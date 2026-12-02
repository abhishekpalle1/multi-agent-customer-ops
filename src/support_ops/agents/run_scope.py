"""Run scope: the mutable state and safety constraints of one customer operation.

The controlled mutation boundary for a single orchestrated operation: captured tool
evidence, case and action binding, escalation provenance, tool budgets, stage tool
availability, and the run-level guard on writes and execution. State comes only from
successful ``ToolRegistry`` results or deterministic services, and changes only through this
module's named transitions.
"""

import asyncio
import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from support_ops.agents.contracts import RouteKind, RunErrorCode, StageName
from support_ops.agents.tool_adapter import serialize_tool_result
from support_ops.domain.actions import AuthorizationResult, ProposedAction
from support_ops.domain.models import AuthContext
from support_ops.observability import records as telemetry_records
from support_ops.observability.attributes import Attr, EventName
from support_ops.observability.tracing import add_event, current_span
from support_ops.rag.contracts import PolicyEvidence
from support_ops.services.clock import Clock
from support_ops.tools.context import ToolExecutionContext, ToolInvocationGuard, ToolServices
from support_ops.tools.contracts import (
    EscalateToHumanOutput,
    ExecuteActionOutput,
    GetActionStatusOutput,
    OrderDetails,
    SearchPolicyOutput,
)
from support_ops.tools.errors import ToolErrorCode
from support_ops.tools.recorder import InMemoryToolRecorder, ToolCallRecord
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.results import ToolResult, ToolResultStatus
from support_ops.tools.spec import AgentName, ToolName

ROUTE_FORBIDS_PROPOSE: Final = "route_forbids_propose"
WRITE_LIMIT_REACHED: Final = "write_limit_reached"
ACTION_NOT_BOUND: Final = "action_not_bound"
EXECUTE_LIMIT_REACHED: Final = "execute_limit_reached"

_DEPENDENCY_ERRORS: Final = frozenset({ToolErrorCode.UNAVAILABLE, ToolErrorCode.INTERNAL_ERROR})

_ABORT_TOOL_RESPONSE: Final = json.dumps(
    {
        "status": "error",
        "error": {
            "code": "tool_budget_exhausted",
            "message": "The stage tool budget has been exhausted.",
            "retryable": False,
            "fields": [],
        },
    },
    sort_keys=True,
    separators=(",", ":"),
)

# Stage tool availability: a successful call retires the tools whose further use cannot add
# evidence to the stage's result. ``OrderAgentResult`` describes one order, so one successful
# ``get_order`` ends Order tool use and discovery runs at most once. Transient failures retire
# nothing, so bounded recovery stays possible. Agents without an entry keep every tool.
_RETIRED_AFTER_SUCCESS: Final[Mapping[AgentName, Mapping[str, frozenset[str]]]] = {
    AgentName.ORDER_AGENT: {
        ToolName.LIST_CUSTOMER_ORDERS.value: frozenset({ToolName.LIST_CUSTOMER_ORDERS.value}),
        ToolName.GET_ORDER.value: frozenset(
            {ToolName.GET_ORDER.value, ToolName.LIST_CUSTOMER_ORDERS.value}
        ),
    },
}

# A definitive answer retires tools too: a ``get_order`` miss (missing and not-owned orders are
# the same ``not_found``) must end in NOT_FOUND, never in an answer about another order.
# Transient errors (``unavailable``, ``internal_error``, ...) are absent and retire nothing.
_RETIRED_AFTER_ERROR: Final[
    Mapping[AgentName, Mapping[tuple[str, ToolErrorCode], frozenset[str]]]
] = {
    AgentName.ORDER_AGENT: {
        (ToolName.GET_ORDER.value, ToolErrorCode.NOT_FOUND): frozenset(
            {ToolName.GET_ORDER.value, ToolName.LIST_CUSTOMER_ORDERS.value}
        ),
    },
}


@dataclass(slots=True)
class OperationRunScope:
    auth: AuthContext
    trace_id: str
    services: ToolServices
    registry: ToolRegistry
    clock: Clock
    run_tool_budget: int
    route: RouteKind | None = None
    case_id: str | None = None
    recorder: InMemoryToolRecorder = field(default_factory=InMemoryToolRecorder)
    run_admitted_calls: int = 0

    authorization: AuthorizationResult | None = None
    proposal: ProposedAction | None = None
    bound_action_id: str | None = None
    executable_action_id: str | None = None
    escalation: EscalateToHumanOutput | None = None
    escalation_source: AgentName | None = None
    """Agent whose successful ``escalate_to_human`` call produced ``escalation``; ``None``
    when the orchestrator escalated deterministically."""
    execution: ExecuteActionOutput | None = None
    last_status: GetActionStatusOutput | None = None

    stage_results: dict[StageName, list[ToolResult]] = field(default_factory=dict)
    stage_budget_refusals: dict[StageName, int] = field(default_factory=dict)
    _base_context: ToolExecutionContext = field(init=False, repr=False)
    guard: "RunToolGuard" = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.guard = RunToolGuard(self)
        self._base_context = ToolExecutionContext(
            auth=self.auth,
            trace_id=self.trace_id,
            case_id=None,
            services=self.services,
            recorder=self.recorder,
            clock=self.clock,
            guard=self.guard,
        )

    # --- transitions --------------------------------------------------------------------

    def enter_route(self, route: RouteKind) -> None:
        if self.route is not None:
            raise RuntimeError("The route is decided once per run.")
        self.route = route

    def tool_context(self) -> ToolExecutionContext:
        """A per-call context carrying the current case. The recorder and the sequence
        counter are shared with every other call of this run."""
        return dataclasses.replace(self._base_context, case_id=self.case_id)

    def capture(
        self,
        *,
        stage: StageName,
        result: ToolResult,
        raw_arguments: str | dict[str, object],
    ) -> None:
        self.stage_results.setdefault(stage, []).append(result)
        if result.status is not ToolResultStatus.OK or result.output is None:
            return
        output = result.output
        if isinstance(output, AuthorizationResult):
            self.authorization = output
            raw = raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments)
            self.proposal = ProposedAction.model_validate_json(raw)
            self.bound_action_id = output.action_id
            # The action's case always wins: also for a duplicate stored in another case,
            # and ``None`` for an unpersisted refusal.
            self.case_id = output.case_id
        elif isinstance(output, EscalateToHumanOutput):
            self.record_escalation(output, source=self._recorded_agent(result.tool_call_id))
        elif isinstance(output, ExecuteActionOutput):
            self.execution = output
        elif isinstance(output, GetActionStatusOutput):
            self.last_status = output

    def record_escalation(
        self, escalation: EscalateToHumanOutput, *, source: AgentName | None
    ) -> None:
        """An escalation adopts its case only when the run has none yet. ``source`` is the
        agent of the recorded tool call, or ``None`` for a deterministic escalation."""
        self.escalation = escalation
        self.escalation_source = source
        if self.case_id is None:
            self.case_id = escalation.case_id

    def record_status_check(self, status: GetActionStatusOutput) -> None:
        self.last_status = status

    def permit_execution(self) -> str:
        """Bind the single executable action, immediately before the Action stage. Only an
        authorization that permits execution can be bound."""
        authorization = self.authorization
        if (
            authorization is None
            or not authorization.execution_permitted
            or authorization.action_id is None
        ):
            raise RuntimeError("Execution is not permitted for this run.")
        self.executable_action_id = authorization.action_id
        return authorization.action_id

    def stage_context(
        self,
        *,
        stage: StageName,
        agent: AgentName,
        stage_tool_budget: int,
    ) -> "StageToolContext":
        return StageToolContext(
            scope=self,
            stage=stage,
            agent=agent,
            stage_tool_budget=stage_tool_budget,
        )

    # --- captured evidence --------------------------------------------------------------

    def records(self) -> tuple[ToolCallRecord, ...]:
        return self.recorder.records()

    def ordered_records(self) -> tuple[ToolCallRecord, ...]:
        return tuple(sorted(self.records(), key=lambda record: record.sequence))

    def execute_admitted(self) -> bool:
        """Whether an ``execute_action`` call reached its handler (outcome may be unknown)."""
        return any(
            record.tool_name == ToolName.EXECUTE_ACTION.value and record.handler_invoked
            for record in self.records()
        )

    def captured_order(self, stage: StageName) -> OrderDetails | None:
        """First successful ``get_order`` output captured in ``stage``."""
        for result in self._ok_results(stage):
            if isinstance(result.output, OrderDetails):
                return result.output
        return None

    def retrieved_policy_section_ids(self, stage: StageName) -> tuple[str, ...]:
        """Rule sections returned by admitted ``search_policy`` calls in ``stage``, first-seen
        order. This is the retrieval candidate set, not a selection and not a citation."""
        sections: dict[str, None] = {}
        for result in self._ok_results(stage):
            if isinstance(result.output, SearchPolicyOutput):
                sections.update(dict.fromkeys(result.output.section_ids))
        return tuple(sections)

    def policy_evidence(self, stage: StageName) -> tuple[PolicyEvidence, ...]:
        """Evidence returned by successful policy tool calls in ``stage``, in capture order."""
        evidence: list[PolicyEvidence] = []
        for result in self._ok_results(stage):
            if isinstance(result.output, SearchPolicyOutput):
                evidence.extend(result.output.evidence)
        return tuple(evidence)

    def dependency_failed(self, stage: StageName) -> bool:
        """Whether a tool in ``stage`` failed because a dependency was unavailable."""
        return any(
            result.status is ToolResultStatus.ERROR
            and result.error is not None
            and result.error.code in _DEPENDENCY_ERRORS
            for result in self.stage_results.get(stage, [])
        )

    def _ok_results(self, stage: StageName) -> list[ToolResult]:
        return [
            result
            for result in self.stage_results.get(stage, [])
            if result.status is ToolResultStatus.OK and result.output is not None
        ]

    def _recorded_agent(self, tool_call_id: str) -> AgentName | None:
        for record in self.records():
            if record.tool_call_id == tool_call_id:
                return record.agent_name
        return None


@dataclass(slots=True)
class StageToolContext:
    """SDK run context for one agent stage. Tool calls of the stage are serialized through
    ``invoke_tool``, which enforces budgets before anything reaches the registry. Tool
    availability for the stage's next model turn is decided by ``tool_enabled``."""

    scope: OperationRunScope
    stage: StageName
    agent: AgentName
    stage_tool_budget: int
    abort_code: RunErrorCode | None = None
    admitted_calls: int = 0
    budget_refusals: int = 0
    retired_tools: set[str] = field(default_factory=set)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def tool_enabled(self, tool_name: str) -> bool:
        """Whether ``tool_name`` is offered to the model on this stage's next turn."""
        return tool_name not in self.retired_tools

    async def invoke_tool(
        self,
        tool_name: str,
        raw: str,
        *,
        provider_tool_call_id: str | None,
    ) -> str:
        async with self._lock:
            if self.abort_code is not None:
                return _ABORT_TOOL_RESPONSE
            if (
                self.admitted_calls >= self.stage_tool_budget
                or self.scope.run_admitted_calls >= self.scope.run_tool_budget
            ):
                # Refused before the registry: no ToolCallRecord, only a refusal count.
                self.abort_code = RunErrorCode.TOOL_BUDGET_EXHAUSTED
                self.budget_refusals += 1
                self.scope.stage_budget_refusals[self.stage] = self.budget_refusals
                add_event(
                    current_span(),
                    EventName.BUDGET_REFUSED,
                    {Attr.TOOL_NAME: telemetry_records.safe_tool_name(tool_name)},
                )
                return _ABORT_TOOL_RESPONSE
            self.admitted_calls += 1
            self.scope.run_admitted_calls += 1
            result = await self.scope.registry.invoke(
                self.scope.tool_context(),
                agent=self.agent,
                tool_name=tool_name,
                arguments=raw,
                provider_tool_call_id=provider_tool_call_id,
            )
            raw_payload: str | dict[str, object]
            try:
                raw_payload = json.loads(raw)
            except json.JSONDecodeError:
                raw_payload = raw
            self.scope.capture(stage=self.stage, result=result, raw_arguments=raw_payload)
            self.retired_tools.update(_retired_by(self.agent, tool_name, result))
            return serialize_tool_result(result)


def _retired_by(agent: AgentName, tool_name: str, result: ToolResult) -> frozenset[str]:
    if result.status is ToolResultStatus.OK:
        return _RETIRED_AFTER_SUCCESS.get(agent, {}).get(tool_name, frozenset())
    if result.error is None:
        return frozenset()
    return _RETIRED_AFTER_ERROR.get(agent, {}).get((tool_name, result.error.code), frozenset())


class RunToolGuard(ToolInvocationGuard):
    """Run-level write limits and action binding, applied by the registry after argument
    parsing and before the handler. A call counts as soon as it is admitted. The check
    order and the reason strings are part of the recorded audit contract."""

    def __init__(self, scope: OperationRunScope) -> None:
        self._scope = scope
        self._resolution_writes = 0
        self._action_escalations = 0
        self._execute_calls = 0

    def admit(self, *, agent: AgentName, spec: Any, arguments: Any) -> str | None:
        name = spec.name.value
        if name == ToolName.PROPOSE_ACTION.value:
            if self._scope.route is not RouteKind.ACTION_REQUEST:
                return ROUTE_FORBIDS_PROPOSE
            if self._resolution_writes >= 1:
                return WRITE_LIMIT_REACHED
            self._resolution_writes += 1
            return None

        if name == ToolName.ESCALATE_TO_HUMAN.value:
            action_id = getattr(arguments, "action_id", None)
            if action_id is not None and action_id != self._scope.bound_action_id:
                return ACTION_NOT_BOUND
            if action_id is not None and self._scope.bound_action_id is None:
                return ACTION_NOT_BOUND
            if agent is AgentName.RESOLUTION_AGENT:
                if self._resolution_writes >= 1:
                    return WRITE_LIMIT_REACHED
                self._resolution_writes += 1
                return None
            if agent is AgentName.ACTION_AGENT:
                if self._action_escalations >= 1:
                    return WRITE_LIMIT_REACHED
                self._action_escalations += 1
                return None
            return None

        if name == ToolName.EXECUTE_ACTION.value:
            if self._scope.executable_action_id is None:
                return ACTION_NOT_BOUND
            if getattr(arguments, "action_id", None) != self._scope.executable_action_id:
                return ACTION_NOT_BOUND
            if self._execute_calls >= 1:
                return EXECUTE_LIMIT_REACHED
            self._execute_calls += 1
            return None

        if name == ToolName.GET_ACTION_STATUS.value:
            if self._scope.bound_action_id is None:
                return ACTION_NOT_BOUND
            if getattr(arguments, "action_id", None) != self._scope.bound_action_id:
                return ACTION_NOT_BOUND
            return None

        return None
