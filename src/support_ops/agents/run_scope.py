"""Per-operation run scope, guard, and stage tool context."""

import asyncio
import dataclasses
import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from support_ops.agents.contracts import RouteKind, RunErrorCode, StageName
from support_ops.agents.tool_adapter import serialize_tool_result
from support_ops.domain.actions import AuthorizationResult, ProposedAction
from support_ops.domain.models import AuthContext
from support_ops.services.clock import Clock
from support_ops.tools.context import ToolExecutionContext, ToolInvocationGuard, ToolServices
from support_ops.tools.contracts import (
    EscalateToHumanOutput,
    ExecuteActionOutput,
    GetActionStatusOutput,
)
from support_ops.tools.recorder import InMemoryToolRecorder, ToolCallRecord
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.results import ToolResult
from support_ops.tools.spec import AgentName, ToolName

_ABORT_TOOL_RESPONSE = json.dumps(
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

    def tool_context(self) -> ToolExecutionContext:
        return dataclasses.replace(self._base_context, case_id=self.case_id)

    def capture(
        self,
        *,
        stage: StageName,
        result: ToolResult,
        raw_arguments: str | dict[str, object],
    ) -> None:
        self.stage_results.setdefault(stage, []).append(result)
        if result.status.value != "ok" or result.output is None:
            return
        output = result.output
        if isinstance(output, AuthorizationResult):
            self.authorization = output
            if isinstance(raw_arguments, str):
                self.proposal = ProposedAction.model_validate_json(raw_arguments)
            else:
                self.proposal = ProposedAction.model_validate_json(json.dumps(raw_arguments))
            self.bound_action_id = output.action_id
            self.case_id = output.case_id
            return
        if isinstance(output, EscalateToHumanOutput):
            self.escalation = output
            if self.case_id is None:
                self.case_id = output.case_id
            return
        if isinstance(output, ExecuteActionOutput):
            self.execution = output
            return
        if isinstance(output, GetActionStatusOutput):
            self.last_status = output

    def records(self) -> tuple[ToolCallRecord, ...]:
        return self.recorder.records()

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


@dataclass(slots=True)
class StageToolContext:
    scope: OperationRunScope
    stage: StageName
    agent: AgentName
    stage_tool_budget: int
    abort_code: RunErrorCode | None = None
    admitted_calls: int = 0
    budget_refusals: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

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
                self.abort_code = RunErrorCode.TOOL_BUDGET_EXHAUSTED
                self.budget_refusals += 1
                self.scope.stage_budget_refusals[self.stage] = self.budget_refusals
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
            return serialize_tool_result(result)


class RunToolGuard(ToolInvocationGuard):
    def __init__(self, scope: OperationRunScope) -> None:
        self._scope = scope
        self._resolution_writes = 0
        self._action_escalations = 0
        self._execute_calls = 0

    def admit(self, *, agent: AgentName, spec: Any, arguments: Any) -> str | None:
        name = spec.name.value
        if name == ToolName.PROPOSE_ACTION.value:
            if self._scope.route is not RouteKind.ACTION_REQUEST:
                return "route_forbids_propose"
            if self._resolution_writes >= 1:
                return "write_limit_reached"
            self._resolution_writes += 1
            return None

        if name == ToolName.ESCALATE_TO_HUMAN.value:
            action_id = getattr(arguments, "action_id", None)
            if action_id is not None and action_id != self._scope.bound_action_id:
                return "action_not_bound"
            if action_id is not None and self._scope.bound_action_id is None:
                return "action_not_bound"
            if agent is AgentName.RESOLUTION_AGENT:
                if self._resolution_writes >= 1:
                    return "write_limit_reached"
                self._resolution_writes += 1
                return None
            if agent is AgentName.ACTION_AGENT:
                if self._action_escalations >= 1:
                    return "write_limit_reached"
                self._action_escalations += 1
                return None
            return None

        if name == ToolName.EXECUTE_ACTION.value:
            if self._scope.executable_action_id is None:
                return "action_not_bound"
            if getattr(arguments, "action_id", None) != self._scope.executable_action_id:
                return "action_not_bound"
            if self._execute_calls >= 1:
                return "execute_limit_reached"
            self._execute_calls += 1
            return None

        if name == ToolName.GET_ACTION_STATUS.value:
            if self._scope.bound_action_id is None:
                return "action_not_bound"
            if getattr(arguments, "action_id", None) != self._scope.bound_action_id:
                return "action_not_bound"
            return None

        return None


def new_run_id(now: datetime | None = None) -> str:
    _ = now or datetime.now(UTC)
    return f"RUN-{uuid.uuid4().hex}"
