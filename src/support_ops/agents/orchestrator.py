"""Orchestrator: what runs, and in what order.

Owns the deterministic customer-operation workflow: Triage, routing, concurrent Order and
Policy work, Resolution, the conditional Action stage, the final outcome, and result
assembly. Python controls every transition; models never choose the next agent.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated

from pydantic import Field, StringConstraints, model_validator

from support_ops.agents.assembly import (
    assemble_result,
    build_action_ref,
    build_escalation_ref,
    new_run_id,
)
from support_ops.agents.contracts import (
    ActionAgentResult,
    AgentOutputs,
    CustomerIntent,
    CustomerOperationResult,
    EscalationRef,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionAgentResult,
    ResolutionKind,
    RouteKind,
    RoutingDecision,
    RunErrorCode,
    RunOutcome,
    StageName,
    StageRecord,
    StageStatus,
)
from support_ops.agents.decisions import (
    OutcomeEvidence,
    decide_outcome,
    merge_parallel,
    plan_route,
    verify_order,
    verify_policy,
    verify_resolution,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.model_provider import ChatModel, open_chat_model
from support_ops.agents.rendering import (
    INTERNAL_ERROR_MESSAGE,
    action_input,
    compose_customer_message,
    resolution_input,
    specialist_input,
    triage_input,
)
from support_ops.agents.run_scope import OperationRunScope
from support_ops.agents.runtime import AgentRuntime
from support_ops.agents.sdk_runtime import OpenAIAgentsRuntime
from support_ops.agents.stages import StageRunner
from support_ops.config import Settings
from support_ops.domain.actions import AuthorizationResult
from support_ops.domain.enums import EscalationReasonCode, Role
from support_ops.domain.models import AuthContext, DomainModel
from support_ops.observability import records as telemetry_records
from support_ops.observability.attributes import Attr, EventName, SpanKindLabel, SpanName
from support_ops.observability.model_hooks import ModelTelemetry
from support_ops.observability.redaction import safe_error_type
from support_ops.observability.tracing import (
    Span,
    add_event,
    current_span,
    mark_error,
    span,
)
from support_ops.observability.tracing import record as record_telemetry
from support_ops.services.clock import Clock
from support_ops.tools.context import TRACE_ID_PATTERN, ToolServices
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName

_CLARIFY_REQUEST = "Could you clarify what help you need?"
_CLARIFY_POLICY_DETAIL = "Please share the specific policy detail you want checked."
_CLARIFY_ORDER_DETAIL = "I need one more order detail to continue."


class CustomerOperationRequest(DomainModel):
    auth: AuthContext
    message: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    trace_id: str | None = Field(default=None)

    @model_validator(mode="after")
    def _shape(self) -> "CustomerOperationRequest":
        if self.auth.role is not Role.CUSTOMER or self.auth.customer_id is None:
            raise ValueError("Customer operations require customer auth with customer_id.")
        if self.trace_id is not None and TRACE_ID_PATTERN.fullmatch(self.trace_id) is None:
            raise ValueError("trace_id is invalid.")
        return self


@dataclass(slots=True)
class _RunProgress:
    """What the route handlers learned so far, besides the captured tool evidence."""

    stages: list[StageRecord] = field(default_factory=list)
    outputs: AgentOutputs = field(default_factory=AgentOutputs)
    run_error: RunErrorCode | None = None
    clarification: str | None = None
    informational: str | None = None
    escalation: EscalationRef | None = None

    def add(self, record: StageRecord) -> None:
        self.stages.append(record)

    def record_output(self, **outputs: object) -> None:
        self.outputs = self.outputs.model_copy(update=outputs)


@dataclass(slots=True)
class CustomerOperationOrchestrator:
    runtime: AgentRuntime
    registry: ToolRegistry
    services: ToolServices
    clock: Clock
    limits: OrchestrationLimits
    agent_model: str

    async def run(self, request: CustomerOperationRequest) -> CustomerOperationResult:
        """Run one customer operation.

        Never raises for business or infrastructure failures: every ``Exception`` becomes a
        valid INTERNAL_ERROR result without exception detail. ``CancelledError`` and other
        ``BaseException``s propagate.
        """
        started = self.clock.now()
        scope = OperationRunScope(
            auth=request.auth,
            trace_id=request.trace_id or f"trace-{uuid.uuid4().hex}",
            services=self.services,
            registry=self.registry,
            clock=self.clock,
            run_tool_budget=self.limits.run_tool_budget,
        )
        progress = _RunProgress()
        with span(SpanName.CUSTOMER_OPERATION, SpanKindLabel.CHAIN) as root:
            contained: Exception | None = None
            try:
                await self._run_route(request, scope, progress)
                result = await self._finish(scope, progress, started)
            except Exception as exc:
                contained = exc
                result = self._contained_failure(scope, progress, started)
            _observe_operation(root, result, contained)
            return result

    # --- routes -------------------------------------------------------------------------

    async def _run_route(
        self, request: CustomerOperationRequest, scope: OperationRunScope, progress: _RunProgress
    ) -> None:
        stages = self._stages()
        triage = await stages.run_agent(
            scope, AgentName.TRIAGE_AGENT, triage_input(request.message), RoutingDecision
        )
        progress.add(triage.record)
        if triage.output is None:
            progress.run_error = triage.error
            return
        progress.record_output(triage=triage.output)
        route, escalation_reason = plan_route(triage.output)
        scope.enter_route(route)
        if route is RouteKind.DIRECT_ESCALATION:
            await self._escalate(
                scope,
                progress,
                escalation_reason or EscalationReasonCode.CUSTOMER_REQUESTED_HUMAN,
            )
        elif route is RouteKind.CLARIFICATION:
            progress.clarification = triage.output.clarification_question or _CLARIFY_REQUEST
        elif route is RouteKind.ORDER_INFO:
            await self._order_info(request, scope, progress, triage.output)
        elif route is RouteKind.POLICY_INFO:
            await self._policy_info(request, scope, progress, triage.output)
        else:
            await self._order_policy_resolution(request, scope, progress, triage.output, route)

    async def _order_info(
        self,
        request: CustomerOperationRequest,
        scope: OperationRunScope,
        progress: _RunProgress,
        triage: RoutingDecision,
    ) -> None:
        order = await self._stages().run_agent(
            scope,
            AgentName.ORDER_AGENT,
            specialist_input(request.message, triage, answer_customer=True),
            OrderAgentResult,
        )
        progress.add(order.record)
        if order.output is None:
            progress.run_error = order.error
            return
        progress.record_output(order=order.output)
        progress.run_error = self._verify_order(scope, order.output)
        if progress.run_error is not None:
            return
        if order.output.status is OrderLookupStatus.RESOLVED:
            progress.informational = order.output.customer_answer
        else:
            progress.clarification = order.output.clarification_question

    async def _policy_info(
        self,
        request: CustomerOperationRequest,
        scope: OperationRunScope,
        progress: _RunProgress,
        triage: RoutingDecision,
    ) -> None:
        policy = await self._stages().run_agent(
            scope,
            AgentName.POLICY_AGENT,
            specialist_input(request.message, triage, answer_customer=True),
            PolicyAgentResult,
        )
        progress.add(policy.record)
        if policy.output is None:
            progress.run_error = policy.error
            return
        progress.record_output(policy=policy.output)
        progress.run_error = self._verify_policy(scope, policy.output)
        if progress.run_error is not None:
            return
        if policy.output.status is PolicyEvidenceStatus.CONFLICTING:
            await self._escalate(scope, progress, EscalationReasonCode.POLICY_UNCLEAR)
        elif policy.output.status is PolicyEvidenceStatus.INSUFFICIENT:
            if triage.intent is CustomerIntent.POLICY_QUESTION:
                progress.clarification = _CLARIFY_POLICY_DETAIL
            else:
                await self._escalate(scope, progress, EscalationReasonCode.UNSUPPORTED_REQUEST)
        else:
            progress.informational = policy.output.customer_answer

    async def _order_policy_resolution(
        self,
        request: CustomerOperationRequest,
        scope: OperationRunScope,
        progress: _RunProgress,
        triage: RoutingDecision,
        route: RouteKind,
    ) -> None:
        """ORDER_POLICY_INFO and ACTION_REQUEST: Order and Policy concurrently, then
        Resolution, then (ACTION_REQUEST only) Action when execution is permitted."""
        stages = self._stages()
        answer_customer = route is RouteKind.ORDER_POLICY_INFO
        with span(SpanName.ORDER_POLICY_PARALLEL, SpanKindLabel.CHAIN):
            order, policy = await asyncio.gather(
                stages.run_agent(
                    scope,
                    AgentName.ORDER_AGENT,
                    specialist_input(request.message, triage, answer_customer=answer_customer),
                    OrderAgentResult,
                ),
                stages.run_agent(
                    scope,
                    AgentName.POLICY_AGENT,
                    specialist_input(request.message, triage, answer_customer=answer_customer),
                    PolicyAgentResult,
                ),
            )
        progress.add(order.record)
        progress.add(policy.record)
        progress.record_output(order=order.output, policy=policy.output)
        merged, merged_error = merge_parallel(order.error, policy.error, order.output)
        if merged is RunOutcome.INTERNAL_ERROR:
            progress.run_error = merged_error
            return
        if merged is RunOutcome.NEEDS_CLARIFICATION:
            question = order.output.clarification_question if order.output is not None else None
            progress.clarification = question or _CLARIFY_ORDER_DETAIL
            return
        if order.output is None or policy.output is None:
            # Unreachable: a stage without output always carries an error merged above.
            progress.run_error = RunErrorCode.INTERNAL
            return
        verification_error = self._verify_specialists(scope, order.output, policy.output)
        if verification_error is not None:
            progress.run_error = verification_error
            return
        await self._resolution(request, scope, progress, triage, route, order.output, policy.output)

    async def _resolution(
        self,
        request: CustomerOperationRequest,
        scope: OperationRunScope,
        progress: _RunProgress,
        triage: RoutingDecision,
        route: RouteKind,
        order: OrderAgentResult,
        policy: PolicyAgentResult,
    ) -> None:
        action_mode = route is RouteKind.ACTION_REQUEST
        resolution = await self._stages().run_agent(
            scope,
            AgentName.RESOLUTION_AGENT,
            resolution_input(
                mode="action" if action_mode else "informational",
                customer_message=request.message,
                triage=triage,
                order=order,
                policy=policy,
                verified_order=scope.captured_order(StageName.ORDER),
                policy_evidence=scope.policy_evidence(StageName.POLICY),
            ),
            ResolutionAgentResult,
        )
        progress.add(resolution.record)
        progress.record_output(resolution=resolution.output)
        result = resolution.output
        if result is None:
            progress.run_error = resolution.error
            return
        progress.run_error = verify_resolution(result.kind, action_mode=action_mode)
        if progress.run_error is not None:
            _verification_failed(StageName.RESOLUTION, progress.run_error)
            return
        if result.kind is ResolutionKind.NEEDS_CLARIFICATION:
            progress.clarification = result.clarification_question
        elif result.kind is ResolutionKind.INFORMATIONAL:
            progress.informational = result.customer_answer
        elif result.kind is ResolutionKind.ESCALATED:
            # The escalation must be a captured tool result, not the agent's claim.
            if scope.escalation is None:
                progress.run_error = RunErrorCode.UNVERIFIED_AGENT_OUTPUT
                _verification_failed(StageName.RESOLUTION, progress.run_error)
                return
            progress.escalation = build_escalation_ref(
                scope.escalation, source=scope.escalation_source
            )
        if not action_mode:
            return
        if result.kind is ResolutionKind.PROPOSED and scope.authorization is None:
            progress.run_error = RunErrorCode.UNVERIFIED_AGENT_OUTPUT
            _verification_failed(StageName.RESOLUTION, progress.run_error)
            return
        authorization = scope.authorization
        if authorization is not None and authorization.execution_permitted:
            await self._action(scope, progress, authorization)

    async def _action(
        self,
        scope: OperationRunScope,
        progress: _RunProgress,
        authorization: AuthorizationResult,
    ) -> None:
        """Admit the Action agent for the one authorized action. Deny and approval-required
        decisions never reach this point."""
        scope.permit_execution()
        action = await self._stages().run_agent(
            scope,
            AgentName.ACTION_AGENT,
            action_input(authorization, scope.proposal),
            ActionAgentResult,
        )
        progress.add(action.record)
        progress.record_output(action=action.output)
        if action.output is None:
            progress.run_error = action.error

    # --- deterministic steps ------------------------------------------------------------

    def _verify_specialists(
        self, scope: OperationRunScope, order: OrderAgentResult, policy: PolicyAgentResult
    ) -> RunErrorCode | None:
        return self._verify_order(scope, order) or self._verify_policy(scope, policy)

    def _verify_order(
        self, scope: OperationRunScope, order: OrderAgentResult
    ) -> RunErrorCode | None:
        captured = scope.captured_order(StageName.ORDER)
        error = verify_order(
            order,
            verified_order_id=captured.order_id if captured is not None else None,
            verified_item_ids=(
                {item.order_item_id for item in captured.items} if captured is not None else set()
            ),
            dependency_failed=scope.dependency_failed(StageName.ORDER),
        )
        if error is not None:
            _verification_failed(StageName.ORDER, error)
        return error

    def _verify_policy(
        self, scope: OperationRunScope, policy: PolicyAgentResult
    ) -> RunErrorCode | None:
        error = verify_policy(
            policy,
            retrieved_section_ids=set(scope.retrieved_policy_section_ids(StageName.POLICY)),
            dependency_failed=scope.dependency_failed(StageName.POLICY),
        )
        if error is not None:
            _verification_failed(StageName.POLICY, error)
        return error

    async def _escalate(
        self,
        scope: OperationRunScope,
        progress: _RunProgress,
        reason_code: EscalationReasonCode,
    ) -> None:
        escalation = await self._stages().escalate(scope, reason_code)
        progress.add(escalation.record)
        progress.run_error = escalation.error
        if escalation.output is not None:
            progress.escalation = build_escalation_ref(escalation.output, source=None)

    async def _finish(
        self, scope: OperationRunScope, progress: _RunProgress, started: datetime
    ) -> CustomerOperationResult:
        execute_admitted = scope.execute_admitted()
        status_check = None
        if scope.execution is None and execute_admitted:
            # An admitted execute whose result was lost (e.g. a stage timeout): read the
            # persisted status instead of retrying.
            checked = await self._stages().check_action_status(scope)
            progress.add(checked.record)
            status_check = checked.output.action_status if checked.output is not None else None

        if progress.escalation is None and scope.escalation is not None:
            progress.escalation = build_escalation_ref(
                scope.escalation, source=scope.escalation_source
            )
        outcome, error_code = decide_outcome(
            OutcomeEvidence(
                authorization=scope.authorization,
                execution_status=(
                    scope.execution.action_status if scope.execution is not None else None
                ),
                execute_admitted=execute_admitted,
                status_check=status_check,
                escalation_captured=scope.escalation is not None,
                run_error=progress.run_error,
                stage_failed=any(stage.status is StageStatus.FAILED for stage in progress.stages),
                clarification_requested=progress.clarification is not None,
            )
        )
        action = build_action_ref(scope)
        return assemble_result(
            scope=scope,
            agent_model=self.agent_model,
            outcome=outcome,
            error_code=error_code,
            route=scope.route or RouteKind.CLARIFICATION,
            action=action,
            escalation=progress.escalation,
            agent_outputs=progress.outputs,
            stages=tuple(progress.stages),
            customer_message=compose_customer_message(
                outcome=outcome,
                informational_text=progress.informational,
                clarification_question=progress.clarification,
                action=action,
                escalation=progress.escalation,
            ),
            started_at=started,
            completed_at=self.clock.now(),
        )

    def _contained_failure(
        self, scope: OperationRunScope, progress: _RunProgress, started: datetime
    ) -> CustomerOperationResult:
        """Minimal valid result after an unexpected exception: no action, escalation, or
        citation claims and no exception detail. Built directly so that it does not depend
        on any assembly step that may have failed."""
        return CustomerOperationResult(
            run_id=new_run_id(),
            trace_id=scope.trace_id,
            agent_model=self.agent_model,
            outcome=RunOutcome.INTERNAL_ERROR,
            error_code=RunErrorCode.INTERNAL,
            route=scope.route or RouteKind.CLARIFICATION,
            case_id=scope.case_id,
            agent_outputs=AgentOutputs(),
            stages=tuple(progress.stages),
            tool_calls=scope.ordered_records(),
            customer_message=INTERNAL_ERROR_MESSAGE,
            started_at=started,
            completed_at=self.clock.now(),
        )

    def _stages(self) -> StageRunner:
        return StageRunner(runtime=self.runtime, clock=self.clock, limits=self.limits)


def _verification_failed(stage: StageName, error: RunErrorCode) -> None:
    """Telemetry-only marker on the operation span; the decision was already made."""
    add_event(
        current_span(),
        EventName.VERIFICATION_FAILED,
        {Attr.STAGE: stage.value, Attr.ERROR_CODE: error.value},
    )


def _observe_operation(
    root: Span, result: CustomerOperationResult, contained: Exception | None
) -> None:
    """Derived view of the authoritative result; never changes it."""
    record_telemetry(root, lambda: telemetry_records.operation_attributes(result))
    if contained is not None:
        mark_error(root, safe_error_type(contained))
    elif result.error_code is not None and telemetry_records.is_operational_run_error(
        result.error_code
    ):
        mark_error(root, result.error_code.value)


def build_customer_operation_orchestrator(
    settings: Settings,
    registry: ToolRegistry,
    services: ToolServices,
    *,
    clock: Clock,
    chat_model: ChatModel,
) -> CustomerOperationOrchestrator:
    """Production wiring. ``registry`` stays a parameter so the Phase 7 harness can inject
    its evaluation registry. The caller owns ``chat_model``'s provider client and must
    close it; this function never creates one."""
    runtime = OpenAIAgentsRuntime(
        model=chat_model,
        registry=registry,
        model_telemetry=ModelTelemetry(model_name=settings.agent_model or ""),
    )
    return CustomerOperationOrchestrator(
        runtime=runtime,
        registry=registry,
        services=services,
        clock=clock,
        limits=OrchestrationLimits(),
        agent_model=settings.agent_model or "",
    )


@asynccontextmanager
async def open_customer_operation_orchestrator(
    settings: Settings,
    registry: ToolRegistry,
    services: ToolServices,
    *,
    clock: Clock,
) -> AsyncIterator[CustomerOperationOrchestrator]:
    """An orchestrator that owns its Gemini client for the scope of the ``async with``;
    the client is closed before the scope, and so the owning event loop, exits."""
    async with open_chat_model(settings) as chat_model:
        yield build_customer_operation_orchestrator(
            settings, registry, services, clock=clock, chat_model=chat_model
        )
