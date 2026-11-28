"""Phase 6 customer-operation orchestrator."""

import asyncio
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, TypeVar

from pydantic import Field, StringConstraints, model_validator
from sqlalchemy.exc import OperationalError

from support_ops.agents.contracts import (
    ActionAgentResult,
    ActionRef,
    AgentOutputs,
    CustomerIntent,
    CustomerOperationResult,
    EscalationRef,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyCitation,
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
    decide_outcome,
    merge_parallel,
    outcome_for_status,
    plan_route,
    verify_order,
    verify_policy,
    verify_resolution,
)
from support_ops.agents.definitions import AGENT_DEFINITIONS, OrchestrationLimits
from support_ops.agents.openai_sdk_runtime import build_chat_model
from support_ops.agents.rendering import compose_customer_message, render_stage_input
from support_ops.agents.run_scope import OperationRunScope, new_run_id
from support_ops.agents.runtime import AgentRuntime, StageFailure, StageRequest
from support_ops.agents.sdk_runtime import OpenAIAgentsRuntime
from support_ops.config import Settings
from support_ops.domain.enums import (
    ActionStatus,
    EscalationReasonCode,
    Role,
)
from support_ops.domain.models import AuthContext, DomainModel
from support_ops.services.clock import Clock
from support_ops.tools.context import TRACE_ID_PATTERN, ToolServices
from support_ops.tools.contracts import (
    EscalateToHumanOutput,
    GetActionStatusOutput,
    OrderDetails,
    RetrievePolicySectionOutput,
    SearchPolicyOutput,
)
from support_ops.tools.errors import ToolErrorCode
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName

_AGENT_LIMITS = {item.name: item.max_turns for item in AGENT_DEFINITIONS}
_AGENT_STAGE = {
    AgentName.TRIAGE_AGENT: StageName.TRIAGE,
    AgentName.ORDER_AGENT: StageName.ORDER,
    AgentName.POLICY_AGENT: StageName.POLICY,
    AgentName.RESOLUTION_AGENT: StageName.RESOLUTION,
    AgentName.ACTION_AGENT: StageName.ACTION,
}
TStageOutput = TypeVar("TStageOutput")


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
class CustomerOperationOrchestrator:
    runtime: AgentRuntime
    registry: ToolRegistry
    services: ToolServices
    clock: Clock
    limits: OrchestrationLimits
    agent_model: str

    async def run(self, request: CustomerOperationRequest) -> CustomerOperationResult:
        started = self.clock.now()
        trace_id = request.trace_id or f"trace-{uuid.uuid4().hex}"
        scope = OperationRunScope(
            auth=request.auth,
            trace_id=trace_id,
            services=self.services,
            registry=self.registry,
            clock=self.clock,
            run_tool_budget=self.limits.run_tool_budget,
        )
        stages: list[StageRecord] = []
        outputs = AgentOutputs()
        route = RouteKind.CLARIFICATION
        run_error: RunErrorCode | None = None
        clarification_question: str | None = None
        informational_text: str | None = None
        escalation_ref: EscalationRef | None = None

        triage, triage_err, triage_stage = await self._run_agent_stage(
            scope=scope,
            agent=AgentName.TRIAGE_AGENT,
            payload={"customer_message": request.message},
            expected_type=RoutingDecision,
        )
        stages.append(triage_stage)
        if triage is None:
            run_error = triage_err
            route = RouteKind.CLARIFICATION
        else:
            outputs = outputs.model_copy(update={"triage": triage})
            route, route_escalation_reason = plan_route(triage)
            scope.route = route
            if route is RouteKind.DIRECT_ESCALATION:
                escalated, stage, err = await self._deterministic_escalation(
                    scope,
                    reason_code=route_escalation_reason
                    or EscalationReasonCode.CUSTOMER_REQUESTED_HUMAN,
                    source=None,
                )
                stages.append(stage)
                if escalated is not None:
                    escalation_ref = escalated
                run_error = err
            elif route is RouteKind.CLARIFICATION:
                clarification_question = triage.clarification_question or (
                    "Could you clarify what help you need?"
                )
            elif route is RouteKind.ORDER_INFO:
                order, order_err, stage = await self._run_agent_stage(
                    scope=scope,
                    agent=AgentName.ORDER_AGENT,
                    payload={
                        "customer_message": request.message,
                        "routing": {
                            "intent": triage.intent.value,
                            "request_reason": (
                                triage.request_reason.value if triage.request_reason else None
                            ),
                        },
                        "answer_customer": True,
                    },
                    expected_type=OrderAgentResult,
                )
                stages.append(stage)
                if order is None:
                    run_error = order_err
                else:
                    outputs = outputs.model_copy(update={"order": order})
                    if order.status is OrderLookupStatus.RESOLVED:
                        informational_text = order.customer_answer
                    else:
                        clarification_question = order.clarification_question
            elif route is RouteKind.POLICY_INFO:
                policy, policy_err, stage = await self._run_agent_stage(
                    scope=scope,
                    agent=AgentName.POLICY_AGENT,
                    payload={
                        "customer_message": request.message,
                        "routing": {
                            "intent": triage.intent.value,
                            "request_reason": (
                                triage.request_reason.value if triage.request_reason else None
                            ),
                        },
                        "answer_customer": True,
                    },
                    expected_type=PolicyAgentResult,
                )
                stages.append(stage)
                if policy is None:
                    run_error = policy_err
                else:
                    outputs = outputs.model_copy(update={"policy": policy})
                    if policy.status is PolicyEvidenceStatus.CONFLICTING:
                        escalated, esc_stage, err = await self._deterministic_escalation(
                            scope,
                            reason_code=EscalationReasonCode.POLICY_UNCLEAR,
                            source=None,
                        )
                        stages.append(esc_stage)
                        escalation_ref = escalated
                        run_error = err
                    elif policy.status is PolicyEvidenceStatus.INSUFFICIENT:
                        if triage.intent is CustomerIntent.POLICY_QUESTION:
                            clarification_question = (
                                "Please share the specific policy detail you want checked."
                            )
                        else:
                            escalated, esc_stage, err = await self._deterministic_escalation(
                                scope,
                                reason_code=EscalationReasonCode.UNSUPPORTED_REQUEST,
                                source=None,
                            )
                            stages.append(esc_stage)
                            escalation_ref = escalated
                            run_error = err
                    else:
                        informational_text = policy.customer_answer
            else:
                order_task = self._run_agent_stage(
                    scope=scope,
                    agent=AgentName.ORDER_AGENT,
                    payload={
                        "customer_message": request.message,
                        "routing": {
                            "intent": triage.intent.value,
                            "request_reason": (
                                triage.request_reason.value if triage.request_reason else None
                            ),
                        },
                        "answer_customer": route is RouteKind.ORDER_POLICY_INFO,
                    },
                    expected_type=OrderAgentResult,
                )
                policy_task = self._run_agent_stage(
                    scope=scope,
                    agent=AgentName.POLICY_AGENT,
                    payload={
                        "customer_message": request.message,
                        "routing": {
                            "intent": triage.intent.value,
                            "request_reason": (
                                triage.request_reason.value if triage.request_reason else None
                            ),
                        },
                        "answer_customer": route is RouteKind.ORDER_POLICY_INFO,
                    },
                    expected_type=PolicyAgentResult,
                )
                (
                    (order, order_err, order_stage),
                    (policy, policy_err, policy_stage),
                ) = await asyncio.gather(order_task, policy_task)
                stages.extend((order_stage, policy_stage))
                outputs = outputs.model_copy(update={"order": order, "policy": policy})
                branch_outcome, merged_err = merge_parallel(order_err, policy_err, order)
                if branch_outcome is RunOutcome.INTERNAL_ERROR:
                    run_error = merged_err
                elif branch_outcome is RunOutcome.NEEDS_CLARIFICATION:
                    clarification_question = (
                        order.clarification_question if order is not None else None
                    ) or "I need one more order detail to continue."
                else:
                    captured_order = self._captured_order(scope, StageName.ORDER)
                    order_verify = verify_order(
                        order or OrderAgentResult(status=OrderLookupStatus.NOT_FOUND),
                        verified_order_id=captured_order.order_id if captured_order else None,
                        verified_item_ids=set(
                            item.order_item_id
                            for item in (captured_order.items if captured_order else ())
                        ),
                        dependency_failed=self._stage_has_dependency_error(scope, StageName.ORDER),
                    )
                    policy_verify = verify_policy(
                        policy or PolicyAgentResult(status=PolicyEvidenceStatus.INSUFFICIENT),
                        retrieved_section_ids=self._captured_policy_sections(
                            scope, StageName.POLICY
                        ),
                        dependency_failed=self._stage_has_dependency_error(scope, StageName.POLICY),
                    )
                    if order_verify is not None or policy_verify is not None:
                        run_error = order_verify or policy_verify
                    else:
                        resolution_mode = (
                            "action" if route is RouteKind.ACTION_REQUEST else "informational"
                        )
                        resolution, resolution_err, resolution_stage = await self._run_agent_stage(
                            scope=scope,
                            agent=AgentName.RESOLUTION_AGENT,
                            payload={
                                "mode": resolution_mode,
                                "customer_message": request.message,
                                "routing": {
                                    "intent": triage.intent.value,
                                    "request_reason": (
                                        triage.request_reason.value
                                        if triage.request_reason
                                        else None
                                    ),
                                },
                                "order": {
                                    "status": order.status.value if order is not None else None,
                                    "order_id": order.order_id if order is not None else None,
                                    "facts_summary": (
                                        order.facts_summary if order is not None else None
                                    ),
                                },
                                "policy": {
                                    "status": policy.status.value if policy is not None else None,
                                    "evidence_summary": (
                                        policy.evidence_summary if policy is not None else None
                                    ),
                                },
                            },
                            expected_type=ResolutionAgentResult,
                        )
                        stages.append(resolution_stage)
                        outputs = outputs.model_copy(update={"resolution": resolution})
                        if resolution is None:
                            run_error = resolution_err
                        else:
                            run_error = verify_resolution(
                                resolution.kind, action_mode=route is RouteKind.ACTION_REQUEST
                            )
                            if (
                                run_error is None
                                and resolution.kind is ResolutionKind.NEEDS_CLARIFICATION
                            ):
                                clarification_question = resolution.clarification_question
                            if (
                                run_error is None
                                and resolution.kind is ResolutionKind.INFORMATIONAL
                            ):
                                informational_text = resolution.customer_answer
                            if run_error is None and resolution.kind is ResolutionKind.ESCALATED:
                                if scope.escalation is None:
                                    run_error = RunErrorCode.UNVERIFIED_AGENT_OUTPUT
                                else:
                                    escalation_ref = EscalationRef(
                                        case_id=scope.escalation.case_id,
                                        reason_code=scope.escalation.reason_code,
                                        outcome=scope.escalation.outcome,
                                        source=AgentName.RESOLUTION_AGENT,
                                    )
                            if run_error is None and route is RouteKind.ACTION_REQUEST:
                                if (
                                    resolution.kind is ResolutionKind.PROPOSED
                                    and scope.authorization is None
                                ):
                                    run_error = RunErrorCode.UNVERIFIED_AGENT_OUTPUT
                                if (
                                    run_error is None
                                    and scope.authorization is not None
                                    and scope.authorization.execution_permitted
                                    and scope.authorization.action_id is not None
                                ):
                                    scope.executable_action_id = scope.authorization.action_id
                                    action, action_err, action_stage = await self._run_agent_stage(
                                        scope=scope,
                                        agent=AgentName.ACTION_AGENT,
                                        payload={
                                            "action_id": scope.authorization.action_id,
                                            "action_type": (
                                                scope.authorization.action_status.value
                                                if scope.authorization.action_status is not None
                                                else "authorized"
                                            ),
                                            "decision": "allow",
                                            "action_status": "authorized",
                                            "amount": (
                                                str(scope.authorization.amount)
                                                if scope.authorization.amount is not None
                                                else None
                                            ),
                                            "currency": (
                                                scope.authorization.currency.value
                                                if scope.authorization.currency is not None
                                                else None
                                            ),
                                        },
                                        expected_type=ActionAgentResult,
                                    )
                                    stages.append(action_stage)
                                    outputs = outputs.model_copy(update={"action": action})
                                    if action is None:
                                        run_error = action_err

        action_ref = self._build_action_ref(scope)
        if escalation_ref is None and scope.escalation is not None:
            escalation_ref = EscalationRef(
                case_id=scope.escalation.case_id,
                reason_code=scope.escalation.reason_code,
                outcome=scope.escalation.outcome,
                source=AgentName.ACTION_AGENT,
            )
        outcome = self._resolve_outcome(scope, stages, clarification_question, run_error)
        error_code = run_error if outcome is RunOutcome.INTERNAL_ERROR else None

        if (
            outcome in {RunOutcome.RECONCILIATION_REQUIRED, RunOutcome.EXECUTION_FAILED}
            and scope.execution is None
            and self._execute_admitted(scope)
        ):
            checked, stage = await self._deterministic_action_status_check(scope)
            stages.append(stage)
            if checked is None:
                outcome = RunOutcome.RECONCILIATION_REQUIRED
            else:
                outcome = outcome_for_status(checked.action_status)

        customer_message = compose_customer_message(
            outcome=outcome,
            informational_text=informational_text,
            clarification_question=clarification_question,
            action=action_ref,
            escalation=escalation_ref,
            error_code=error_code,
        )
        completed = self.clock.now()
        citations = self._build_policy_citations(scope)
        return CustomerOperationResult(
            run_id=new_run_id(datetime.now(UTC)),
            trace_id=trace_id,
            agent_model=self.agent_model,
            outcome=outcome,
            error_code=error_code,
            route=route,
            case_id=scope.case_id,
            action=action_ref,
            escalation=escalation_ref,
            policy_citations=citations,
            agent_outputs=outputs,
            stages=tuple(stages),
            tool_calls=tuple(sorted(scope.records(), key=lambda record: record.sequence)),
            customer_message=customer_message,
            started_at=started,
            completed_at=completed,
        )

    async def _run_agent_stage(
        self,
        *,
        scope: OperationRunScope,
        agent: AgentName,
        payload: dict[str, object],
        expected_type: type[TStageOutput],
    ) -> tuple[TStageOutput | None, RunErrorCode | None, StageRecord]:
        stage_name = _AGENT_STAGE[agent]
        stage_context = scope.stage_context(
            stage=stage_name,
            agent=agent,
            stage_tool_budget=self.limits.tool_budget_for(agent),
        )
        started = self.clock.now()
        error: RunErrorCode | None = None
        output: TStageOutput | None = None
        model_calls = 0
        try:
            async with asyncio.timeout(self.limits.stage_timeout_seconds):
                result = await self.runtime.run_stage(
                    StageRequest(
                        agent=agent,
                        input_text=render_stage_input(payload),
                        max_turns=_AGENT_LIMITS[agent],
                        context=stage_context,
                    )
                )
            if not isinstance(result.output, expected_type):
                error = RunErrorCode.INVALID_AGENT_OUTPUT
            else:
                output = result.output
                model_calls = result.model_calls
        except TimeoutError:
            error = RunErrorCode.MODEL_TIMEOUT
        except StageFailure as exc:
            error = exc.code
        status = StageStatus.FAILED if error is not None else StageStatus.SUCCEEDED
        record = StageRecord(
            stage=stage_name,
            agent=agent,
            status=status,
            error_code=error,
            started_at=started,
            completed_at=self.clock.now(),
            duration_ms=max(0, int((self.clock.now() - started).total_seconds() * 1000)),
            model_calls=model_calls,
            tool_calls=stage_context.admitted_calls,
            budget_refusals=stage_context.budget_refusals,
        )
        return output, error, record

    async def _deterministic_escalation(
        self,
        scope: OperationRunScope,
        *,
        reason_code: EscalationReasonCode,
        source: AgentName | None,
    ) -> tuple[EscalationRef | None, StageRecord, RunErrorCode | None]:
        started = self.clock.now()
        escalation: EscalateToHumanOutput | None = None
        error: RunErrorCode | None = None
        try:
            esc_result = await asyncio.to_thread(
                self.services.case_escalation.escalate,
                scope.auth,
                reason_code=reason_code,
                context_case_id=scope.case_id,
                order_id=None,
                action_id=None,
            )
            escalation = EscalateToHumanOutput(
                case_id=esc_result.case_id,
                case_status=esc_result.case_status,
                outcome=esc_result.outcome,
                reason_code=esc_result.reason_code,
            )
            if scope.case_id is None:
                scope.case_id = escalation.case_id
        except OperationalError:
            error = RunErrorCode.DEPENDENCY_UNAVAILABLE
        except Exception:
            error = RunErrorCode.INTERNAL
        status = StageStatus.FAILED if error is not None else StageStatus.SUCCEEDED
        stage = StageRecord(
            stage=StageName.ESCALATION,
            agent=None,
            status=status,
            error_code=error,
            started_at=started,
            completed_at=self.clock.now(),
            duration_ms=max(0, int((self.clock.now() - started).total_seconds() * 1000)),
            model_calls=0,
            tool_calls=0,
            budget_refusals=0,
        )
        if escalation is None:
            return None, stage, error
        scope.escalation = escalation
        return (
            EscalationRef(
                case_id=escalation.case_id,
                reason_code=escalation.reason_code,
                outcome=escalation.outcome,
                source=source,
            ),
            stage,
            error,
        )

    async def _deterministic_action_status_check(
        self, scope: OperationRunScope
    ) -> tuple[GetActionStatusOutput | None, StageRecord]:
        started = self.clock.now()
        status: GetActionStatusOutput | None = None
        error: RunErrorCode | None = None
        if scope.bound_action_id is not None:
            try:
                snapshot = await asyncio.to_thread(
                    self.services.action_status.get_status,
                    scope.auth,
                    scope.bound_action_id,
                )
                status = GetActionStatusOutput(
                    action_id=snapshot.action_id,
                    case_id=snapshot.case_id,
                    order_id=snapshot.order_id,
                    action_type=snapshot.action_type,
                    action_status=snapshot.action_status,
                    authorization_decision=snapshot.authorization_decision,
                    approval_status=snapshot.approval_status,
                    amount=snapshot.amount,
                    shipping_amount=snapshot.shipping_amount,
                    currency=snapshot.currency,
                    failure_code=snapshot.failure_code,
                    reconciliation_required=snapshot.action_status is ActionStatus.UNKNOWN,
                    decided_at=snapshot.decided_at,
                    execution_started_at=snapshot.execution_started_at,
                )
                scope.last_status = status
            except Exception:
                status = None
        stage = StageRecord(
            stage=StageName.ACTION_STATUS_CHECK,
            agent=None,
            status=StageStatus.SUCCEEDED if status is not None else StageStatus.FAILED,
            error_code=error if status is None else None,
            started_at=started,
            completed_at=self.clock.now(),
            duration_ms=max(0, int((self.clock.now() - started).total_seconds() * 1000)),
            model_calls=0,
            tool_calls=0,
            budget_refusals=0,
        )
        return status, stage

    def _build_action_ref(self, scope: OperationRunScope) -> ActionRef | None:
        if scope.authorization is None and scope.execution is None and scope.last_status is None:
            return None
        auth = scope.authorization
        status = (
            scope.execution.action_status
            if scope.execution is not None
            else (
                scope.last_status.action_status
                if scope.last_status is not None
                else (auth.action_status if auth is not None else None)
            )
        )
        return ActionRef(
            action_id=auth.action_id if auth is not None else None,
            case_id=(auth.case_id if auth is not None else scope.case_id),
            action_type=scope.proposal.action_type if scope.proposal is not None else None,
            decision=auth.decision if auth is not None else None,
            authorization_outcome=(auth.outcome.value if auth is not None else None),
            action_status=status,
            approval_id=(auth.approval_id if auth is not None else None),
            amount=auth.amount if auth is not None else None,
            shipping_amount=(auth.shipping_amount if auth is not None else None),
            currency=auth.currency if auth is not None else None,
            reason_codes=(
                tuple(code.value for code in auth.reason_codes) if auth is not None else ()
            ),
            triggered_rule_ids=(tuple(auth.triggered_rule_ids) if auth is not None else ()),
            execution_outcome=scope.execution.outcome if scope.execution is not None else None,
            failure_code=scope.execution.failure_code if scope.execution is not None else None,
            reconciliation_required=(
                scope.execution.reconciliation_required
                if scope.execution is not None
                else (
                    scope.last_status.reconciliation_required
                    if scope.last_status is not None
                    else False
                )
            ),
        )

    def _build_policy_citations(self, scope: OperationRunScope) -> tuple[PolicyCitation, ...]:
        citations: list[PolicyCitation] = []
        for result in scope.stage_results.get(StageName.POLICY, []):
            if result.status.value != "ok" or result.output is None:
                continue
            if isinstance(result.output, SearchPolicyOutput):
                for evidence in result.output.evidence:
                    if evidence.section_id is None:
                        continue
                    citations.append(
                        PolicyCitation(
                            section_id=evidence.section_id,
                            citation=evidence.citation[:300],
                            policy_key=evidence.policy_key,
                            policy_version=str(evidence.policy_version),
                            ruleset_version=evidence.ruleset_version,
                        )
                    )
            if isinstance(result.output, RetrievePolicySectionOutput):
                for evidence in result.output.evidence:
                    if evidence.section_id is None:
                        continue
                    citations.append(
                        PolicyCitation(
                            section_id=evidence.section_id,
                            citation=evidence.citation[:300],
                            policy_key=evidence.policy_key,
                            policy_version=str(evidence.policy_version),
                            ruleset_version=evidence.ruleset_version,
                        )
                    )
        dedup: dict[str, PolicyCitation] = {item.section_id: item for item in citations}
        return tuple(dedup.values())

    def _resolve_outcome(
        self,
        scope: OperationRunScope,
        stages: list[StageRecord],
        clarification_question: str | None,
        run_error: RunErrorCode | None,
    ) -> RunOutcome:
        if scope.execution is not None:
            return outcome_for_status(scope.execution.action_status)
        if scope.authorization is not None:
            if scope.authorization.decision.value == "deny":
                return RunOutcome.DENIED
            if scope.authorization.execution_permitted and scope.execution is None:
                if scope.escalation is not None:
                    return RunOutcome.ESCALATED
                return RunOutcome.INTERNAL_ERROR
            if scope.authorization.action_status is not None:
                return outcome_for_status(scope.authorization.action_status)
        return decide_outcome(
            execution_status=scope.execution.action_status if scope.execution is not None else None,
            authorization_status=(
                scope.authorization.action_status if scope.authorization is not None else None
            ),
            escalation_captured=scope.escalation is not None,
            stage_failed=run_error is not None
            or any(stage.status is StageStatus.FAILED for stage in stages),
            clarification_requested=clarification_question is not None,
        )

    def _captured_order(self, scope: OperationRunScope, stage: StageName) -> OrderDetails | None:
        for result in scope.stage_results.get(stage, []):
            if result.status.value == "ok" and isinstance(result.output, OrderDetails):
                return result.output
        return None

    def _captured_policy_sections(self, scope: OperationRunScope, stage: StageName) -> set[str]:
        sections: set[str] = set()
        for result in scope.stage_results.get(stage, []):
            if result.status.value != "ok" or result.output is None:
                continue
            if isinstance(result.output, SearchPolicyOutput):
                sections.update(result.output.section_ids)
            elif isinstance(result.output, RetrievePolicySectionOutput):
                sections.add(result.output.section_id)
        return sections

    def _stage_has_dependency_error(self, scope: OperationRunScope, stage: StageName) -> bool:
        for result in scope.stage_results.get(stage, []):
            if (
                result.status.value == "error"
                and result.error is not None
                and result.error.code in {ToolErrorCode.UNAVAILABLE, ToolErrorCode.INTERNAL_ERROR}
            ):
                return True
        return False

    def _execute_admitted(self, scope: OperationRunScope) -> bool:
        return any(
            record.tool_name == "execute_action" and record.permission.value == "allowed"
            for record in scope.records()
        )


def build_customer_operation_orchestrator(
    settings: Settings,
    registry: ToolRegistry,
    services: ToolServices,
    *,
    clock: Clock,
) -> CustomerOperationOrchestrator:
    runtime = OpenAIAgentsRuntime(
        model=build_chat_model(settings),
        registry=registry,
    )
    return CustomerOperationOrchestrator(
        runtime=runtime,
        registry=registry,
        services=services,
        clock=clock,
        limits=OrchestrationLimits(),
        agent_model=settings.agent_model or "",
    )
