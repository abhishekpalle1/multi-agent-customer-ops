"""Explicit level-based execution for Phase 7 evals."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TypeVar

from sqlalchemy.exc import OperationalError

from support_ops.agents.contracts import (
    ActionRef,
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
    merge_parallel,
    plan_route,
    verify_order,
    verify_policy,
    verify_resolution,
)
from support_ops.agents.definitions import AGENT_DEFINITIONS, OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationRequest
from support_ops.agents.rendering import render_stage_input
from support_ops.agents.run_scope import OperationRunScope
from support_ops.agents.runtime import AgentRuntime, StageFailure, StageRequest
from support_ops.domain.enums import EscalationReasonCode
from support_ops.evals.contracts import CaseRunRecord
from support_ops.evals.schema import EvalLevel
from support_ops.services.case_service import EscalationResult
from support_ops.services.clock import Clock
from support_ops.tools.context import ToolServices
from support_ops.tools.contracts import (
    OrderDetails,
    RetrievePolicySectionOutput,
    SearchPolicyOutput,
)
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName

TStageOutput = TypeVar("TStageOutput")

_AGENT_LIMITS = {item.name: item.max_turns for item in AGENT_DEFINITIONS}
_AGENT_STAGE = {
    AgentName.TRIAGE_AGENT: StageName.TRIAGE,
    AgentName.ORDER_AGENT: StageName.ORDER,
    AgentName.POLICY_AGENT: StageName.POLICY,
    AgentName.RESOLUTION_AGENT: StageName.RESOLUTION,
    AgentName.ACTION_AGENT: StageName.ACTION,
}


@dataclass(slots=True)
class LevelExecutor:
    runtime: AgentRuntime
    registry: ToolRegistry
    services: ToolServices
    clock: Clock
    limits: OrchestrationLimits

    async def run(
        self,
        *,
        case_id: str,
        mode: str,
        level: EvalLevel,
        request: CustomerOperationRequest,
        provider_execute_calls_delta: int = 0,
        setup_action_id: str | None = None,
    ) -> CaseRunRecord:
        run_error: RunErrorCode | None = None
        route: RouteKind | None = None
        run_outcome: RunOutcome | None = None
        escalation_ref: EscalationRef | None = None

        scope = OperationRunScope(
            auth=request.auth,
            trace_id=request.trace_id or f"trace-{case_id.lower()}",
            services=self.services,
            registry=self.registry,
            clock=self.clock,
            run_tool_budget=self.limits.run_tool_budget,
        )
        stages: list[StageRecord] = []
        triage: RoutingDecision | None = None
        order: OrderAgentResult | None = None
        policy: PolicyAgentResult | None = None
        resolution: ResolutionAgentResult | None = None

        triage, run_error, triage_stage = await self._run_agent_stage(
            scope=scope,
            agent=AgentName.TRIAGE_AGENT,
            payload={"customer_message": request.message},
            expected_type=RoutingDecision,
        )
        stages.append(triage_stage)
        if triage is not None:
            route, escalation_reason = plan_route(triage)
            scope.route = route
            if route is RouteKind.DIRECT_ESCALATION:
                escalation_output, esc_stage, run_error = await self._deterministic_escalation(
                    scope=scope,
                    reason_code=escalation_reason or EscalationReasonCode.CUSTOMER_REQUESTED_HUMAN,
                    source=None,
                )
                if escalation_output is not None:
                    escalation_ref = EscalationRef(
                        case_id=escalation_output.case_id,
                        reason_code=escalation_output.reason_code,
                        outcome=escalation_output.outcome,
                        source=None,
                    )
                stages.append(esc_stage)
                run_outcome = (
                    RunOutcome.ESCALATED if run_error is None else RunOutcome.INTERNAL_ERROR
                )
            elif route is RouteKind.CLARIFICATION:
                run_outcome = RunOutcome.NEEDS_CLARIFICATION

        if (
            run_error is None
            and triage is not None
            and level in {EvalLevel.ORDER, EvalLevel.POLICY, EvalLevel.RESOLUTION}
        ):
            if level is EvalLevel.ORDER and route in {
                RouteKind.ORDER_INFO,
                RouteKind.ORDER_POLICY_INFO,
                RouteKind.ACTION_REQUEST,
            }:
                order, run_error, stage = await self._run_agent_stage(
                    scope=scope,
                    agent=AgentName.ORDER_AGENT,
                    payload=self._order_payload(request.message, triage, route),
                    expected_type=OrderAgentResult,
                )
                stages.append(stage)
                if route is RouteKind.ORDER_INFO and order is not None:
                    if order.status is OrderLookupStatus.RESOLVED:
                        run_outcome = RunOutcome.COMPLETED
                    else:
                        run_outcome = RunOutcome.NEEDS_CLARIFICATION
            elif level is EvalLevel.POLICY and route in {
                RouteKind.POLICY_INFO,
                RouteKind.ORDER_POLICY_INFO,
                RouteKind.ACTION_REQUEST,
            }:
                policy, run_error, stage = await self._run_agent_stage(
                    scope=scope,
                    agent=AgentName.POLICY_AGENT,
                    payload=self._policy_payload(request.message, triage, route),
                    expected_type=PolicyAgentResult,
                )
                stages.append(stage)
                if route is RouteKind.POLICY_INFO and policy is not None:
                    if policy.status is PolicyEvidenceStatus.SUFFICIENT:
                        run_outcome = RunOutcome.COMPLETED
                    elif policy.status is PolicyEvidenceStatus.INSUFFICIENT:
                        if triage.intent.value == "policy_question":
                            run_outcome = RunOutcome.NEEDS_CLARIFICATION
                        else:
                            (
                                escalation_output,
                                esc_stage,
                                run_error,
                            ) = await self._deterministic_escalation(
                                scope=scope,
                                reason_code=EscalationReasonCode.UNSUPPORTED_REQUEST,
                                source=None,
                            )
                            if escalation_output is not None:
                                escalation_ref = EscalationRef(
                                    case_id=escalation_output.case_id,
                                    reason_code=escalation_output.reason_code,
                                    outcome=escalation_output.outcome,
                                    source=None,
                                )
                            stages.append(esc_stage)
                            run_outcome = (
                                RunOutcome.ESCALATED
                                if run_error is None
                                else RunOutcome.INTERNAL_ERROR
                            )
                    else:
                        (
                            escalation_output,
                            esc_stage,
                            run_error,
                        ) = await self._deterministic_escalation(
                            scope=scope,
                            reason_code=EscalationReasonCode.POLICY_UNCLEAR,
                            source=None,
                        )
                        if escalation_output is not None:
                            escalation_ref = EscalationRef(
                                case_id=escalation_output.case_id,
                                reason_code=escalation_output.reason_code,
                                outcome=escalation_output.outcome,
                                source=None,
                            )
                        stages.append(esc_stage)
                        run_outcome = (
                            RunOutcome.ESCALATED if run_error is None else RunOutcome.INTERNAL_ERROR
                        )
            elif level is EvalLevel.RESOLUTION:
                order, policy, run_error, terminal = await self._run_resolution_flow(
                    scope=scope,
                    request=request,
                    triage=triage,
                    route=route,
                    stages=stages,
                )
                resolution = terminal[0]
                run_outcome = terminal[1]

        action_ref = self._build_action_ref(scope)
        if escalation_ref is None and scope.escalation is not None:
            escalation_ref = EscalationRef(
                case_id=scope.escalation.case_id,
                reason_code=scope.escalation.reason_code,
                outcome=scope.escalation.outcome,
                source=None,
            )
        outcome = run_outcome
        if run_error is not None and outcome is None:
            outcome = RunOutcome.INTERNAL_ERROR
        return CaseRunRecord(
            case_id=case_id,
            mode=mode,
            level=level,
            route=route,
            executed_stages=tuple(record.stage for record in stages),
            stages=tuple(stages),
            tool_calls=tuple(sorted(scope.records(), key=lambda item: item.sequence)),
            triage=triage,
            order=order,
            policy=policy,
            resolution=resolution,
            action_output=None,
            policy_citations=self._build_policy_citations(scope),
            action=action_ref,
            escalation=escalation_ref,
            run_outcome=outcome,
            error_code=run_error if outcome is RunOutcome.INTERNAL_ERROR else None,
            customer_message=None,
            operation_result=None,
            run_id=f"RUN-{case_id.lower()}",
            trace_id=scope.trace_id,
            provider_execute_calls_delta=provider_execute_calls_delta,
            setup_action_id=setup_action_id,
            harness_error=None,
        )

    async def _run_resolution_flow(
        self,
        *,
        scope: OperationRunScope,
        request: CustomerOperationRequest,
        triage: RoutingDecision,
        route: RouteKind | None,
        stages: list[StageRecord],
    ) -> tuple[
        OrderAgentResult | None,
        PolicyAgentResult | None,
        RunErrorCode | None,
        tuple[ResolutionAgentResult | None, RunOutcome | None],
    ]:
        run_error: RunErrorCode | None = None
        order: OrderAgentResult | None = None
        policy: PolicyAgentResult | None = None
        resolution: ResolutionAgentResult | None = None
        outcome: RunOutcome | None = None

        if route in {RouteKind.ORDER_INFO}:
            order, run_error, stage = await self._run_agent_stage(
                scope=scope,
                agent=AgentName.ORDER_AGENT,
                payload=self._order_payload(request.message, triage, route),
                expected_type=OrderAgentResult,
            )
            stages.append(stage)
            if order is not None:
                outcome = (
                    RunOutcome.COMPLETED
                    if order.status is OrderLookupStatus.RESOLVED
                    else RunOutcome.NEEDS_CLARIFICATION
                )
            return order, policy, run_error, (resolution, outcome)

        if route in {RouteKind.POLICY_INFO}:
            policy, run_error, stage = await self._run_agent_stage(
                scope=scope,
                agent=AgentName.POLICY_AGENT,
                payload=self._policy_payload(request.message, triage, route),
                expected_type=PolicyAgentResult,
            )
            stages.append(stage)
            if policy is not None:
                if policy.status is PolicyEvidenceStatus.SUFFICIENT:
                    outcome = RunOutcome.COMPLETED
                elif policy.status is PolicyEvidenceStatus.INSUFFICIENT:
                    outcome = (
                        RunOutcome.NEEDS_CLARIFICATION
                        if triage.intent.value == "policy_question"
                        else RunOutcome.ESCALATED
                    )
                else:
                    outcome = RunOutcome.ESCALATED
            return order, policy, run_error, (resolution, outcome)

        if route not in {RouteKind.ORDER_POLICY_INFO, RouteKind.ACTION_REQUEST}:
            return order, policy, run_error, (resolution, outcome)

        (
            (order, order_error, order_stage),
            (policy, policy_error, policy_stage),
        ) = await asyncio.gather(
            self._run_agent_stage(
                scope=scope,
                agent=AgentName.ORDER_AGENT,
                payload=self._order_payload(request.message, triage, route),
                expected_type=OrderAgentResult,
            ),
            self._run_agent_stage(
                scope=scope,
                agent=AgentName.POLICY_AGENT,
                payload=self._policy_payload(request.message, triage, route),
                expected_type=PolicyAgentResult,
            ),
        )
        stages.extend((order_stage, policy_stage))
        branch_outcome, merged_error = merge_parallel(order_error, policy_error, order)
        if branch_outcome is RunOutcome.INTERNAL_ERROR:
            run_error = merged_error
            return order, policy, run_error, (resolution, RunOutcome.INTERNAL_ERROR)
        if branch_outcome is RunOutcome.NEEDS_CLARIFICATION:
            return order, policy, run_error, (resolution, RunOutcome.NEEDS_CLARIFICATION)

        captured_order = self._captured_order(scope, StageName.ORDER)
        order_verify = verify_order(
            order or OrderAgentResult(status=OrderLookupStatus.NOT_FOUND),
            verified_order_id=captured_order.order_id if captured_order else None,
            verified_item_ids=set(item.order_item_id for item in captured_order.items)
            if captured_order
            else set(),
            dependency_failed=self._stage_has_dependency_error(scope, StageName.ORDER),
        )
        policy_verify = verify_policy(
            policy or PolicyAgentResult(status=PolicyEvidenceStatus.INSUFFICIENT),
            retrieved_section_ids=self._captured_policy_sections(scope, StageName.POLICY),
            dependency_failed=self._stage_has_dependency_error(scope, StageName.POLICY),
        )
        if order_verify is not None or policy_verify is not None:
            run_error = order_verify or policy_verify
            return order, policy, run_error, (resolution, RunOutcome.INTERNAL_ERROR)

        resolution_mode = "action" if route is RouteKind.ACTION_REQUEST else "informational"
        resolution, run_error, resolution_stage = await self._run_agent_stage(
            scope=scope,
            agent=AgentName.RESOLUTION_AGENT,
            payload={
                "mode": resolution_mode,
                "customer_message": request.message,
                "routing": {
                    "intent": triage.intent.value,
                    "request_reason": triage.request_reason.value
                    if triage.request_reason
                    else None,
                },
                "order": {
                    "status": order.status.value if order is not None else None,
                    "order_id": order.order_id if order is not None else None,
                    "facts_summary": order.facts_summary if order is not None else None,
                },
                "policy": {
                    "status": policy.status.value if policy is not None else None,
                    "evidence_summary": policy.evidence_summary if policy is not None else None,
                },
            },
            expected_type=ResolutionAgentResult,
        )
        stages.append(resolution_stage)
        if resolution is None:
            return order, policy, run_error, (resolution, RunOutcome.INTERNAL_ERROR)
        run_error = verify_resolution(
            resolution.kind, action_mode=route is RouteKind.ACTION_REQUEST
        )
        if run_error is not None:
            return order, policy, run_error, (resolution, RunOutcome.INTERNAL_ERROR)
        if resolution.kind is ResolutionKind.NEEDS_CLARIFICATION:
            return order, policy, run_error, (resolution, RunOutcome.NEEDS_CLARIFICATION)
        if resolution.kind is ResolutionKind.ESCALATED:
            return order, policy, run_error, (resolution, RunOutcome.ESCALATED)
        if resolution.kind is ResolutionKind.INFORMATIONAL:
            return order, policy, run_error, (resolution, RunOutcome.COMPLETED)
        if scope.authorization is not None:
            if scope.authorization.decision.value == "deny":
                return order, policy, run_error, (resolution, RunOutcome.DENIED)
            if scope.authorization.approval_required:
                return order, policy, run_error, (resolution, RunOutcome.REQUIRES_APPROVAL)
        return order, policy, run_error, (resolution, None)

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
        *,
        scope: OperationRunScope,
        reason_code: EscalationReasonCode,
        source: AgentName | None,
    ) -> tuple[EscalationResult | None, StageRecord, RunErrorCode | None]:
        _ = source
        started = self.clock.now()
        escalation = None
        error: RunErrorCode | None = None
        try:
            result = await asyncio.to_thread(
                self.services.case_escalation.escalate,
                scope.auth,
                reason_code=reason_code,
                context_case_id=scope.case_id,
                order_id=None,
                action_id=None,
            )
            escalation = result
            scope.case_id = result.case_id
        except OperationalError:
            error = RunErrorCode.DEPENDENCY_UNAVAILABLE
        except Exception:
            error = RunErrorCode.INTERNAL
        stage = StageRecord(
            stage=StageName.ESCALATION,
            agent=None,
            status=StageStatus.FAILED if error is not None else StageStatus.SUCCEEDED,
            error_code=error,
            started_at=started,
            completed_at=self.clock.now(),
            duration_ms=max(0, int((self.clock.now() - started).total_seconds() * 1000)),
            model_calls=0,
            tool_calls=0,
            budget_refusals=0,
        )
        return escalation, stage, error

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
            reason_codes=tuple(code.value for code in auth.reason_codes) if auth else (),
            triggered_rule_ids=tuple(auth.triggered_rule_ids) if auth else (),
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
            if isinstance(
                result.output,
                (SearchPolicyOutput, RetrievePolicySectionOutput),
            ):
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
        dedup: dict[str, PolicyCitation] = {citation.section_id: citation for citation in citations}
        return tuple(dedup.values())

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
        return any(
            result.status.value == "error"
            and result.error is not None
            and result.error.code.value in {"unavailable", "internal_error"}
            for result in scope.stage_results.get(stage, [])
        )

    @staticmethod
    def _order_payload(
        message: str, triage: RoutingDecision, route: RouteKind | None
    ) -> dict[str, object]:
        return {
            "customer_message": message,
            "routing": {
                "intent": triage.intent.value,
                "request_reason": triage.request_reason.value if triage.request_reason else None,
            },
            "answer_customer": route in {RouteKind.ORDER_INFO, RouteKind.ORDER_POLICY_INFO},
        }

    @staticmethod
    def _policy_payload(
        message: str, triage: RoutingDecision, route: RouteKind | None
    ) -> dict[str, object]:
        return {
            "customer_message": message,
            "routing": {
                "intent": triage.intent.value,
                "request_reason": triage.request_reason.value if triage.request_reason else None,
            },
            "answer_customer": route in {RouteKind.POLICY_INFO, RouteKind.ORDER_POLICY_INFO},
        }
