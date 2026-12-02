"""Explicit level-based execution for Phase 7 evals.

Runs a case only up to its evaluation level (routing, order, policy, or resolution) while
reusing the Phase 6 building blocks: the same stage runner, stage-input builders, run scope,
decisions, and result builders as ``CustomerOperationOrchestrator``. Only the level-specific
stopping rules live here. Dependency direction is Phase 7 -> Phase 6.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from support_ops.agents.assembly import (
    build_action_ref,
    build_escalation_ref,
    build_policy_citations,
)
from support_ops.agents.contracts import (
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
)
from support_ops.agents.decisions import (
    merge_parallel,
    plan_route,
    verify_order,
    verify_policy,
    verify_resolution,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationRequest
from support_ops.agents.rendering import resolution_input, specialist_input, triage_input
from support_ops.agents.run_scope import OperationRunScope
from support_ops.agents.runtime import AgentRuntime
from support_ops.agents.stages import StageRunner
from support_ops.domain.enums import EscalationReasonCode
from support_ops.evals.contracts import CaseRunRecord
from support_ops.evals.schema import EvalLevel
from support_ops.services.clock import Clock
from support_ops.tools.context import ToolServices
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName

_ORDER_ANSWER_ROUTES = frozenset({RouteKind.ORDER_INFO, RouteKind.ORDER_POLICY_INFO})
_POLICY_ANSWER_ROUTES = frozenset({RouteKind.POLICY_INFO, RouteKind.ORDER_POLICY_INFO})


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
        order: OrderAgentResult | None = None
        policy: PolicyAgentResult | None = None
        resolution: ResolutionAgentResult | None = None

        triage_stage = await self._stages().run_agent(
            scope, AgentName.TRIAGE_AGENT, triage_input(request.message), RoutingDecision
        )
        stages.append(triage_stage.record)
        triage = triage_stage.output
        run_error = triage_stage.error
        if triage is not None:
            route, escalation_reason = plan_route(triage)
            scope.enter_route(route)
            if route is RouteKind.DIRECT_ESCALATION:
                escalation_ref, run_error = await self._escalate(
                    scope,
                    stages,
                    escalation_reason or EscalationReasonCode.CUSTOMER_REQUESTED_HUMAN,
                )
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
                order, run_error = await self._order_stage(scope, stages, request, triage, route)
                if route is RouteKind.ORDER_INFO and order is not None:
                    run_outcome = (
                        RunOutcome.COMPLETED
                        if order.status is OrderLookupStatus.RESOLVED
                        else RunOutcome.NEEDS_CLARIFICATION
                    )
            elif level is EvalLevel.POLICY and route in {
                RouteKind.POLICY_INFO,
                RouteKind.ORDER_POLICY_INFO,
                RouteKind.ACTION_REQUEST,
            }:
                policy, run_error = await self._policy_stage(scope, stages, request, triage, route)
                if route is RouteKind.POLICY_INFO and policy is not None:
                    if policy.status is PolicyEvidenceStatus.SUFFICIENT:
                        run_outcome = RunOutcome.COMPLETED
                    elif (
                        policy.status is PolicyEvidenceStatus.INSUFFICIENT
                        and triage.intent.value == "policy_question"
                    ):
                        run_outcome = RunOutcome.NEEDS_CLARIFICATION
                    else:
                        reason = (
                            EscalationReasonCode.UNSUPPORTED_REQUEST
                            if policy.status is PolicyEvidenceStatus.INSUFFICIENT
                            else EscalationReasonCode.POLICY_UNCLEAR
                        )
                        escalation_ref, run_error = await self._escalate(scope, stages, reason)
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
                resolution, run_outcome = terminal

        if escalation_ref is None and scope.escalation is not None:
            escalation_ref = build_escalation_ref(scope.escalation, source=scope.escalation_source)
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
            tool_calls=scope.ordered_records(),
            triage=triage,
            order=order,
            policy=policy,
            resolution=resolution,
            action_output=None,
            policy_citations=build_policy_citations(scope, policy),
            retrieved_policy_section_ids=scope.retrieved_policy_section_ids(StageName.POLICY),
            action=build_action_ref(scope),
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
        order: OrderAgentResult | None = None
        policy: PolicyAgentResult | None = None

        if route is RouteKind.ORDER_INFO:
            order, run_error = await self._order_stage(scope, stages, request, triage, route)
            outcome = None
            if order is not None:
                outcome = (
                    RunOutcome.COMPLETED
                    if order.status is OrderLookupStatus.RESOLVED
                    else RunOutcome.NEEDS_CLARIFICATION
                )
            return order, policy, run_error, (None, outcome)

        if route is RouteKind.POLICY_INFO:
            policy, run_error = await self._policy_stage(scope, stages, request, triage, route)
            outcome = None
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
            return order, policy, run_error, (None, outcome)

        if route not in {RouteKind.ORDER_POLICY_INFO, RouteKind.ACTION_REQUEST}:
            return order, policy, None, (None, None)

        runner = self._stages()
        order_stage, policy_stage = await asyncio.gather(
            runner.run_agent(
                scope,
                AgentName.ORDER_AGENT,
                self._specialist_input(request, triage, route, AgentName.ORDER_AGENT),
                OrderAgentResult,
            ),
            runner.run_agent(
                scope,
                AgentName.POLICY_AGENT,
                self._specialist_input(request, triage, route, AgentName.POLICY_AGENT),
                PolicyAgentResult,
            ),
        )
        stages.extend((order_stage.record, policy_stage.record))
        order, policy = order_stage.output, policy_stage.output
        branch_outcome, merged_error = merge_parallel(order_stage.error, policy_stage.error, order)
        if branch_outcome is RunOutcome.INTERNAL_ERROR:
            return order, policy, merged_error, (None, RunOutcome.INTERNAL_ERROR)
        if branch_outcome is RunOutcome.NEEDS_CLARIFICATION:
            return order, policy, None, (None, RunOutcome.NEEDS_CLARIFICATION)

        captured_order = scope.captured_order(StageName.ORDER)
        order_verify = verify_order(
            order or OrderAgentResult(status=OrderLookupStatus.NOT_FOUND),
            verified_order_id=captured_order.order_id if captured_order else None,
            verified_item_ids=(
                {item.order_item_id for item in captured_order.items} if captured_order else set()
            ),
            dependency_failed=scope.dependency_failed(StageName.ORDER),
        )
        policy_verify = verify_policy(
            policy or PolicyAgentResult(status=PolicyEvidenceStatus.INSUFFICIENT),
            retrieved_section_ids=set(scope.retrieved_policy_section_ids(StageName.POLICY)),
            dependency_failed=scope.dependency_failed(StageName.POLICY),
        )
        if order_verify is not None or policy_verify is not None:
            return order, policy, order_verify or policy_verify, (None, RunOutcome.INTERNAL_ERROR)

        resolution_stage = await runner.run_agent(
            scope,
            AgentName.RESOLUTION_AGENT,
            resolution_input(
                mode="action" if route is RouteKind.ACTION_REQUEST else "informational",
                customer_message=request.message,
                triage=triage,
                order=order,
                policy=policy,
                verified_order=captured_order,
                policy_evidence=scope.policy_evidence(StageName.POLICY),
            ),
            ResolutionAgentResult,
        )
        stages.append(resolution_stage.record)
        resolution = resolution_stage.output
        if resolution is None:
            return order, policy, resolution_stage.error, (None, RunOutcome.INTERNAL_ERROR)
        run_error = verify_resolution(
            resolution.kind, action_mode=route is RouteKind.ACTION_REQUEST
        )
        if run_error is not None:
            return order, policy, run_error, (resolution, RunOutcome.INTERNAL_ERROR)
        terminal = {
            ResolutionKind.NEEDS_CLARIFICATION: RunOutcome.NEEDS_CLARIFICATION,
            ResolutionKind.ESCALATED: RunOutcome.ESCALATED,
            ResolutionKind.INFORMATIONAL: RunOutcome.COMPLETED,
        }.get(resolution.kind)
        if terminal is not None:
            return order, policy, None, (resolution, terminal)
        if scope.authorization is not None:
            if scope.authorization.decision.value == "deny":
                return order, policy, None, (resolution, RunOutcome.DENIED)
            if scope.authorization.approval_required:
                return order, policy, None, (resolution, RunOutcome.REQUIRES_APPROVAL)
        # An executable proposal is intentionally non-terminal at the resolution level.
        return order, policy, None, (resolution, None)

    async def _order_stage(
        self,
        scope: OperationRunScope,
        stages: list[StageRecord],
        request: CustomerOperationRequest,
        triage: RoutingDecision,
        route: RouteKind | None,
    ) -> tuple[OrderAgentResult | None, RunErrorCode | None]:
        stage = await self._stages().run_agent(
            scope,
            AgentName.ORDER_AGENT,
            self._specialist_input(request, triage, route, AgentName.ORDER_AGENT),
            OrderAgentResult,
        )
        stages.append(stage.record)
        return stage.output, stage.error

    async def _policy_stage(
        self,
        scope: OperationRunScope,
        stages: list[StageRecord],
        request: CustomerOperationRequest,
        triage: RoutingDecision,
        route: RouteKind | None,
    ) -> tuple[PolicyAgentResult | None, RunErrorCode | None]:
        stage = await self._stages().run_agent(
            scope,
            AgentName.POLICY_AGENT,
            self._specialist_input(request, triage, route, AgentName.POLICY_AGENT),
            PolicyAgentResult,
        )
        stages.append(stage.record)
        return stage.output, stage.error

    async def _escalate(
        self,
        scope: OperationRunScope,
        stages: list[StageRecord],
        reason_code: EscalationReasonCode,
    ) -> tuple[EscalationRef | None, RunErrorCode | None]:
        stage = await self._stages().escalate(scope, reason_code)
        stages.append(stage.record)
        if stage.output is None:
            return None, stage.error
        return build_escalation_ref(stage.output, source=None), stage.error

    @staticmethod
    def _specialist_input(
        request: CustomerOperationRequest,
        triage: RoutingDecision,
        route: RouteKind | None,
        agent: AgentName,
    ) -> dict[str, object]:
        answer_routes = (
            _ORDER_ANSWER_ROUTES if agent is AgentName.ORDER_AGENT else _POLICY_ANSWER_ROUTES
        )
        return specialist_input(request.message, triage, answer_customer=route in answer_routes)

    def _stages(self) -> StageRunner:
        return StageRunner(runtime=self.runtime, clock=self.clock, limits=self.limits)
