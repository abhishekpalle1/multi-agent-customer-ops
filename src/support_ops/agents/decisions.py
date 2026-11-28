"""Pure orchestration decision helpers."""

from support_ops.agents.contracts import (
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionKind,
    RouteKind,
    RoutingDecision,
    RunErrorCode,
    RunOutcome,
)
from support_ops.domain.enums import ActionStatus, EscalationReasonCode


def plan_route(decision: RoutingDecision) -> tuple[RouteKind, EscalationReasonCode | None]:
    if decision.direct_escalation or decision.intent is CustomerIntent.HUMAN_ESCALATION:
        reason = (
            EscalationReasonCode.CUSTOMER_REQUESTED_HUMAN
            if decision.intent is CustomerIntent.HUMAN_ESCALATION
            else EscalationReasonCode.UNSUPPORTED_REQUEST
        )
        return RouteKind.DIRECT_ESCALATION, reason
    if (
        decision.clarification_question is not None
        or decision.intent is CustomerIntent.AMBIGUOUS_REQUEST
    ):
        return RouteKind.CLARIFICATION, None
    if decision.intent in {
        CustomerIntent.REFUND,
        CustomerIntent.RETURN,
        CustomerIntent.REPLACEMENT,
        CustomerIntent.CANCELLATION,
    }:
        return RouteKind.ACTION_REQUEST, None
    if decision.intent in {CustomerIntent.TRACKING, CustomerIntent.ORDER_STATUS}:
        return (
            (RouteKind.ORDER_POLICY_INFO if decision.needs_policy else RouteKind.ORDER_INFO),
            None,
        )
    if decision.intent is CustomerIntent.POLICY_QUESTION:
        return (
            (RouteKind.ORDER_POLICY_INFO if decision.needs_order else RouteKind.POLICY_INFO),
            None,
        )
    return RouteKind.POLICY_INFO, None


def merge_parallel(
    order_error: RunErrorCode | None,
    policy_error: RunErrorCode | None,
    order_result: OrderAgentResult | None,
) -> tuple[RunOutcome | None, RunErrorCode | None]:
    if order_error is not None or policy_error is not None:
        return RunOutcome.INTERNAL_ERROR, order_error or policy_error
    if order_result is not None and order_result.status in {
        OrderLookupStatus.NEEDS_CLARIFICATION,
        OrderLookupStatus.NOT_FOUND,
    }:
        return RunOutcome.NEEDS_CLARIFICATION, None
    return None, None


def verify_order(
    result: OrderAgentResult,
    *,
    verified_order_id: str | None,
    verified_item_ids: set[str],
    dependency_failed: bool = False,
) -> RunErrorCode | None:
    if (
        result.status in {OrderLookupStatus.NEEDS_CLARIFICATION, OrderLookupStatus.NOT_FOUND}
        and dependency_failed
    ):
        return RunErrorCode.DEPENDENCY_UNAVAILABLE
    if result.status is not OrderLookupStatus.RESOLVED:
        return None
    if verified_order_id is None or result.order_id != verified_order_id:
        return RunErrorCode.UNVERIFIED_AGENT_OUTPUT
    if not set(result.item_ids).issubset(verified_item_ids):
        return RunErrorCode.UNVERIFIED_AGENT_OUTPUT
    return None


def verify_policy(
    result: PolicyAgentResult,
    *,
    retrieved_section_ids: set[str],
    dependency_failed: bool = False,
) -> RunErrorCode | None:
    if (
        result.status in {PolicyEvidenceStatus.CONFLICTING, PolicyEvidenceStatus.INSUFFICIENT}
        and dependency_failed
    ):
        return RunErrorCode.DEPENDENCY_UNAVAILABLE
    if result.status is PolicyEvidenceStatus.SUFFICIENT and not set(result.section_ids).issubset(
        retrieved_section_ids
    ):
        return RunErrorCode.UNVERIFIED_AGENT_OUTPUT
    return None


def verify_resolution(kind: ResolutionKind, *, action_mode: bool) -> RunErrorCode | None:
    allowed = (
        {ResolutionKind.PROPOSED, ResolutionKind.NEEDS_CLARIFICATION, ResolutionKind.ESCALATED}
        if action_mode
        else {
            ResolutionKind.INFORMATIONAL,
            ResolutionKind.NEEDS_CLARIFICATION,
            ResolutionKind.ESCALATED,
        }
    )
    return None if kind in allowed else RunErrorCode.AGENT_CONTRACT_VIOLATION


def outcome_for_status(status: ActionStatus) -> RunOutcome:
    return {
        ActionStatus.SUCCEEDED: RunOutcome.COMPLETED,
        ActionStatus.FAILED: RunOutcome.EXECUTION_FAILED,
        ActionStatus.UNKNOWN: RunOutcome.RECONCILIATION_REQUIRED,
        ActionStatus.EXECUTING: RunOutcome.RECONCILIATION_REQUIRED,
        ActionStatus.AWAITING_APPROVAL: RunOutcome.REQUIRES_APPROVAL,
        ActionStatus.DENIED: RunOutcome.DENIED,
        ActionStatus.REJECTED: RunOutcome.DENIED,
        ActionStatus.AUTHORIZED: RunOutcome.EXECUTION_FAILED,
        ActionStatus.PROPOSED: RunOutcome.INTERNAL_ERROR,
    }[status]


def decide_outcome(
    *,
    execution_status: ActionStatus | None,
    authorization_status: ActionStatus | None,
    escalation_captured: bool,
    stage_failed: bool,
    clarification_requested: bool,
) -> RunOutcome:
    if execution_status is not None:
        return outcome_for_status(execution_status)
    if authorization_status is not None:
        return outcome_for_status(authorization_status)
    if escalation_captured:
        return RunOutcome.ESCALATED
    if stage_failed:
        return RunOutcome.INTERNAL_ERROR
    if clarification_requested:
        return RunOutcome.NEEDS_CLARIFICATION
    return RunOutcome.COMPLETED
