"""Decisions: the deterministic decisions orchestration makes.

Pure routing, parallel-merge, evidence-verification, and outcome-precedence logic. No model
calls, tool calls, provider calls, or database I/O happen here.
"""

from collections.abc import Collection
from dataclasses import dataclass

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
from support_ops.domain.actions import AuthorizationResult
from support_ops.domain.enums import ActionStatus, AuthorizationDecision, EscalationReasonCode

_ACTION_INTENTS = frozenset(
    {
        CustomerIntent.REFUND,
        CustomerIntent.RETURN,
        CustomerIntent.REPLACEMENT,
        CustomerIntent.CANCELLATION,
    }
)
_ORDER_INTENTS = frozenset({CustomerIntent.ORDER_STATUS})


def plan_route(decision: RoutingDecision) -> tuple[RouteKind, EscalationReasonCode | None]:
    """First matching rule wins. Only DIRECT_ESCALATION carries an escalation reason."""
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
    if decision.intent in _ACTION_INTENTS:
        return RouteKind.ACTION_REQUEST, None
    if decision.intent in _ORDER_INTENTS:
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
    """Merge the concurrent Order and Policy stages. A failure wins (Order's code first);
    an unresolved order asks for clarification; otherwise Resolution runs (``None``)."""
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
    """A RESOLVED claim must match the order returned by ``get_order`` in the same stage.
    A negative answer after a dependency failure is not trusted as a real miss."""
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
    """SUFFICIENT citations must be sections the tools returned in the same stage."""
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


def verified_policy_section_ids(
    result: PolicyAgentResult | None, *, retrieved_section_ids: Collection[str]
) -> tuple[str, ...]:
    """The agent-selected sections that admitted retrieval proved, in the agent's order.

    Fail closed: a SUFFICIENT result with any selected ID that was not retrieved verifies
    nothing, matching ``verify_policy``. For other statuses unproven IDs are never exposed;
    evaluations report them as a provenance failure."""
    if result is None:
        return ()
    retrieved = set(retrieved_section_ids)
    verified = tuple(item for item in result.section_ids if item in retrieved)
    if result.status is PolicyEvidenceStatus.SUFFICIENT and len(verified) != len(
        result.section_ids
    ):
        return ()
    return verified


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


@dataclass(frozen=True, slots=True)
class OutcomeEvidence:
    """Everything ``decide_outcome`` may look at, all of it captured or deterministic."""

    authorization: AuthorizationResult | None = None
    execution_status: ActionStatus | None = None
    """Status from a captured ``execute_action`` result."""
    execute_admitted: bool = False
    status_check: ActionStatus | None = None
    """Status from the deterministic ACTION_STATUS_CHECK (``None`` if it failed)."""
    escalation_captured: bool = False
    run_error: RunErrorCode | None = None
    """The most specific stage or verification error recorded during the run."""
    stage_failed: bool = False
    clarification_requested: bool = False


def decide_outcome(evidence: OutcomeEvidence) -> tuple[RunOutcome, RunErrorCode | None]:
    """The single first-match outcome precedence. ``error_code`` is set iff the outcome is
    INTERNAL_ERROR."""
    if evidence.execution_status is not None:
        return _with_error(outcome_for_status(evidence.execution_status), evidence.run_error)
    if evidence.execute_admitted:
        if evidence.status_check is None:
            return RunOutcome.RECONCILIATION_REQUIRED, None
        return _with_error(outcome_for_status(evidence.status_check), evidence.run_error)
    authorization = evidence.authorization
    if authorization is not None:
        if authorization.decision is AuthorizationDecision.DENY:
            return RunOutcome.DENIED, None
        if authorization.execution_permitted:
            if evidence.escalation_captured:
                return RunOutcome.ESCALATED, None
            return (
                RunOutcome.INTERNAL_ERROR,
                evidence.run_error or RunErrorCode.ACTION_NOT_EXECUTED,
            )
        if authorization.action_status is not None:
            return _with_error(outcome_for_status(authorization.action_status), evidence.run_error)
    if evidence.escalation_captured:
        return RunOutcome.ESCALATED, None
    if evidence.stage_failed or evidence.run_error is not None:
        return RunOutcome.INTERNAL_ERROR, evidence.run_error or RunErrorCode.INTERNAL
    if evidence.clarification_requested:
        return RunOutcome.NEEDS_CLARIFICATION, None
    return RunOutcome.COMPLETED, None


def _with_error(
    outcome: RunOutcome, run_error: RunErrorCode | None
) -> tuple[RunOutcome, RunErrorCode | None]:
    if outcome is RunOutcome.INTERNAL_ERROR:
        return outcome, run_error or RunErrorCode.INTERNAL
    return outcome, None
