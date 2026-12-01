import _orchestrator_harness as h
import pytest

from support_ops.agents.contracts import (
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionKind,
    RoutingDecision,
    RunErrorCode,
    RunOutcome,
)
from support_ops.agents.decisions import (
    OutcomeEvidence,
    decide_outcome,
    merge_parallel,
    outcome_for_status,
    plan_route,
    verify_order,
    verify_policy,
    verify_resolution,
)
from support_ops.domain.enums import ActionStatus, AuthorizationDecision


def test_plan_route_table() -> None:
    route, reason = plan_route(
        RoutingDecision(
            intent=CustomerIntent.HUMAN_ESCALATION,
            needs_order=False,
            needs_policy=False,
            needs_resolution=False,
            direct_escalation=False,
        )
    )
    assert route.value == "direct_escalation"
    assert reason.value == "customer_requested_human"


@pytest.mark.parametrize(
    ("needs_policy", "expected"),
    [(False, "order_info"), (True, "order_policy_info")],
)
def test_order_status_routes_like_former_tracking_intent(needs_policy: bool, expected: str) -> None:
    decision = RoutingDecision(
        intent=CustomerIntent.ORDER_STATUS,
        needs_order=True,
        needs_policy=needs_policy,
        needs_resolution=False,
        direct_escalation=False,
    )

    assert plan_route(decision) == (expected, None)


def test_merge_verify_and_outcome_mapping() -> None:
    merged, code = merge_parallel(RunErrorCode.INTERNAL, None, None)
    assert merged is RunOutcome.INTERNAL_ERROR
    assert code is RunErrorCode.INTERNAL

    order = OrderAgentResult(
        status=OrderLookupStatus.RESOLVED, order_id="ORD-1", item_ids=("ITEM-1",)
    )
    assert verify_order(order, verified_order_id="ORD-1", verified_item_ids={"ITEM-1"}) is None
    assert (
        verify_order(order, verified_order_id="ORD-2", verified_item_ids={"ITEM-1"})
        is RunErrorCode.UNVERIFIED_AGENT_OUTPUT
    )

    policy = PolicyAgentResult(status=PolicyEvidenceStatus.SUFFICIENT, section_ids=("DMG-4.2",))
    assert verify_policy(policy, retrieved_section_ids={"DMG-4.2"}) is None
    assert (
        verify_policy(policy, retrieved_section_ids={"RET-3.1"})
        is RunErrorCode.UNVERIFIED_AGENT_OUTPUT
    )

    assert verify_resolution(ResolutionKind.PROPOSED, action_mode=True) is None
    assert (
        verify_resolution(ResolutionKind.INFORMATIONAL, action_mode=True)
        is RunErrorCode.AGENT_CONTRACT_VIOLATION
    )
    assert outcome_for_status(ActionStatus.SUCCEEDED) is RunOutcome.COMPLETED

    decided = decide_outcome(OutcomeEvidence(escalation_captured=True))
    assert decided == (RunOutcome.ESCALATED, None)


def test_merge_parallel_prefers_order_code_then_policy_code() -> None:
    assert merge_parallel(RunErrorCode.MODEL_UNAVAILABLE, RunErrorCode.INTERNAL, None) == (
        RunOutcome.INTERNAL_ERROR,
        RunErrorCode.MODEL_UNAVAILABLE,
    )
    assert merge_parallel(None, RunErrorCode.TURN_LIMIT_EXCEEDED, None) == (
        RunOutcome.INTERNAL_ERROR,
        RunErrorCode.TURN_LIMIT_EXCEEDED,
    )
    not_found = OrderAgentResult(status=OrderLookupStatus.NOT_FOUND)
    assert merge_parallel(None, None, not_found) == (RunOutcome.NEEDS_CLARIFICATION, None)


_ALLOW = h.authorization()
_DENY = h.authorization(decision=AuthorizationDecision.DENY, status=ActionStatus.DENIED)
_PENDING = h.authorization(
    decision=AuthorizationDecision.REQUIRES_APPROVAL,
    status=ActionStatus.AWAITING_APPROVAL,
    approval_id="APR-1",
)


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        # 1. captured execution, then the status fallback for an admitted but lost execute
        (
            OutcomeEvidence(authorization=_ALLOW, execution_status=ActionStatus.FAILED),
            (RunOutcome.EXECUTION_FAILED, None),
        ),
        (
            OutcomeEvidence(
                authorization=_ALLOW,
                execute_admitted=True,
                status_check=ActionStatus.SUCCEEDED,
                run_error=RunErrorCode.MODEL_TIMEOUT,
                escalation_captured=True,
            ),
            (RunOutcome.COMPLETED, None),
        ),
        (
            OutcomeEvidence(authorization=_ALLOW, execute_admitted=True, status_check=None),
            (RunOutcome.RECONCILIATION_REQUIRED, None),
        ),
        # 2. authorization
        (OutcomeEvidence(authorization=_DENY), (RunOutcome.DENIED, None)),
        (OutcomeEvidence(authorization=_PENDING), (RunOutcome.REQUIRES_APPROVAL, None)),
        (
            OutcomeEvidence(authorization=_ALLOW, escalation_captured=True),
            (RunOutcome.ESCALATED, None),
        ),
        (
            OutcomeEvidence(authorization=_ALLOW),
            (RunOutcome.INTERNAL_ERROR, RunErrorCode.ACTION_NOT_EXECUTED),
        ),
        (
            OutcomeEvidence(authorization=_ALLOW, run_error=RunErrorCode.MODEL_UNAVAILABLE),
            (RunOutcome.INTERNAL_ERROR, RunErrorCode.MODEL_UNAVAILABLE),
        ),
        # 3-6. no action
        (
            OutcomeEvidence(escalation_captured=True, run_error=RunErrorCode.INTERNAL),
            (RunOutcome.ESCALATED, None),
        ),
        (
            OutcomeEvidence(run_error=RunErrorCode.UNVERIFIED_AGENT_OUTPUT),
            (RunOutcome.INTERNAL_ERROR, RunErrorCode.UNVERIFIED_AGENT_OUTPUT),
        ),
        (OutcomeEvidence(stage_failed=True), (RunOutcome.INTERNAL_ERROR, RunErrorCode.INTERNAL)),
        (
            OutcomeEvidence(clarification_requested=True),
            (RunOutcome.NEEDS_CLARIFICATION, None),
        ),
        (OutcomeEvidence(), (RunOutcome.COMPLETED, None)),
    ],
)
def test_decide_outcome_precedence(
    evidence: OutcomeEvidence, expected: tuple[RunOutcome, RunErrorCode | None]
) -> None:
    assert decide_outcome(evidence) == expected
