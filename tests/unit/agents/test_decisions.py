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
    decide_outcome,
    merge_parallel,
    outcome_for_status,
    plan_route,
    verify_order,
    verify_policy,
    verify_resolution,
)
from support_ops.domain.enums import ActionStatus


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

    decided = decide_outcome(
        execution_status=None,
        authorization_status=None,
        escalation_captured=True,
        stage_failed=False,
        clarification_requested=False,
    )
    assert decided is RunOutcome.ESCALATED
