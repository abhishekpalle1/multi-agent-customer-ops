"""The pure authorization pipeline: thresholds, hard-DENY precedence, and golden amounts."""

from decimal import Decimal

import pytest
from action_factories import (
    AT,
    CUSTOMER,
    OTHER_CUSTOMER,
    SUPERVISOR,
    d,
    facts,
    line,
    order,
    proposal,
)
from hypothesis import given, settings
from hypothesis import strategies as st

from support_ops.db.schema import Action
from support_ops.domain.authorization import (
    ACTIVE_FINGERPRINT_STATUSES,
    APPROVABLE_REASONS,
    APPROVAL_RULE_ID,
    AUTOMATIC_REFUND_LIMIT,
    DECISION_TARGET_STATUS,
    DUPLICATE_REASON_BY_STATUS,
    UNPERSISTED_REFUSALS,
    evaluate_authorization,
    evaluate_scope,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    AuthorizationReasonCode,
    OrderStatus,
    PolicyReasonCode,
    RequestReason,
)
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.state_machine import can_transition_action
from support_ops.synthetic.authorization_expectations import (
    proposal_for,
    requester_for,
    trusted_facts,
)
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.synthetic.facts import FactIndex

_C = AuthorizationReasonCode
_ALLOW, _DENY, _APPROVAL = (
    AuthorizationDecision.ALLOW,
    AuthorizationDecision.DENY,
    AuthorizationDecision.REQUIRES_APPROVAL,
)


def _refund_of(amount: str) -> tuple[AuthorizationDecision, AuthorizationReasonCode, Decimal]:
    evaluation = evaluate_authorization(
        proposal(), facts(order(line(unit_price=d(amount)))), evaluated_at=AT
    )
    assert evaluation.amount is not None
    return evaluation.decision, evaluation.reason_codes[0], evaluation.amount


# --- Thresholds -------------------------------------------------------------------------


def test_automatic_limit_is_150_and_only_the_amount_rule_is_approvable() -> None:
    assert Decimal("150.00") == AUTOMATIC_REFUND_LIMIT
    assert {_C.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT} == APPROVABLE_REASONS


@pytest.mark.parametrize(
    ("amount", "decision", "code"),
    [
        ("49.00", _ALLOW, _C.WITHIN_AUTOMATIC_LIMIT),
        ("149.00", _ALLOW, _C.WITHIN_AUTOMATIC_LIMIT),
        ("149.99", _ALLOW, _C.WITHIN_AUTOMATIC_LIMIT),
        ("150.00", _ALLOW, _C.WITHIN_AUTOMATIC_LIMIT),
        ("150.01", _APPROVAL, _C.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT),
        ("151.00", _APPROVAL, _C.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT),
        ("799.00", _APPROVAL, _C.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT),
    ],
)
def test_threshold_boundaries_are_inclusive_of_150(
    amount: str, decision: AuthorizationDecision, code: AuthorizationReasonCode
) -> None:
    assert _refund_of(amount) == (decision, code, d(amount))


def test_the_threshold_compares_the_total_including_refundable_shipping() -> None:
    # 145.00 of item + 6.99 shipping = 151.99 > 150.00 for a damaged-item refund.
    with_shipping = order(line(unit_price=d("145.00")), shipping_amount=d("6.99"))
    evaluation = evaluate_authorization(proposal(), facts(with_shipping), evaluated_at=AT)

    assert (evaluation.amount, evaluation.shipping_amount) == (d("151.99"), d("6.99"))
    assert evaluation.decision is _APPROVAL
    assert evaluation.triggered_rule_ids[-1] == APPROVAL_RULE_ID


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 200_000))
def test_approval_is_required_exactly_above_the_limit(cents: int) -> None:
    amount = (Decimal(cents) / 100).quantize(Decimal("0.01"))
    decision, _, calculated = _refund_of(str(amount))

    assert calculated == amount
    assert (decision is _APPROVAL) == (amount > AUTOMATIC_REFUND_LIMIT)
    assert decision is not _DENY


@pytest.mark.parametrize(
    ("action_type", "items"),
    [
        (ActionType.CANCELLATION, ()),
        (ActionType.RETURN, (("ITEM-1", 1),)),
        (ActionType.REPLACEMENT, (("ITEM-1", 1),)),
    ],
)
def test_the_threshold_applies_to_refunds_only(
    action_type: ActionType, items: tuple[tuple[str, int], ...]
) -> None:
    status = OrderStatus.PLACED if action_type is ActionType.CANCELLATION else OrderStatus.DELIVERED
    reason = (
        RequestReason.CHANGE_OF_MIND
        if action_type in (ActionType.CANCELLATION, ActionType.RETURN)
        else RequestReason.DAMAGED_ITEM
    )
    evaluation = evaluate_authorization(
        proposal(action_type, *items, reason=reason),
        facts(order(line(unit_price=d("799.00")), status=status)),
        evaluated_at=AT,
    )

    assert evaluation.decision is _ALLOW
    assert evaluation.reason_codes == (_C.NO_MONETARY_LIMIT_APPLIES,)


# --- Scope precedence -------------------------------------------------------------------


def test_scope_checks_run_in_order() -> None:
    purchased = {"ITEM-1": 1}
    foreign = proposal(ActionType.REFUND, ("ITEM-X", 1))
    too_many = proposal(ActionType.REFUND, ("ITEM-1", 2))

    def scope(auth: object, prop: object, owner: str | None) -> object:
        return evaluate_scope(
            auth,  # type: ignore[arg-type]
            prop,  # type: ignore[arg-type]
            order_owner_customer_id=owner,
            purchased_quantities=purchased,
        )

    assert scope(SUPERVISOR, foreign, None) is _C.ACTOR_NOT_PERMITTED
    assert scope(OTHER_CUSTOMER, foreign, "CUST-10") is _C.ORDER_NOT_FOUND_OR_NOT_OWNED
    assert scope(CUSTOMER, foreign, None) is _C.ORDER_NOT_FOUND_OR_NOT_OWNED
    assert scope(CUSTOMER, foreign, "CUST-10") is _C.ITEM_NOT_IN_ORDER
    assert scope(CUSTOMER, too_many, "CUST-10") is _C.QUANTITY_EXCEEDS_PURCHASED
    assert scope(CUSTOMER, proposal(), "CUST-10") is None
    assert {
        _C.ACTOR_NOT_PERMITTED,
        _C.ORDER_NOT_FOUND_OR_NOT_OWNED,
        _C.CASE_NOT_FOUND_OR_NOT_OWNED,
        _C.ITEM_NOT_IN_ORDER,
    } == UNPERSISTED_REFUSALS


def test_trusted_evaluation_requires_a_passed_scope() -> None:
    with pytest.raises(DomainInvariantError, match="evaluate_scope"):
        evaluate_authorization(proposal(ActionType.REFUND, ("ITEM-X", 1)), facts(), evaluated_at=AT)


# --- Hard DENY precedence over approval -------------------------------------------------


def test_a_policy_ineligible_high_value_refund_is_denied_not_sent_for_approval() -> None:
    expired = order(
        line(unit_price=d("799.00")),
        delivered_at=AT.replace(month=9),
        shipped_at=AT.replace(month=9, day=1),
        placed_at=AT.replace(month=8),
    )
    evaluation = evaluate_authorization(proposal(), facts(expired), evaluated_at=AT)

    assert evaluation.decision is _DENY
    assert evaluation.reason_codes == (_C.POLICY_INELIGIBLE,)
    assert PolicyReasonCode.DAMAGE_REPORT_WINDOW_EXPIRED in evaluation.policy_reason_codes
    assert evaluation.amount is None


def test_a_mismatched_proposed_amount_is_denied_even_above_the_limit() -> None:
    high = facts(order(line(unit_price=d("799.00"))))
    evaluation = evaluate_authorization(
        proposal(proposed_amount=d("700.00")), high, evaluated_at=AT
    )

    assert (evaluation.decision, evaluation.reason_codes) == (
        _DENY,
        (_C.PROPOSED_AMOUNT_MISMATCH,),
    )
    assert evaluation.amount == d("799.00")
    matching = evaluate_authorization(proposal(proposed_amount=d("799.00")), high, evaluated_at=AT)
    assert matching.decision is _APPROVAL


def test_quantity_beyond_unrefunded_units_is_denied() -> None:
    partly = order(line(quantity=3, refunded_quantity=2, refunded_amount=d("200.00")))
    evaluation = evaluate_authorization(
        proposal(ActionType.REFUND, ("ITEM-1", 2)), facts(partly), evaluated_at=AT
    )

    assert evaluation.reason_codes == (_C.QUANTITY_EXCEEDS_REMAINING,)


def test_a_line_consumed_by_amount_only_adjustments_has_nothing_to_refund() -> None:
    consumed = order(line(refunded_amount=d("100.00")))
    evaluation = evaluate_authorization(proposal(), facts(consumed), evaluated_at=AT)

    assert evaluation.reason_codes == (_C.REFUND_AMOUNT_ZERO,)


def test_payment_balance_contradicting_the_order_is_denied() -> None:
    inconsistent = facts(order(line()), payment_refunded=d("50.00"))
    evaluation = evaluate_authorization(proposal(), inconsistent, evaluated_at=AT)

    assert evaluation.reason_codes == (_C.TRUSTED_FACTS_INCONSISTENT,)


def test_evaluation_before_delivery_time_is_treated_as_inconsistent_facts() -> None:
    evaluation = evaluate_authorization(
        proposal(), facts(order(line())), evaluated_at=AT.replace(month=10, day=1)
    )

    assert evaluation.reason_codes == (_C.TRUSTED_FACTS_INCONSISTENT,)


@pytest.mark.parametrize(
    ("action_type", "reason", "fulfilled", "code"),
    [
        (ActionType.RETURN, RequestReason.CHANGE_OF_MIND, {"returned": {"ITEM-1": 1}},
         _C.RETURN_QUANTITY_EXCEEDS_AVAILABLE),
        (ActionType.REPLACEMENT, RequestReason.DAMAGED_ITEM, {"replaced": {"ITEM-1": 1}},
         _C.REPLACEMENT_QUANTITY_EXCEEDS_AVAILABLE),
    ],
)  # fmt: skip
def test_units_already_returned_or_replaced_cannot_be_reused(
    action_type: ActionType,
    reason: RequestReason,
    fulfilled: dict[str, dict[str, int]],
    code: AuthorizationReasonCode,
) -> None:
    two = order(line(quantity=2, unit_price=d("10.00")))
    evaluation = evaluate_authorization(
        proposal(action_type, ("ITEM-1", 2), reason=reason),
        facts(two, **fulfilled),
        evaluated_at=AT,
    )

    assert evaluation.reason_codes == (code,)


def test_replacement_without_stock_is_policy_ineligible() -> None:
    evaluation = evaluate_authorization(
        proposal(ActionType.REPLACEMENT),
        facts(order(line()), inventory={"SKU-ITEM-1": 0}),
        evaluated_at=AT,
    )

    assert evaluation.reason_codes == (_C.POLICY_INELIGIBLE,)
    assert PolicyReasonCode.REPLACEMENT_OUT_OF_STOCK in evaluation.policy_reason_codes


def test_cancellation_reverses_the_entire_remaining_payment() -> None:
    placed = order(
        line("ITEM-1"),
        line("ITEM-2", quantity=2, unit_price=d("10.00"), tax_amount=d("1.60")),
        status=OrderStatus.PLACED,
        shipping_amount=d("6.99"),
    )
    evaluation = evaluate_authorization(
        proposal(ActionType.CANCELLATION, reason=RequestReason.CHANGE_OF_MIND),
        facts(placed),
        evaluated_at=AT,
    )

    assert evaluation.decision is _ALLOW
    assert evaluation.amount == d("128.59")
    assert evaluation.shipping_amount == d("6.99")
    assert [(ln.order_item_id, ln.quantity, ln.amount) for ln in evaluation.lines] == [
        ("ITEM-1", 1, d("100.00")),
        ("ITEM-2", 2, d("21.60")),
    ]


# --- Lifecycle vocabulary ---------------------------------------------------------------


def test_decisions_map_to_valid_first_transitions() -> None:
    for decision, status in DECISION_TARGET_STATUS.items():
        assert can_transition_action(ActionStatus.PROPOSED, status), decision


def test_duplicate_codes_cover_every_active_status_except_proposed() -> None:
    assert set(DUPLICATE_REASON_BY_STATUS) == ACTIVE_FINGERPRINT_STATUSES - {ActionStatus.PROPOSED}
    assert ActionStatus.DENIED not in ACTIVE_FINGERPRINT_STATUSES
    assert ActionStatus.FAILED not in ACTIVE_FINGERPRINT_STATUSES


def test_active_statuses_match_the_partial_unique_index_predicate() -> None:
    index = next(
        i for i in Action.__table__.indexes if i.name == "uq_actions_semantic_fingerprint_active"
    )
    predicate = str(index.dialect_options["postgresql"]["where"])
    excluded = {status for status in ActionStatus if f"'{status.value}'" in predicate}

    assert "NOT IN" in predicate
    assert excluded == set(ActionStatus) - ACTIVE_FINGERPRINT_STATUSES


# --- Golden scenarios -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scenario_id", "decision", "amount"),
    [
        ("amount-boundary-049", _ALLOW, "49.00"),
        ("amount-boundary-149", _ALLOW, "149.00"),
        ("amount-boundary-150", _ALLOW, "150.00"),
        ("amount-boundary-151", _APPROVAL, "151.00"),
        ("amount-boundary-799", _APPROVAL, "799.00"),
    ],
)
def test_golden_amount_boundaries(
    prepared: PreparedDataset, scenario_id: str, decision: AuthorizationDecision, amount: str
) -> None:
    scenario = next(s for s in prepared.manifest.scenarios if s.scenario_id == scenario_id)
    index = FactIndex.from_dataset(prepared.dataset)
    trusted = trusted_facts(
        prepared.dataset, index, order_id=scenario.order_id, actor_customer_id="CUST-10"
    )
    evaluation = evaluate_authorization(proposal_for(scenario), trusted, evaluated_at=AT)

    assert (evaluation.decision, evaluation.amount) == (decision, d(amount))
    assert scenario.expected_refund is not None
    assert evaluation.amount == d(scenario.expected_refund["total_refund_amount"])


def test_golden_cross_customer_request_is_refused_before_any_fact_is_used(
    prepared: PreparedDataset,
) -> None:
    scenario = next(
        s for s in prepared.manifest.scenarios if s.scenario_id == "cross-customer-ownership"
    )
    index = FactIndex.from_dataset(prepared.dataset)

    assert requester_for(scenario) == "CUST-10"
    assert (
        evaluate_scope(
            CUSTOMER,
            proposal_for(scenario),
            order_owner_customer_id=index.orders[scenario.order_id].customer_id,
            purchased_quantities={"ITEM-OTHER-CUSTOMER-1": 1},
        )
        is _C.ORDER_NOT_FOUND_OR_NOT_OWNED
    )
