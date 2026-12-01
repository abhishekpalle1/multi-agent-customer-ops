"""Execution rules: certainty mapping, exact revalidation, and balance application."""

from datetime import timedelta
from decimal import Decimal

import pytest
from action_factories import AT, d, facts, line, order, proposal
from hypothesis import given, settings
from hypothesis import strategies as st

from support_ops.domain.actions import (
    AuthorizedLine,
    StoredActionPlan,
    TrustedActionFacts,
)
from support_ops.domain.authorization import evaluate_authorization
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    Currency,
    PaymentStatus,
    ProviderDiagnostic,
    ProviderOperation,
    RequestReason,
)
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.execution import (
    STATUS_AFTER_LOOKUP,
    STATUS_AFTER_PROVIDER,
    LookupOutcome,
    ProviderOutcome,
    apply_refund,
    revalidate_for_execution,
)
from support_ops.domain.fingerprint import provider_idempotency_key
from support_ops.domain.money import ZERO
from support_ops.domain.state_machine import can_transition_action
from support_ops.providers.contracts import (
    PaymentRefundRequest,
    ProviderLookupResult,
    ProviderResult,
)
from support_ops.services.action_execution_service import verify_provider_result
from support_ops.services.reconciliation_service import lookup_matches


def _plan(
    trusted: TrustedActionFacts, *items: tuple[str, int], **overrides: object
) -> StoredActionPlan:
    reason = overrides.pop("reason", RequestReason.DAMAGED_ITEM)
    action_type = overrides.pop("action_type", ActionType.REFUND)
    evaluation = evaluate_authorization(
        proposal(action_type, *items, reason=reason),  # type: ignore[arg-type]
        trusted,
        evaluated_at=AT,
    )
    assert evaluation.decision is not AuthorizationDecision.DENY
    values: dict[str, object] = {
        "action_id": "ACT-T1",
        "case_id": "CASE-T1",
        "customer_id": "CUST-10",
        "order_id": trusted.order.order_id,
        "action_type": action_type,
        "reason": reason,
        "status": ActionStatus.AUTHORIZED,
        "authorization_decision": evaluation.decision,
        "authorization_policy_version": evaluation.authorization_policy_version,
        "decided_at": AT,
        "lines": evaluation.lines,
        "amount": evaluation.amount,
        "shipping_amount": evaluation.shipping_amount,
        "currency": evaluation.currency,
        "idempotency_key": provider_idempotency_key("ACT-T1"),
        "provider_operation": None,
        "provider_reference": None,
        "provider_diagnostic": None,
        "failure_code": None,
        "reconciliation_attempts": 0,
        "execution_started_at": None,
    }
    values.update(overrides)
    return StoredActionPlan.model_validate(values)


# --- Certainty mapping ------------------------------------------------------------------


def test_provider_certainty_maps_to_exactly_one_status() -> None:
    assert dict(STATUS_AFTER_PROVIDER) == {
        ProviderOutcome.COMMITTED: ActionStatus.SUCCEEDED,
        ProviderOutcome.REJECTED_NOT_COMMITTED: ActionStatus.FAILED,
        ProviderOutcome.INDETERMINATE: ActionStatus.UNKNOWN,
    }
    for status in STATUS_AFTER_PROVIDER.values():
        assert can_transition_action(ActionStatus.EXECUTING, status)


def test_reconciliation_resolves_unknown_only_with_certainty() -> None:
    assert dict(STATUS_AFTER_LOOKUP) == {
        LookupOutcome.COMMITTED: ActionStatus.SUCCEEDED,
        LookupOutcome.NOT_COMMITTED: ActionStatus.FAILED,
        LookupOutcome.INDETERMINATE: ActionStatus.UNKNOWN,
    }
    assert can_transition_action(ActionStatus.UNKNOWN, ActionStatus.SUCCEEDED)
    assert can_transition_action(ActionStatus.UNKNOWN, ActionStatus.FAILED)
    assert not can_transition_action(ActionStatus.UNKNOWN, ActionStatus.EXECUTING)
    assert not can_transition_action(ActionStatus.FAILED, ActionStatus.EXECUTING)


def _request() -> PaymentRefundRequest:
    return PaymentRefundRequest(
        idempotency_key="a" * 64,
        payment_id="PAY-1",
        order_id="ORD-1",
        amount=d("10.00"),
        currency=Currency.USD,
    )


@pytest.mark.parametrize(
    "result",
    [
        {"idempotency_key": "b" * 64},
        {"operation": ProviderOperation.RETURN_LABEL},
        {"amount": d("10.01")},
    ],
)
def test_contradictory_committed_results_become_indeterminate(result: dict[str, object]) -> None:
    committed = ProviderResult.model_validate(
        {
            "operation": ProviderOperation.PAYMENT_REFUND,
            "idempotency_key": "a" * 64,
            "outcome": ProviderOutcome.COMMITTED,
            "reference": "PRF-1",
            "amount": d("10.00"),
            "currency": Currency.USD,
            **result,
        }
    )
    verified = verify_provider_result(committed, _request())

    assert verified.outcome is ProviderOutcome.INDETERMINATE
    assert verified.diagnostic is ProviderDiagnostic.RESULT_MISMATCH


def test_a_matching_committed_result_is_accepted() -> None:
    committed = ProviderResult(
        operation=ProviderOperation.PAYMENT_REFUND,
        idempotency_key="a" * 64,
        outcome=ProviderOutcome.COMMITTED,
        reference="PRF-1",
        amount=d("10.00"),
        currency=Currency.USD,
    )
    assert verify_provider_result(committed, _request()) == committed


def test_lookup_must_match_the_stored_operation_and_amount() -> None:
    plan = _plan(facts(), ("ITEM-1", 1))
    good = ProviderLookupResult(
        operation=ProviderOperation.PAYMENT_REFUND,
        idempotency_key=plan.idempotency_key,
        outcome=LookupOutcome.COMMITTED,
        reference="PRF-1",
        amount=plan.amount,
        currency=Currency.USD,
    )
    assert lookup_matches(good, plan, ProviderOperation.PAYMENT_REFUND)
    assert not lookup_matches(
        good.model_copy(update={"amount": d("1.00")}), plan, ProviderOperation.PAYMENT_REFUND
    )
    assert not lookup_matches(good, plan, ProviderOperation.RETURN_LABEL)


def test_provider_results_require_explicit_structure() -> None:
    with pytest.raises(ValueError, match="needs a provider reference"):
        ProviderResult(
            operation=ProviderOperation.PAYMENT_REFUND,
            idempotency_key="a" * 64,
            outcome=ProviderOutcome.COMMITTED,
        )
    with pytest.raises(ValueError, match="diagnostic only"):
        ProviderResult(
            operation=ProviderOperation.PAYMENT_REFUND,
            idempotency_key="a" * 64,
            outcome=ProviderOutcome.INDETERMINATE,
        )


# --- Exact revalidation -----------------------------------------------------------------


def test_unchanged_facts_revalidate() -> None:
    trusted = facts(order(line(unit_price=d("40.00"))))
    assert revalidate_for_execution(_plan(trusted, ("ITEM-1", 1)), trusted).ok


def test_windows_use_the_original_decision_time_not_execution_time() -> None:
    trusted = facts(order(line(unit_price=d("799.00"))))
    plan = _plan(trusted, ("ITEM-1", 1), decided_at=AT + timedelta(days=23))

    # Delivered 7 days before AT: day 30 at decided_at is still inside the window.
    assert revalidate_for_execution(plan, trusted).ok
    late = plan.model_copy(update={"decided_at": AT + timedelta(days=24)})
    assert revalidate_for_execution(late, trusted).detail == "policy_ineligible"


def test_changed_balances_fail_closed() -> None:
    trusted = facts(order(line(quantity=2, unit_price=d("40.00"))))
    plan = _plan(trusted, ("ITEM-1", 2))
    refunded_meanwhile = facts(
        order(
            line(quantity=2, unit_price=d("40.00"), refunded_quantity=1, refunded_amount=d("40.00"))
        )
    )

    check = revalidate_for_execution(plan, refunded_meanwhile)
    assert not check.ok
    assert check.detail == "quantity_exceeds_remaining"


_CHANGED_LINE = (AuthorizedLine(order_item_id="ITEM-1", quantity=1, amount=Decimal("41.00")),)


@pytest.mark.parametrize(
    ("overrides", "detail"),
    [
        ({"amount": Decimal("41.00"), "lines": _CHANGED_LINE}, "line_calculation_changed"),
        ({"shipping_amount": Decimal("0.01"), "amount": Decimal("40.01")}, "amount_changed"),
        ({"status": ActionStatus.AWAITING_APPROVAL}, "action_not_authorized"),
        ({"order_id": "ORD-OTHER"}, "order_mismatch"),
    ],
)
def test_any_stored_calculation_difference_fails_closed(
    overrides: dict[str, object], detail: str
) -> None:
    trusted = facts(order(line(unit_price=d("40.00"))))
    plan = _plan(trusted, ("ITEM-1", 1)).model_copy(update=overrides)

    assert revalidate_for_execution(plan, trusted).detail == detail


# --- Balance application ----------------------------------------------------------------


def test_apply_refund_updates_every_maintained_balance() -> None:
    trusted = facts(order(line(quantity=2, unit_price=d("40.00")), shipping_amount=d("5.00")))
    plan = _plan(trusted, ("ITEM-1", 1))
    applied = apply_refund(trusted.order, trusted.payment, plan.lines, plan.shipping_amount or ZERO)

    assert applied.order.lines[0].refunded_quantity == 1
    assert applied.order.lines[0].refunded_amount == d("40.00")
    assert applied.order.shipping_refunded_amount == d("5.00")
    assert applied.payment.amount_refunded == d("45.00")
    assert applied.payment.status is PaymentStatus.PARTIALLY_REFUNDED


def test_apply_refund_refuses_to_over_refund() -> None:
    trusted = facts(order(line(unit_price=d("40.00"))))
    lines = (AuthorizedLine(order_item_id="ITEM-1", quantity=1, amount=d("40.01")),)

    with pytest.raises(DomainInvariantError):
        apply_refund(trusted.order, trusted.payment, lines, ZERO)


@settings(max_examples=150, deadline=None)
@given(
    quantity=st.integers(1, 5),
    unit_cents=st.integers(1, 50_000),
    discount_cents=st.integers(0, 500),
    tax_cents=st.integers(0, 2_000),
    shipping_cents=st.integers(0, 1_500),
    claims=st.lists(
        st.tuples(st.integers(1, 5), st.sampled_from(list(RequestReason))), min_size=1, max_size=6
    ),
    order_of_execution=st.randoms(use_true_random=False),
)
def test_racing_authorized_refunds_never_over_refund(
    quantity: int,
    unit_cents: int,
    discount_cents: int,
    tax_cents: int,
    shipping_cents: int,
    claims: list[tuple[int, RequestReason]],
    order_of_execution: object,
) -> None:
    """Every claim is authorized against the same starting facts (as concurrent requests
    are), then executed one at a time in a random order, each revalidated against the
    current balances (as the in-flight index enforces). Money never exceeds what was paid,
    and the maintained balances equal the sum of executed refunds."""
    gross = unit_cents * quantity

    def cents(value: int) -> Decimal:
        return (Decimal(value) / 100).quantize(Decimal("0.01"))

    start = facts(
        order(
            line(
                quantity=quantity,
                unit_price=cents(unit_cents),
                discount_amount=cents(min(discount_cents, gross)),
                tax_amount=cents(tax_cents),
            ),
            shipping_amount=cents(shipping_cents),
        )
    )
    plans = []
    for index, (units, reason) in enumerate(claims):
        if units > quantity:
            continue
        evaluation = evaluate_authorization(
            proposal(ActionType.REFUND, ("ITEM-1", units), reason=reason), start, evaluated_at=AT
        )
        if evaluation.decision is not AuthorizationDecision.DENY:
            plans.append(_plan(start, ("ITEM-1", units), reason=reason, action_id=f"ACT-T{index}"))
    order_of_execution.shuffle(plans)  # type: ignore[attr-defined]

    current, executed = start, ZERO
    for plan in plans:
        if not revalidate_for_execution(plan, current).ok:
            continue
        applied = apply_refund(
            current.order, current.payment, plan.lines, plan.shipping_amount or ZERO
        )
        current = TrustedActionFacts(
            actor_customer_id="CUST-10",
            order=applied.order,
            payment=applied.payment,
            line_fulfillment=current.line_fulfillment,
            inventory=current.inventory,
        )
        executed += plan.amount or ZERO

    final = current.order.lines[0]
    assert final.refunded_quantity <= final.quantity
    assert final.refunded_amount <= final.paid_total
    assert current.payment.amount_refunded == executed
    assert current.payment.amount_refunded <= current.payment.amount
    assert current.order.shipping_refunded_amount <= current.order.shipping_amount
