"""ActionExecutionService and ReconciliationService against PostgreSQL."""

from datetime import timedelta
from typing import Any

import pytest
from phase3_world import (
    CUSTOMER,
    OTHER_CUSTOMER,
    Phase3Services,
    count,
    golden_proposal,
    money,
    row,
    scalar,
)
from sqlalchemy import Connection, text
from sqlalchemy.exc import IntegrityError

from support_ops.domain.actions import (
    AuthorizationResult,
    ExecutionOutcome,
    ProposedAction,
    ProposedItem,
    ReconciliationOutcome,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    ExecutionFailureCode,
    ProviderDiagnostic,
    RequestReason,
)
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.execution import LookupOutcome, ProviderOutcome
from support_ops.providers.fakes import FakeLookupMode, FakeMode
from support_ops.services import outcomes as outcomes_module
from support_ops.services.errors import ActionNotFoundError
from support_ops.synthetic.dataset import PreparedDataset


def _authorize(services: Phase3Services, prepared: PreparedDataset, sid: str) -> str:
    result = services.authorization.authorize(CUSTOMER, golden_proposal(prepared, sid))
    assert result.execution_permitted, result
    return str(result.action_id)


def _action(db: Connection, action_id: str) -> Any:
    return row(db, "SELECT * FROM actions WHERE action_id = :a", a=action_id)


def _assert_ledger_matches_balances(db: Connection, order_id: str) -> None:
    mismatches = db.execute(
        text(
            """
            SELECT oi.order_item_id FROM order_items oi
            LEFT JOIN (SELECT order_item_id, sum(quantity) q, sum(amount) a FROM refund_items
                       GROUP BY order_item_id) l ON l.order_item_id = oi.order_item_id
            WHERE oi.order_id = :o AND (oi.refunded_quantity <> coalesce(l.q, 0)
                                        OR oi.refunded_amount <> coalesce(l.a, 0))
            """
        ),
        {"o": order_id},
    ).all()
    assert mismatches == []
    totals = row(
        db,
        "SELECT o.shipping_refunded_amount, p.amount_refunded, "
        "coalesce((SELECT sum(shipping_amount) FROM refunds WHERE order_id = :o), 0) AS ship, "
        "coalesce((SELECT sum(amount) FROM refunds WHERE order_id = :o), 0) AS total "
        "FROM orders o JOIN payments p ON p.order_id = o.order_id WHERE o.order_id = :o",
        o=order_id,
    )
    assert totals.shipping_refunded_amount == totals.ship
    assert totals.amount_refunded == totals.total


# --- Refunds ----------------------------------------------------------------------------


def test_successful_refund_writes_the_ledger_and_balances_exactly(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    result = services.execution.execute(CUSTOMER, action_id)

    assert result.outcome is ExecutionOutcome.SUCCEEDED
    assert result.provider_called
    assert result.refund_id == action_id.replace("ACT-", "REF-")
    action = _action(db, action_id)
    assert (action.status, action.provider_operation) == ("succeeded", "payment_refund")
    assert action.provider_reference == services.fakes.payment.committed_reference(
        action.idempotency_key
    )
    assert action.execution_started_at == action.completed_at == services.clock.now()
    refund = row(db, "SELECT * FROM refunds WHERE action_id = :a", a=action_id)
    assert (refund.amount, refund.shipping_amount, refund.payment_id) == (
        money("104.18"),
        money("6.99"),
        "PAY-DAMAGED-008",
    )
    item = row(db, "SELECT * FROM refund_items WHERE refund_id = :r", r=refund.refund_id)
    assert (item.quantity, item.amount) == (1, money("97.19"))
    payment = row(db, "SELECT * FROM payments WHERE order_id = 'ORD-DAMAGED-008'")
    assert (payment.amount_refunded, payment.status) == (money("104.18"), "refunded")
    _assert_ledger_matches_balances(db, "ORD-DAMAGED-008")
    events = (
        db.execute(
            text("SELECT event_type FROM audit_log WHERE action_id = :a ORDER BY audit_id"),
            {"a": action_id},
        )
        .scalars()
        .all()
    )
    assert events == ["authorization.decided", "execution.started", "execution.succeeded"]
    assert count(db, "outbox", event_type="action.succeeded") == 1


@pytest.mark.parametrize(
    ("scenario_id", "order_id", "amount", "payment_status"),
    [
        ("partial-quantity-prior-refund", "ORD-PARTIAL-REFUND-001", "31.46", "partially_refunded"),
        ("amount-only-adjustment-cap", "ORD-ADJUSTED-001", "56.40", "partially_refunded"),
        ("multi-item-one-line-partial", "ORD-MULTI-PARTIAL-001", "80.45", "partially_refunded"),
        ("nonreturnable-damaged-exception-refund", "ORD-CLEARANCE-DAMAGED-001", "37.22",
         "refunded"),
    ],
)  # fmt: skip
def test_refund_history_scenarios_settle_exactly(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    scenario_id: str,
    order_id: str,
    amount: str,
    payment_status: str,
) -> None:
    action_id = _authorize(services, prepared, scenario_id)
    assert services.execution.execute(CUSTOMER, action_id).action_status is ActionStatus.SUCCEEDED

    assert scalar(db, "SELECT amount FROM refunds WHERE action_id = :a", a=action_id) == money(
        amount
    )
    assert scalar(db, "SELECT status FROM payments WHERE order_id = :o", o=order_id) == (
        payment_status
    )
    _assert_ledger_matches_balances(db, order_id)


def test_repeated_execution_never_double_refunds(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    services.execution.execute(CUSTOMER, action_id)
    again = services.execution.execute(CUSTOMER, action_id)

    assert again.outcome is ExecutionOutcome.NOT_EXECUTABLE
    assert not again.provider_called
    assert count(db, "refunds", action_id=action_id) == 1
    assert len(services.fakes.payment.execute_calls) == 1


def test_a_second_claim_on_an_already_refunded_unit_fails_closed_without_a_provider_call(
    services: Phase3Services, db: Connection
) -> None:
    def claim(reason: RequestReason) -> AuthorizationResult:
        return services.authorization.authorize(
            CUSTOMER,
            ProposedAction(
                action_type=ActionType.REFUND,
                order_id="ORD-MULTI-PARTIAL-001",
                reason=reason,
                items=(ProposedItem(order_item_id="ITEM-MULTI-PARTIAL-001-2", quantity=1),),
            ),
        )

    damaged, change_of_mind = claim(RequestReason.DAMAGED_ITEM), claim(RequestReason.CHANGE_OF_MIND)
    assert damaged.execution_permitted
    assert change_of_mind.execution_permitted
    services.execution.execute(CUSTOMER, str(damaged.action_id))

    second = services.execution.execute(CUSTOMER, str(change_of_mind.action_id))

    assert second.outcome is ExecutionOutcome.FAILED
    assert second.failure_code is ExecutionFailureCode.PRECONDITION_FAILED
    assert not second.provider_called
    assert len(services.fakes.payment.execute_calls) == 1
    assert count(db, "refunds", order_id="ORD-MULTI-PARTIAL-001") == 2
    _assert_ledger_matches_balances(db, "ORD-MULTI-PARTIAL-001")


def test_a_tampered_authorized_amount_fails_closed(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    db.execute(
        text("UPDATE action_items SET amount = amount + 1 WHERE action_id = :a"), {"a": action_id}
    )
    db.execute(
        text("UPDATE actions SET amount = amount + 1 WHERE action_id = :a"), {"a": action_id}
    )

    result = services.execution.execute(CUSTOMER, action_id)

    assert result.failure_code is ExecutionFailureCode.PRECONDITION_FAILED
    assert services.fakes.total_execute_calls() == 0
    assert count(db, "refunds", action_id=action_id) == 0


def test_only_the_owning_customer_can_execute(
    services: Phase3Services, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")

    with pytest.raises(ActionNotFoundError):
        services.execution.execute(OTHER_CUSTOMER, action_id)
    with pytest.raises(ActionNotFoundError):
        services.execution.execute(CUSTOMER, "ACT-DOES-NOT-EXIST")
    assert services.fakes.total_execute_calls() == 0


# --- Provider outcomes and reconciliation -----------------------------------------------


@pytest.mark.parametrize(
    ("mode", "diagnostic"),
    [
        (FakeMode.INVALID_REQUEST, ProviderDiagnostic.INVALID_REQUEST),
        (FakeMode.RATE_LIMIT, ProviderDiagnostic.RATE_LIMITED),
        (FakeMode.SERVICE_UNAVAILABLE, ProviderDiagnostic.UNAVAILABLE),
    ],
)
def test_confirmed_rejection_before_commit_fails_without_ledger(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    mode: FakeMode,
    diagnostic: ProviderDiagnostic,
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    services.fakes.payment.script(mode)

    result = services.execution.execute(CUSTOMER, action_id)

    assert (result.outcome, result.failure_code, result.provider_diagnostic) == (
        ExecutionOutcome.FAILED,
        ExecutionFailureCode.PROVIDER_REJECTED,
        diagnostic,
    )
    action = _action(db, action_id)
    assert (action.status, action.failure_code, action.provider_reference) == (
        "failed",
        "provider_rejected",
        None,
    )
    assert count(db, "refunds", action_id=action_id) == 0


def test_timeout_after_commit_becomes_unknown_and_reconciles_to_one_ledger_entry(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "timeout-after-commit-base")
    services.fakes.payment.script(FakeMode.TIMEOUT_AFTER_COMMIT)

    first = services.execution.execute(CUSTOMER, action_id)
    assert (first.outcome, first.action_status) == (ExecutionOutcome.UNKNOWN, ActionStatus.UNKNOWN)
    assert first.reconciliation_required
    assert _action(db, action_id).provider_diagnostic == "timeout"
    assert count(db, "refunds", action_id=action_id) == 0
    assert services.fakes.payment.commit_count() == 1

    blocked = services.execution.execute(CUSTOMER, action_id)
    assert blocked.outcome is ExecutionOutcome.NOT_EXECUTABLE
    assert len(services.fakes.payment.execute_calls) == 1

    resolved = services.reconciliation.reconcile(action_id)
    assert resolved.outcome is ReconciliationOutcome.RESOLVED_SUCCEEDED
    assert resolved.reconciliation_attempts == 1
    again = services.reconciliation.reconcile(action_id)
    assert again.outcome is ReconciliationOutcome.NOT_APPLICABLE

    assert count(db, "refunds", action_id=action_id) == 1
    assert len(services.fakes.payment.execute_calls) == 1
    assert len(services.fakes.payment.lookup_calls) == 1
    action = _action(db, action_id)
    assert action.status == "succeeded"
    assert action.last_reconciled_at == services.clock.now()
    _assert_ledger_matches_balances(db, "ORD-TIMEOUT-COMMIT-001")
    assert count(db, "audit_log", event_type="reconciliation.succeeded") == 1


@pytest.mark.parametrize("mode", [FakeMode.TIMEOUT_BEFORE_COMMIT, FakeMode.HTTP_500])
def test_uncertain_non_commit_reconciles_to_failed_and_fences_the_key(
    services: Phase3Services, db: Connection, prepared: PreparedDataset, mode: FakeMode
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    services.fakes.payment.script(mode)

    assert services.execution.execute(CUSTOMER, action_id).action_status is ActionStatus.UNKNOWN
    resolved = services.reconciliation.reconcile(action_id)

    assert resolved.outcome is ReconciliationOutcome.RESOLVED_FAILED
    assert resolved.failure_code is ExecutionFailureCode.PROVIDER_NOT_COMMITTED
    assert count(db, "refunds", action_id=action_id) == 0
    key = _action(db, action_id).idempotency_key
    late = services.fakes.payment.lookup(key)
    assert late.outcome is LookupOutcome.NOT_COMMITTED
    assert services.fakes.payment.commit_count() == 0


def test_an_unexpected_provider_exception_after_commit_is_treated_as_unknown(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    services.fakes.payment.script(FakeMode.RAISE_AFTER_COMMIT)

    result = services.execution.execute(CUSTOMER, action_id)

    assert result.action_status is ActionStatus.UNKNOWN
    assert result.provider_diagnostic is ProviderDiagnostic.INDETERMINATE_ERROR
    assert services.reconciliation.reconcile(action_id).outcome is (
        ReconciliationOutcome.RESOLVED_SUCCEEDED
    )
    assert count(db, "refunds", action_id=action_id) == 1


def test_a_contradictory_provider_amount_is_never_recorded(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    services.fakes.payment.script(FakeMode.WRONG_AMOUNT)

    result = services.execution.execute(CUSTOMER, action_id)
    assert result.provider_diagnostic is ProviderDiagnostic.RESULT_MISMATCH
    still = services.reconciliation.reconcile(action_id)

    assert still.outcome is ReconciliationOutcome.STILL_UNKNOWN
    assert count(db, "refunds", action_id=action_id) == 0


def test_indeterminate_lookups_count_attempts_until_resolved(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    services.fakes.payment.script(FakeMode.TIMEOUT_AFTER_COMMIT)
    services.execution.execute(CUSTOMER, action_id)
    services.fakes.payment.lookup_mode = FakeLookupMode.INDETERMINATE

    for attempt in (1, 2):
        result = services.reconciliation.reconcile(action_id)
        assert (result.outcome, result.reconciliation_attempts) == (
            ReconciliationOutcome.STILL_UNKNOWN,
            attempt,
        )
    services.fakes.payment.lookup_mode = FakeLookupMode.AUTHORITATIVE
    final = services.reconciliation.reconcile(action_id)

    assert (final.outcome, final.reconciliation_attempts) == (
        ReconciliationOutcome.RESOLVED_SUCCEEDED,
        3,
    )
    assert count(db, "audit_log", event_type="reconciliation.still_unknown") == 2
    assert count(db, "refunds", action_id=action_id) == 1


def test_a_persistence_failure_after_commit_becomes_unknown_then_reconciles_once(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")

    def broken(*_: object, **__: object) -> None:
        raise DomainInvariantError("simulated persistence failure")

    with monkeypatch.context() as patch:
        patch.setattr(outcomes_module, "apply_refund", broken)
        result = services.execution.execute(CUSTOMER, action_id)

    assert result.action_status is ActionStatus.UNKNOWN
    assert _action(db, action_id).provider_diagnostic == "persistence_failed"
    assert count(db, "refunds", action_id=action_id) == 0
    assert services.fakes.payment.commit_count() == 1

    assert services.reconciliation.reconcile(action_id).outcome is (
        ReconciliationOutcome.RESOLVED_SUCCEEDED
    )
    assert count(db, "refunds", action_id=action_id) == 1
    _assert_ledger_matches_balances(db, "ORD-DAMAGED-008")


def test_an_unresolved_action_blocks_other_executions_on_the_same_order(
    services: Phase3Services, db: Connection
) -> None:
    def authorize(item: str) -> str:
        result = services.authorization.authorize(
            CUSTOMER,
            ProposedAction(
                action_type=ActionType.REFUND,
                order_id="ORD-MULTI-PARTIAL-001",
                reason=RequestReason.DAMAGED_ITEM,
                items=(ProposedItem(order_item_id=item, quantity=1),),
            ),
        )
        return str(result.action_id)

    first, second = authorize("ITEM-MULTI-PARTIAL-001-1"), authorize("ITEM-MULTI-PARTIAL-001-3")
    services.fakes.payment.script(FakeMode.TIMEOUT_AFTER_COMMIT)
    services.execution.execute(CUSTOMER, first)

    blocked = services.execution.execute(CUSTOMER, second)
    assert (blocked.outcome, blocked.action_status) == (
        ExecutionOutcome.BLOCKED_IN_FLIGHT,
        ActionStatus.AUTHORIZED,
    )
    assert len(services.fakes.payment.execute_calls) == 1

    services.reconciliation.reconcile(first)
    assert services.execution.execute(CUSTOMER, second).action_status is ActionStatus.SUCCEEDED
    _assert_ledger_matches_balances(db, "ORD-MULTI-PARTIAL-001")


class _SimulatedCrash(BaseException):
    """Stops the process between T1 and the provider call (not an ``Exception``)."""


def test_a_stale_executing_action_is_moved_to_unknown_and_reconciled(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")

    def crash(_: object) -> None:
        raise _SimulatedCrash

    services.fakes.payment.refund = crash  # type: ignore[method-assign,assignment]
    with pytest.raises(_SimulatedCrash):
        services.execution.execute(CUSTOMER, action_id)
    assert _action(db, action_id).status == "executing"

    lease = timedelta(minutes=5)
    early = services.reconciliation.mark_stale_executing_unknown(action_id, lease=lease)
    assert early.outcome is ReconciliationOutcome.NOT_APPLICABLE
    services.clock.advance(timedelta(minutes=10))
    marked = services.reconciliation.mark_stale_executing_unknown(action_id, lease=lease)
    assert marked.outcome is ReconciliationOutcome.MARKED_UNKNOWN
    assert _action(db, action_id).provider_diagnostic == "stale_execution"

    resolved = services.reconciliation.reconcile(action_id)
    assert resolved.outcome is ReconciliationOutcome.RESOLVED_FAILED
    assert count(db, "refunds", action_id=action_id) == 0


# --- Cancellation, return, replacement --------------------------------------------------


def test_cancellation_reverses_the_whole_payment_and_cancels_the_order(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "cancel-placed-order")
    result = services.execution.execute(CUSTOMER, action_id)

    assert result.action_status is ActionStatus.SUCCEEDED
    order = row(db, "SELECT status, shipping_refunded_amount FROM orders "
                "WHERE order_id = 'ORD-PLACED-001'")  # fmt: skip
    assert (order.status, order.shipping_refunded_amount) == ("cancelled", money("6.99"))
    payment = row(db, "SELECT amount, amount_refunded, status FROM payments "
                  "WHERE order_id = 'ORD-PLACED-001'")  # fmt: skip
    assert (payment.amount_refunded, payment.status) == (payment.amount, "refunded")
    assert scalar(db, "SELECT amount FROM refunds WHERE action_id = :a", a=action_id) == money(
        "104.18"
    )
    _assert_ledger_matches_balances(db, "ORD-PLACED-001")


def test_return_creates_the_return_and_its_label_without_moving_money(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "returnable-change-of-mind-return")
    result = services.execution.execute(CUSTOMER, action_id)

    assert result.action_status is ActionStatus.SUCCEEDED
    ret = row(db, "SELECT * FROM returns WHERE action_id = :a", a=action_id)
    assert (ret.status, ret.label_code) == ("label_created", result.provider_reference)
    assert scalar(db, "SELECT quantity FROM return_items WHERE return_id = :r",
                  r=ret.return_id) == 2  # fmt: skip
    assert count(db, "refunds", action_id=action_id) == 0
    assert services.fakes.payment.execute_calls == []

    again = services.authorization.authorize(
        CUSTOMER, golden_proposal(prepared, "returnable-change-of-mind-return")
    )
    assert again.action_id == action_id
    assert again.duplicate_of_existing


def _inventory(db: Connection) -> int:
    return int(
        scalar(
            db,
            "SELECT available_quantity FROM inventory WHERE product_id = 'SKU-GOLDEN-HEADPHONES'",
        )
    )


def test_replacement_success_consumes_the_reserved_unit(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    before = _inventory(db)
    action_id = _authorize(services, prepared, "replacement-in-stock")
    result = services.execution.execute(CUSTOMER, action_id)

    assert result.action_status is ActionStatus.SUCCEEDED
    assert _inventory(db) == before - 1
    replacement = row(db, "SELECT * FROM replacements WHERE action_id = :a", a=action_id)
    assert replacement.status == "created"
    assert count(db, "replacement_items", replacement_id=replacement.replacement_id) == 1


@pytest.mark.parametrize(
    ("mode", "lookup", "status", "reserved", "rows"),
    [
        (FakeMode.INVALID_REQUEST, None, ActionStatus.FAILED, 0, 0),
        (FakeMode.TIMEOUT_BEFORE_COMMIT, None, ActionStatus.UNKNOWN, 1, 0),
        (FakeMode.TIMEOUT_BEFORE_COMMIT, ReconciliationOutcome.RESOLVED_FAILED,
         ActionStatus.FAILED, 0, 0),
        (FakeMode.TIMEOUT_AFTER_COMMIT, ReconciliationOutcome.RESOLVED_SUCCEEDED,
         ActionStatus.SUCCEEDED, 1, 1),
    ],
)  # fmt: skip
def test_replacement_reservation_is_accounted_for_on_every_path(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    mode: FakeMode,
    lookup: ReconciliationOutcome | None,
    status: ActionStatus,
    reserved: int,
    rows: int,
) -> None:
    before = _inventory(db)
    action_id = _authorize(services, prepared, "replacement-in-stock")
    services.fakes.replacement.script(mode)
    services.execution.execute(CUSTOMER, action_id)
    if lookup is not None:
        assert services.reconciliation.reconcile(action_id).outcome is lookup

    assert _action(db, action_id).status == status.value
    assert _inventory(db) == before - reserved
    assert count(db, "replacements", action_id=action_id) == rows


def test_a_database_failure_before_the_provider_call_rolls_back_the_reservation(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from support_ops.services import action_execution_service as execution_module

    before = _inventory(db)
    action_id = _authorize(services, prepared, "replacement-in-stock")

    def broken(*_: object, **__: object) -> None:
        raise IntegrityError("simulated", {}, Exception("simulated"))

    monkeypatch.setattr(execution_module, "append_audit", broken)
    with pytest.raises(IntegrityError):
        services.execution.execute(CUSTOMER, action_id)

    assert _inventory(db) == before
    assert _action(db, action_id).status == "authorized"
    assert services.fakes.total_execute_calls() == 0


# --- Append-only history ----------------------------------------------------------------


def test_ledger_and_audit_history_stay_append_only(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    action_id = _authorize(services, prepared, "damaged-day-008-refund")
    services.execution.execute(CUSTOMER, action_id)

    for statement in (
        "UPDATE refunds SET amount = amount WHERE action_id = :a",
        "DELETE FROM refund_items WHERE refund_id IN "
        "(SELECT refund_id FROM refunds WHERE action_id = :a)",
        "UPDATE audit_log SET event_type = event_type WHERE action_id = :a",
        "DELETE FROM audit_log WHERE action_id = :a",
    ):
        with pytest.raises(IntegrityError) as caught, db.begin_nested():
            db.execute(text(statement), {"a": action_id})
        assert getattr(caught.value.orig, "sqlstate", None) == "23000"


def test_provider_outcome_vocabulary_is_explicit() -> None:
    assert {o.value for o in ProviderOutcome} == {
        "committed",
        "rejected_not_committed",
        "indeterminate",
    }
