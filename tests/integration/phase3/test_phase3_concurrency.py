"""Concurrency guards with committed data and real parallel connections (destructive).

These tests need committed rows visible to several connections, so they run only when every
destructive-test guard passes, hold the test-database lock exclusively, require empty
Phase-2-owned tables (otherwise they skip rather than delete data), commit the golden world,
and always truncate it again in ``finally``.
"""

import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
from migration_helpers import HEAD_REVISION, current_revision
from phase3_world import (
    CUSTOMER,
    SUPERVISOR,
    Phase3Services,
    build_services,
    golden_proposal,
    insert_golden_world,
)
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from support_ops.db.session import create_session_factory
from support_ops.domain.actions import (
    AuthorizationOutcome,
    ExecutionOutcome,
    ProposedAction,
    ProposedItem,
)
from support_ops.domain.enums import ActionStatus, ActionType, RequestReason
from support_ops.domain.fingerprint import provider_idempotency_key
from support_ops.providers.fakes import FakeProviders
from support_ops.services.clock import FixedClock
from support_ops.services.errors import ApprovalConflictError
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR
from support_ops.synthetic.seeding import owned_table_counts, reset_owned_tables

pytestmark = pytest.mark.destructive_db

WORKERS = 6


@pytest.fixture
def committed(exclusive_test_database: Engine, prepared: PreparedDataset) -> Iterator[Engine]:
    engine = exclusive_test_database
    if current_revision(engine) != HEAD_REVISION:
        pytest.skip(f"Concurrency tests need schema {HEAD_REVISION}.")
    with engine.connect() as connection:
        occupied = sorted(t for t, n in owned_table_counts(connection).items() if n)
    if occupied:
        pytest.skip(f"Concurrency tests need empty Phase-2-owned tables; found data in {occupied}.")
    with engine.begin() as connection:
        insert_golden_world(connection, prepared.dataset)
    try:
        yield engine
    finally:
        with engine.begin() as connection:
            reset_owned_tables(connection)
        with engine.connect() as connection:
            assert not any(owned_table_counts(connection).values())


@pytest.fixture
def services(committed: Engine) -> Phase3Services:
    return build_services(
        create_session_factory(committed), FixedClock(SCENARIO_ANCHOR), FakeProviders()
    )


def _race[T](task: Callable[[int], T], workers: int = WORKERS) -> list[T]:
    barrier = threading.Barrier(workers)

    def run(index: int) -> T:
        barrier.wait(timeout=30)
        return task(index)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, range(workers)))


def _scalar(engine: Engine, sql: str, **params: object) -> object:
    with engine.connect() as connection:
        return connection.execute(text(sql), params).scalar()


def test_concurrent_equivalent_proposals_create_exactly_one_action(
    services: Phase3Services, committed: Engine, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "duplicate-refund-request-base")
    results = _race(lambda _: services.authorization.authorize(CUSTOMER, proposal))

    outcomes = sorted(r.outcome.value for r in results)
    assert outcomes.count(AuthorizationOutcome.CREATED.value) == 1
    assert outcomes.count(AuthorizationOutcome.DUPLICATE_EXISTING.value) == WORKERS - 1
    assert len({r.action_id for r in results}) == 1
    assert _scalar(committed, "SELECT count(*) FROM actions") == 1
    assert _scalar(committed, "SELECT count(*) FROM cases") == 1


def test_concurrent_execution_of_one_action_calls_the_provider_once(
    services: Phase3Services, committed: Engine, prepared: PreparedDataset
) -> None:
    authorized = services.authorization.authorize(
        CUSTOMER, golden_proposal(prepared, "duplicate-refund-request-base")
    )
    results = _race(lambda _: services.execution.execute(CUSTOMER, str(authorized.action_id)))

    assert [r.outcome for r in results].count(ExecutionOutcome.SUCCEEDED) == 1
    assert {r.outcome for r in results} <= {
        ExecutionOutcome.SUCCEEDED,
        ExecutionOutcome.NOT_EXECUTABLE,
    }
    assert len(services.fakes.payment.execute_calls) == 1
    assert services.fakes.payment.commit_count() == 1
    assert _scalar(committed, "SELECT count(*) FROM refunds WHERE action_id = :a",
                   a=authorized.action_id) == 1  # fmt: skip


def test_concurrent_refunds_cannot_exceed_the_remaining_quantity(
    services: Phase3Services, committed: Engine
) -> None:
    def claim(reason: RequestReason) -> str:
        result = services.authorization.authorize(
            CUSTOMER,
            ProposedAction(
                action_type=ActionType.REFUND,
                order_id="ORD-MULTI-PARTIAL-001",
                reason=reason,
                items=(ProposedItem(order_item_id="ITEM-MULTI-PARTIAL-001-2", quantity=1),),
            ),
        )
        assert result.execution_permitted
        return str(result.action_id)

    actions = [claim(RequestReason.DAMAGED_ITEM), claim(RequestReason.CHANGE_OF_MIND)]
    results = _race(lambda i: services.execution.execute(CUSTOMER, actions[i % 2]), workers=4)
    for action_id in actions:
        services.execution.execute(CUSTOMER, action_id)

    succeeded = [r for r in results if r.outcome is ExecutionOutcome.SUCCEEDED]
    assert len(succeeded) == 1
    assert services.fakes.payment.commit_count() == 1
    refunded_units = _scalar(
        committed,
        "SELECT refunded_quantity FROM order_items "
        "WHERE order_item_id = 'ITEM-MULTI-PARTIAL-001-2'",
    )
    assert refunded_units == 2
    assert (
        _scalar(
            committed,
            "SELECT count(*) FROM actions WHERE status = 'failed' AND failure_code = "
            "'precondition_failed'",
        )
        == 1
    )
    mismatched = _scalar(
        committed,
        "SELECT count(*) FROM order_items oi WHERE oi.order_id = 'ORD-MULTI-PARTIAL-001' AND "
        "oi.refunded_amount <> coalesce((SELECT sum(amount) FROM refund_items ri "
        "WHERE ri.order_item_id = oi.order_item_id), 0)",
    )
    assert mismatched == 0


def test_concurrent_approval_decisions_have_exactly_one_winner(
    services: Phase3Services, prepared: PreparedDataset
) -> None:
    pending = services.authorization.authorize(
        CUSTOMER, golden_proposal(prepared, "amount-boundary-799")
    )

    def decide(index: int) -> str:
        try:
            if index % 2:
                services.approvals.approve(SUPERVISOR, str(pending.approval_id))
            else:
                services.approvals.reject(SUPERVISOR, str(pending.approval_id), reason="No.")
        except ApprovalConflictError:
            return "conflict"
        return "decided"

    assert sorted(_race(decide)) == ["conflict"] * (WORKERS - 1) + ["decided"]


def test_the_fingerprint_index_is_the_final_guard_across_connections(committed: Engine) -> None:
    insert_sql = text(
        "INSERT INTO actions (action_id, case_id, order_id, action_type, status, reason, amount, "
        "currency, idempotency_key, semantic_fingerprint, authorization_decision, decided_at, "
        "authorization_policy_version) VALUES (:a, 'CASE-RACE', 'ORD-DAMAGED-008', 'refund', "
        "'authorized', 'damaged_item', 104.18, 'USD', :k, :f, 'allow', now(), 'p3-auth-2026.11')"
    )
    with committed.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO cases (case_id, customer_id, order_id, status) "
                "VALUES ('CASE-RACE', 'CUST-10', 'ORD-DAMAGED-008', 'open')"
            )
        )
    errors: list[BaseException] = []
    first = committed.connect()
    try:
        first_tx = first.begin()
        first.execute(insert_sql, {"a": "ACT-RACE-1", "k": provider_idempotency_key("ACT-RACE-1"),
                                   "f": "d" * 64})  # fmt: skip

        def second_insert() -> None:
            try:
                with committed.begin() as connection:
                    connection.execute(text("SET LOCAL lock_timeout = '30s'"))
                    connection.execute(
                        insert_sql,
                        {"a": "ACT-RACE-2", "k": provider_idempotency_key("ACT-RACE-2"),
                         "f": "d" * 64},
                    )  # fmt: skip
            except IntegrityError as exc:
                errors.append(exc)

        racer = threading.Thread(target=second_insert)
        racer.start()
        racer.join(timeout=2)
        assert racer.is_alive(), "the second insert must wait for the first transaction"
        first_tx.commit()
        racer.join(timeout=30)
    finally:
        first.close()

    assert len(errors) == 1
    assert getattr(errors[0], "orig", None) is not None
    assert errors[0].orig.sqlstate == "23505"  # type: ignore[union-attr]
    assert _scalar(committed, "SELECT count(*) FROM actions") == 1
    assert _scalar(committed, "SELECT status FROM actions") == ActionStatus.AUTHORIZED.value
