"""Migration 0003 on a seeded Phase 2 database (destructive).

Validates the upgrade path a real development/test database takes: schema at ``0002`` with
the ``p2-v1`` dataset seeded -> ``0003``, with unchanged dataset fingerprints, a passing
reconciliation, no ORM drift, a ``0003 -> 0002 -> 0003`` round trip with data present, and
the refusal to upgrade when actions already exist. Always restores head and an empty
baseline.
"""

from collections.abc import Iterator

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from migration_helpers import (
    HEAD_REVISION,
    PHASE_1_REVISION,
    alembic_config,
    current_revision,
    migrate,
    policy_corpus_row_count,
)
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from support_ops.db.schema import Base
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.synthetic.reconcile import persisted_fingerprints, reconcile
from support_ops.synthetic.records import table_fingerprints
from support_ops.synthetic.seeding import (
    SeedOutcome,
    owned_table_counts,
    reset_owned_tables,
    seed_engine,
)

pytestmark = pytest.mark.destructive_db


@pytest.fixture
def empty_head(exclusive_test_database: Engine) -> Iterator[Engine]:
    engine = exclusive_test_database
    if current_revision(engine) != HEAD_REVISION:
        pytest.skip(f"Migration tests need schema {HEAD_REVISION}.")
    if policy_corpus_row_count(engine):
        pytest.skip("Migration tests need empty policy-corpus tables (0004 downgrade guard).")
    with engine.connect() as connection:
        occupied = sorted(t for t, n in owned_table_counts(connection).items() if n)
    if occupied:
        pytest.skip(f"Migration tests need empty Phase-2-owned tables; found data in {occupied}.")
    try:
        yield engine
    finally:
        with engine.begin() as connection:
            reset_owned_tables(connection)
        if current_revision(engine) != HEAD_REVISION:
            migrate(engine, "upgrade", "head")
        assert current_revision(engine) == HEAD_REVISION
        with engine.connect() as connection:
            assert not any(owned_table_counts(connection).values())


def _ignore_foreign_tables(
    obj: object, name: str | None, type_: str, reflected: bool, compare_to: object
) -> bool:
    return not (type_ == "table" and reflected and compare_to is None)


def test_seeded_phase_2_database_upgrades_to_0003_unchanged(
    empty_head: Engine, prepared: PreparedDataset
) -> None:
    engine = empty_head
    expected = table_fingerprints(prepared.dataset)
    migrate(engine, "downgrade", PHASE_1_REVISION)
    assert seed_engine(engine, prepared, reset=False, lock_key=None) is SeedOutcome.INSERTED

    migrate(engine, "upgrade", "head")

    assert current_revision(engine) == HEAD_REVISION
    with engine.connect() as connection:
        assert persisted_fingerprints(connection, prepared.dataset) == expected
        report = reconcile(connection, prepared.dataset, prepared.manifest)
        context = MigrationContext.configure(
            connection, opts={"compare_type": True, "include_object": _ignore_foreign_tables}
        )
        assert compare_metadata(context, Base.metadata) == []
    assert report.fingerprint == prepared.manifest.dataset_fingerprint

    migrate(engine, "downgrade", PHASE_1_REVISION)
    migrate(engine, "upgrade", "head")
    with engine.connect() as connection:
        assert persisted_fingerprints(connection, prepared.dataset) == expected
    assert seed_engine(engine, prepared, reset=False, lock_key=None) is SeedOutcome.ALREADY_PRESENT


def test_upgrade_refuses_a_database_that_already_has_actions(empty_head: Engine) -> None:
    engine = empty_head
    migrate(engine, "downgrade", PHASE_1_REVISION)
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            for statement in (
                "INSERT INTO customers (customer_id, email, full_name) "
                "VALUES ('CUST-M', 'm@itest.invalid', 'M')",
                "INSERT INTO orders (order_id, customer_id, status, currency, shipping_amount, "
                "placed_at) VALUES ('ORD-M', 'CUST-M', 'placed', 'USD', 0, now())",
                "INSERT INTO cases (case_id, customer_id, order_id, status) "
                "VALUES ('CASE-M', 'CUST-M', 'ORD-M', 'open')",
                "INSERT INTO actions (action_id, case_id, order_id, action_type, status, reason, "
                "idempotency_key) VALUES ('ACT-M', 'CASE-M', 'ORD-M', 'cancellation', "
                "'proposed', 'change_of_mind', :key)",
            ):
                connection.execute(text(statement), {"key": "a" * 64})
            with pytest.raises(DBAPIError) as caught:
                command.upgrade(alembic_config(connection), "head")
            assert getattr(caught.value.orig, "sqlstate", None) == "55000"
        finally:
            transaction.rollback()

    assert current_revision(engine) == PHASE_1_REVISION
