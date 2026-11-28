"""Destructive migration round trips: head -> 0001_enable_pgvector -> head, and
head (0004) -> 0002 -> head.

Runs only when every destructive-test guard passes (APP_ENV=test,
ALLOW_TEST_DATABASE_RESET=true, a non-empty TEST_DATABASE_URL distinct from DATABASE_URL);
otherwise it is skipped with a visible reason. It holds the test-database advisory lock
exclusively, so it never runs while another test session uses the shared test database, and
it always restores head before releasing the lock. It also skips while the policy-corpus
tables hold rows, because migration 0004 refuses to downgrade over ingested policy data.
"""

import pytest
from migration_helpers import (
    HEAD_REVISION,
    PHASE_0_REVISION,
    PHASE_1_REVISION,
    current_revision,
    migrate,
    policy_corpus_row_count,
)
from sqlalchemy import Engine, text

from support_ops.db.schema import Base

pytestmark = pytest.mark.destructive_db

DOMAIN_TABLES = sorted(Base.metadata.tables)
PHASE_3_INDEXES = ("uq_actions_semantic_fingerprint_active", "uq_actions_order_id_in_flight")
PHASE_4_TRIGGERS = (
    "trg_policy_docs_immutable",
    "trg_policy_chunks_immutable",
    "trg_policy_chunk_embeddings_immutable",
)


@pytest.fixture
def migratable(exclusive_test_database: Engine) -> Engine:
    if policy_corpus_row_count(exclusive_test_database):
        pytest.skip("Round trips need empty policy-corpus tables (0004 downgrade guard).")
    return exclusive_test_database


def _existing_domain_tables(engine: Engine) -> set[str]:
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = ANY(:tables)"
            ),
            {"tables": DOMAIN_TABLES},
        )
        return set(rows.scalars())


def _exists(engine: Engine, sql: str) -> bool:
    with engine.connect() as connection:
        return bool(connection.execute(text(sql)).scalar_one())


def _vector_installed(engine: Engine) -> bool:
    return _exists(engine, "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")


def _ledger_function_exists(engine: Engine) -> bool:
    return _exists(
        engine,
        "SELECT EXISTS (SELECT 1 FROM pg_proc WHERE proname = 'reject_refund_ledger_mutation')",
    )


def _ledger_trigger_count(engine: Engine) -> int:
    with engine.connect() as connection:
        return int(
            connection.execute(
                text(
                    "SELECT count(*) FROM pg_trigger WHERE tgname IN "
                    "('trg_refunds_append_only', 'trg_refund_items_append_only')"
                )
            ).scalar_one()
        )


def _phase_3_objects(engine: Engine) -> tuple[int, int, int]:
    """(Phase 3 action columns, Phase 3 partial indexes, audit-log triggers) present."""
    with engine.connect() as connection:
        columns = connection.execute(
            text(
                "SELECT count(*) FROM information_schema.columns WHERE table_name = 'actions' "
                "AND table_schema = current_schema() AND column_name IN "
                "('semantic_fingerprint', 'provider_operation', 'failure_code')"
            )
        ).scalar_one()
        indexes = connection.execute(
            text("SELECT count(*) FROM pg_indexes WHERE indexname = ANY(:names)"),
            {"names": list(PHASE_3_INDEXES)},
        ).scalar_one()
        triggers = connection.execute(
            text("SELECT count(*) FROM pg_trigger WHERE tgname = 'trg_audit_log_append_only'")
        ).scalar_one()
    return int(columns), int(indexes), int(triggers)


def _phase_4_trigger_count(engine: Engine) -> int:
    with engine.connect() as connection:
        return int(
            connection.execute(
                text("SELECT count(*) FROM pg_trigger WHERE tgname = ANY(:names)"),
                {"names": list(PHASE_4_TRIGGERS)},
            ).scalar_one()
        )


def test_downgrade_to_phase_0_and_restore_head(
    migratable: Engine, alembic_head_revision: str | None
) -> None:
    engine = migratable
    assert alembic_head_revision == HEAD_REVISION
    assert current_revision(engine) == HEAD_REVISION
    assert _existing_domain_tables(engine) == set(DOMAIN_TABLES)

    try:
        migrate(engine, "downgrade", PHASE_0_REVISION)

        assert current_revision(engine) == PHASE_0_REVISION
        assert _existing_domain_tables(engine) == set()
        assert not _ledger_function_exists(engine)
        assert _vector_installed(engine)
    finally:
        migrate(engine, "upgrade", "head")

    assert current_revision(engine) == HEAD_REVISION
    assert _existing_domain_tables(engine) == set(DOMAIN_TABLES)
    assert _ledger_function_exists(engine)
    assert _ledger_trigger_count(engine) == 2
    assert _phase_3_objects(engine) == (3, 2, 1)
    assert _phase_4_trigger_count(engine) == 3
    assert _vector_installed(engine)


def test_downgrade_head_to_phase_1_and_restore_head(migratable: Engine) -> None:
    engine = migratable
    assert current_revision(engine) == HEAD_REVISION

    try:
        migrate(engine, "downgrade", PHASE_1_REVISION)

        assert current_revision(engine) == PHASE_1_REVISION
        assert _existing_domain_tables(engine) == set(DOMAIN_TABLES) - {"policy_chunk_embeddings"}
        assert _phase_3_objects(engine) == (0, 0, 0)
        assert _phase_4_trigger_count(engine) == 0
        assert _ledger_trigger_count(engine) == 2
    finally:
        migrate(engine, "upgrade", "head")

    assert current_revision(engine) == HEAD_REVISION
    assert _existing_domain_tables(engine) == set(DOMAIN_TABLES)
    assert _phase_3_objects(engine) == (3, 2, 1)
    assert _phase_4_trigger_count(engine) == 3
    assert _ledger_trigger_count(engine) == 2
