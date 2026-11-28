"""Migration 0004 guards and round trip (destructive; restores head and empty tables)."""

import asyncio
from collections.abc import Iterator

import pytest
from alembic import command
from migration_helpers import (
    HEAD_REVISION,
    PHASE_3_REVISION,
    alembic_config,
    current_revision,
    migrate,
)
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from support_ops.rag.corpus import PolicyCorpus
from support_ops.rag.embeddings import FakeEmbeddingProvider
from support_ops.rag.ingestion import ingest_on_connection

pytestmark = pytest.mark.destructive_db

PHASE_4_TABLE_EXISTS = "SELECT to_regclass('policy_chunk_embeddings') IS NOT NULL"
PHASE_4_COLUMNS = (
    "SELECT count(*) FROM information_schema.columns WHERE table_schema = current_schema() "
    "AND ((table_name = 'policy_docs' AND column_name IN ('ruleset_version', 'synthetic')) "
    "OR (table_name = 'policy_chunks' AND column_name IN "
    "('family_id', 'chunk_kind', 'section_part', 'search_vector')))"
)


@pytest.fixture
def at_head(empty_policy_tables: Engine) -> Iterator[Engine]:
    engine = empty_policy_tables
    if current_revision(engine) != HEAD_REVISION:
        pytest.skip(f"Migration tests need schema {HEAD_REVISION}.")
    try:
        yield engine
    finally:
        if current_revision(engine) != HEAD_REVISION:
            migrate(engine, "upgrade", "head")
        assert current_revision(engine) == HEAD_REVISION


def _phase_4_state(engine: Engine) -> tuple[bool, int, bool]:
    with engine.connect() as connection:
        table = bool(connection.execute(text(PHASE_4_TABLE_EXISTS)).scalar_one())
        columns = int(connection.execute(text(PHASE_4_COLUMNS)).scalar_one())
        nullable = connection.execute(
            text(
                "SELECT is_nullable FROM information_schema.columns WHERE table_schema = "
                "current_schema() AND table_name = 'policy_chunks' AND column_name = 'section_id'"
            )
        ).scalar_one()
    return table, columns, nullable == "YES"


def test_0004_round_trip_removes_and_restores_only_phase_4_objects(at_head: Engine) -> None:
    engine = at_head
    assert _phase_4_state(engine) == (True, 6, True)

    migrate(engine, "downgrade", PHASE_3_REVISION)
    assert current_revision(engine) == PHASE_3_REVISION
    assert _phase_4_state(engine) == (False, 0, False)
    with engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one()
            == 1
        )
        assert connection.execute(
            text("SELECT to_regclass('policy_docs') IS NOT NULL")
        ).scalar_one()

    migrate(engine, "upgrade", "head")
    assert _phase_4_state(engine) == (True, 6, True)


def test_0004_downgrade_refuses_while_policy_rows_exist(
    at_head: Engine, corpus: PolicyCorpus
) -> None:
    with at_head.connect() as connection:
        transaction = connection.begin()
        try:
            asyncio.run(ingest_on_connection(connection, corpus, FakeEmbeddingProvider(16)))
            with pytest.raises(DBAPIError) as caught:
                command.downgrade(alembic_config(connection), PHASE_3_REVISION)
            assert getattr(caught.value.orig, "sqlstate", None) == "55000"
        finally:
            transaction.rollback()

    assert current_revision(at_head) == HEAD_REVISION


def test_0004_upgrade_refuses_a_database_with_pre_phase_4_policy_rows(at_head: Engine) -> None:
    migrate(at_head, "downgrade", PHASE_3_REVISION)
    with at_head.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(
                text(
                    "INSERT INTO policy_docs (policy_doc_id, policy_key, version, title, "
                    "source_path, content_sha256, effective_from) VALUES ('POL-OLD-V1', 'old', "
                    "1, 'Old', 'data/policies/old_v1.md', repeat('a', 64), now())"
                )
            )
            with pytest.raises(DBAPIError) as caught:
                command.upgrade(alembic_config(connection), "head")
            assert getattr(caught.value.orig, "sqlstate", None) == "55000"
        finally:
            transaction.rollback()

    assert current_revision(at_head) == PHASE_3_REVISION
