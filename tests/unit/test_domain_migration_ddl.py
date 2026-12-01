"""Offline checks that migrations 0002-0004 match the ORM schema (no database needed).

The migrations are hand-written with frozen enum values, so these tests compare their
rendered PostgreSQL DDL with DDL compiled from ``support_ops.db.schema`` column by column and
constraint by constraint: ``0002`` against the ORM minus the Phase 3 and Phase 4 additions,
``0003`` against exactly the Phase 3 additions, and ``0004`` against exactly the Phase 4
additions. The integration suite repeats the comparison against a real database with
Alembic's ``compare_metadata``.
"""

import io
import re
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Float, Numeric
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import configure_mappers
from sqlalchemy.schema import CreateIndex, CreateTable

from support_ops.db.schema import Base

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE_0 = "0001_enable_pgvector"
PHASE_1 = "0002_create_domain_schema"
PHASE_3 = "0003_action_execution_controls"
PHASE_4 = "0004_policy_retrieval"
CORE_TABLES = {
    "customers", "products", "orders", "order_items", "shipments", "payments", "refunds",
    "returns", "replacements", "inventory", "cases", "actions", "approvals", "audit_log",
    "outbox", "policy_docs", "policy_chunks",
}  # fmt: skip
CHILD_TABLES = {
    "action_items", "action_policy_references", "action_triggered_rules", "refund_items",
    "return_items", "replacement_items",
}  # fmt: skip

PHASE_3_ACTION_COLUMNS = {
    "semantic_fingerprint", "currency", "shipping_amount", "authorization_policy_version",
    "provider_operation", "provider_reference", "provider_diagnostic", "failure_code",
    "reconciliation_attempts", "last_reconciled_at",
}  # fmt: skip
PHASE_3_ACTION_CHECKS = {
    "semantic_fingerprint_format", "currency", "currency_matches_amount",
    "shipping_amount_within_amount", "policy_version_matches_decision",
    "authorization_policy_version_not_blank", "provider_operation",
    "provider_operation_matches_status", "provider_reference_matches_status",
    "provider_reference_not_blank", "provider_diagnostic", "unknown_requires_provider_diagnostic",
    "failure_code", "failure_code_matches_status", "reconciliation_attempts_non_negative",
    "last_reconciled_at_matches_attempts",
}  # fmt: skip
PHASE_3_INDEXES = {"uq_actions_semantic_fingerprint_active", "uq_actions_order_id_in_flight"}
REFUND_CHECK = "CONSTRAINT ck_actions_refund_requires_positive_amount CHECK "
PHASE_1_REFUND_CHECK = (
    REFUND_CHECK + "(action_type <> 'refund' OR (amount IS NOT NULL AND amount > 0))"
)
PHASE_3_ACTION_ITEM_PARTS = {
    "amount NUMERIC(12, 2)",
    "CONSTRAINT ck_action_items_amount_non_negative CHECK (amount IS NULL OR amount >= 0)",
}

PHASE_4_TABLES = {"policy_chunk_embeddings"}
PHASE_4_COLUMNS = {
    "policy_docs": {"ruleset_version", "synthetic"},
    "policy_chunks": {"family_id", "chunk_kind", "section_part", "search_vector"},
}
PHASE_4_CONSTRAINTS = {
    "policy_docs": {"ck_policy_docs_ruleset_version_not_blank"},
    "policy_chunks": {
        "ck_policy_chunks_chunk_kind",
        "ck_policy_chunks_family_id_format",
        "ck_policy_chunks_section_id_format",
        "ck_policy_chunks_kind_matches_section",
        "ck_policy_chunks_section_in_family",
        "ck_policy_chunks_section_part_non_negative",
        "uq_policy_chunks_policy_doc_id_section_id_section_part",
    },
}
PHASE_4_INDEXES = {
    "ix_policy_docs_policy_key_effective_from",
    "ix_policy_chunks_search_vector",
    "ix_policy_chunk_embeddings_embedding_model_embedding_dimension",
}
PHASE_4_TRIGGERS = {
    "policy_docs": "trg_policy_docs_immutable",
    "policy_chunks": "trg_policy_chunks_immutable",
    "policy_chunk_embeddings": "trg_policy_chunk_embeddings_immutable",
}
NULLABLE_SECTION_ID = "section_id VARCHAR(64)"
PHASE_1_SECTION_ID = "section_id VARCHAR(64) NOT NULL"

_CREATE_TABLE = re.compile(r"CREATE TABLE (\w+) \((.*?)\n\)", re.DOTALL)
_CREATE_INDEX = re.compile(r"CREATE (?:UNIQUE )?INDEX \w+ ON .*")


def _offline_sql(direction: str, revisions: str) -> str:
    buffer = io.StringIO()
    config = Config(str(REPO_ROOT / "alembic.ini"), output_buffer=buffer)
    config.attributes["configure_logger"] = False
    getattr(command, direction)(config, revisions, sql=True)
    return buffer.getvalue()


def _table_parts(sql: str) -> dict[str, set[str]]:
    return {
        name: {part.strip() for part in re.split(r",\s*\n", body)}
        for name, body in _CREATE_TABLE.findall(sql)
    }


def _indexes(sql: str) -> set[str]:
    return {match.group(0).rstrip(";").strip() for match in _CREATE_INDEX.finditer(sql)}


def _orm_ddl() -> tuple[dict[str, set[str]], dict[str, str]]:
    dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
    tables: dict[str, set[str]] = {}
    indexes: dict[str, str] = {}
    for table in Base.metadata.sorted_tables:
        tables.update(_table_parts(str(CreateTable(table).compile(dialect=dialect))))
        for index in table.indexes:
            indexes[str(index.name)] = str(CreateIndex(index).compile(dialect=dialect)).strip()
    return tables, indexes


def _is_phase_3_action_part(part: str) -> bool:
    return part.split(" ", 1)[0] in PHASE_3_ACTION_COLUMNS or any(
        part.startswith(f"CONSTRAINT ck_actions_{name} CHECK") for name in PHASE_3_ACTION_CHECKS
    )


def _is_phase_4_part(table: str, part: str) -> bool:
    if part.startswith("CONSTRAINT "):
        return part.split(" ", 2)[1] in PHASE_4_CONSTRAINTS.get(table, set())
    return part.split(" ", 1)[0] in PHASE_4_COLUMNS.get(table, set())


def _phase_4_parts(orm_tables: dict[str, set[str]]) -> dict[str, set[str]]:
    return {
        table: {p for p in orm_tables[table] if _is_phase_4_part(table, p)}
        for table in PHASE_4_COLUMNS
    }


@pytest.fixture(scope="module")
def upgrade_sql() -> str:
    return _offline_sql("upgrade", f"{PHASE_0}:{PHASE_1}")


@pytest.fixture(scope="module")
def downgrade_sql() -> str:
    return _offline_sql("downgrade", f"{PHASE_1}:{PHASE_0}")


@pytest.fixture(scope="module")
def phase_3_upgrade_sql() -> str:
    return _offline_sql("upgrade", f"{PHASE_1}:{PHASE_3}")


@pytest.fixture(scope="module")
def phase_3_downgrade_sql() -> str:
    return _offline_sql("downgrade", f"{PHASE_3}:{PHASE_1}")


@pytest.fixture(scope="module")
def phase_4_upgrade_sql() -> str:
    return _offline_sql("upgrade", f"{PHASE_3}:{PHASE_4}")


@pytest.fixture(scope="module")
def phase_4_downgrade_sql() -> str:
    return _offline_sql("downgrade", f"{PHASE_4}:{PHASE_3}")


def test_schema_defines_the_architecture_tables_plus_item_children() -> None:
    configure_mappers()

    assert set(Base.metadata.tables) == CORE_TABLES | CHILD_TABLES | PHASE_4_TABLES


def test_migration_ddl_matches_orm_metadata(upgrade_sql: str) -> None:
    expected_tables, orm_indexes = _orm_ddl()
    actions = {p for p in expected_tables["actions"] if not _is_phase_3_action_part(p)}
    actions = {p for p in actions if not p.startswith(REFUND_CHECK)} | {PHASE_1_REFUND_CHECK}
    expected_tables["actions"] = actions
    expected_tables["action_items"] -= PHASE_3_ACTION_ITEM_PARTS
    for table, parts in _phase_4_parts(expected_tables).items():
        expected_tables[table] -= parts
    expected_tables["policy_chunks"] = (
        expected_tables["policy_chunks"] - {NULLABLE_SECTION_ID}
    ) | {PHASE_1_SECTION_ID}
    for table in PHASE_4_TABLES:
        del expected_tables[table]
    expected_indexes = {
        ddl for name, ddl in orm_indexes.items() if name not in PHASE_3_INDEXES | PHASE_4_INDEXES
    }

    actual_tables = _table_parts(upgrade_sql)

    assert set(actual_tables) == set(expected_tables)
    for name, parts in expected_tables.items():
        assert actual_tables[name] == parts, name
    assert _indexes(upgrade_sql) == expected_indexes


def test_phase_3_migration_adds_exactly_the_orm_phase_3_changes(phase_3_upgrade_sql: str) -> None:
    orm_tables, orm_indexes = _orm_ddl()
    action_parts = {p for p in orm_tables["actions"] if _is_phase_3_action_part(p)}
    action_parts.add(next(p for p in orm_tables["actions"] if p.startswith(REFUND_CHECK)))

    assert {p.split(" ", 1)[0] for p in action_parts if not p.startswith("CONSTRAINT")} == (
        PHASE_3_ACTION_COLUMNS
    )
    for part in action_parts:
        verb = "ADD" if part.startswith("CONSTRAINT") else "ADD COLUMN"
        assert f"ALTER TABLE actions {verb} {part};" in phase_3_upgrade_sql, part
    for part in PHASE_3_ACTION_ITEM_PARTS:
        assert part in orm_tables["action_items"]
        verb = "ADD" if part.startswith("CONSTRAINT") else "ADD COLUMN"
        assert f"ALTER TABLE action_items {verb} {part};" in phase_3_upgrade_sql, part
    assert _indexes(phase_3_upgrade_sql) == {orm_indexes[name] for name in PHASE_3_INDEXES}
    added = re.findall(r"ALTER TABLE (\w+) ADD (?:COLUMN )?(\w+ \w+)", phase_3_upgrade_sql)
    assert len(added) == len(action_parts) + len(PHASE_3_ACTION_ITEM_PARTS)


def test_phase_3_migration_refuses_existing_actions_and_makes_audit_log_append_only(
    phase_3_upgrade_sql: str,
) -> None:
    assert "IF EXISTS (SELECT 1 FROM actions) THEN" in phase_3_upgrade_sql
    assert "ALTER TABLE actions DROP CONSTRAINT ck_actions_refund_requires_positive_amount" in (
        phase_3_upgrade_sql
    )
    assert (
        "CREATE TRIGGER trg_audit_log_append_only BEFORE UPDATE OR DELETE ON audit_log "
        "FOR EACH ROW EXECUTE FUNCTION reject_audit_log_mutation()"
    ) in phase_3_upgrade_sql
    assert "INSERT INTO" not in phase_3_upgrade_sql.replace("INSERT INTO alembic_version", "")
    assert "TRUNCATE" not in phase_3_upgrade_sql


def test_phase_3_downgrade_reverses_every_change(
    phase_3_downgrade_sql: str, phase_3_upgrade_sql: str
) -> None:
    for column in PHASE_3_ACTION_COLUMNS:
        assert f"ALTER TABLE actions DROP COLUMN {column};" in phase_3_downgrade_sql
    assert "ALTER TABLE action_items DROP COLUMN amount;" in phase_3_downgrade_sql
    for name in PHASE_3_ACTION_CHECKS:
        assert f"DROP CONSTRAINT ck_actions_{name};" in phase_3_downgrade_sql
    for index in PHASE_3_INDEXES:
        assert f"DROP INDEX {index};" in phase_3_downgrade_sql
    assert f"ALTER TABLE actions ADD {PHASE_1_REFUND_CHECK};" in phase_3_downgrade_sql
    assert "DROP TRIGGER IF EXISTS trg_audit_log_append_only ON audit_log" in phase_3_downgrade_sql
    assert "DROP FUNCTION IF EXISTS reject_audit_log_mutation()" in phase_3_downgrade_sql
    assert "DROP TABLE" not in phase_3_downgrade_sql
    assert "DROP EXTENSION" not in phase_3_downgrade_sql.upper()
    assert "trg_refunds_append_only" not in phase_3_downgrade_sql
    assert f"version_num='{PHASE_1}'" in phase_3_downgrade_sql


def test_money_columns_are_numeric_12_2_and_no_float_columns_exist() -> None:
    for table in Base.metadata.tables.values():
        for column in table.columns:
            assert not isinstance(column.type, Float), f"{table.name}.{column.name}"
            if isinstance(column.type, Numeric):
                assert (column.type.precision, column.type.scale) == (12, 2), column.name


def test_all_timestamps_are_timezone_aware(upgrade_sql: str) -> None:
    assert "TIMESTAMP WITHOUT TIME ZONE" not in upgrade_sql
    assert re.search(r"\bTIMESTAMP\b(?! WITH TIME ZONE)", upgrade_sql) is None


def test_upgrade_creates_append_only_ledger_triggers(upgrade_sql: str) -> None:
    assert "CREATE FUNCTION reject_refund_ledger_mutation() RETURNS trigger" in upgrade_sql
    for table in ("refunds", "refund_items"):
        assert (
            f"CREATE TRIGGER trg_{table}_append_only BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION reject_refund_ledger_mutation()"
        ) in upgrade_sql
    assert "TRUNCATE" not in upgrade_sql
    assert "integrity_constraint_violation" in upgrade_sql


def test_upgrade_adds_no_seed_data_or_retrieval_columns(upgrade_sql: str) -> None:
    assert "INSERT INTO" not in upgrade_sql.replace("INSERT INTO alembic_version", "")
    assert re.search(r"\b(VECTOR|TSVECTOR|HALFVEC)\b", upgrade_sql.upper()) is None
    assert "USING HNSW" not in upgrade_sql.upper()
    assert "USING IVFFLAT" not in upgrade_sql.upper()


def test_downgrade_drops_everything_in_reverse_and_keeps_the_vector_extension(
    downgrade_sql: str, upgrade_sql: str
) -> None:
    created = [name for name, _ in _CREATE_TABLE.findall(upgrade_sql)]
    dropped = re.findall(r"DROP TABLE (\w+);", downgrade_sql)

    assert dropped == list(reversed(created))
    assert "DROP EXTENSION" not in downgrade_sql.upper()
    assert "DROP FUNCTION IF EXISTS reject_refund_ledger_mutation()" in downgrade_sql
    first_drop_table = downgrade_sql.index("DROP TABLE")
    for table in ("refunds", "refund_items"):
        trigger = f"DROP TRIGGER IF EXISTS trg_{table}_append_only ON {table}"
        assert downgrade_sql.index(trigger) < first_drop_table
    assert f"version_num='{PHASE_0}'" in downgrade_sql


def test_phase_4_migration_adds_exactly_the_orm_phase_4_changes(phase_4_upgrade_sql: str) -> None:
    orm_tables, orm_indexes = _orm_ddl()
    added = 0
    for table, parts in _phase_4_parts(orm_tables).items():
        found = {p.split(" ", 2)[1] for p in parts if p.startswith("CONSTRAINT ")}
        assert found == PHASE_4_CONSTRAINTS[table]
        assert {p.split(" ", 1)[0] for p in parts if not p.startswith("CONSTRAINT ")} == (
            PHASE_4_COLUMNS[table]
        )
        for part in parts:
            verb = "ADD" if part.startswith("CONSTRAINT") else "ADD COLUMN"
            assert f"ALTER TABLE {table} {verb} {part};" in phase_4_upgrade_sql, part
            added += 1
    assert "ALTER TABLE policy_chunks ALTER COLUMN section_id DROP NOT NULL;" in phase_4_upgrade_sql
    assert NULLABLE_SECTION_ID in orm_tables["policy_chunks"]
    created = _table_parts(phase_4_upgrade_sql)
    assert set(created) == PHASE_4_TABLES
    for table in PHASE_4_TABLES:
        assert created[table] == orm_tables[table]
    assert _indexes(phase_4_upgrade_sql) == {orm_indexes[name] for name in PHASE_4_INDEXES}
    assert len(re.findall(r"ALTER TABLE \w+ ADD ", phase_4_upgrade_sql)) == added


def test_phase_4_migration_is_guarded_immutable_and_dimension_free(
    phase_4_upgrade_sql: str,
) -> None:
    assert (
        "IF EXISTS (SELECT 1 FROM policy_docs) OR EXISTS (SELECT 1 FROM policy_chunks) THEN"
    ) in phase_4_upgrade_sql
    assert "object_not_in_prerequisite_state" in phase_4_upgrade_sql
    assert "CREATE FUNCTION reject_policy_corpus_mutation() RETURNS trigger" in phase_4_upgrade_sql
    for table, trigger in PHASE_4_TRIGGERS.items():
        assert (
            f"CREATE TRIGGER {trigger} BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION reject_policy_corpus_mutation()"
        ) in phase_4_upgrade_sql
    upper = phase_4_upgrade_sql.upper()
    assert "embedding VECTOR NOT NULL" in phase_4_upgrade_sql
    assert re.search(r"\bVECTOR\(\d+\)", upper) is None
    assert "USING HNSW" not in upper
    assert "USING IVFFLAT" not in upper
    assert "CREATE EXTENSION" not in upper
    assert "INSERT INTO" not in phase_4_upgrade_sql.replace("INSERT INTO alembic_version", "")
    assert "TRUNCATE" not in upper


def test_phase_4_downgrade_reverses_every_change(phase_4_downgrade_sql: str) -> None:
    assert (
        "IF EXISTS (SELECT 1 FROM policy_chunk_embeddings) OR EXISTS (SELECT 1 FROM "
        "policy_chunks) OR EXISTS (SELECT 1 FROM policy_docs) THEN"
    ) in phase_4_downgrade_sql
    for table, trigger in PHASE_4_TRIGGERS.items():
        assert f"DROP TRIGGER IF EXISTS {trigger} ON {table}" in phase_4_downgrade_sql
    assert "DROP FUNCTION IF EXISTS reject_policy_corpus_mutation()" in phase_4_downgrade_sql
    assert re.findall(r"DROP TABLE (\w+);", phase_4_downgrade_sql) == ["policy_chunk_embeddings"]
    for table, columns in PHASE_4_COLUMNS.items():
        for column in columns:
            assert f"ALTER TABLE {table} DROP COLUMN {column};" in phase_4_downgrade_sql
    for table, constraints in PHASE_4_CONSTRAINTS.items():
        for constraint in constraints:
            assert f"ALTER TABLE {table} DROP CONSTRAINT {constraint};" in phase_4_downgrade_sql
    for index in PHASE_4_INDEXES:
        assert f"DROP INDEX {index};" in phase_4_downgrade_sql
    assert "ALTER TABLE policy_chunks ALTER COLUMN section_id SET NOT NULL;" in (
        phase_4_downgrade_sql
    )
    assert "DROP EXTENSION" not in phase_4_downgrade_sql.upper()
    assert "trg_refunds_append_only" not in phase_4_downgrade_sql
    assert "trg_audit_log_append_only" not in phase_4_downgrade_sql
    assert f"version_num='{PHASE_3}'" in phase_4_downgrade_sql
