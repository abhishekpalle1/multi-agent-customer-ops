"""Phase 4 policy retrieval: corpus metadata, lexical search, embeddings, immutability.

Revision ID: 0004_policy_retrieval
Revises: 0003_action_execution_controls
Create Date: 2026-11-28

Hand-written and frozen like ``0002``/``0003`` (no application imports; literal values).

- ``policy_docs``: ``ruleset_version`` and ``synthetic``; index on
  ``(policy_key, effective_from)`` for effective-date resolution.
- ``policy_chunks``: ``chunk_kind`` (``overview``/``rule``), ``family_id``,
  ``section_part``; ``section_id`` becomes nullable (overview chunks have none) with a
  rule-ID format CHECK and kind/family consistency CHECKs; ``UNIQUE NULLS NOT DISTINCT
  (policy_doc_id, section_id, section_part)``; a stored generated ``search_vector``
  (``english`` configuration, heading weight A, content weight B) with a GIN index.
- ``policy_chunk_embeddings``: one row per (chunk, embedding model, dimension) with a
  dimension-free ``vector`` column and a CHECK tying ``vector_dims`` to the declared
  dimension. No approximate-nearest-neighbour index: the corpus is tiny and exact scans
  are used (a dimension-specific expression index can be added later).
- Row-level triggers make the three policy tables immutable (UPDATE/DELETE rejected);
  corrections are new policy versions. TRUNCATE (guarded test resets) is unaffected.

The upgrade refuses to run while ``policy_docs`` or ``policy_chunks`` has rows (no policy
data existed before Phase 4); the downgrade refuses while any policy-corpus row exists, so
ingested, immutable policy metadata is never silently discarded. Neither direction touches
the ``vector`` extension owned by ``0001``. No data is written.
"""

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy.types import UserDefinedType

revision: str = "0004_policy_retrieval"
down_revision: str | None = "0003_action_execution_controls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CHUNK_KIND = ("overview", "rule")
SHA256_REGEX = "^[0-9a-f]{64}$"
RULE_SECTION_ID_REGEX = "^[A-Z]{2,5}-[0-9]+([.][0-9]+)+$"
FAMILY_ID_REGEX = "^[A-Z]{2,5}-[0-9]+$"
SEARCH_VECTOR_SQL = (
    "setweight(to_tsvector('english'::regconfig, heading), 'A') || "
    "setweight(to_tsvector('english'::regconfig, content), 'B')"
)

DOCS_INDEX = "ix_policy_docs_policy_key_effective_from"
SEARCH_INDEX = "ix_policy_chunks_search_vector"
SECTION_UNIQUE = "uq_policy_chunks_policy_doc_id_section_id_section_part"
EMBEDDINGS_TABLE = "policy_chunk_embeddings"
EMBEDDINGS_INDEX = "ix_policy_chunk_embeddings_embedding_model_embedding_dimension"

IMMUTABLE_FUNCTION = "reject_policy_corpus_mutation"
IMMUTABLE_TRIGGERS = {
    "policy_docs": "trg_policy_docs_immutable",
    "policy_chunks": "trg_policy_chunks_immutable",
    EMBEDDINGS_TABLE: "trg_policy_chunk_embeddings_immutable",
}

CHUNK_CHECKS: tuple[tuple[str, str], ...] = (
    ("chunk_kind", f"chunk_kind IN ({', '.join(repr(v) for v in CHUNK_KIND)})"),
    ("family_id_format", f"family_id ~ '{FAMILY_ID_REGEX}'"),
    ("section_id_format", f"section_id IS NULL OR section_id ~ '{RULE_SECTION_ID_REGEX}'"),
    ("kind_matches_section", "(chunk_kind = 'rule') = (section_id IS NOT NULL)"),
    ("section_in_family", "section_id IS NULL OR starts_with(section_id, family_id || '.')"),
    ("section_part_non_negative", "section_part >= 0"),
)


class _Vector(UserDefinedType[Any]):
    """Frozen copy of the dimension-free pgvector column type."""

    cache_ok = True

    def get_col_spec(self, **kw: Any) -> str:
        return "VECTOR"


def _ck(table: str, name: str) -> str:
    return op.f(f"ck_{table}_{name}")


def _refuse_if_rows(tables: tuple[str, ...], message: str) -> None:
    # Table names are the fixed literals of this module, never input.
    condition = " OR ".join(f"EXISTS (SELECT 1 FROM {table})" for table in tables)  # noqa: S608
    op.execute(
        f"""
        DO $$
        BEGIN
            IF {condition} THEN
                RAISE EXCEPTION USING
                    MESSAGE = '{message}',
                    ERRCODE = 'object_not_in_prerequisite_state';
            END IF;
        END
        $$
        """
    )


def upgrade() -> None:
    _refuse_if_rows(
        ("policy_docs", "policy_chunks"),
        "migration 0004 requires empty policy_docs and policy_chunks tables",
    )

    op.add_column("policy_docs", sa.Column("ruleset_version", sa.String(64), nullable=False))
    op.add_column("policy_docs", sa.Column("synthetic", sa.Boolean(), nullable=False))
    op.create_check_constraint(
        _ck("policy_docs", "ruleset_version_not_blank"),
        "policy_docs",
        "btrim(ruleset_version) <> ''",
    )
    op.create_index(op.f(DOCS_INDEX), "policy_docs", ["policy_key", "effective_from"])

    op.alter_column("policy_chunks", "section_id", existing_type=sa.String(64), nullable=True)
    op.add_column("policy_chunks", sa.Column("family_id", sa.String(64), nullable=False))
    op.add_column("policy_chunks", sa.Column("chunk_kind", sa.String(16), nullable=False))
    op.add_column("policy_chunks", sa.Column("section_part", sa.Integer(), nullable=False))
    op.add_column(
        "policy_chunks",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed(SEARCH_VECTOR_SQL, persisted=True),
            nullable=False,
        ),
    )
    for name, condition in CHUNK_CHECKS:
        op.create_check_constraint(_ck("policy_chunks", name), "policy_chunks", condition)
    op.create_unique_constraint(
        op.f(SECTION_UNIQUE),
        "policy_chunks",
        ["policy_doc_id", "section_id", "section_part"],
        postgresql_nulls_not_distinct=True,
    )
    op.create_index(op.f(SEARCH_INDEX), "policy_chunks", ["search_vector"], postgresql_using="gin")

    op.create_table(
        EMBEDDINGS_TABLE,
        sa.Column("chunk_id", sa.String(64), nullable=False),
        sa.Column("embedding_model", sa.String(128), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("embedding_input_sha256", sa.String(64), nullable=False),
        sa.Column("embedding", _Vector(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "chunk_id",
            "embedding_model",
            "embedding_dimension",
            name=op.f(f"pk_{EMBEDDINGS_TABLE}"),
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["policy_chunks.chunk_id"],
            name=op.f(f"fk_{EMBEDDINGS_TABLE}_chunk_id_policy_chunks"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "btrim(embedding_model) <> ''",
            name=_ck(EMBEDDINGS_TABLE, "embedding_model_not_blank"),
        ),
        sa.CheckConstraint(
            "embedding_dimension BETWEEN 1 AND 16000",
            name=_ck(EMBEDDINGS_TABLE, "embedding_dimension_range"),
        ),
        sa.CheckConstraint(
            f"embedding_input_sha256 ~ '{SHA256_REGEX}'",
            name=_ck(EMBEDDINGS_TABLE, "embedding_input_sha256_format"),
        ),
        sa.CheckConstraint(
            "vector_dims(embedding) = embedding_dimension",
            name=_ck(EMBEDDINGS_TABLE, "embedding_matches_dimension"),
        ),
    )
    op.create_index(
        op.f(EMBEDDINGS_INDEX), EMBEDDINGS_TABLE, ["embedding_model", "embedding_dimension"]
    )

    # Row-level only: TRUNCATE by a guarded test reset still works. The message names only
    # the table and operation, never row contents.
    op.execute(
        f"""
        CREATE FUNCTION {IMMUTABLE_FUNCTION}() RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            RAISE EXCEPTION USING
                MESSAGE = 'policy corpus table ' || TG_TABLE_NAME
                    || ' is immutable; ' || TG_OP || ' is not permitted',
                ERRCODE = 'integrity_constraint_violation',
                HINT = 'Publish a new policy version instead of changing ingested policy.';
        END;
        $$
        """
    )
    for table, trigger in IMMUTABLE_TRIGGERS.items():
        op.execute(
            f"CREATE TRIGGER {trigger} BEFORE UPDATE OR DELETE ON {table} "
            f"FOR EACH ROW EXECUTE FUNCTION {IMMUTABLE_FUNCTION}()"
        )


def downgrade() -> None:
    _refuse_if_rows(
        (EMBEDDINGS_TABLE, "policy_chunks", "policy_docs"),
        "downgrading 0004 requires empty policy corpus tables",
    )
    for table, trigger in IMMUTABLE_TRIGGERS.items():
        op.execute(f"DROP TRIGGER IF EXISTS {trigger} ON {table}")
    op.execute(f"DROP FUNCTION IF EXISTS {IMMUTABLE_FUNCTION}()")

    op.drop_index(op.f(EMBEDDINGS_INDEX), table_name=EMBEDDINGS_TABLE)
    op.drop_table(EMBEDDINGS_TABLE)

    op.drop_index(op.f(SEARCH_INDEX), table_name="policy_chunks")
    op.drop_constraint(op.f(SECTION_UNIQUE), "policy_chunks", "unique")
    for name, _ in reversed(CHUNK_CHECKS):
        op.drop_constraint(_ck("policy_chunks", name), "policy_chunks", "check")
    for column in ("search_vector", "section_part", "chunk_kind", "family_id"):
        op.drop_column("policy_chunks", column)
    op.alter_column("policy_chunks", "section_id", existing_type=sa.String(64), nullable=False)

    op.drop_index(op.f(DOCS_INDEX), table_name="policy_docs")
    op.drop_constraint(_ck("policy_docs", "ruleset_version_not_blank"), "policy_docs", "check")
    op.drop_column("policy_docs", "synthetic")
    op.drop_column("policy_docs", "ruleset_version")
