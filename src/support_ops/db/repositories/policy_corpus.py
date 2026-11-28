"""Policy-corpus persistence and search queries (SQLAlchemy Core, bound parameters only).

Functions take a ``Connection`` whose transaction the caller owns, never commit, and return
plain dataclasses (never ORM rows). No SQL is built from query text: lexical terms are
validated ``[a-z0-9]+`` tokens passed as one bound parameter; vectors are bound with an
explicit ``CAST(... AS VECTOR)``.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

from sqlalchemy import Connection, Float, bindparam, func, insert, literal_column, or_, select, text
from sqlalchemy.sql.elements import ColumnElement

from support_ops.db.locks import POLICY_INGEST_LOCK_KEY
from support_ops.db.schema import PolicyChunk, PolicyChunkEmbedding, PolicyDoc
from support_ops.db.vector import Vector
from support_ops.domain.enums import PolicyChunkKind

TEXT_SEARCH_CONFIG: Final = "english"
"""Matches the generated ``search_vector`` column (migration 0004)."""
_REGCONFIG: Final[ColumnElement[Any]] = literal_column(f"'{TEXT_SEARCH_CONFIG}'::regconfig")


@dataclass(frozen=True, slots=True)
class StoredDocument:
    policy_doc_id: str
    policy_key: str
    version: int
    title: str
    source_path: str
    content_sha256: str
    effective_from: datetime
    effective_until: datetime | None
    ruleset_version: str
    synthetic: bool


@dataclass(frozen=True, slots=True)
class StoredChunk:
    chunk_id: str
    policy_doc_id: str
    chunk_kind: PolicyChunkKind
    section_id: str | None
    family_id: str
    ordinal: int
    section_part: int
    heading: str
    content: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class StoredEmbedding:
    chunk_id: str
    embedding_model: str
    embedding_dimension: int
    embedding_input_sha256: str
    stored_dimension: int


@dataclass(frozen=True, slots=True)
class Ranked:
    chunk_id: str
    score: float
    """``ts_rank`` for lexical rows; cosine distance for vector rows."""


_DOC_COLUMNS = (
    PolicyDoc.policy_doc_id,
    PolicyDoc.policy_key,
    PolicyDoc.version,
    PolicyDoc.title,
    PolicyDoc.source_path,
    PolicyDoc.content_sha256,
    PolicyDoc.effective_from,
    PolicyDoc.effective_until,
    PolicyDoc.ruleset_version,
    PolicyDoc.synthetic,
)
_CHUNK_COLUMNS = (
    PolicyChunk.chunk_id,
    PolicyChunk.policy_doc_id,
    PolicyChunk.chunk_kind,
    PolicyChunk.section_id,
    PolicyChunk.family_id,
    PolicyChunk.ordinal,
    PolicyChunk.section_part,
    PolicyChunk.heading,
    PolicyChunk.content,
    PolicyChunk.content_sha256,
)


def _document(row: Any) -> StoredDocument:
    return StoredDocument(**{c.key: getattr(row, c.key) for c in _DOC_COLUMNS})


def _chunk(row: Any) -> StoredChunk:
    return StoredChunk(**{c.key: getattr(row, c.key) for c in _CHUNK_COLUMNS})


# --- Ingestion --------------------------------------------------------------------------


def lock_policy_ingestion(connection: Connection, *, lock_timeout: str = "120s") -> None:
    """Serialize ingestion write transactions (transaction-scoped advisory lock)."""
    connection.execute(text(f"SET LOCAL lock_timeout = '{lock_timeout}'"))
    connection.execute(select(func.pg_advisory_xact_lock(POLICY_INGEST_LOCK_KEY)))


def documents_for_keys(connection: Connection, keys: Iterable[str]) -> list[StoredDocument]:
    rows = connection.execute(
        select(*_DOC_COLUMNS)
        .where(PolicyDoc.policy_key.in_(sorted(set(keys))))
        .order_by(PolicyDoc.policy_key, PolicyDoc.version)
    )
    return [_document(row) for row in rows]


def chunks_for_documents(connection: Connection, doc_ids: Iterable[str]) -> list[StoredChunk]:
    rows = connection.execute(
        select(*_CHUNK_COLUMNS)
        .where(PolicyChunk.policy_doc_id.in_(sorted(set(doc_ids))))
        .order_by(PolicyChunk.policy_doc_id, PolicyChunk.ordinal)
    )
    return [_chunk(row) for row in rows]


def embeddings_for_chunks(
    connection: Connection, chunk_ids: Iterable[str], *, model: str, dimension: int
) -> dict[str, StoredEmbedding]:
    rows = connection.execute(
        select(
            PolicyChunkEmbedding.chunk_id,
            PolicyChunkEmbedding.embedding_model,
            PolicyChunkEmbedding.embedding_dimension,
            PolicyChunkEmbedding.embedding_input_sha256,
            func.vector_dims(PolicyChunkEmbedding.embedding).label("stored_dimension"),
        ).where(
            PolicyChunkEmbedding.chunk_id.in_(sorted(set(chunk_ids))),
            PolicyChunkEmbedding.embedding_model == model,
            PolicyChunkEmbedding.embedding_dimension == dimension,
        )
    )
    return {
        row.chunk_id: StoredEmbedding(
            chunk_id=row.chunk_id,
            embedding_model=row.embedding_model,
            embedding_dimension=row.embedding_dimension,
            embedding_input_sha256=row.embedding_input_sha256,
            stored_dimension=int(row.stored_dimension),
        )
        for row in rows
    }


def insert_documents(connection: Connection, rows: Sequence[Mapping[str, object]]) -> None:
    if rows:
        connection.execute(insert(PolicyDoc), list(rows))


def insert_chunks(connection: Connection, rows: Sequence[Mapping[str, object]]) -> None:
    if rows:
        connection.execute(insert(PolicyChunk), list(rows))


def insert_embeddings(connection: Connection, rows: Sequence[Mapping[str, object]]) -> None:
    if rows:
        connection.execute(insert(PolicyChunkEmbedding), list(rows))


def corpus_counts(connection: Connection) -> dict[str, int]:
    return {
        table.__tablename__: int(
            connection.execute(select(func.count()).select_from(table)).scalar_one()
        )
        for table in (PolicyDoc, PolicyChunk, PolicyChunkEmbedding)
    }


# --- Retrieval --------------------------------------------------------------------------


def active_documents(
    connection: Connection, *, as_of: datetime, policy_keys: Sequence[str] | None = None
) -> list[StoredDocument]:
    """Per policy key, the version with the latest ``effective_from <= as_of``, unless that
    version's own ``effective_until <= as_of`` (mirrors ``support_ops.rag.versions``)."""
    latest = select(*_DOC_COLUMNS).where(PolicyDoc.effective_from <= as_of)
    if policy_keys is not None:
        latest = latest.where(PolicyDoc.policy_key.in_(list(policy_keys)))
    candidates = (
        latest.distinct(PolicyDoc.policy_key)
        .order_by(PolicyDoc.policy_key, PolicyDoc.effective_from.desc(), PolicyDoc.version.desc())
        .subquery()
    )
    rows = connection.execute(
        select(candidates)
        .where(or_(candidates.c.effective_until.is_(None), candidates.c.effective_until > as_of))
        .order_by(candidates.c.policy_key)
    )
    return [_document(row) for row in rows]


def chunks_by_id(connection: Connection, chunk_ids: Iterable[str]) -> dict[str, StoredChunk]:
    rows = connection.execute(
        select(*_CHUNK_COLUMNS).where(PolicyChunk.chunk_id.in_(sorted(set(chunk_ids))))
    )
    return {row.chunk_id: _chunk(row) for row in rows}


def exact_section_chunks(
    connection: Connection, *, doc_ids: Sequence[str], section_ids: Sequence[str]
) -> list[StoredChunk]:
    rows = connection.execute(
        select(*_CHUNK_COLUMNS)
        .where(
            PolicyChunk.policy_doc_id.in_(list(doc_ids)),
            PolicyChunk.section_id.in_(list(section_ids)),
        )
        .order_by(PolicyChunk.section_id, PolicyChunk.section_part, PolicyChunk.chunk_id)
    )
    return [_chunk(row) for row in rows]


def lexical_ranking(
    connection: Connection, *, doc_ids: Sequence[str], terms: Sequence[str], limit: int
) -> list[Ranked]:
    if not terms or not doc_ids:
        return []
    query = func.to_tsquery(_REGCONFIG, bindparam("tsquery_text", " | ".join(terms)))
    rank = func.ts_rank(PolicyChunk.search_vector, query, 1).label("rank")
    rows = connection.execute(
        select(PolicyChunk.chunk_id, rank)
        .where(
            PolicyChunk.policy_doc_id.in_(list(doc_ids)),
            PolicyChunk.search_vector.op("@@")(query),
        )
        .order_by(rank.desc(), PolicyChunk.chunk_id)
        .limit(limit)
    )
    return [Ranked(chunk_id=row.chunk_id, score=float(row.rank)) for row in rows]


def count_embeddings(
    connection: Connection, *, doc_ids: Sequence[str], model: str, dimension: int
) -> int:
    return int(
        connection.execute(
            select(func.count())
            .select_from(PolicyChunkEmbedding)
            .join(PolicyChunk, PolicyChunk.chunk_id == PolicyChunkEmbedding.chunk_id)
            .where(
                PolicyChunk.policy_doc_id.in_(list(doc_ids)),
                PolicyChunkEmbedding.embedding_model == model,
                PolicyChunkEmbedding.embedding_dimension == dimension,
            )
        ).scalar_one()
    )


def vector_ranking(
    connection: Connection,
    *,
    doc_ids: Sequence[str],
    model: str,
    vector: Sequence[float],
    limit: int,
) -> list[Ranked]:
    """Exact cosine-distance scan (no ANN index) over the active documents' chunks."""
    if not doc_ids:
        return []
    query_vector = bindparam("query_vector", tuple(vector), type_=Vector())
    distance = PolicyChunkEmbedding.embedding.op("<=>", return_type=Float())(query_vector)
    rows = connection.execute(
        select(PolicyChunkEmbedding.chunk_id, distance.label("distance"))
        .join(PolicyChunk, PolicyChunk.chunk_id == PolicyChunkEmbedding.chunk_id)
        .where(
            PolicyChunk.policy_doc_id.in_(list(doc_ids)),
            PolicyChunkEmbedding.embedding_model == model,
            PolicyChunkEmbedding.embedding_dimension == len(vector),
        )
        .order_by(distance, PolicyChunkEmbedding.chunk_id)
        .limit(limit)
    )
    return [Ranked(chunk_id=row.chunk_id, score=float(row.distance)) for row in rows]
