"""Deterministic, idempotent, transactional policy ingestion.

Flow::

    data/policies/*.md -> parse -> rule-parity validation -> deterministic chunks
      -> read-only preflight (immutable-version conflicts fail before any embedding call)
      -> embed missing (chunk, model, dimension) inputs OUTSIDE any transaction
      -> one short write transaction: advisory lock, re-check identities/hashes/version
         windows under the lock, insert, verify everything read back
      -> commit -> post-commit verification on a fresh connection

Guarantees:

- Re-ingesting an identical corpus is a verified no-op.
- A changed file for an already-ingested ``(policy_key, version)`` fails
  (``PolicyVersionConflictError``); historical policy text is never overwritten (database
  triggers also reject UPDATE/DELETE).
- A new version creates new document/chunk rows; old versions remain queryable.
- An embedding failure persists nothing; a failed write rolls back entirely and a plain
  re-run is safe. Primary-key/unique constraints remain the final protection against
  concurrent duplicates.
- Adding embeddings for a new (model, dimension) to unchanged chunks only inserts
  embedding rows (embeddings are derived data, not policy history).
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from enum import StrEnum

from sqlalchemy import Connection, Engine

from support_ops.db.repositories import policy_corpus as repo
from support_ops.rag.chunking import PolicyChunkDraft, chunk_document
from support_ops.rag.corpus import PolicyCorpus, window_of
from support_ops.rag.documents import PolicyDocument, sha256_text
from support_ops.rag.embeddings import (
    Embedding,
    EmbeddingDocument,
    EmbeddingProvider,
    validate_embedding,
)
from support_ops.rag.errors import PolicyIngestionError, PolicyVersionConflictError
from support_ops.rag.versions import VersionWindow, validate_version_windows


class IngestOutcome(StrEnum):
    INSERTED = "inserted"
    EMBEDDINGS_ADDED = "embeddings_added"
    UNCHANGED = "unchanged"


@dataclass(frozen=True, slots=True)
class IngestReport:
    outcome: IngestOutcome
    documents_inserted: int
    chunks_inserted: int
    embeddings_inserted: int
    document_count: int
    chunk_count: int
    embedding_model: str
    embedding_dimension: int
    corpus_fingerprint: str


@dataclass(frozen=True, slots=True)
class PreparedChunk:
    draft: PolicyChunkDraft
    embedding_input: str
    embedding_input_sha256: str


@dataclass(frozen=True, slots=True)
class ChunkEmbedding:
    chunk_id: str
    embedding_input_sha256: str
    vector: Embedding


def prepare_chunks(
    corpus: PolicyCorpus, format_document: Callable[[EmbeddingDocument], str]
) -> tuple[PreparedChunk, ...]:
    prepared: list[PreparedChunk] = []
    for document in corpus.documents:
        for draft in chunk_document(document):
            embedding_input = format_document(
                EmbeddingDocument(title=draft.embedding_title, text=draft.content)
            )
            prepared.append(
                PreparedChunk(
                    draft=draft,
                    embedding_input=embedding_input,
                    embedding_input_sha256=sha256_text(embedding_input),
                )
            )
    return tuple(prepared)


def _expected_document(document: PolicyDocument) -> repo.StoredDocument:
    return repo.StoredDocument(
        policy_doc_id=document.policy_doc_id,
        policy_key=document.policy_key,
        version=document.version,
        title=document.title,
        source_path=document.source_path,
        content_sha256=document.content_sha256,
        effective_from=document.effective_from,
        effective_until=document.effective_until,
        ruleset_version=document.ruleset_version,
        synthetic=document.synthetic,
    )


def _expected_chunk(draft: PolicyChunkDraft) -> repo.StoredChunk:
    return repo.StoredChunk(
        chunk_id=draft.chunk_id,
        policy_doc_id=draft.policy_doc_id,
        chunk_kind=draft.chunk_kind,
        section_id=draft.section_id,
        family_id=draft.family_id,
        ordinal=draft.ordinal,
        section_part=draft.section_part,
        heading=draft.heading,
        content=draft.content,
        content_sha256=draft.content_sha256,
    )


def _row(value: object) -> dict[str, object]:
    return {f.name: getattr(value, f.name) for f in fields(value)}  # type: ignore[arg-type]


def _check_existing(
    connection: Connection, corpus: PolicyCorpus, chunks: Sequence[PreparedChunk]
) -> tuple[PolicyDocument, ...]:
    """Raise on any immutable-version conflict; return the documents not yet ingested."""
    stored = {
        (d.policy_key, d.version): d
        for d in repo.documents_for_keys(connection, {d.policy_key for d in corpus.documents})
    }
    windows: dict[tuple[str, int], VersionWindow] = {
        key: VersionWindow(d.policy_key, d.version, d.effective_from, d.effective_until)
        for key, d in stored.items()
    }
    new: list[PolicyDocument] = []
    existing_ids: list[str] = []
    for document in corpus.documents:
        key = (document.policy_key, document.version)
        windows[key] = window_of(document)
        current = stored.get(key)
        if current is None:
            new.append(document)
        elif current != _expected_document(document):
            raise PolicyVersionConflictError(
                f"{document.policy_key} v{document.version} is already ingested with "
                "different content or metadata; ingested versions are immutable. Publish a "
                "new policy version instead."
            )
        else:
            existing_ids.append(document.policy_doc_id)
    validate_version_windows(windows.values())

    if existing_ids:
        expected = {
            c.draft.chunk_id: _expected_chunk(c.draft)
            for c in chunks
            if c.draft.policy_doc_id in set(existing_ids)
        }
        actual = {c.chunk_id: c for c in repo.chunks_for_documents(connection, existing_ids)}
        if actual != expected:
            raise PolicyVersionConflictError(
                "Ingested chunks of an existing policy version differ from the source; "
                "ingested versions are immutable."
            )
    return tuple(new)


def _existing_embeddings(
    connection: Connection, chunks: Sequence[PreparedChunk], *, model: str, dimension: int
) -> dict[str, repo.StoredEmbedding]:
    stored = repo.embeddings_for_chunks(
        connection, [c.draft.chunk_id for c in chunks], model=model, dimension=dimension
    )
    for chunk in chunks:
        row = stored.get(chunk.draft.chunk_id)
        if row is not None and row.embedding_input_sha256 != chunk.embedding_input_sha256:
            raise PolicyVersionConflictError(
                f"The stored {model}/{dimension} embedding of {chunk.draft.chunk_id} was made "
                "from different input text; embeddings are immutable."
            )
    return stored


def chunks_needing_embeddings(
    connection: Connection,
    corpus: PolicyCorpus,
    chunks: Sequence[PreparedChunk],
    *,
    model: str,
    dimension: int,
) -> tuple[PreparedChunk, ...]:
    """Read-only preflight: fail fast on conflicts, return chunks lacking an embedding."""
    _check_existing(connection, corpus, chunks)
    stored = _existing_embeddings(connection, chunks, model=model, dimension=dimension)
    return tuple(c for c in chunks if c.draft.chunk_id not in stored)


async def embed_chunks(
    provider: EmbeddingProvider, chunks: Sequence[PreparedChunk]
) -> dict[str, ChunkEmbedding]:
    if not chunks:
        return {}
    vectors = await provider.embed_documents(
        [EmbeddingDocument(title=c.draft.embedding_title, text=c.draft.content) for c in chunks]
    )
    if len(vectors) != len(chunks):
        raise PolicyIngestionError("The embedding provider returned the wrong number of vectors.")
    return {
        chunk.draft.chunk_id: ChunkEmbedding(
            chunk_id=chunk.draft.chunk_id,
            embedding_input_sha256=chunk.embedding_input_sha256,
            vector=validate_embedding(vector, provider.dimension),
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    }


def persist_corpus(
    connection: Connection,
    corpus: PolicyCorpus,
    chunks: Sequence[PreparedChunk],
    embeddings: Mapping[str, ChunkEmbedding],
    *,
    model: str,
    dimension: int,
) -> IngestReport:
    """Insert what is missing and verify, inside the caller's transaction (never commits)."""
    repo.lock_policy_ingestion(connection)
    new_documents = _check_existing(connection, corpus, chunks)
    new_ids = {d.policy_doc_id for d in new_documents}
    new_chunks = [c for c in chunks if c.draft.policy_doc_id in new_ids]
    repo.insert_documents(connection, [_row(_expected_document(d)) for d in new_documents])
    repo.insert_chunks(connection, [_row(_expected_chunk(c.draft)) for c in new_chunks])

    stored = _existing_embeddings(connection, chunks, model=model, dimension=dimension)
    embedding_rows: list[dict[str, object]] = []
    for chunk in chunks:
        if chunk.draft.chunk_id in stored:
            continue
        computed = embeddings.get(chunk.draft.chunk_id)
        if computed is None or computed.embedding_input_sha256 != chunk.embedding_input_sha256:
            raise PolicyIngestionError(
                f"No embedding was computed for {chunk.draft.chunk_id}; re-run ingestion."
            )
        embedding_rows.append(
            {
                "chunk_id": chunk.draft.chunk_id,
                "embedding_model": model,
                "embedding_dimension": dimension,
                "embedding_input_sha256": computed.embedding_input_sha256,
                "embedding": validate_embedding(computed.vector, dimension),
            }
        )
    repo.insert_embeddings(connection, embedding_rows)
    verify_corpus(connection, corpus, chunks, model=model, dimension=dimension)

    if new_documents:
        outcome = IngestOutcome.INSERTED
    elif embedding_rows:
        outcome = IngestOutcome.EMBEDDINGS_ADDED
    else:
        outcome = IngestOutcome.UNCHANGED
    return IngestReport(
        outcome=outcome,
        documents_inserted=len(new_documents),
        chunks_inserted=len(new_chunks),
        embeddings_inserted=len(embedding_rows),
        document_count=len(corpus.documents),
        chunk_count=len(chunks),
        embedding_model=model,
        embedding_dimension=dimension,
        corpus_fingerprint=corpus.fingerprint,
    )


def verify_corpus(
    connection: Connection,
    corpus: PolicyCorpus,
    chunks: Sequence[PreparedChunk],
    *,
    model: str,
    dimension: int,
) -> None:
    """Every corpus document, chunk, and (model, dimension) embedding is persisted exactly."""
    stored_docs = {
        d.policy_doc_id: d
        for d in repo.documents_for_keys(connection, {d.policy_key for d in corpus.documents})
    }
    for document in corpus.documents:
        if stored_docs.get(document.policy_doc_id) != _expected_document(document):
            raise PolicyIngestionError(f"Verification failed for {document.policy_doc_id}.")
    doc_ids = [d.policy_doc_id for d in corpus.documents]
    expected_chunks = {c.draft.chunk_id: _expected_chunk(c.draft) for c in chunks}
    actual_chunks = {c.chunk_id: c for c in repo.chunks_for_documents(connection, doc_ids)}
    if actual_chunks != expected_chunks:
        raise PolicyIngestionError("Verification failed: persisted chunks differ from the corpus.")
    stored = repo.embeddings_for_chunks(
        connection, expected_chunks, model=model, dimension=dimension
    )
    for chunk in chunks:
        row = stored.get(chunk.draft.chunk_id)
        if (
            row is None
            or row.embedding_input_sha256 != chunk.embedding_input_sha256
            or row.stored_dimension != dimension
        ):
            raise PolicyIngestionError(
                f"Verification failed: missing or stale embedding for {chunk.draft.chunk_id}."
            )


async def ingest_on_connection(
    connection: Connection, corpus: PolicyCorpus, provider: EmbeddingProvider
) -> IngestReport:
    """Ingest within a transaction the caller owns (tests, rolled-back benchmarks)."""
    chunks = prepare_chunks(corpus, provider.format_document)
    missing = chunks_needing_embeddings(
        connection, corpus, chunks, model=provider.model_id, dimension=provider.dimension
    )
    embeddings = await embed_chunks(provider, missing)
    return persist_corpus(
        connection,
        corpus,
        chunks,
        embeddings,
        model=provider.model_id,
        dimension=provider.dimension,
    )


async def ingest_corpus(
    engine: Engine, corpus: PolicyCorpus, provider: EmbeddingProvider
) -> IngestReport:
    """Production path: preflight, embed outside any transaction, one short write
    transaction, then verification through a fresh connection."""
    chunks = prepare_chunks(corpus, provider.format_document)
    model, dimension = provider.model_id, provider.dimension
    with engine.connect() as connection, connection.begin():
        missing = chunks_needing_embeddings(
            connection, corpus, chunks, model=model, dimension=dimension
        )
    embeddings = await embed_chunks(provider, missing)
    with engine.begin() as connection:
        report = persist_corpus(
            connection, corpus, chunks, embeddings, model=model, dimension=dimension
        )
    with engine.connect() as connection:
        verify_corpus(connection, corpus, chunks, model=model, dimension=dimension)
    return report
