"""Policy ingestion against PostgreSQL (rolled back; ``TEST_DATABASE_URL`` only)."""

import asyncio
import re
from collections.abc import Sequence
from datetime import UTC, datetime

import pytest
from sqlalchemy import Connection, text
from sqlalchemy.exc import DBAPIError

from support_ops.db.repositories import policy_corpus as repo
from support_ops.domain.enums import PolicyChunkKind
from support_ops.domain.policy_engine import POLICY_RULES
from support_ops.rag import ingestion
from support_ops.rag.corpus import PolicyCorpus, validate_corpus
from support_ops.rag.documents import PolicyDocument, sha256_text
from support_ops.rag.embeddings import (
    Embedding,
    EmbeddingDocument,
    EmbeddingUnavailableError,
    FakeEmbeddingProvider,
)
from support_ops.rag.errors import (
    PolicyIngestionError,
    PolicyVersionConflictError,
    PolicyVersionError,
)
from support_ops.rag.ingestion import IngestOutcome, IngestReport, ingest_on_connection
from support_ops.rag.service import PolicyRetrievalService, shared_connection

JUNE = datetime(2026, 6, 1, tzinfo=UTC)


def _ingest(
    connection: Connection, corpus: PolicyCorpus, provider: FakeEmbeddingProvider
) -> IngestReport:
    return asyncio.run(ingest_on_connection(connection, corpus, provider))


def _returns(corpus: PolicyCorpus) -> PolicyDocument:
    return next(d for d in corpus.documents if d.policy_key == "returns")


def _with_version(corpus: PolicyCorpus, version: int, effective_from: datetime) -> PolicyCorpus:
    v1 = _returns(corpus)
    newer = v1.model_copy(
        update={
            "version": version,
            "effective_from": effective_from,
            "source_path": f"data/policies/returns_v{version}.md",
            "content_sha256": sha256_text(f"returns v{version}"),
        }
    )
    return validate_corpus([*corpus.documents, newer])


def _scalar(connection: Connection, sql: str, **params: object) -> object:
    return connection.execute(text(sql), params).scalar_one()


def test_corpus_is_ingested_with_expected_counts_ids_and_metadata(
    db: Connection, corpus: PolicyCorpus, policy_world: tuple[Connection, IngestReport]
) -> None:
    report = policy_world[1]
    assert report.outcome in {IngestOutcome.INSERTED, IngestOutcome.UNCHANGED}
    assert (report.document_count, report.chunk_count) == (6, 19)
    assert report.corpus_fingerprint == corpus.fingerprint

    counts = repo.corpus_counts(db)
    assert counts["policy_docs"] >= 6
    stored = repo.documents_for_keys(db, {d.policy_key for d in corpus.documents})
    assert sorted(d.policy_doc_id for d in stored) == sorted(
        d.policy_doc_id for d in corpus.documents
    )
    assert {d.ruleset_version for d in stored} == {"synthetic-p1-2026.11"}
    assert all(d.synthetic and d.effective_until is None for d in stored)

    chunks = repo.chunks_for_documents(db, [d.policy_doc_id for d in stored])
    assert len(chunks) == 19
    rules = sorted(c.section_id for c in chunks if c.chunk_kind is PolicyChunkKind.RULE)
    assert rules == sorted(POLICY_RULES)
    overviews = [c for c in chunks if c.chunk_kind is PolicyChunkKind.OVERVIEW]
    assert len(overviews) == 6
    assert all(c.section_id is None for c in overviews)
    assert sorted(c.family_id for c in overviews) == [
        "CAN-5", "DMG-4", "ORD-1", "RET-3", "RFD-2", "RPL-6",
    ]  # fmt: skip


def test_persisted_content_hashes_match_an_independent_database_digest(db: Connection) -> None:
    mismatched = _scalar(
        db,
        "SELECT count(*) FROM policy_chunks "
        "WHERE content_sha256 <> encode(sha256(convert_to(content, 'UTF8')), 'hex')",
    )
    embeddings = _scalar(
        db,
        "SELECT count(*) FROM policy_chunk_embeddings "
        "WHERE embedding_model = 'fake-hash-v1' AND embedding_dimension = 256 "
        "AND vector_dims(embedding) = 256",
    )

    assert mismatched == 0
    assert embeddings == 19


def test_search_vector_is_generated_with_weighted_heading_and_content(db: Connection) -> None:
    vector = str(
        _scalar(
            db,
            "SELECT search_vector::text FROM policy_chunks "
            "WHERE chunk_id = 'PCH-DAMAGED_ITEMS-V1-DMG-4.2-P0'",
        )
    )

    assert "'damag':1A" in vector
    assert re.search(r"'window':\d+B", vector)


def test_postgres_tokenizes_rule_ids_apart_so_exact_lookup_is_separate(db: Connection) -> None:
    # Documents why rule IDs are matched by the exact path, not by full-text search: the
    # english parser splits DMG-4.2 into 'dmg' and '-4.2', and drops CAN as a stop word.
    assert _scalar(db, "SELECT to_tsvector('english', 'DMG-4.2')::text") == "'-4.2':2 'dmg':1"
    assert _scalar(db, "SELECT to_tsvector('english', 'CAN-5.2')::text") == "'-5.2':2"


def test_identical_reingestion_is_a_verified_no_op(
    db: Connection, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> None:
    before = repo.corpus_counts(db)

    report = _ingest(db, corpus, fake)

    assert report.outcome is IngestOutcome.UNCHANGED
    assert (report.documents_inserted, report.chunks_inserted, report.embeddings_inserted) == (
        0,
        0,
        0,
    )
    assert repo.corpus_counts(db) == before


def test_a_new_embedding_configuration_adds_only_embedding_rows(
    db: Connection, corpus: PolicyCorpus
) -> None:
    before = repo.corpus_counts(db)

    report = _ingest(db, corpus, FakeEmbeddingProvider(64))

    assert report.outcome is IngestOutcome.EMBEDDINGS_ADDED
    assert report.embeddings_inserted == 19
    after = repo.corpus_counts(db)
    assert after["policy_docs"] == before["policy_docs"]
    assert after["policy_chunks"] == before["policy_chunks"]
    assert after["policy_chunk_embeddings"] == before["policy_chunk_embeddings"] + 19


def test_changed_content_for_an_ingested_version_is_rejected(
    db: Connection, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> None:
    returns = _returns(corpus)
    changed = returns.model_copy(
        update={"overview": returns.overview + " Changed.", "content_sha256": sha256_text("x")}
    )
    edited = validate_corpus([d if d is not returns else changed for d in corpus.documents])
    before = repo.corpus_counts(db)

    with pytest.raises(PolicyVersionConflictError, match="immutable"):
        _ingest(db, edited, fake)

    assert repo.corpus_counts(db) == before


def test_changed_chunk_text_with_an_unchanged_document_hash_is_rejected(
    db: Connection, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> None:
    returns = _returns(corpus)
    changed = returns.model_copy(update={"overview": returns.overview + " Changed."})
    edited = validate_corpus([d if d is not returns else changed for d in corpus.documents])

    with pytest.raises(PolicyVersionConflictError, match="chunks"):
        _ingest(db, edited, fake)


class _ReformattingProvider(FakeEmbeddingProvider):
    def format_document(self, document: EmbeddingDocument) -> str:
        return f"different | {document.text}"


def test_stale_embedding_input_for_the_same_model_and_dimension_is_rejected(
    db: Connection, corpus: PolicyCorpus
) -> None:
    with pytest.raises(PolicyVersionConflictError, match="different input text"):
        _ingest(db, corpus, _ReformattingProvider(256))


def test_a_new_version_adds_rows_and_old_versions_stay_queryable(
    db: Connection, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> None:
    report = _ingest(db, _with_version(corpus, 2, JUNE), fake)

    assert report.outcome is IngestOutcome.INSERTED
    assert (report.documents_inserted, report.chunks_inserted, report.embeddings_inserted) == (
        1,
        3,
        3,
    )
    service = PolicyRetrievalService(shared_connection(db), embedding_provider=fake)
    may = asyncio.run(service.get_section("RET-3.1", as_of=datetime(2026, 5, 31, tzinfo=UTC)))
    june = asyncio.run(service.get_section("RET-3.1", as_of=JUNE))
    assert [(e.policy_version, e.chunk_id) for e in may] == [(1, "PCH-RETURNS-V1-RET-3.1-P0")]
    assert [(e.policy_version, e.chunk_id) for e in june] == [(2, "PCH-RETURNS-V2-RET-3.1-P0")]
    assert june[0].effective_from == JUNE


def test_versions_that_conflict_with_persisted_history_are_rejected(
    db: Connection, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> None:
    _ingest(db, _with_version(corpus, 2, JUNE), fake)
    # Valid on its own (v1 January, v3 March) but v2 already starts in June.
    earlier_v3 = _with_version(corpus, 3, datetime(2026, 3, 1, tzinfo=UTC))

    with pytest.raises(PolicyVersionError, match="must start after"):
        _ingest(db, earlier_v3, fake)


class _FailingProvider(FakeEmbeddingProvider):
    async def embed_documents(
        self, documents: Sequence[EmbeddingDocument]
    ) -> tuple[Embedding, ...]:
        raise EmbeddingUnavailableError("Embedding request failed (APITimeoutError).")


def test_embedding_failure_persists_nothing(db: Connection, corpus: PolicyCorpus) -> None:
    before = repo.corpus_counts(db)

    with pytest.raises(EmbeddingUnavailableError):
        _ingest(db, _with_version(corpus, 2, JUNE), _FailingProvider(256))

    assert repo.corpus_counts(db) == before
    assert repo.documents_for_keys(db, ["returns"])[-1].version == 1


def test_failed_persistence_rolls_back_and_a_retry_succeeds(
    db: Connection,
    corpus: PolicyCorpus,
    fake: FakeEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    newer = _with_version(corpus, 2, JUNE)
    before = repo.corpus_counts(db)

    def broken_verify(*args: object, **kwargs: object) -> None:
        raise PolicyIngestionError("Verification failed (injected).")

    attempt = db.begin_nested()
    with monkeypatch.context() as patch:
        patch.setattr(ingestion, "verify_corpus", broken_verify)
        with pytest.raises(PolicyIngestionError, match="injected"):
            _ingest(db, newer, fake)
    attempt.rollback()
    assert repo.corpus_counts(db) == before

    report = _ingest(db, newer, fake)

    assert report.outcome is IngestOutcome.INSERTED
    assert repo.corpus_counts(db)["policy_docs"] == before["policy_docs"] + 1


def _sqlstate(error: DBAPIError) -> str | None:
    return getattr(error.orig, "sqlstate", None)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE policy_docs SET title = 'Changed' WHERE policy_doc_id = 'POL-RETURNS-V1'",
        "DELETE FROM policy_docs WHERE policy_doc_id = 'POL-RETURNS-V1'",
        "UPDATE policy_chunks SET content = 'Changed' WHERE chunk_id = 'PCH-RETURNS-V1-RET-3.1-P0'",
        "DELETE FROM policy_chunks WHERE chunk_id = 'PCH-RETURNS-V1-RET-3.1-P0'",
        "UPDATE policy_chunk_embeddings SET embedding_input_sha256 = repeat('0', 64)",
        "DELETE FROM policy_chunk_embeddings",
    ],
)
def test_ingested_policy_rows_are_immutable(db: Connection, statement: str) -> None:
    savepoint = db.begin_nested()
    with pytest.raises(DBAPIError) as caught:
        db.execute(text(statement))
    savepoint.rollback()

    assert _sqlstate(caught.value) == "23000"
    assert "immutable" in str(caught.value.orig)


@pytest.mark.parametrize(
    ("dimension", "vector"),
    [(4, "[1,0,0]"), (3, "[1,0,0,0]")],
)
def test_the_database_rejects_vectors_whose_length_differs_from_the_declared_dimension(
    db: Connection, dimension: int, vector: str
) -> None:
    savepoint = db.begin_nested()
    with pytest.raises(DBAPIError) as caught:
        db.execute(
            text(
                "INSERT INTO policy_chunk_embeddings (chunk_id, embedding_model, "
                "embedding_dimension, embedding_input_sha256, embedding) VALUES "
                "('PCH-RETURNS-V1-RET-3.1-P0', 'itest', :dimension, repeat('a', 64), "
                "CAST(:vector AS vector))"
            ),
            {"dimension": dimension, "vector": vector},
        )
    savepoint.rollback()

    assert _sqlstate(caught.value) == "23514"


def test_rule_and_overview_shape_is_enforced_by_check_constraints(db: Connection) -> None:
    savepoint = db.begin_nested()
    with pytest.raises(DBAPIError) as caught:
        db.execute(
            text(
                "INSERT INTO policy_chunks (chunk_id, policy_doc_id, section_id, ordinal, "
                "heading, content, content_sha256, family_id, chunk_kind, section_part) VALUES "
                "('PCH-ITEST-1', 'POL-RETURNS-V1', 'RET-3', 99, 'h', 'c', repeat('a', 64), "
                "'RET-3', 'overview', 0)"
            )
        )
    savepoint.rollback()

    assert _sqlstate(caught.value) == "23514"
