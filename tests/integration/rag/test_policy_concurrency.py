"""Committed-transaction ingestion behaviour and concurrency (destructive).

Runs only with the destructive-test guards (APP_ENV=test, ALLOW_TEST_DATABASE_RESET=true),
holds the test-database lock exclusively, requires empty policy-corpus tables, and
truncates them in a ``finally`` block (TRUNCATE bypasses the row-level immutability
triggers, as with the refund ledger).
"""

import asyncio
import threading
from collections.abc import Callable, Sequence

import pytest
from sqlalchemy import Engine

from support_ops.db.repositories.policy_corpus import corpus_counts
from support_ops.rag import ingestion
from support_ops.rag.corpus import PolicyCorpus, validate_corpus
from support_ops.rag.documents import sha256_text
from support_ops.rag.embeddings import (
    Embedding,
    EmbeddingDocument,
    EmbeddingUnavailableError,
    FakeEmbeddingProvider,
)
from support_ops.rag.errors import (
    PolicyIngestionError,
    PolicySectionNotFoundError,
    PolicyVersionConflictError,
)
from support_ops.rag.ingestion import (
    IngestOutcome,
    IngestReport,
    embed_chunks,
    ingest_corpus,
    persist_corpus,
    prepare_chunks,
    verify_corpus,
)
from support_ops.rag.service import PolicyRetrievalService, read_only_snapshot
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR

pytestmark = pytest.mark.destructive_db

FULL_COUNTS = {"policy_docs": 6, "policy_chunks": 19, "policy_chunk_embeddings": 19}


class _BarrierProvider(FakeEmbeddingProvider):
    """Both ingestions finish their read-only preflight before either persists."""

    def __init__(self, barrier: threading.Barrier) -> None:
        super().__init__(256)
        self._barrier = barrier

    async def embed_documents(
        self, documents: Sequence[EmbeddingDocument]
    ) -> tuple[Embedding, ...]:
        await asyncio.to_thread(self._barrier.wait, 30)
        return await super().embed_documents(documents)


def _run_concurrently[T](*calls: Callable[[], T]) -> list[T | BaseException]:
    results: list[T | BaseException] = [RuntimeError("not run")] * len(calls)

    def runner(index: int, call: Callable[[], T]) -> None:
        try:
            results[index] = call()
        except BaseException as exc:
            results[index] = exc

    threads = [threading.Thread(target=runner, args=(i, c)) for i, c in enumerate(calls)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    return results


def _counts(engine: Engine) -> dict[str, int]:
    with engine.connect() as connection:
        return corpus_counts(connection)


def test_ingestion_commits_once_and_is_idempotent_across_transactions(
    empty_policy_tables: Engine, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> None:
    first = asyncio.run(ingest_corpus(empty_policy_tables, corpus, fake))
    second = asyncio.run(ingest_corpus(empty_policy_tables, corpus, fake))

    assert first.outcome is IngestOutcome.INSERTED
    assert (first.documents_inserted, first.chunks_inserted, first.embeddings_inserted) == (
        6,
        19,
        19,
    )
    assert second.outcome is IngestOutcome.UNCHANGED
    assert _counts(empty_policy_tables) == FULL_COUNTS


def test_concurrent_identical_ingestions_do_not_duplicate(
    empty_policy_tables: Engine, corpus: PolicyCorpus
) -> None:
    barrier = threading.Barrier(2)
    provider = _BarrierProvider(barrier)

    results = _run_concurrently(
        lambda: asyncio.run(ingest_corpus(empty_policy_tables, corpus, provider)),
        lambda: asyncio.run(ingest_corpus(empty_policy_tables, corpus, provider)),
    )

    assert all(isinstance(r, IngestReport) for r in results), results
    outcomes = sorted(r.outcome.value for r in results if isinstance(r, IngestReport))
    assert outcomes == ["inserted", "unchanged"]
    assert _counts(empty_policy_tables) == FULL_COUNTS


def test_concurrent_conflicting_content_for_one_version_admits_exactly_one(
    empty_policy_tables: Engine, corpus: PolicyCorpus
) -> None:
    returns = next(d for d in corpus.documents if d.policy_key == "returns")
    edited = returns.model_copy(
        update={"overview": returns.overview + " Edited.", "content_sha256": sha256_text("e")}
    )
    other = validate_corpus([d if d is not returns else edited for d in corpus.documents])
    barrier = threading.Barrier(2)
    provider = _BarrierProvider(barrier)

    results = _run_concurrently(
        lambda: asyncio.run(ingest_corpus(empty_policy_tables, corpus, provider)),
        lambda: asyncio.run(ingest_corpus(empty_policy_tables, other, provider)),
    )

    winners = [i for i, r in enumerate(results) if isinstance(r, IngestReport)]
    losers = [r for r in results if isinstance(r, PolicyVersionConflictError)]
    assert len(winners) == 1, results
    assert len(losers) == 1, results
    winner = (corpus, other)[winners[0]]
    with empty_policy_tables.connect() as connection:
        verify_corpus(
            connection,
            winner,
            prepare_chunks(winner, provider.format_document),
            model=provider.model_id,
            dimension=provider.dimension,
        )
    assert _counts(empty_policy_tables) == FULL_COUNTS


def test_retrieval_never_sees_an_uncommitted_ingestion(
    empty_policy_tables: Engine, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> None:
    engine = empty_policy_tables
    service = PolicyRetrievalService(read_only_snapshot(engine), clock=FixedClock(SCENARIO_ANCHOR))
    chunks = prepare_chunks(corpus, fake.format_document)
    embeddings = asyncio.run(embed_chunks(fake, chunks))

    with engine.connect() as writer:
        transaction = writer.begin()
        persist_corpus(
            writer, corpus, chunks, embeddings, model=fake.model_id, dimension=fake.dimension
        )
        with pytest.raises(PolicySectionNotFoundError):
            asyncio.run(service.get_section("DMG-4.2"))
        transaction.commit()

    assert asyncio.run(service.get_section("DMG-4.2"))[0].chunk_id == (
        "PCH-DAMAGED_ITEMS-V1-DMG-4.2-P0"
    )


class _FailingProvider(FakeEmbeddingProvider):
    async def embed_documents(
        self, documents: Sequence[EmbeddingDocument]
    ) -> tuple[Embedding, ...]:
        raise EmbeddingUnavailableError("Embedding request failed (APIConnectionError).")


def test_embedding_failure_commits_nothing_and_a_retry_succeeds(
    empty_policy_tables: Engine, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> None:
    with pytest.raises(EmbeddingUnavailableError):
        asyncio.run(ingest_corpus(empty_policy_tables, corpus, _FailingProvider(256)))

    assert not any(_counts(empty_policy_tables).values())
    assert asyncio.run(ingest_corpus(empty_policy_tables, corpus, fake)).outcome is (
        IngestOutcome.INSERTED
    )


def test_persistence_failure_rolls_back_entirely_and_a_retry_succeeds(
    empty_policy_tables: Engine,
    corpus: PolicyCorpus,
    fake: FakeEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_verify(*args: object, **kwargs: object) -> None:
        raise PolicyIngestionError("Verification failed (injected).")

    with monkeypatch.context() as patch:
        patch.setattr(ingestion, "verify_corpus", broken_verify)
        with pytest.raises(PolicyIngestionError, match="injected"):
            asyncio.run(ingest_corpus(empty_policy_tables, corpus, fake))

    assert not any(_counts(empty_policy_tables).values())
    assert asyncio.run(ingest_corpus(empty_policy_tables, corpus, fake)).outcome is (
        IngestOutcome.INSERTED
    )
    assert _counts(empty_policy_tables) == FULL_COUNTS
