"""Phase 4 integration fixtures (``TEST_DATABASE_URL`` only).

Non-destructive tests share one module-scoped connection whose outer transaction holds the
ingested corpus (fake embeddings) and is **always rolled back**, so the shared test database
never changes. Each test runs inside a SAVEPOINT that is rolled back afterwards. Destructive
tests (committed transactions, concurrency, migrations) use ``empty_policy_tables``, which
requires the exclusive test-database lock and empty policy-corpus tables, and truncates them
in a ``finally`` block.
"""

import asyncio
from collections.abc import Iterator

import pytest
from sqlalchemy import Connection, Engine, text

from support_ops.db.repositories.policy_corpus import corpus_counts
from support_ops.rag.corpus import PolicyCorpus, load_corpus
from support_ops.rag.embeddings import FakeEmbeddingProvider
from support_ops.rag.ingestion import IngestReport, ingest_on_connection
from support_ops.rag.service import PolicyRetrievalService, shared_connection
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR

FAKE_DIMENSION = 256
TRUNCATE_POLICY_CORPUS = "TRUNCATE TABLE policy_chunk_embeddings, policy_chunks, policy_docs"


@pytest.fixture(scope="session")
def corpus() -> PolicyCorpus:
    return load_corpus()


@pytest.fixture(scope="session")
def fake() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider(FAKE_DIMENSION)


@pytest.fixture(scope="module")
def policy_world(
    test_engine: Engine, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> Iterator[tuple[Connection, IngestReport]]:
    connection = test_engine.connect()
    transaction = connection.begin()
    try:
        connection.execute(text("SET LOCAL lock_timeout = '30s'"))
        report = asyncio.run(ingest_on_connection(connection, corpus, fake))
        yield connection, report
    finally:
        transaction.rollback()
        connection.close()


@pytest.fixture
def db(policy_world: tuple[Connection, IngestReport]) -> Iterator[Connection]:
    connection = policy_world[0]
    savepoint = connection.begin_nested()
    try:
        yield connection
    finally:
        if savepoint.is_active:
            savepoint.rollback()


@pytest.fixture
def service(db: Connection, fake: FakeEmbeddingProvider) -> PolicyRetrievalService:
    return PolicyRetrievalService(
        shared_connection(db), embedding_provider=fake, clock=FixedClock(SCENARIO_ANCHOR)
    )


@pytest.fixture
def empty_policy_tables(exclusive_test_database: Engine) -> Iterator[Engine]:
    engine = exclusive_test_database
    with engine.connect() as connection:
        if any(corpus_counts(connection).values()):
            pytest.skip("Destructive policy tests need empty policy-corpus tables.")
    try:
        yield engine
    finally:
        with engine.begin() as connection:
            connection.execute(text(TRUNCATE_POLICY_CORPUS))
        with engine.connect() as connection:
            assert not any(corpus_counts(connection).values())
