from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import pytest
from phase3_world import (
    CUSTOMER,
    insert_golden_world,
    joined_session_factory,
)
from policy_world import ingest_policy_world
from sqlalchemy import Connection, Engine, text
from sqlalchemy.orm import Session, sessionmaker

from support_ops.providers.fakes import FakeProviders
from support_ops.rag.corpus import PolicyCorpus, load_corpus
from support_ops.rag.embeddings import Embedding, EmbeddingDocument, FakeEmbeddingProvider
from support_ops.rag.ingestion import IngestReport
from support_ops.rag.service import PolicyRetrievalService, shared_connection
from support_ops.services.clock import FixedClock
from support_ops.services.ids import SequentialIdGenerator
from support_ops.synthetic.dataset import PreparedDataset, prepare_dataset
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR
from support_ops.synthetic.seeding import SeedError, SeedOutcome, owned_table_counts, seed_dataset
from support_ops.tools.catalog import build_tool_registry, build_tool_services
from support_ops.tools.context import ToolExecutionContext, ToolServices
from support_ops.tools.recorder import InMemoryToolRecorder

FAKE_DIMENSION = 256


@dataclass
class CountingEmbeddingProvider:
    wrapped: FakeEmbeddingProvider
    calls: int = 0

    @property
    def model_id(self) -> str:
        return self.wrapped.model_id

    @property
    def dimension(self) -> int:
        return self.wrapped.dimension

    def format_query(self, text: str) -> str:
        return self.wrapped.format_query(text)

    def format_document(self, document: EmbeddingDocument) -> str:
        return self.wrapped.format_document(document)

    async def embed_query(self, text: str) -> Embedding:
        self.calls += 1
        return await self.wrapped.embed_query(text)

    async def embed_documents(
        self, documents: Sequence[EmbeddingDocument]
    ) -> tuple[Embedding, ...]:
        return await self.wrapped.embed_documents(documents)


@pytest.fixture(scope="session")
def prepared() -> PreparedDataset:
    return prepare_dataset()


@pytest.fixture(scope="session")
def corpus() -> PolicyCorpus:
    return load_corpus()


@pytest.fixture(scope="session")
def fake_embeddings() -> CountingEmbeddingProvider:
    return CountingEmbeddingProvider(FakeEmbeddingProvider(FAKE_DIMENSION))


@pytest.fixture(scope="module")
def world(
    test_engine: Engine,
    prepared: PreparedDataset,
    corpus: PolicyCorpus,
    fake_embeddings: CountingEmbeddingProvider,
) -> Iterator[tuple[Connection, IngestReport]]:
    connection = test_engine.connect()
    transaction = connection.begin()
    try:
        connection.execute(text("SET LOCAL lock_timeout = '30s'"))
        if any(owned_table_counts(connection).values()):
            try:
                if seed_dataset(connection, prepared) is not SeedOutcome.ALREADY_PRESENT:
                    pytest.fail("seed_dataset must not insert into a non-empty database")
            except SeedError as exc:
                pytest.skip(f"Test database holds other data: {exc}")
        else:
            insert_golden_world(connection, prepared.dataset)
        report = ingest_policy_world(connection, corpus, fake_embeddings.wrapped)
        yield connection, report
    finally:
        transaction.rollback()
        connection.close()


@pytest.fixture
def db(world: tuple[Connection, IngestReport]) -> Iterator[Connection]:
    connection = world[0]
    savepoint = connection.begin_nested()
    try:
        yield connection
    finally:
        if savepoint.is_active:
            savepoint.rollback()


@pytest.fixture
def session_factory(db: Connection) -> sessionmaker[Session]:
    return joined_session_factory(db)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(SCENARIO_ANCHOR)


@pytest.fixture
def fakes() -> FakeProviders:
    return FakeProviders()


@pytest.fixture
def tool_services(
    db: Connection,
    session_factory: sessionmaker[Session],
    clock: FixedClock,
    fakes: FakeProviders,
    fake_embeddings: CountingEmbeddingProvider,
) -> ToolServices:
    retrieval = PolicyRetrievalService(
        shared_connection(db), embedding_provider=fake_embeddings, clock=clock
    )
    return build_tool_services(
        session_factory,
        clock=clock,
        ids=SequentialIdGenerator("IT"),
        providers=fakes.as_providers(),
        policy=None,
        policy_retrieval=retrieval,
    )


@pytest.fixture
def registry():
    return build_tool_registry()


@pytest.fixture
def make_context(tool_services: ToolServices, clock: FixedClock):
    def _make(
        *,
        trace_id: str = "trace-tools",
        auth=CUSTOMER,
        case_id: str | None = None,
    ) -> tuple[ToolExecutionContext, InMemoryToolRecorder]:
        recorder = InMemoryToolRecorder()
        context = ToolExecutionContext(
            auth=auth,
            trace_id=trace_id,
            case_id=case_id,
            services=tool_services,
            recorder=recorder,
            clock=clock,
        )
        return context, recorder

    return _make
