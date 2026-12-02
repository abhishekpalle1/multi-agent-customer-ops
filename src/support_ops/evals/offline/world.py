"""Offline eval world setup within a caller-owned transaction."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from sqlalchemy import Connection, func, insert, select
from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.schema import Base
from support_ops.providers.fakes import FakeProviders
from support_ops.rag.corpus import load_corpus
from support_ops.rag.embeddings import EmbeddingProvider, FakeEmbeddingProvider
from support_ops.rag.ingestion import ingest_on_connection
from support_ops.rag.service import PolicyRetrievalService, shared_connection
from support_ops.services.clock import Clock
from support_ops.services.ids import IdGenerator
from support_ops.synthetic.dataset import prepare_dataset
from support_ops.synthetic.records import dataset_fingerprint, record_values
from support_ops.tools.catalog import build_tool_registry, build_tool_services
from support_ops.tools.context import ToolServices
from support_ops.tools.registry import ToolRegistry


@dataclass(frozen=True, slots=True)
class SeedStatus:
    status: str
    fingerprint: str


def joined_session_factory(connection: Connection) -> sessionmaker[Session]:
    return sessionmaker(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )


def ensure_synthetic_world(connection: Connection) -> SeedStatus:
    prepared = prepare_dataset()
    expected_fingerprint = dataset_fingerprint(prepared.dataset)
    table = Base.metadata.tables["orders"]
    order_count = int(connection.execute(select(func.count()).select_from(table)).scalar_one())
    if order_count > 0:
        return SeedStatus(status="already_present", fingerprint=expected_fingerprint)
    for name, rows in prepared.dataset.tables().items():
        values = [record_values(row) for row in rows]
        if values:
            connection.execute(insert(Base.metadata.tables[name]), values)
    return SeedStatus(status="inserted", fingerprint=expected_fingerprint)


def ingest_policy(
    connection: Connection,
    *,
    provider: EmbeddingProvider | None = None,
) -> None:
    corpus_provider: EmbeddingProvider = provider or FakeEmbeddingProvider(256)
    asyncio.run(ingest_on_connection(connection, load_corpus(), corpus_provider))


def build_eval_services(
    *,
    connection: Connection,
    clock: Clock,
    ids: IdGenerator,
    fakes: FakeProviders,
    embedding_provider: EmbeddingProvider | None = None,
) -> tuple[ToolServices, ToolRegistry]:
    """``embedding_provider`` embeds `search_policy` queries and must match the identity the
    corpus was ingested with; the deterministic fake is the default for offline/unit use."""
    factory = joined_session_factory(connection)
    retrieval = PolicyRetrievalService(
        shared_connection(connection),
        embedding_provider=embedding_provider or FakeEmbeddingProvider(256),
        clock=clock,
    )
    services = build_tool_services(
        factory,
        clock=clock,
        ids=ids,
        providers=fakes.as_providers(),
        policy_retrieval=retrieval,
    )
    return services, build_tool_registry()
