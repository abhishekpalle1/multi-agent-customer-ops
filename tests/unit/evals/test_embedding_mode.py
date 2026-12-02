"""Offline fake embeddings, live production-equivalent identity, and bounded embedding cost.

No test here reaches Gemini: live mode is exercised through an injected provider opener.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

import pytest
from sqlalchemy import Connection

from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.model_provider import ProviderConfigError
from support_ops.config import Settings
from support_ops.evals.embedding_mode import (
    OFFLINE_IDENTITY,
    CountingEmbeddingProvider,
    EmbeddingBudgetExceededError,
    EmbeddingIdentity,
    EmbeddingIdentityMismatchError,
    EmbeddingKind,
    EmbeddingUsage,
    EvalEmbeddings,
    embedding_input_budget,
    production_identity,
    require_matching_identities,
)
from support_ops.rag.config import SELECTED_EMBEDDING_DIMENSION
from support_ops.rag.embeddings import EmbeddingDocument, EmbeddingProvider, FakeEmbeddingProvider

MODEL = "gemini-embedding-2"


def _settings(**values: object) -> Settings:
    return Settings(_env_file=None, **values)


def _live_settings() -> Settings:
    return _settings(embedding_model=MODEL, gemini_api_key="unused-in-tests")


def _opener(provider: EmbeddingProvider, opened: list[int]):  # type: ignore[no-untyped-def]
    @asynccontextmanager
    async def open_provider() -> AsyncIterator[EmbeddingProvider]:
        opened.append(1)
        yield provider

    return open_provider


def test_production_identity_is_the_application_embedding_configuration() -> None:
    identity = production_identity(_live_settings())

    assert identity == EmbeddingIdentity(EmbeddingKind.GEMINI, MODEL, SELECTED_EMBEDDING_DIMENSION)
    assert identity != OFFLINE_IDENTITY


def test_live_identity_requires_a_configured_embedding_model() -> None:
    with pytest.raises(ProviderConfigError):
        production_identity(_settings(embedding_model=""))


def test_offline_mode_uses_fake_embeddings_without_a_live_provider() -> None:
    embeddings = EvalEmbeddings(mode="offline", settings=_settings(), case_count=200)

    assert embeddings.identity == OFFLINE_IDENTITY
    assert embeddings.production is None
    assert OFFLINE_IDENTITY.model_id == "fake-hash-v1"


@pytest.mark.parametrize(
    "query",
    [
        EmbeddingIdentity(EmbeddingKind.FAKE, MODEL, 768),
        EmbeddingIdentity(EmbeddingKind.GEMINI, "other-model", 768),
        EmbeddingIdentity(EmbeddingKind.GEMINI, MODEL, 256),
    ],
)
def test_corpus_and_query_identities_must_match_exactly(query: EmbeddingIdentity) -> None:
    corpus = EmbeddingIdentity(EmbeddingKind.GEMINI, MODEL, 768)

    with pytest.raises(EmbeddingIdentityMismatchError):
        require_matching_identities(corpus, query)
    require_matching_identities(corpus, corpus)


def test_mismatched_live_provider_fails_before_any_embedding_call() -> None:
    wrong = FakeEmbeddingProvider(256)
    opened: list[int] = []
    embeddings = EvalEmbeddings(
        mode="live",
        settings=_live_settings(),
        case_count=1,
        live_provider_opener=_opener(wrong, opened),
    )

    # The identity check runs before the connection is used, so no database is needed.
    with pytest.raises(EmbeddingIdentityMismatchError):
        embeddings.ingest_corpus(cast(Connection, None))

    assert opened == [1]
    assert (embeddings.usage.corpus_inputs, embeddings.usage.query_inputs) == (0, 0)


def test_queries_cannot_open_before_the_corpus_is_ingested() -> None:
    embeddings = EvalEmbeddings(mode="offline", settings=_settings(), case_count=1)

    async def open_query() -> None:
        async with embeddings.open_query_provider():
            raise AssertionError("must not open")

    with pytest.raises(EmbeddingIdentityMismatchError):
        asyncio.run(open_query())


def test_embedding_input_budget_bounds_corpus_plus_policy_tool_budget_per_case() -> None:
    per_case = OrchestrationLimits().policy_tool_budget

    assert embedding_input_budget(chunk_count=19, case_count=1) == 19 + per_case
    assert embedding_input_budget(chunk_count=19, case_count=100) == 19 + 100 * per_case


def test_counting_provider_charges_before_calling_and_enforces_the_budget() -> None:
    inner = FakeEmbeddingProvider(256)
    usage = EmbeddingUsage(budget=2)
    queries = CountingEmbeddingProvider(inner, usage, corpus=False)
    documents = CountingEmbeddingProvider(inner, usage, corpus=True)

    async def exercise() -> None:
        await queries.embed_query("first")
        await documents.embed_documents([EmbeddingDocument(title="t", text="x")])
        assert (usage.corpus_inputs, usage.query_inputs) == (1, 1)

        with pytest.raises(EmbeddingBudgetExceededError):
            await queries.embed_query("third")

    asyncio.run(exercise())
    assert (usage.corpus_inputs, usage.query_inputs) == (1, 1)
