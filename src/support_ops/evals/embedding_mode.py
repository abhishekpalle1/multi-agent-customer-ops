"""Mode-specific embedding composition for evaluations.

- Offline: ``FakeEmbeddingProvider`` for both the policy corpus and queries. Deterministic,
  free, no secrets, no network. It checks the harness, evaluators and reference scripts; it
  does not measure retrieval quality.
- Live: the production-equivalent Gemini provider (``EMBEDDING_MODEL`` at
  ``SELECTED_EMBEDDING_DIMENSION``) for the corpus and every query, with the same retrieval
  method, top-k and configuration version as application composition.

Corpus and query embeddings must share one identity (provider kind, model, dimension); a
mismatch fails before any case runs. The corpus is ingested inside the run's rolled-back
``TEST_DATABASE_URL`` transaction. ``ingest_on_connection`` embeds only chunks that lack an
embedding for the same (model, dimension) and input hash, so already-present embeddings are
reused and everything else is embedded (and counted) once per run.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import Connection

from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.model_provider import ProviderConfigError, open_policy_embedding_providers
from support_ops.config import Settings
from support_ops.evals.contracts import RetrievalIdentity
from support_ops.rag.chunking import chunk_document
from support_ops.rag.config import (
    DEFAULT_TOP_K,
    FAKE_EMBEDDING_DIMENSION,
    FAKE_EMBEDDING_MODEL,
    RETRIEVAL_CONFIG_VERSION,
    SELECTED_EMBEDDING_DIMENSION,
)
from support_ops.rag.contracts import RetrievalMethod
from support_ops.rag.corpus import load_corpus
from support_ops.rag.embeddings import (
    Embedding,
    EmbeddingDocument,
    EmbeddingProvider,
    FakeEmbeddingProvider,
)
from support_ops.rag.ingestion import IngestReport, ingest_on_connection

OFFLINE_RETRIEVAL_METHOD = "offline-oracle"
# `search_policy` embeds at most one query per admitted call.
QUERY_EMBEDDINGS_PER_CASE = OrchestrationLimits().policy_tool_budget

LiveProviderOpener = Callable[[], AbstractAsyncContextManager[EmbeddingProvider]]


class EmbeddingKind(StrEnum):
    FAKE = "fake"
    GEMINI = "gemini"


@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
    kind: EmbeddingKind
    model_id: str
    dimension: int

    def describe(self) -> str:
        return f"{self.kind.value}/{self.model_id}/{self.dimension}"


class EmbeddingIdentityMismatchError(RuntimeError):
    """Corpus and query embeddings (or the configured identity) do not match."""


class EmbeddingBudgetExceededError(RuntimeError):
    """The run would exceed its embedding-input budget."""


OFFLINE_IDENTITY = EmbeddingIdentity(
    EmbeddingKind.FAKE, FAKE_EMBEDDING_MODEL, FAKE_EMBEDDING_DIMENSION
)


def production_identity(settings: Settings) -> EmbeddingIdentity:
    """The embedding identity application composition uses for policy retrieval."""
    if not settings.embedding_model:
        raise ProviderConfigError("EMBEDDING_MODEL is not set.")
    dimension = SELECTED_EMBEDDING_DIMENSION
    if dimension is None:
        raise ProviderConfigError("No production embedding dimension is selected.")
    return EmbeddingIdentity(EmbeddingKind.GEMINI, settings.embedding_model, dimension)


def require_matching_identities(corpus: EmbeddingIdentity, query: EmbeddingIdentity) -> None:
    if corpus != query:
        raise EmbeddingIdentityMismatchError(
            f"Corpus embeddings ({corpus.describe()}) and query embeddings "
            f"({query.describe()}) must share one provider, model and dimension."
        )


def embedding_input_budget(*, chunk_count: int, case_count: int) -> int:
    """Upper bound on embedding inputs for a live run: one per corpus chunk plus the Policy
    tool budget of query embeddings per case."""
    return chunk_count + case_count * QUERY_EMBEDDINGS_PER_CASE


@dataclass(slots=True)
class EmbeddingUsage:
    """Embedding inputs sent during one run, charged before each provider call."""

    budget: int | None = None
    corpus_inputs: int = 0
    query_inputs: int = 0

    def charge(self, count: int, *, corpus: bool) -> None:
        if self.budget is not None and self.corpus_inputs + self.query_inputs + count > self.budget:
            raise EmbeddingBudgetExceededError(
                f"Embedding input budget of {self.budget} would be exceeded."
            )
        if corpus:
            self.corpus_inputs += count
        else:
            self.query_inputs += count


class CountingEmbeddingProvider:
    """Charges a shared ``EmbeddingUsage`` before delegating; adds no behaviour otherwise."""

    def __init__(self, inner: EmbeddingProvider, usage: EmbeddingUsage, *, corpus: bool) -> None:
        self._inner = inner
        self._usage = usage
        self._corpus = corpus

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def format_query(self, text: str) -> str:
        return self._inner.format_query(text)

    def format_document(self, document: EmbeddingDocument) -> str:
        return self._inner.format_document(document)

    async def embed_query(self, text: str) -> Embedding:
        self._usage.charge(1, corpus=self._corpus)
        return await self._inner.embed_query(text)

    async def embed_documents(
        self, documents: Sequence[EmbeddingDocument]
    ) -> tuple[Embedding, ...]:
        self._usage.charge(len(documents), corpus=self._corpus)
        return await self._inner.embed_documents(documents)


@asynccontextmanager
async def _open_gemini_provider(
    settings: Settings, identity: EmbeddingIdentity
) -> AsyncIterator[EmbeddingProvider]:
    # The client is bound to the event loop that uses it, so each loop opens (and closes) its own.
    async with open_policy_embedding_providers(
        settings, dimensions=[identity.dimension]
    ) as providers:
        yield providers[0]


@asynccontextmanager
async def _open_fake_provider() -> AsyncIterator[EmbeddingProvider]:
    yield FakeEmbeddingProvider(FAKE_EMBEDDING_DIMENSION)


class EvalEmbeddings:
    """Embedding composition for one evaluation run."""

    def __init__(
        self,
        *,
        mode: str,
        settings: Settings,
        case_count: int,
        live_provider_opener: LiveProviderOpener | None = None,
    ) -> None:
        if mode not in {"offline", "live"}:
            raise ValueError(f"Unknown evaluation mode: {mode}")
        self.mode = mode
        self._settings = settings
        self.production = production_identity(settings) if mode == "live" else None
        self.identity = self.production or OFFLINE_IDENTITY
        self.usage = EmbeddingUsage()
        self._case_count = case_count
        self._opener = live_provider_opener
        self._ingest_report: IngestReport | None = None

    @property
    def kind(self) -> EmbeddingKind:
        return self.identity.kind

    def _open(self) -> AbstractAsyncContextManager[EmbeddingProvider]:
        if self.mode == "offline":
            return _open_fake_provider()
        if self._opener is not None:
            return self._opener()
        return _open_gemini_provider(self._settings, self.identity)

    def _identity_of(self, provider: EmbeddingProvider) -> EmbeddingIdentity:
        return EmbeddingIdentity(self.kind, provider.model_id, provider.dimension)

    def ingest_corpus(self, connection: Connection) -> IngestReport:
        """Ingest the policy corpus with this mode's provider inside the caller's transaction,
        then fix the budget now that the corpus size is known."""
        corpus = load_corpus()

        async def ingest() -> IngestReport:
            async with self._open() as provider:
                corpus_identity = self._identity_of(provider)
                require_matching_identities(self.identity, corpus_identity)
                counted = CountingEmbeddingProvider(provider, self.usage, corpus=True)
                return await ingest_on_connection(connection, corpus, counted)

        if self.mode == "live":
            # Corpus chunks are bounded by the prepared chunk count, which equals the report's
            # chunk count; fixing the budget first keeps ingestion itself bounded.
            self.usage.budget = embedding_input_budget(
                chunk_count=_chunk_count(), case_count=self._case_count
            )
        report = asyncio.run(ingest())
        self._ingest_report = report
        return report

    @asynccontextmanager
    async def open_query_provider(self) -> AsyncIterator[EmbeddingProvider]:
        """A per-case query provider. Fails when its identity differs from the corpus's."""
        if self._ingest_report is None:
            raise EmbeddingIdentityMismatchError("The corpus was not ingested before queries.")
        corpus_identity = EmbeddingIdentity(
            self.kind,
            self._ingest_report.embedding_model,
            self._ingest_report.embedding_dimension,
        )
        async with self._open() as provider:
            require_matching_identities(corpus_identity, self._identity_of(provider))
            yield CountingEmbeddingProvider(provider, self.usage, corpus=False)

    def retrieval_identity(self) -> RetrievalIdentity:
        report = self._ingest_report
        if report is None:
            raise EmbeddingIdentityMismatchError("The corpus was not ingested.")
        method = RetrievalMethod.VECTOR.value if self.mode == "live" else OFFLINE_RETRIEVAL_METHOD
        return RetrievalIdentity(
            embedding_provider=self.kind.value,
            embedding_model=report.embedding_model,
            embedding_dimension=report.embedding_dimension,
            retrieval_method=method,
            top_k=DEFAULT_TOP_K,
            retrieval_config_version=RETRIEVAL_CONFIG_VERSION,
            corpus_fingerprint=report.corpus_fingerprint,
            corpus_chunk_count=report.chunk_count,
            production_equivalent=(
                self.mode == "live"
                and self.production is not None
                and EmbeddingIdentity(self.kind, report.embedding_model, report.embedding_dimension)
                == self.production
            ),
            corpus_embedding_inputs=self.usage.corpus_inputs,
            query_embedding_inputs=self.usage.query_inputs,
            embedding_input_budget=self.usage.budget,
        )


def _chunk_count() -> int:
    return sum(len(chunk_document(document)) for document in load_corpus().documents)
