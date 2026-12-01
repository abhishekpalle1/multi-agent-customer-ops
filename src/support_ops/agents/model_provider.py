"""Model provider: how Gemini and model infrastructure are constructed.

The single provider-construction boundary: builds the OpenAI-compatible Gemini client, the
Agents SDK chat model, the embedding helpers, and the SDK provider configuration. Model
identifiers come only from configuration. It performs no orchestration.
"""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from agents import OpenAIChatCompletionsModel, set_tracing_disabled
from openai import AsyncOpenAI

from support_ops.config import Settings
from support_ops.rag.config import GEMINI_EMBEDDING_BATCH_SIZE
from support_ops.rag.embeddings import GeminiEmbeddingProvider

# Alias so other modules need not import the SDK or ``openai`` to type a chat model.
ChatModel = OpenAIChatCompletionsModel


class ProviderConfigError(RuntimeError):
    """Provider configuration is missing or invalid."""


def configure_agents_sdk() -> None:
    # The SDK's default trace exporter targets OpenAI's platform, so SDK tracing stays off.
    # Repository-owned OpenTelemetry spans (support_ops.observability) cover model calls.
    set_tracing_disabled(True)


def build_gemini_client(settings: Settings) -> AsyncOpenAI:
    if settings.gemini_api_key is None:
        raise ProviderConfigError("GEMINI_API_KEY is not set.")
    return AsyncOpenAI(
        api_key=settings.gemini_api_key.get_secret_value(),
        base_url=settings.gemini_openai_base_url,
    )


def build_chat_model(
    settings: Settings,
    *,
    model: str | None = None,
    client: AsyncOpenAI | None = None,
) -> OpenAIChatCompletionsModel:
    """Wrap a configured Gemini model (``AGENT_MODEL`` unless overridden) for the Agents SDK."""
    model_id = model or settings.agent_model
    if not model_id:
        raise ProviderConfigError("AGENT_MODEL is not set.")
    return OpenAIChatCompletionsModel(
        model=model_id,
        openai_client=client or build_gemini_client(settings),
    )


@asynccontextmanager
async def open_gemini_client(settings: Settings) -> AsyncIterator[AsyncOpenAI]:
    """A Gemini client that is closed, awaited, before this scope exits.

    The async client is bound to the event loop that first uses it, so it must be closed
    by the coroutine that owns it while that loop is still running; the client's finalizer
    cannot do this safely.
    """
    client = build_gemini_client(settings)
    try:
        yield client
    finally:
        await client.close()


@asynccontextmanager
async def open_chat_model(
    settings: Settings,
    *,
    model: str | None = None,
    client: AsyncOpenAI | None = None,
) -> AsyncIterator[ChatModel]:
    """Chat model whose Gemini client is closed, awaited, before this scope exits.

    An injected ``client`` stays owned by its caller and is not closed here.
    """
    if client is not None:
        yield build_chat_model(settings, model=model, client=client)
        return
    async with open_gemini_client(settings) as owned:
        yield build_chat_model(settings, model=model, client=owned)


@asynccontextmanager
async def open_policy_embedding_providers(
    settings: Settings,
    *,
    dimensions: Sequence[int],
    batch_size: int = GEMINI_EMBEDDING_BATCH_SIZE,
) -> AsyncIterator[list[GeminiEmbeddingProvider]]:
    """One provider per dimension over a single shared client that this scope owns and closes."""
    if not settings.embedding_model:
        raise ProviderConfigError("EMBEDDING_MODEL is not set.")
    async with open_gemini_client(settings) as client:
        yield [
            build_policy_embedding_provider(
                settings, dimension=dimension, batch_size=batch_size, client=client
            )
            for dimension in dimensions
        ]


async def create_embeddings(
    settings: Settings,
    texts: Sequence[str],
    *,
    client: AsyncOpenAI | None = None,
) -> list[list[float]]:
    """Embed ``texts`` with ``EMBEDDING_MODEL``; vectors are returned in input order.

    An injected ``client`` stays owned by its caller; otherwise a client is opened and
    closed within this call.
    """
    if not settings.embedding_model:
        raise ProviderConfigError("EMBEDDING_MODEL is not set.")
    if client is not None:
        return await _embed_texts(client, settings.embedding_model, texts)
    async with open_gemini_client(settings) as owned:
        return await _embed_texts(owned, settings.embedding_model, texts)


async def _embed_texts(client: AsyncOpenAI, model: str, texts: Sequence[str]) -> list[list[float]]:
    response = await client.embeddings.create(
        model=model,
        input=list(texts),
        encoding_format="float",
    )
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


def build_policy_embedding_provider(
    settings: Settings,
    *,
    dimension: int,
    batch_size: int = GEMINI_EMBEDDING_BATCH_SIZE,
    client: AsyncOpenAI | None = None,
) -> GeminiEmbeddingProvider:
    """Phase 4 policy-retrieval embeddings with ``EMBEDDING_MODEL`` at ``dimension``."""
    if not settings.embedding_model:
        raise ProviderConfigError("EMBEDDING_MODEL is not set.")
    return GeminiEmbeddingProvider(
        client or build_gemini_client(settings),
        model_id=settings.embedding_model,
        dimension=dimension,
        batch_size=batch_size,
    )
