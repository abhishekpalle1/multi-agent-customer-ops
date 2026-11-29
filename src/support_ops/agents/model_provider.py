"""Model provider: how Gemini and model infrastructure are constructed.

The single provider-construction boundary: builds the OpenAI-compatible Gemini client, the
Agents SDK chat model, the embedding helpers, and the SDK provider configuration. Model
identifiers come only from configuration. It performs no orchestration.
"""

from collections.abc import Sequence

from agents import OpenAIChatCompletionsModel, set_tracing_disabled
from openai import AsyncOpenAI

from support_ops.config import Settings
from support_ops.rag.config import GEMINI_EMBEDDING_BATCH_SIZE
from support_ops.rag.embeddings import GeminiEmbeddingProvider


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


async def create_embeddings(
    settings: Settings,
    texts: Sequence[str],
    *,
    client: AsyncOpenAI | None = None,
) -> list[list[float]]:
    """Embed ``texts`` with ``EMBEDDING_MODEL``; vectors are returned in input order."""
    if not settings.embedding_model:
        raise ProviderConfigError("EMBEDDING_MODEL is not set.")
    embeddings_client = client or build_gemini_client(settings)
    response = await embeddings_client.embeddings.create(
        model=settings.embedding_model,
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
