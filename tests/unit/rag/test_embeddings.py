"""Embedding providers: deterministic fake and the Gemini adapter against a stub client."""

import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast

import httpx
import openai
import pytest
from hypothesis import given
from hypothesis import strategies as st
from openai import AsyncOpenAI

from support_ops.agents.openai_sdk_runtime import (
    ProviderConfigError,
    build_policy_embedding_provider,
)
from support_ops.config import Settings
from support_ops.rag.embeddings import (
    EmbeddingAuthError,
    EmbeddingConfigError,
    EmbeddingContractError,
    EmbeddingDocument,
    EmbeddingRateLimitedError,
    EmbeddingRequestRejectedError,
    EmbeddingUnavailableError,
    FakeEmbeddingProvider,
    GeminiEmbeddingProvider,
    fake_features,
    l2_norm,
    normalize_response_indices,
    validate_embedding,
)

DOCS = (
    EmbeddingDocument("Damaged Items Policy v1: DMG-4.2", "A damaged item is eligible."),
    EmbeddingDocument("Cancellation Policy v1: CAN-5.1", "Orders may be cancelled early."),
)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True)) / (l2_norm(a) * l2_norm(b))


# --- Fake -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fake_vectors_are_deterministic_unit_length_and_order_independent() -> None:
    provider = FakeEmbeddingProvider(64)

    forward = await provider.embed_documents(DOCS)
    backward = await provider.embed_documents(tuple(reversed(DOCS)))

    assert forward == tuple(reversed(backward))
    assert forward == await FakeEmbeddingProvider(64).embed_documents(DOCS)
    assert all(len(v) == 64 and abs(l2_norm(v) - 1.0) < 1e-12 for v in forward)
    assert provider.model_id == "fake-hash-v1"


@pytest.mark.asyncio
async def test_fake_ranks_shared_vocabulary_above_unrelated_text() -> None:
    provider = FakeEmbeddingProvider(256)
    query = await provider.embed_query("damaged item eligible")
    damaged, cancellation = await provider.embed_documents(DOCS)

    assert _cosine(query, damaged) > _cosine(query, cancellation)


@pytest.mark.asyncio
async def test_fake_has_no_synonym_knowledge() -> None:
    provider = FakeEmbeddingProvider(256)

    broken = await provider.embed_query("broken")
    damaged = await provider.embed_query("damaged")

    assert _cosine(broken, damaged) < 0.5


def test_fake_features_stem_lightly_drop_stop_words_and_keep_rule_ids() -> None:
    assert fake_features("The damaged items were DAMAGE; see DMG-4.2") == (
        "damag",
        "dmg-4.2",
        "item",
        "see",
    )


@pytest.mark.asyncio
async def test_fake_handles_stop_word_only_text_without_a_zero_vector() -> None:
    vector = await FakeEmbeddingProvider(16).embed_query("can I do it?")

    assert abs(l2_norm(vector) - 1.0) < 1e-12


@given(st.text(max_size=80), st.integers(1, 64))
def test_fake_embedding_is_a_pure_function_of_text(text: str, dimension: int) -> None:
    provider = FakeEmbeddingProvider(dimension)

    first = provider.embed_text(text)

    assert first == FakeEmbeddingProvider(dimension).embed_text(text)
    assert len(first) == dimension
    assert all(math.isfinite(value) for value in first)


@pytest.mark.parametrize("dimension", [0, 16001, -1])
def test_dimension_bounds_are_enforced(dimension: int) -> None:
    with pytest.raises(EmbeddingConfigError):
        FakeEmbeddingProvider(dimension)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([1.0, 2.0], "3-dimensional"),
        ([1.0, math.nan, 0.0], "finite"),
        ([1.0, math.inf, 0.0], "finite"),
        ([True, 0.0, 0.0], "real numbers"),
        (["1", 0.0, 0.0], "real numbers"),
        ([0.0, 0.0, 0.0], "zero norm"),
    ],
)
def test_validate_embedding_rejects_bad_vectors(values: list[Any], message: str) -> None:
    with pytest.raises(EmbeddingContractError, match=message):
        validate_embedding(values, 3)


# --- Gemini adapter (stub client; no network) --------------------------------------------


class _StubEmbeddings:
    def __init__(self, respond: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._respond = respond

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._respond(kwargs)


def _stub(respond: Any) -> tuple[AsyncOpenAI, _StubEmbeddings]:
    embeddings = _StubEmbeddings(respond)
    return cast(AsyncOpenAI, SimpleNamespace(embeddings=embeddings)), embeddings


def _response(vectors: Sequence[Sequence[float]], indices: Sequence[int] | None = None) -> Any:
    order = indices if indices is not None else range(len(vectors))
    return SimpleNamespace(
        data=[
            SimpleNamespace(embedding=list(v), index=i) for v, i in zip(vectors, order, strict=True)
        ]
    )


def _unit(dimension: int, hot: int) -> list[float]:
    vector = [0.0] * dimension
    vector[hot] = 1.0
    return vector


@pytest.mark.asyncio
async def test_gemini_requests_dimensions_and_formats_asymmetric_inputs() -> None:
    client, stub = _stub(lambda kw: _response([_unit(4, i) for i in range(len(kw["input"]))]))
    provider = GeminiEmbeddingProvider(client, model_id="embed-model", dimension=4)

    vectors = await provider.embed_documents(DOCS)
    query = await provider.embed_query("Is shipping refunded?")

    assert vectors == (tuple(_unit(4, 0)), tuple(_unit(4, 0)))
    assert query == tuple(_unit(4, 0))
    assert [call["input"] for call in stub.calls] == [
        ["title: Damaged Items Policy v1: DMG-4.2 | text: A damaged item is eligible."],
        ["title: Cancellation Policy v1: CAN-5.1 | text: Orders may be cancelled early."],
        ["task: search result | query: Is shipping refunded?"],
    ]
    assert {(c["model"], c["dimensions"], c["encoding_format"]) for c in stub.calls} == {
        ("embed-model", 4, "float")
    }


@pytest.mark.asyncio
async def test_gemini_batches_explicitly_and_restores_input_order_by_index() -> None:
    client, stub = _stub(lambda kw: _response([_unit(4, 1), _unit(4, 0)], indices=[1, 0]))
    provider = GeminiEmbeddingProvider(client, model_id="m", dimension=4, batch_size=2)

    vectors = await provider.embed_documents(DOCS)

    assert len(stub.calls) == 1
    assert vectors == (tuple(_unit(4, 0)), tuple(_unit(4, 1)))


# Observed live (Phase 4 probe): the endpoint omits ``index`` when it is 0.
@pytest.mark.parametrize(
    ("indices", "hot_by_position", "expected_hot_order"),
    [
        ([None], [0], [0]),
        ([None, 1], [0, 1], [0, 1]),
        ([2, None, 1], [2, 0, 1], [0, 1, 2]),
        ([1, None], [1, 0], [0, 1]),
    ],
)
@pytest.mark.asyncio
async def test_gemini_accepts_one_omitted_zero_index_and_reorders_by_normalized_index(
    indices: list[int | None], hot_by_position: list[int], expected_hot_order: list[int]
) -> None:
    vectors_by_position = [_unit(4, hot) for hot in hot_by_position]
    client, _ = _stub(lambda kw: _response(vectors_by_position, indices=indices))  # type: ignore[arg-type]
    provider = GeminiEmbeddingProvider(client, model_id="m", dimension=4, batch_size=4)
    documents = [EmbeddingDocument(f"t{i}", f"x{i}") for i in range(len(indices))]

    vectors = await provider.embed_documents(documents)

    assert vectors == tuple(tuple(_unit(4, hot)) for hot in expected_hot_order)


@pytest.mark.parametrize(
    ("indices", "input_count", "message"),
    [
        ([None, None], 2, "More than one embedding index is missing"),
        ([None, 0], 2, "explicit index 0"),
        ([0, None], 2, "explicit index 0"),
        ([0, 2], 2, "cover exactly"),
        ([None, 2], 2, "cover exactly"),
        ([1, 1], 2, "not unique"),
        ([0, 0, 2], 3, "not unique"),
        ([None, -1], 2, "cover exactly"),
        ([-1], 1, "cover exactly"),
        ([None, 5], 2, "cover exactly"),
        ([1.0, None], 2, "integers"),
        (["1", None], 2, "integers"),
        ([True, None], 2, "integers"),
        ([False], 1, "integers"),
        ([None], 2, "Sent 2 inputs but received 1"),
        ([None, 1, 2], 2, "Sent 2 inputs but received 3"),
    ],
)
def test_index_normalization_rejects_inconsistent_responses(
    indices: list[object], input_count: int, message: str
) -> None:
    with pytest.raises(EmbeddingContractError, match=message):
        normalize_response_indices(indices, input_count)


def test_index_normalization_maps_the_omitted_index_to_integer_zero() -> None:
    normalized = normalize_response_indices([2, None, 1], 3)

    assert normalized == (2, 0, 1)
    assert all(type(value) is int for value in normalized)
    assert normalize_response_indices([0, 1], 2) == (0, 1)


@pytest.mark.parametrize(
    "indices",
    [[None, None], [None, 0], [1, 1], [None, -1], [None, 5], [True, None], [1.5, None]],
)
@pytest.mark.asyncio
async def test_gemini_provider_rejects_invalid_index_sets(indices: list[object]) -> None:
    client, _ = _stub(lambda kw: _response([_unit(4, 0), _unit(4, 1)], indices=indices))  # type: ignore[arg-type]
    provider = GeminiEmbeddingProvider(client, model_id="m", dimension=4, batch_size=2)

    with pytest.raises(EmbeddingContractError):
        await provider.embed_documents(DOCS)


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (_response([_unit(4, 0), _unit(4, 1)]), "received 2 embeddings"),
        (_response([]), "received 0 embeddings"),
        (_response([_unit(3, 0)]), "4-dimensional"),
        (_response([_unit(3, 0)], indices=[None]), "4-dimensional"),  # type: ignore[list-item]
        (_response([_unit(4, 0)], indices=[5]), "cover exactly"),
        (_response([[math.nan, 0.0, 0.0, 1.0]]), "finite"),
        (_response([[math.inf, 0.0, 0.0, 1.0]], indices=[None]), "finite"),  # type: ignore[list-item]
    ],
)
@pytest.mark.asyncio
async def test_gemini_contract_violations_are_rejected(response: Any, message: str) -> None:
    client, _ = _stub(lambda kw: response)
    provider = GeminiEmbeddingProvider(client, model_id="m", dimension=4)

    with pytest.raises(EmbeddingContractError, match=message):
        await provider.embed_query("q")


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://embeddings.invalid/v1/embeddings")


def _status_error(cls: type[openai.APIStatusError], status: int) -> openai.APIStatusError:
    response = httpx.Response(status, request=_request())
    return cls("secret-key-123 leaked text", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_status_error(openai.AuthenticationError, 401), EmbeddingAuthError),
        (_status_error(openai.PermissionDeniedError, 403), EmbeddingAuthError),
        (_status_error(openai.RateLimitError, 429), EmbeddingRateLimitedError),
        (_status_error(openai.InternalServerError, 500), EmbeddingUnavailableError),
        (_status_error(openai.BadRequestError, 400), EmbeddingRequestRejectedError),
        (openai.APITimeoutError(request=_request()), EmbeddingUnavailableError),
        (openai.APIConnectionError(request=_request()), EmbeddingUnavailableError),
    ],
)
@pytest.mark.asyncio
async def test_provider_errors_are_classified_without_leaking_payloads(
    error: openai.OpenAIError, expected: type[Exception]
) -> None:
    def fail(kw: Any) -> Any:
        raise error

    client, _ = _stub(fail)
    provider = GeminiEmbeddingProvider(client, model_id="m", dimension=4)

    with pytest.raises(expected) as caught:
        await provider.embed_query("private query text")

    message = str(caught.value)
    assert type(error).__name__ in message
    assert "secret" not in message
    assert "private query text" not in message
    assert "embeddings.invalid" not in message
    assert caught.value.__cause__ is None


def test_runtime_factory_builds_the_provider_from_configuration() -> None:
    settings = Settings(_env_file=None, embedding_model="gemini-embedding-x", gemini_api_key="k")  # type: ignore[call-arg]

    provider = build_policy_embedding_provider(settings, dimension=768)

    assert (provider.model_id, provider.dimension) == ("gemini-embedding-x", 768)


def test_runtime_factory_requires_an_embedding_model() -> None:
    with pytest.raises(ProviderConfigError, match="EMBEDDING_MODEL"):
        build_policy_embedding_provider(Settings(_env_file=None), dimension=768)  # type: ignore[call-arg]
