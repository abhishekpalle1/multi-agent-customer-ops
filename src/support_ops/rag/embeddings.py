"""Embedding providers behind an explicit contract.

``EmbeddingProvider`` reports its model identity and vector dimension, formats query and
document inputs (asymmetric retrieval), and embeds one query or a batch of documents. Every
returned vector is validated: exact dimension, finite real values, non-zero norm. Each text
is embedded independently, so input order never changes a text's vector.

- ``FakeEmbeddingProvider``: deterministic, offline, platform-independent hashed
  bag-of-words. It validates retrieval *mechanics* only; it has no semantics (no synonym
  map), so paraphrase queries are expected to do poorly on it.
- ``GeminiEmbeddingProvider``: the configured Gemini embedding model through the
  OpenAI-compatible endpoint. It receives an ``AsyncOpenAI`` client built by
  ``support_ops.agents.openai_sdk_runtime`` (the only client-construction site), requests
  ``dimensions`` explicitly, and never logs keys, payloads, or input text.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

import openai
from openai import AsyncOpenAI

from support_ops.db.vector import MAX_VECTOR_DIMENSION
from support_ops.rag.config import FAKE_EMBEDDING_DIMENSION, FAKE_EMBEDDING_MODEL

Embedding = tuple[float, ...]


class EmbeddingError(RuntimeError):
    """Base class for structured embedding-provider errors."""


class EmbeddingConfigError(EmbeddingError):
    pass


class EmbeddingAuthError(EmbeddingError):
    pass


class EmbeddingRateLimitedError(EmbeddingError):
    pass


class EmbeddingUnavailableError(EmbeddingError):
    pass


class EmbeddingRequestRejectedError(EmbeddingError):
    pass


class EmbeddingContractError(EmbeddingError):
    """The provider response violated the contract (count, index, dimension, values)."""


@dataclass(frozen=True, slots=True)
class EmbeddingDocument:
    title: str
    text: str


class EmbeddingProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def format_query(self, text: str) -> str: ...

    def format_document(self, document: EmbeddingDocument) -> str: ...

    async def embed_query(self, text: str) -> Embedding: ...

    async def embed_documents(
        self, documents: Sequence[EmbeddingDocument]
    ) -> tuple[Embedding, ...]: ...


def check_dimension(dimension: int) -> int:
    if isinstance(dimension, bool) or not 1 <= dimension <= MAX_VECTOR_DIMENSION:
        raise EmbeddingConfigError("Embedding dimension must be between 1 and 16000.")
    return dimension


def validate_embedding(values: Sequence[float], dimension: int) -> Embedding:
    if len(values) != dimension:
        raise EmbeddingContractError(
            f"Expected a {dimension}-dimensional embedding, got {len(values)} dimensions."
        )
    vector: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise EmbeddingContractError("Embedding values must be real numbers.")
        number = float(value)
        if not math.isfinite(number):
            raise EmbeddingContractError("Embedding values must be finite.")
        vector.append(number)
    if not any(vector):
        raise EmbeddingContractError("Embedding has zero norm.")
    return tuple(vector)


def l2_norm(vector: Sequence[float]) -> float:
    return math.sqrt(math.fsum(value * value for value in vector))


# --- Deterministic fake ---------------------------------------------------------------

_TOKEN = re.compile(r"[a-z]{2,5}-[0-9]+(?:\.[0-9]+)+|[a-z0-9]+")
_STOP_WORD_TEXT: Final = (
    "a an and are as at be been but by can could do does for from has have how i if in "
    "into is it its me my of on or our so than that the their them then there these this "
    "to was we were what when where which who will with would you your"
)
STOP_WORDS: Final = frozenset(_STOP_WORD_TEXT.split(" "))
_BIAS_FEATURE: Final = "__bias__"


def fake_features(text: str) -> tuple[str, ...]:
    """Sorted unique features: lowercase tokens, stop words removed, crude suffix stemming.
    Rule IDs such as ``dmg-4.2`` stay whole."""
    features: set[str] = set()
    for token in _TOKEN.findall(text.lower()):
        if token in STOP_WORDS:
            continue
        features.add(_stem(token) if token.isalpha() else token)
    return tuple(sorted(features))


def _stem(token: str) -> str:
    if len(token) > 4:
        for suffix, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("s", "")):
            if token.endswith(suffix) and not token.endswith("ss"):
                token = token[: -len(suffix)] + replacement
                break
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


class FakeEmbeddingProvider:
    """Feature hashing (SHA-256 bucket + sign) into ``dimension`` buckets, L2-normalized.
    Same input -> same vector on every platform; no randomness, network, or model."""

    def __init__(
        self, dimension: int = FAKE_EMBEDDING_DIMENSION, *, model_id: str = FAKE_EMBEDDING_MODEL
    ) -> None:
        self._dimension = check_dimension(dimension)
        if not model_id.strip():
            raise EmbeddingConfigError("model_id must not be blank.")
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    def format_query(self, text: str) -> str:
        return text

    def format_document(self, document: EmbeddingDocument) -> str:
        return f"{document.title}\n{document.text}"

    def embed_text(self, text: str) -> Embedding:
        vector = [0.0] * self._dimension
        features = fake_features(text) or (_BIAS_FEATURE,)
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self._dimension
            vector[index] += 1.0 if digest[4] & 1 == 0 else -1.0
        norm = l2_norm(vector)
        if norm == 0.0:
            # Opposite-signed collisions cancelled out; fall back to the bias feature.
            digest = hashlib.sha256(_BIAS_FEATURE.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:4], "big") % self._dimension] = 1.0
            norm = 1.0
        return validate_embedding([value / norm for value in vector], self._dimension)

    async def embed_query(self, text: str) -> Embedding:
        return self.embed_text(self.format_query(text))

    async def embed_documents(
        self, documents: Sequence[EmbeddingDocument]
    ) -> tuple[Embedding, ...]:
        return tuple(self.embed_text(self.format_document(d)) for d in documents)


# --- Gemini (OpenAI-compatible endpoint) -----------------------------------------------


def gemini_query_text(text: str) -> str:
    return f"task: search result | query: {text}"


def gemini_document_text(document: EmbeddingDocument) -> str:
    return f"title: {document.title or 'none'} | text: {document.text}"


def classify_provider_error(exc: Exception) -> EmbeddingError:
    """Structured error naming only the exception class and HTTP status (no payloads)."""
    status = getattr(exc, "status_code", None)
    detail = f"{type(exc).__name__}" + (f", HTTP {status}" if status is not None else "")
    message = f"Embedding request failed ({detail})."
    if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
        return EmbeddingAuthError(message)
    if isinstance(exc, openai.RateLimitError):
        return EmbeddingRateLimitedError(message)
    if isinstance(
        exc, openai.APITimeoutError | openai.APIConnectionError | openai.InternalServerError
    ):
        return EmbeddingUnavailableError(message)
    if isinstance(exc, openai.APIStatusError) and (status or 0) >= 500:
        return EmbeddingUnavailableError(message)
    return EmbeddingRequestRejectedError(message)


def normalize_response_indices(raw_indices: Sequence[object], input_count: int) -> tuple[int, ...]:
    """Normalize the ``data[].index`` values of one embeddings response.

    Gemini's OpenAI-compatible endpoint omits ``index`` when its value is zero (verified by
    the Phase 4 live probe: one input -> ``[None]``, two inputs -> ``[None, 1]``). Exactly one
    missing index is accepted and read as ``0``, and only if no explicit ``0`` is present.
    Every other index must be a non-boolean integer, all must be unique, and together they
    must be exactly ``{0, ..., input_count - 1}``. Raises ``EmbeddingContractError``
    otherwise; the raw response-list order is never trusted.
    """
    if len(raw_indices) != input_count:
        raise EmbeddingContractError(
            f"Sent {input_count} inputs but received {len(raw_indices)} embeddings."
        )
    missing = [position for position, value in enumerate(raw_indices) if value is None]
    if len(missing) > 1:
        raise EmbeddingContractError("More than one embedding index is missing.")
    explicit_zero = any(type(value) is int and value == 0 for value in raw_indices)
    if missing and explicit_zero:
        raise EmbeddingContractError("An omitted index and an explicit index 0 are both present.")
    normalized: list[int] = []
    for value in raw_indices:
        if value is None:
            normalized.append(0)
        elif isinstance(value, bool) or not isinstance(value, int):
            raise EmbeddingContractError("Embedding indices must be integers.")
        else:
            normalized.append(value)
    if len(set(normalized)) != len(normalized):
        raise EmbeddingContractError("Embedding indices are not unique.")
    if set(normalized) != set(range(input_count)):
        raise EmbeddingContractError("Embedding indices do not cover exactly the inputs.")
    return tuple(normalized)


class GeminiEmbeddingProvider:
    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        model_id: str,
        dimension: int,
        batch_size: int = 1,
    ) -> None:
        if not model_id.strip():
            raise EmbeddingConfigError("EMBEDDING_MODEL is not set.")
        if batch_size < 1:
            raise EmbeddingConfigError("batch_size must be positive.")
        self._client = client
        self._model_id = model_id
        self._dimension = check_dimension(dimension)
        self._batch_size = batch_size

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    def format_query(self, text: str) -> str:
        return gemini_query_text(text)

    def format_document(self, document: EmbeddingDocument) -> str:
        return gemini_document_text(document)

    async def _embed(self, inputs: Sequence[str]) -> tuple[Embedding, ...]:
        vectors: list[Embedding] = []
        for start in range(0, len(inputs), self._batch_size):
            batch = list(inputs[start : start + self._batch_size])
            try:
                response = await self._client.embeddings.create(
                    model=self._model_id,
                    input=batch,
                    dimensions=self._dimension,
                    encoding_format="float",
                )
            except openai.OpenAIError as exc:
                raise classify_provider_error(exc) from None
            data = list(response.data)
            indices = normalize_response_indices([item.index for item in data], len(batch))
            by_index = dict(zip(indices, data, strict=True))
            for index in range(len(batch)):
                vectors.append(validate_embedding(by_index[index].embedding, self._dimension))
        return tuple(vectors)

    async def embed_query(self, text: str) -> Embedding:
        return (await self._embed([self.format_query(text)]))[0]

    async def embed_documents(
        self, documents: Sequence[EmbeddingDocument]
    ) -> tuple[Embedding, ...]:
        return await self._embed([self.format_document(d) for d in documents])
