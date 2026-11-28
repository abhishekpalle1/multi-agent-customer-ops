"""Live probe of the Gemini OpenAI-compatible embedding contract (no fallbacks).

Verifies, for each candidate dimension, that a ``dimensions=`` request is honoured, that
returned vectors are unit-normalized, that response indexes normalize under the provider's
strict rule (``normalize_response_indices``: the endpoint omits ``index`` when it is 0,
which is supported), and how list input behaves: one embedding per input (each matching
its single-text embedding, paired by normalized index) versus one aggregated embedding. It
only *reports*; it never truncates, re-normalizes, or switches providers. Only synthetic
policy text is sent, and nothing but shapes, norms, indexes, and similarities is reported.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import openai
from openai import AsyncOpenAI

from support_ops.rag.embeddings import (
    EmbeddingContractError,
    l2_norm,
    normalize_response_indices,
)

PROBE_TEXTS: Final = (
    "Damaged items reported within 30 days of delivery are eligible for a refund.",
    "Change-of-mind returns must be requested within 30 days of delivery.",
)
NORM_TOLERANCE: Final = 1e-3
MATCH_THRESHOLD: Final = 0.999


@dataclass(frozen=True, slots=True)
class ProbeCall:
    requested_dimension: int | None
    input_count: int
    returned_count: int
    returned_indices: tuple[object, ...]
    """Raw ``data[].index`` values, in response order."""
    returned_dimensions: tuple[int, ...]
    norms: tuple[float, ...]
    error: str | None

    @property
    def normalized_indices(self) -> tuple[int, ...] | None:
        try:
            return normalize_response_indices(self.returned_indices, self.input_count)
        except EmbeddingContractError:
            return None

    @property
    def indices_valid(self) -> bool:
        return self.error is None and self.normalized_indices is not None

    @property
    def omitted_zero_index(self) -> bool:
        return None in self.returned_indices


@dataclass(frozen=True, slots=True)
class DimensionProbe:
    requested_dimension: int
    single: tuple[ProbeCall, ...]
    listed: ProbeCall
    list_vs_single_cosine: tuple[float, ...]

    @property
    def dimension_honoured(self) -> bool:
        calls = (*self.single, self.listed)
        return all(
            c.error is None and set(c.returned_dimensions) == {self.requested_dimension}
            for c in calls
        )

    @property
    def normalized(self) -> bool:
        calls = (*self.single, self.listed)
        return all(abs(n - 1.0) <= NORM_TOLERANCE for c in calls for n in c.norms) and all(
            c.norms for c in calls
        )

    @property
    def indices_supported(self) -> bool:
        return all(c.indices_valid for c in (*self.single, self.listed))

    @property
    def list_behaviour(self) -> str:
        if self.listed.error is not None:
            return "error"
        if self.listed.returned_count == 1 and self.listed.input_count > 1:
            return "aggregated"
        if not self.listed.indices_valid:
            return "invalid_indices"
        if self.listed.returned_count == len(PROBE_TEXTS) and all(
            c >= MATCH_THRESHOLD for c in self.list_vs_single_cosine
        ):
            return "one_per_input"
        return "unexpected"


@dataclass(frozen=True, slots=True)
class ProbeReport:
    model: str
    default_call: ProbeCall
    dimensions: tuple[DimensionProbe, ...]

    @property
    def contract_holds(self) -> bool:
        return self.default_call.indices_valid and all(
            d.dimension_honoured
            and d.normalized
            and d.indices_supported
            and d.list_behaviour == "one_per_input"
            for d in self.dimensions
        )


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return math.nan
    denominator = l2_norm(a) * l2_norm(b)
    return math.fsum(x * y for x, y in zip(a, b, strict=True)) / denominator


async def _call(
    client: AsyncOpenAI, model: str, texts: Sequence[str], dimension: int | None
) -> tuple[ProbeCall, list[list[float]]]:
    try:
        if dimension is None:
            response = await client.embeddings.create(
                model=model, input=list(texts), encoding_format="float"
            )
        else:
            response = await client.embeddings.create(
                model=model, input=list(texts), dimensions=dimension, encoding_format="float"
            )
    except openai.OpenAIError as exc:
        status = getattr(exc, "status_code", None)
        return (
            ProbeCall(dimension, len(texts), 0, (), (), (), f"{type(exc).__name__} {status or ''}"),
            [],
        )
    # Record indices exactly as returned; reorder by normalized index only when they are
    # valid under the provider's strict rule (raw response order is never trusted).
    items = list(response.data)
    raw_indices: tuple[object, ...] = tuple(item.index for item in items)
    vectors = [list(item.embedding) for item in items]
    try:
        order = normalize_response_indices(raw_indices, len(texts))
        vectors = [vectors[order.index(i)] for i in range(len(order))]
    except EmbeddingContractError:
        pass
    return (
        ProbeCall(
            requested_dimension=dimension,
            input_count=len(texts),
            returned_count=len(vectors),
            returned_indices=raw_indices,
            returned_dimensions=tuple(len(v) for v in vectors),
            norms=tuple(round(l2_norm(v), 6) for v in vectors),
            error=None,
        ),
        vectors,
    )


async def probe_embedding_contract(
    client: AsyncOpenAI, model: str, dimensions: Sequence[int]
) -> ProbeReport:
    default_call, _ = await _call(client, model, PROBE_TEXTS[:1], None)
    probes: list[DimensionProbe] = []
    for dimension in dimensions:
        singles: list[ProbeCall] = []
        single_vectors: list[list[float]] = []
        for probe_text in PROBE_TEXTS:
            call, vectors = await _call(client, model, [probe_text], dimension)
            singles.append(call)
            single_vectors.append(vectors[0] if vectors else [])
        listed, listed_vectors = await _call(client, model, PROBE_TEXTS, dimension)
        similarities = tuple(
            round(cosine(listed_vectors[i], single_vectors[i]), 6)
            if i < len(listed_vectors) and single_vectors[i]
            else math.nan
            for i in range(len(PROBE_TEXTS))
        )
        probes.append(DimensionProbe(dimension, tuple(singles), listed, similarities))
    return ProbeReport(model=model, default_call=default_call, dimensions=tuple(probes))


def format_probe(report: ProbeReport) -> str:
    d = report.default_call
    lines = [
        f"Embedding model: {report.model}",
        f"Default (no dimensions): returned_dimensions={list(d.returned_dimensions)} "
        f"indices={list(d.returned_indices)} norms={list(d.norms)} error={d.error}",
    ]
    for p in report.dimensions:
        lines.append(
            f"dimensions={p.requested_dimension}: single dims="
            f"{[list(c.returned_dimensions) for c in p.single]} single indices="
            f"{[list(c.returned_indices) for c in p.single]} single norms="
            f"{[list(c.norms) for c in p.single]} single errors={[c.error for c in p.single]}"
        )
        lines.append(
            f"    list of {p.listed.input_count}: returned_count={p.listed.returned_count} "
            f"indices={list(p.listed.returned_indices)} "
            f"dims={list(p.listed.returned_dimensions)} norms={list(p.listed.norms)} "
            f"normalized_indices={p.listed.normalized_indices} "
            f"cosine_vs_single(by normalized index)={list(p.list_vs_single_cosine)} "
            f"error={p.listed.error}"
        )
        omitted = any(c.omitted_zero_index for c in (*p.single, p.listed))
        lines.append(
            f"    dimension_honoured={p.dimension_honoured} normalized={p.normalized} "
            f"indices_supported={p.indices_supported} omitted_zero_index={omitted} "
            f"list_behaviour={p.list_behaviour}"
        )
    lines.append(f"Contract holds: {report.contract_holds}")
    return "\n".join(lines)
