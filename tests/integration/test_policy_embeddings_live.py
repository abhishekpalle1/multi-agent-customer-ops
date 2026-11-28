"""Phase 4 live Gemini embedding tests (``@pytest.mark.live_llm``; excluded from PR CI).

1. Contract probe: ``dimensions=`` honoured for every candidate dimension, unit-normalized
   vectors, and one embedding per input for list input (each matching its single-text
   embedding). The probe never truncates or re-normalizes; a differing contract fails.
2. The policy embedding provider returns validated vectors of the requested dimension.
3. Live retrieval-quality regression for the selected production dimension (skipped until
   one is selected), on the test database inside a rolled-back transaction.

The Phase 0 smoke test (``test_gemini_smoke.py``) is unchanged.
"""

import asyncio

import pytest
from sqlalchemy import Engine

from support_ops.agents.openai_sdk_runtime import (
    build_gemini_client,
    build_policy_embedding_provider,
)
from support_ops.config import Settings, get_settings
from support_ops.rag.benchmark import format_report, run_benchmark
from support_ops.rag.config import CANDIDATE_DIMENSIONS, SELECTED_EMBEDDING_DIMENSION
from support_ops.rag.contracts import RetrievalMethod
from support_ops.rag.corpus import load_corpus
from support_ops.rag.embeddings import EmbeddingDocument, l2_norm
from support_ops.rag.evaluation import (
    LIVE_GATE,
    gate_failures,
    load_eval_dataset,
    validate_eval_dataset,
)
from support_ops.rag.probe import format_probe, probe_embedding_contract

pytestmark = [
    pytest.mark.live_llm,
    pytest.mark.skipif(get_settings().gemini_api_key is None, reason="GEMINI_API_KEY is not set"),
]


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    settings = get_settings()
    if not settings.embedding_model:
        pytest.fail("Live policy embedding tests require EMBEDDING_MODEL.", pytrace=False)
    return settings


@pytest.mark.asyncio
async def test_embedding_contract_probe(live_settings: Settings) -> None:
    assert live_settings.embedding_model is not None
    report = await probe_embedding_contract(
        build_gemini_client(live_settings), live_settings.embedding_model, CANDIDATE_DIMENSIONS
    )
    print(format_probe(report))

    assert report.contract_holds


@pytest.mark.asyncio
@pytest.mark.parametrize("dimension", CANDIDATE_DIMENSIONS)
async def test_policy_embedding_provider_returns_validated_vectors(
    live_settings: Settings, dimension: int
) -> None:
    provider = build_policy_embedding_provider(live_settings, dimension=dimension)

    documents = await provider.embed_documents(
        [EmbeddingDocument("Damaged Items Policy v1: DMG-4.1", "Damage must be reported.")]
    )
    query = await provider.embed_query("How long do I have to report damage?")

    assert len(documents[0]) == len(query) == dimension
    assert abs(l2_norm(query) - 1.0) < 1e-3


def test_live_retrieval_quality_meets_the_live_gate(
    live_settings: Settings, test_engine: Engine
) -> None:
    if SELECTED_EMBEDDING_DIMENSION is None:
        pytest.skip("No production embedding dimension selected yet.")
    corpus = load_corpus()
    dataset, sha = load_eval_dataset()
    validate_eval_dataset(dataset, corpus)
    provider = build_policy_embedding_provider(
        live_settings, dimension=SELECTED_EMBEDDING_DIMENSION
    )

    report = asyncio.run(run_benchmark(test_engine, corpus, dataset, sha, [provider], LIVE_GATE))
    print(format_report(report))

    vector = next(r for r in report.results if r.method is RetrievalMethod.VECTOR)
    assert gate_failures(vector, LIVE_GATE) == ()
