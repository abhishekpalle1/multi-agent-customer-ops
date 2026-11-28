"""Offline (fake-embedding) retrieval quality: algorithm correctness, not Gemini quality.

The deterministic fake is a hashed bag-of-words with no synonym knowledge, so paraphrase
queries are expected to do poorly on it. The ``offline-fake-v1`` gate (hybrid Recall@5 >=
0.80 as a regression floor, exact rule lookup 1.0) guards the retrieval mechanics; per-query
failures are printed (``pytest -rP``) and reported honestly rather than tuned away.
"""

import asyncio

import pytest
from sqlalchemy import Connection

from support_ops.rag.benchmark import embed_queries, evaluate_configuration
from support_ops.rag.contracts import RetrievalMethod
from support_ops.rag.corpus import PolicyCorpus
from support_ops.rag.embeddings import FakeEmbeddingProvider
from support_ops.rag.evaluation import (
    OFFLINE_GATE,
    ConfigResult,
    gate_failures,
    load_eval_dataset,
    validate_eval_dataset,
)


@pytest.fixture(scope="module")
def offline_results(
    policy_world: tuple[Connection, object], corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> dict[str, ConfigResult]:
    connection = policy_world[0]
    dataset, _ = load_eval_dataset()
    validate_eval_dataset(dataset, corpus)
    embeddings, _ = asyncio.run(embed_queries(fake, dataset))
    results = {}
    for method in RetrievalMethod:
        if method is RetrievalMethod.EXACT:
            continue
        savepoint = connection.begin_nested()
        try:
            results[method.value] = evaluate_configuration(
                connection,
                dataset,
                label=method.value,
                method=method,
                query_embeddings=None if method is RetrievalMethod.LEXICAL else embeddings,
            )
        finally:
            savepoint.rollback()
    return results


def test_offline_hybrid_meets_the_offline_gate(offline_results: dict[str, ConfigResult]) -> None:
    for result in offline_results.values():
        s = result.summary
        print(
            f"{result.label}: R@1={s.recall_at_1:.3f} R@3={s.recall_at_3:.3f} "
            f"R@5={s.recall_at_5:.3f} MRR={s.mrr:.3f} nDCG@5={s.ndcg_at_5:.3f} "
            f"exact={result.exact_lookup_accuracy:.3f} intrusions={s.distractor_intrusions}"
        )
        for outcome in result.outcomes:
            if outcome.failed:
                print(
                    f"  FAIL {outcome.query_id} [{outcome.category}] "
                    f"missing@5={list(outcome.missing_at_5)} "
                    f"distractor_intrusion={outcome.distractor_intrusion} "
                    f"top5={list(outcome.ranked_targets[:5])}"
                )

    assert gate_failures(offline_results["hybrid"], OFFLINE_GATE) == ()


def test_exact_rule_lookup_is_perfect_for_every_configuration(
    offline_results: dict[str, ConfigResult],
) -> None:
    assert {r.exact_lookup_accuracy for r in offline_results.values()} == {1.0}


def test_hybrid_ranks_explicit_rule_id_queries_first(
    offline_results: dict[str, ConfigResult],
) -> None:
    exact = [o for o in offline_results["hybrid"].outcomes if o.category == "exact_id"]

    assert len(exact) == 3
    assert all(o.recall_at_3 == 1.0 and o.reciprocal_rank == 1.0 for o in exact)


def test_offline_evaluation_is_deterministic(
    policy_world: tuple[Connection, object],
    fake: FakeEmbeddingProvider,
    offline_results: dict[str, ConfigResult],
) -> None:
    connection = policy_world[0]
    dataset, _ = load_eval_dataset()
    embeddings, _ = asyncio.run(embed_queries(fake, dataset))

    again = evaluate_configuration(
        connection,
        dataset,
        label="hybrid",
        method=RetrievalMethod.HYBRID,
        query_embeddings=embeddings,
    )

    assert [o.ranked_targets for o in again.outcomes] == [
        o.ranked_targets for o in offline_results["hybrid"].outcomes
    ]
