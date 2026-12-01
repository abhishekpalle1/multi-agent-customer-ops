"""Retrieval-evaluation dataset, metrics, gates, and the configuration-selection rule."""

import math
from dataclasses import replace

import pytest

from support_ops.rag.contracts import RetrievalMethod
from support_ops.rag.corpus import load_corpus
from support_ops.rag.evaluation import (
    LIVE_GATE,
    OFFLINE_GATE,
    ConfigResult,
    EvalQuery,
    MetricSummary,
    TargetSet,
    gate_failures,
    latency_stats,
    load_eval_dataset,
    score_query,
    select_configuration,
    summarize,
    validate_eval_dataset,
)


def _query(
    relevant: tuple[str, ...] = ("RET-3.1",),
    acceptable: tuple[str, ...] = (),
    distractors: tuple[str, ...] = (),
    category: str = "window",
    overviews: tuple[str, ...] = (),
) -> EvalQuery:
    return EvalQuery(
        query_id="PR-900",
        category=category,
        text="query text",
        relevant=TargetSet(rules=relevant, overviews=overviews),
        acceptable=TargetSet(rules=acceptable),
        distractors=TargetSet(rules=distractors),
        notes="",
    )


def test_committed_dataset_is_valid_and_covers_every_executable_rule() -> None:
    dataset, sha = load_eval_dataset()

    validate_eval_dataset(dataset, load_corpus())
    assert dataset.dataset_version == "policy-retrieval-eval-v2"
    assert len(dataset.queries) == 32
    assert len(sha) == 64
    assert {q.query_id for q in dataset.queries} == {f"PR-{i:03d}" for i in range(1, 33)}
    overview_queries = {q.query_id for q in dataset.queries if q.relevant.overviews}
    assert overview_queries == {"PR-014", "PR-023"}
    exact = [q for q in dataset.queries if q.category == "exact_id"]
    assert len(exact) == 3


def test_eval_queries_reject_overlapping_groups_and_empty_relevance() -> None:
    with pytest.raises(ValueError, match="two relevance groups"):
        _query(relevant=("RET-3.1",), distractors=("RET-3.1",))
    with pytest.raises(ValueError, match="no relevant targets"):
        _query(relevant=())
    with pytest.raises(ValueError, match="Unknown category"):
        _query(category="other")


def test_perfect_ranking_scores_one() -> None:
    outcome = score_query(_query(acceptable=("RET-3.2",)), ["rule:RET-3.1", "rule:RET-3.2"])

    assert outcome.recall_at_1 == outcome.recall_at_5 == outcome.reciprocal_rank == 1.0
    assert outcome.ndcg_at_5 == pytest.approx(1.0)
    assert not outcome.failed


def test_multi_relevant_recall_reciprocal_rank_and_ndcg() -> None:
    query = _query(
        relevant=("DMG-4.1", "DMG-4.2"), distractors=("RET-3.2",), category="adversarial"
    )
    ranked = ["rule:RET-3.2", "rule:DMG-4.2", "rule:RFD-2.2", "rule:DMG-4.1"]

    outcome = score_query(query, ranked)

    assert outcome.recall_at_1 == 0.0
    assert outcome.recall_at_3 == 0.5
    assert outcome.recall_at_5 == 1.0
    assert outcome.reciprocal_rank == 0.5
    assert outcome.first_relevant_rank == 2
    assert outcome.distractor_intrusion
    assert outcome.distractor_at_rank_1
    ideal = 2 / math.log2(2) + 2 / math.log2(3)
    assert outcome.ndcg_at_5 == pytest.approx((2 / math.log2(3) + 2 / math.log2(5)) / ideal)
    assert outcome.failed


def test_overview_targets_are_scored_independently_of_rule_targets() -> None:
    query = _query(relevant=(), overviews=("RFD-2",), acceptable=("RFD-2.1",), category="overview")

    rule_only = score_query(query, ["rule:RFD-2.1"])
    with_overview = score_query(query, ["rule:RFD-2.1", "overview:RFD-2"])

    assert rule_only.recall_at_5 == 0.0
    assert with_overview.recall_at_5 == 1.0
    assert with_overview.reciprocal_rank == 0.5


def test_duplicate_targets_collapse_to_first_rank_and_missing_targets_score_zero() -> None:
    outcome = score_query(_query(), ["rule:RET-3.2", "rule:RET-3.2", "rule:RET-3.1"])

    assert outcome.ranked_targets == ("rule:RET-3.2", "rule:RET-3.1")
    assert outcome.first_relevant_rank == 2
    empty = score_query(_query(), [])
    assert (empty.recall_at_5, empty.reciprocal_rank, empty.ndcg_at_5) == (0.0, 0.0, 0.0)
    assert empty.missing_at_5 == ("rule:RET-3.1",)


def test_summary_averages_and_counts_adversarial_rank_one_distractors() -> None:
    good = score_query(_query(), ["rule:RET-3.1"])
    bad = score_query(
        _query(distractors=("DMG-4.1",), category="adversarial"), ["rule:DMG-4.1", "rule:RET-3.1"]
    )

    summary = summarize([good, bad])

    assert summary.recall_at_5 == 1.0
    assert summary.recall_at_1 == 0.5
    assert summary.mrr == 0.75
    assert summary.distractor_intrusions == 1
    assert summary.adversarial_rank_1_distractors == 1


def test_latency_stats() -> None:
    assert latency_stats([]) == (0.0, 0.0)
    assert latency_stats([float(i) for i in range(1, 21)]) == (10.5, 19.0)


def _summary(recall: float, mrr: float, ndcg: float | None = None, adv: int = 0) -> MetricSummary:
    return MetricSummary(
        query_count=32,
        recall_at_1=mrr,
        recall_at_3=recall,
        recall_at_5=recall,
        hit_at_1=mrr,
        hit_at_3=recall,
        hit_at_5=recall,
        mrr=mrr,
        ndcg_at_5=mrr if ndcg is None else ndcg,
        distractor_intrusions=adv,
        adversarial_rank_1_distractors=adv,
    )


def _result(
    method: RetrievalMethod, dimension: int | None, summary: MetricSummary, exact: float = 1.0
) -> ConfigResult:
    label = method.value if dimension is None else f"{method.value}@{dimension}"
    return ConfigResult(
        label, method, "m" if dimension else None, dimension, summary, (), exact, 1.0, 2.0
    )


def test_live_gate_checks_recall_exact_mrr_and_adversarial_distractors() -> None:
    passing = _result(RetrievalMethod.VECTOR, 768, _summary(0.97, 0.85))

    assert gate_failures(passing, LIVE_GATE) == ()
    failing = replace(passing, summary=_summary(0.90, 0.70, adv=1), exact_lookup_accuracy=0.9)
    assert len(gate_failures(failing, LIVE_GATE)) == 4
    assert gate_failures(replace(passing, summary=_summary(0.86, 0.1)), OFFLINE_GATE) == ()


def test_selection_prefers_vector_smallest_dimension_within_one_query_of_the_best() -> None:
    results = [
        _result(RetrievalMethod.LEXICAL, None, _summary(0.95, 0.80)),
        _result(RetrievalMethod.HYBRID, 768, _summary(0.99, 0.90)),
        _result(RetrievalMethod.VECTOR, 768, _summary(0.97, 0.88)),
        _result(RetrievalMethod.VECTOR, 1536, _summary(0.99, 0.90)),
        _result(RetrievalMethod.VECTOR, 3072, _summary(1.00, 0.90)),
    ]

    selection = select_configuration(results, LIVE_GATE)

    assert selection.selected_label == "vector@768"
    assert selection.selected_dimension == 768
    assert not selection.decision_required


def test_selection_skips_smaller_dimensions_outside_the_tolerance() -> None:
    results = [
        _result(RetrievalMethod.VECTOR, 768, _summary(0.95, 0.80)),
        _result(RetrievalMethod.VECTOR, 1536, _summary(1.00, 0.95)),
    ]

    assert select_configuration(results, LIVE_GATE).selected_label == "vector@1536"


def test_selection_ignores_lexical_when_vector_passes() -> None:
    results = [
        _result(RetrievalMethod.LEXICAL, None, _summary(1.00, 0.99)),
        _result(RetrievalMethod.VECTOR, 768, _summary(0.95, 0.85)),
    ]

    selection = select_configuration(results, LIVE_GATE)

    assert selection.selected_label == "vector@768"
    assert not selection.decision_required


def test_selection_requires_a_decision_when_no_vector_passes() -> None:
    results = [
        _result(RetrievalMethod.HYBRID, 768, _summary(0.99, 0.95)),
        _result(RetrievalMethod.VECTOR, 768, _summary(0.90, 0.95)),
    ]

    selection = select_configuration(results, LIVE_GATE)

    assert selection.selected_label is None
    assert selection.decision_required
    assert select_configuration([], LIVE_GATE).decision_required
