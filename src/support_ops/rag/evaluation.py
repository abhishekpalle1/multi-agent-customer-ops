"""Retrieval evaluation: dataset contracts, deterministic metrics, gates, and selection.

Relevance is judged per *target*, where a ranked chunk maps to ``rule:<RULE-ID>`` (rule
chunk) or ``overview:<FAMILY-ID>`` (overview chunk); chunks of the same target collapse
to its first rank. Each query lists strongly ``relevant``, ``acceptable``, and
``distractor`` targets separately for executable rules and overviews.

Per query (ranked targets truncated to the top 10):

- ``Recall@k``: share of relevant targets in the top ``k``;
- ``Hit@k``: 1 if any relevant target is in the top ``k``;
- reciprocal rank: ``1 / rank`` of the first relevant target (0 if absent);
- ``nDCG@5``: graded gain 2 (relevant) / 1 (acceptable) / 0;
- distractor intrusion: a distractor ranked above the best relevant target (or present
  while no relevant target is);
- rank-1 distractor: a distractor ranked first.

``policy_retrieval_recall_at_5`` (architecture section 15) is the mean ``Recall@5``.
Precision@k is not reported: with one or two relevant targets per query it is low by
construction; ``nDCG@5`` captures ranking quality instead.
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Self

from pydantic import model_validator
from pydantic.types import StringConstraints

from support_ops.domain.models import DomainModel, UtcDatetime
from support_ops.domain.policy_engine import POLICY_RULES
from support_ops.rag.contracts import PolicyEvidence, RetrievalMethod, normalize_query_text
from support_ops.rag.corpus import PolicyCorpus
from support_ops.rag.documents import (
    REPO_ROOT,
    FamilyId,
    RuleSectionId,
    normalize_text,
    sha256_text,
)

EVAL_DATASET_PATH: Final = REPO_ROOT / "data" / "golden" / "policy_retrieval_eval.json"
BENCHMARK_PATH: Final = REPO_ROOT / "data" / "golden" / "policy_retrieval_benchmark.json"
RANK_DEPTH: Final = 10
CATEGORIES: Final = frozenset(
    {
        "adversarial",
        "damaged_exception",
        "window",
        "window_boundary",
        "cancellation",
        "overview",
        "order_eligibility",
        "synonym",
        "refund_history",
        "shipping",
        "replacement",
        "exact_id",
        "multi_intent",
    }
)


class TargetSet(DomainModel):
    rules: tuple[RuleSectionId, ...] = ()
    overviews: tuple[FamilyId, ...] = ()

    def targets(self) -> frozenset[str]:
        return frozenset(
            [rule_target(r) for r in self.rules] + [overview_target(f) for f in self.overviews]
        )


class EvalQuery(DomainModel):
    query_id: Annotated[str, StringConstraints(pattern=r"^PR-[0-9]{3}$")]
    category: str
    text: str
    relevant: TargetSet
    acceptable: TargetSet
    distractors: TargetSet
    notes: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.category not in CATEGORIES:
            raise ValueError(f"Unknown category {self.category!r}.")
        normalize_query_text(self.text)
        relevant = self.relevant.targets()
        acceptable = self.acceptable.targets()
        distractors = self.distractors.targets()
        if not relevant:
            raise ValueError(f"{self.query_id} has no relevant targets.")
        if relevant & acceptable or relevant & distractors or acceptable & distractors:
            raise ValueError(f"{self.query_id} lists a target in two relevance groups.")
        return self


class EvalDataset(DomainModel):
    dataset_version: str
    description: str
    as_of: UtcDatetime
    ruleset_version: str
    queries: tuple[EvalQuery, ...]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        ids = [q.query_id for q in self.queries]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate query IDs.")
        return self


def rule_target(section_id: str) -> str:
    return f"rule:{section_id}"


def overview_target(family_id: str) -> str:
    return f"overview:{family_id}"


def evidence_target(evidence: PolicyEvidence) -> str:
    if evidence.section_id is None:
        return overview_target(evidence.family_id)
    return rule_target(evidence.section_id)


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> tuple[EvalDataset, str]:
    """The dataset and the SHA-256 of its normalized text (line-ending independent), which
    is recorded so labels are provably frozen before live runs."""
    raw = path.read_bytes().decode("utf-8")
    return EvalDataset.model_validate_json(raw), sha256_text(normalize_text(raw))


def validate_eval_dataset(dataset: EvalDataset, corpus: PolicyCorpus) -> None:
    rules = {s.section_id for d in corpus.documents for s in d.sections}
    families = {d.family_id for d in corpus.documents if d.overview}
    rulesets = {d.ruleset_version for d in corpus.documents}
    if rulesets != {dataset.ruleset_version}:
        raise ValueError("Eval dataset ruleset does not match the corpus.")
    strongly_relevant: set[str] = set()
    for query in dataset.queries:
        for group in (query.relevant, query.acceptable, query.distractors):
            unknown_rules = set(group.rules) - rules
            unknown_families = set(group.overviews) - families
            if unknown_rules or unknown_families:
                raise ValueError(
                    f"{query.query_id} references unknown targets "
                    f"{sorted(unknown_rules | unknown_families)}."
                )
        strongly_relevant.update(query.relevant.rules)
    uncovered = sorted(set(POLICY_RULES) - strongly_relevant)
    if uncovered:
        raise ValueError(f"Executable rules never strongly relevant: {uncovered}.")


# --- Metrics ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    query_id: str
    category: str
    ranked_targets: tuple[str, ...]
    relevant: frozenset[str]
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    reciprocal_rank: float
    ndcg_at_5: float
    first_relevant_rank: int | None
    distractor_intrusion: bool
    distractor_at_rank_1: bool

    @property
    def missing_at_5(self) -> tuple[str, ...]:
        return tuple(sorted(self.relevant - set(self.ranked_targets[:5])))

    @property
    def failed(self) -> bool:
        return self.recall_at_5 < 1.0 or self.distractor_intrusion


def dedupe_targets(targets: Sequence[str], depth: int = RANK_DEPTH) -> tuple[str, ...]:
    return tuple(dict.fromkeys(targets))[:depth]


def _recall(relevant: frozenset[str], ranked: Sequence[str], k: int) -> float:
    return len(relevant & set(ranked[:k])) / len(relevant)


def _dcg(gains: Sequence[float]) -> float:
    return math.fsum(gain / math.log2(position + 1) for position, gain in enumerate(gains, 1))


def score_query(query: EvalQuery, ranked: Sequence[str]) -> QueryOutcome:
    ranked = dedupe_targets(ranked)
    relevant = query.relevant.targets()
    acceptable = query.acceptable.targets()
    distractors = query.distractors.targets()
    first = next((i for i, t in enumerate(ranked, 1) if t in relevant), None)
    first_distractor = next((i for i, t in enumerate(ranked, 1) if t in distractors), None)

    def gain(target: str) -> float:
        return 2.0 if target in relevant else 1.0 if target in acceptable else 0.0

    ideal = sorted([2.0] * len(relevant) + [1.0] * len(acceptable), reverse=True)[:5]
    ndcg = _dcg([gain(t) for t in ranked[:5]]) / _dcg(ideal)
    return QueryOutcome(
        query_id=query.query_id,
        category=query.category,
        ranked_targets=ranked,
        relevant=relevant,
        recall_at_1=_recall(relevant, ranked, 1),
        recall_at_3=_recall(relevant, ranked, 3),
        recall_at_5=_recall(relevant, ranked, 5),
        hit_at_1=float(first is not None and first <= 1),
        hit_at_3=float(first is not None and first <= 3),
        hit_at_5=float(first is not None and first <= 5),
        reciprocal_rank=0.0 if first is None else 1.0 / first,
        ndcg_at_5=ndcg,
        first_relevant_rank=first,
        distractor_intrusion=first_distractor is not None
        and (first is None or first_distractor < first),
        distractor_at_rank_1=first_distractor == 1,
    )


@dataclass(frozen=True, slots=True)
class MetricSummary:
    query_count: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float
    ndcg_at_5: float
    distractor_intrusions: int
    adversarial_rank_1_distractors: int


def summarize(outcomes: Sequence[QueryOutcome]) -> MetricSummary:
    if not outcomes:
        raise ValueError("No query outcomes to summarize.")

    def mean(values: Sequence[float]) -> float:
        return math.fsum(values) / len(values)

    return MetricSummary(
        query_count=len(outcomes),
        recall_at_1=mean([o.recall_at_1 for o in outcomes]),
        recall_at_3=mean([o.recall_at_3 for o in outcomes]),
        recall_at_5=mean([o.recall_at_5 for o in outcomes]),
        hit_at_1=mean([o.hit_at_1 for o in outcomes]),
        hit_at_3=mean([o.hit_at_3 for o in outcomes]),
        hit_at_5=mean([o.hit_at_5 for o in outcomes]),
        mrr=mean([o.reciprocal_rank for o in outcomes]),
        ndcg_at_5=mean([o.ndcg_at_5 for o in outcomes]),
        distractor_intrusions=sum(o.distractor_intrusion for o in outcomes),
        adversarial_rank_1_distractors=sum(
            o.distractor_at_rank_1 for o in outcomes if o.category == "adversarial"
        ),
    )


@dataclass(frozen=True, slots=True)
class ConfigResult:
    label: str
    method: RetrievalMethod
    embedding_model: str | None
    embedding_dimension: int | None
    summary: MetricSummary
    outcomes: tuple[QueryOutcome, ...]
    exact_lookup_accuracy: float
    latency_ms_median: float
    latency_ms_p95: float


def latency_stats(samples_ms: Sequence[float]) -> tuple[float, float]:
    if not samples_ms:
        return 0.0, 0.0
    ordered = sorted(samples_ms)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    return statistics.median(ordered), p95


# --- Gates and selection ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QualityGate:
    name: str
    min_recall_at_5: float
    min_exact_lookup_accuracy: float = 1.0
    min_mrr: float | None = None
    max_adversarial_rank_1_distractors: int | None = None


OFFLINE_GATE: Final = QualityGate(name="offline-fake-v1", min_recall_at_5=0.80)
"""Fake embeddings validate retrieval *mechanics*, not semantic quality. Approved Phase 4
regression floor: the initially proposed 0.85 was lowered to 0.80 after the first honest
measurement (hybrid Recall@5 0.8125; the fake has no synonym knowledge and was not tuned)."""
LIVE_GATE: Final = QualityGate(
    name="live-gemini-v1",
    min_recall_at_5=0.95,
    min_mrr=0.80,
    max_adversarial_rank_1_distractors=0,
)
"""Architecture ``policy_retrieval_recall_at_5 >= 0.95`` plus approved Phase 4 gates."""


def gate_failures(result: ConfigResult, gate: QualityGate) -> tuple[str, ...]:
    s = result.summary
    failures: list[str] = []
    if s.recall_at_5 < gate.min_recall_at_5:
        failures.append(f"Recall@5 {s.recall_at_5:.4f} < {gate.min_recall_at_5}")
    if result.exact_lookup_accuracy < gate.min_exact_lookup_accuracy:
        failures.append(
            f"exact lookup accuracy {result.exact_lookup_accuracy:.4f} < "
            f"{gate.min_exact_lookup_accuracy}"
        )
    if gate.min_mrr is not None and s.mrr < gate.min_mrr:
        failures.append(f"MRR {s.mrr:.4f} < {gate.min_mrr}")
    if (
        gate.max_adversarial_rank_1_distractors is not None
        and s.adversarial_rank_1_distractors > gate.max_adversarial_rank_1_distractors
    ):
        failures.append(
            f"{s.adversarial_rank_1_distractors} adversarial queries rank a distractor first"
        )
    return tuple(failures)


@dataclass(frozen=True, slots=True)
class Selection:
    selected_label: str | None
    selected_dimension: int | None
    decision_required: bool
    rationale: str


def _within(best: MetricSummary, other: MetricSummary, tolerance: float) -> bool:
    return (
        best.recall_at_5 - other.recall_at_5 <= tolerance + 1e-12
        and best.mrr - other.mrr <= tolerance + 1e-12
        and best.ndcg_at_5 - other.ndcg_at_5 <= tolerance + 1e-12
    )


def select_configuration(results: Sequence[ConfigResult], gate: QualityGate) -> Selection:
    """Approved Phase 4 rule: among configurations passing ``gate`` select vector retrieval;
    pick the smallest dimension tied (within one query, ``1/N``) with the best vector on
    Recall@5, MRR, and nDCG@5."""
    if not results:
        return Selection(None, None, True, "No configurations were evaluated.")
    tolerance = 1.0 / results[0].summary.query_count
    passing = [r for r in results if not gate_failures(r, gate)]
    vectors = [r for r in passing if r.method is RetrievalMethod.VECTOR]
    if not vectors:
        others = ", ".join(r.label for r in passing) or "none"
        return Selection(
            None,
            None,
            True,
            f"No vector configuration meets {gate.name} (passing: {others}).",
        )

    def key(r: ConfigResult) -> tuple[float, float, float]:
        return (r.summary.recall_at_5, r.summary.mrr, r.summary.ndcg_at_5)

    best = max(vectors, key=key)
    tied = [r for r in vectors if _within(best.summary, r.summary, tolerance)]
    chosen = min(tied, key=lambda r: (r.embedding_dimension or 0, r.label))
    tied_labels = ", ".join(sorted(r.label for r in tied))
    return Selection(
        chosen.label,
        chosen.embedding_dimension,
        False,
        f"{chosen.label} meets {gate.name}; smallest dimension among vector configurations "
        f"within one query (tolerance {tolerance:.4f}) of the best ({best.label}). "
        f"Tied: {tied_labels}.",
    )
