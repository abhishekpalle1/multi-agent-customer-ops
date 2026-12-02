"""Deterministic aggregates for the Retrieval Quality and Policy Agent Grounding sections.

Both are derived only from fields the saved report records: the retrieved, selected and
verified rule IDs in each case summary and the expectations stored in the grounding checks.
Reports that predate retrieval/selection separation (schema 2) yield no aggregates; their
`cited_rules` combined retrieved and selected evidence and is never reinterpreted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from support_ops.evals.contracts import CaseEvaluationResult, EvaluationRunResult
from support_ops.evals.evaluators import definitions
from support_ops.evals.reporting.analysis import (
    find_check,
    has_evidence_separation,
    ran_policy,
    required_rules,
    supported_rules,
)
from support_ops.evals.schema import EvalLevel


class EvidenceAvailability(StrEnum):
    AVAILABLE = "available"
    LEGACY = "legacy"  # the report predates retrieval/selection separation
    NO_POLICY_CASES = "no_policy_cases"


@dataclass(frozen=True, slots=True)
class RetrievalRow:
    label: str
    cases: int = 0
    cases_requiring_rules: int = 0
    required_expected: int = 0
    required_retrieved: int = 0
    cases_missing_required: int = 0
    cases_with_noise: int = 0
    noise_candidates: int = 0

    @property
    def recall(self) -> float | None:
        return self.required_retrieved / self.required_expected if self.required_expected else None


@dataclass(frozen=True, slots=True)
class RetrievalQuality:
    availability: EvidenceAvailability
    overall: RetrievalRow = field(default_factory=lambda: RetrievalRow("Overall"))
    by_level: tuple[RetrievalRow, ...] = ()


@dataclass(frozen=True, slots=True)
class GroundingRow:
    label: str
    cases: int = 0
    cases_missing_required: int = 0
    required_misses: int = 0
    cases_unsupported: int = 0
    unsupported_selected: int = 0
    cases_forbidden: int = 0
    cases_unretrieved: int = 0
    unretrieved_selected: int = 0


@dataclass(frozen=True, slots=True)
class PolicyGrounding:
    availability: EvidenceAvailability
    overall: GroundingRow = field(default_factory=lambda: GroundingRow("Overall"))
    by_level: tuple[GroundingRow, ...] = ()


def _separated(cases: Sequence[CaseEvaluationResult]) -> EvidenceAvailability | None:
    scored = [case for case in cases if ran_policy(case)]
    if not scored:
        return EvidenceAvailability.NO_POLICY_CASES
    if not any(has_evidence_separation(case) for case in scored):
        return EvidenceAvailability.LEGACY
    return None


def _retrieval_row(label: str, cases: Sequence[CaseEvaluationResult]) -> RetrievalRow:
    in_scope = requiring = expected_total = retrieved_total = 0
    missing_cases = noise_cases = noise_total = 0
    for case in cases:
        supported = supported_rules(case)
        if supported is None:
            continue
        in_scope += 1
        retrieved = set(case.summary.retrieved_rules)
        required = required_rules(case) or set()
        if required:
            requiring += 1
            expected_total += len(required)
            found = required & retrieved
            retrieved_total += len(found)
            missing_cases += int(found != required)
        # Overview chunks carry no rule ID and are never counted as unsupported rules.
        noise = retrieved - supported
        noise_cases += int(bool(noise))
        noise_total += len(noise)
    return RetrievalRow(
        label,
        in_scope,
        requiring,
        expected_total,
        retrieved_total,
        missing_cases,
        noise_cases,
        noise_total,
    )


def retrieval_quality(result: EvaluationRunResult) -> RetrievalQuality:
    policy_cases = [
        case for case in result.cases if ran_policy(case) and has_evidence_separation(case)
    ]
    blocked = _separated(result.cases)
    if blocked is not None:
        return RetrievalQuality(blocked)
    levels = sorted({case.level for case in policy_cases}, key=list(EvalLevel).index)
    return RetrievalQuality(
        EvidenceAvailability.AVAILABLE,
        _retrieval_row("Overall", policy_cases),
        tuple(
            _retrieval_row(level.value, [case for case in policy_cases if case.level is level])
            for level in levels
        ),
    )


def _grounding_row(label: str, cases: Sequence[CaseEvaluationResult]) -> GroundingRow:
    scored = missing_cases = misses = unsupported_cases = unsupported = 0
    forbidden_cases = unretrieved_cases = unretrieved_total = 0
    for case in cases:
        scored += 1
        missing = find_check(case, definitions.GROUNDING_MISSING_REQUIRED.code)
        if missing is not None and not missing.passed:
            missing_cases += 1
            misses += len(missing.actual) if isinstance(missing.actual, list | tuple) else 0
        extra = find_check(case, definitions.GROUNDING_UNSUPPORTED.code)
        if extra is not None and not extra.passed:
            unsupported_cases += 1
            unsupported += len(extra.actual) if isinstance(extra.actual, list | tuple) else 0
        forbidden = find_check(case, definitions.GROUNDING_FORBIDDEN_CITED.code)
        forbidden_cases += int(forbidden is not None and not forbidden.passed)
        not_retrieved = set(case.summary.selected_rules) - set(case.summary.retrieved_rules)
        unretrieved_cases += int(bool(not_retrieved))
        unretrieved_total += len(not_retrieved)
    return GroundingRow(
        label,
        scored,
        missing_cases,
        misses,
        unsupported_cases,
        unsupported,
        forbidden_cases,
        unretrieved_cases,
        unretrieved_total,
    )


def policy_grounding(result: EvaluationRunResult) -> PolicyGrounding:
    blocked = _separated(result.cases)
    if blocked is not None:
        return PolicyGrounding(blocked)
    scored = [
        case
        for case in result.cases
        if has_evidence_separation(case)
        and any(
            evaluator.evaluator == "grounding" and evaluator.status != "not_applicable"
            for evaluator in case.evaluators
        )
    ]
    levels = sorted({case.level for case in scored}, key=list(EvalLevel).index)
    return PolicyGrounding(
        EvidenceAvailability.AVAILABLE,
        _grounding_row("Overall", scored),
        tuple(
            _grounding_row(level.value, [case for case in scored if case.level is level])
            for level in levels
        ),
    )
