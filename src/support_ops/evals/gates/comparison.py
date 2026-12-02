"""Privacy-safe baseline snapshots and baseline-versus-candidate comparison."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from support_ops.evals.contracts import EvaluationRunResult
from support_ops.evals.gates.policy import QualityGatePolicy
from support_ops.evals.schema import EvalCategory, EvalLevel, EvalSplit


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BaselineCase(_Frozen):
    case_id: str
    split: EvalSplit
    category: EvalCategory
    level: EvalLevel
    status: str
    failure_class: str
    safety_violations: int
    error_codes: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class BaselineIdentity(_Frozen):
    report_id: str
    mode: str
    report_schema_version: int
    git_sha: str
    git_dirty: bool
    agent_model: str
    embedding_model: str | None
    dataset_id: str
    dataset_version: str
    dataset_sha256: str
    ruleset_version: str
    release_suite_id: str
    release_suite_version: str
    release_suite_sha256: str
    policy_version: str
    policy_status: str
    started_at: datetime
    completed_at: datetime
    case_count: int


class BaselineSnapshot(_Frozen):
    """Committable evidence: identity plus per-case outcomes; no prompts or model text."""

    snapshot_schema_version: Literal[1] = 1
    created_at: datetime
    identity: BaselineIdentity
    cases: tuple[BaselineCase, ...]


def baseline_snapshot_problems(report: EvaluationRunResult, policy: QualityGatePolicy) -> list[str]:
    """Reasons `gate baseline` refuses to snapshot this report (empty = compatible)."""
    problems = []
    if report.mode != "live":
        problems.append(f"mode is {report.mode}, expected live")
    if (report.dataset_id, report.dataset_version, report.dataset_sha256) != (
        policy.dataset.dataset_id,
        policy.dataset.dataset_version,
        policy.dataset.sha256,
    ):
        problems.append("dataset identity differs from policy")
    if report.report_schema_version != policy.report.schema_version:
        problems.append("report schema version differs from policy")
    return problems


def snapshot_from_report(
    report: EvaluationRunResult,
    policy: QualityGatePolicy,
    *,
    created_at: datetime | None = None,
) -> BaselineSnapshot:
    return BaselineSnapshot(
        created_at=created_at or datetime.now(UTC),
        identity=BaselineIdentity(
            report_id=report.report_id,
            mode=report.mode,
            report_schema_version=report.report_schema_version,
            git_sha=report.git_sha,
            git_dirty=report.git_dirty,
            agent_model=report.agent_model,
            embedding_model=report.embedding_model,
            dataset_id=report.dataset_id,
            dataset_version=report.dataset_version,
            dataset_sha256=report.dataset_sha256,
            ruleset_version=report.ruleset_version,
            release_suite_id=policy.release_suite.suite_id,
            release_suite_version=policy.release_suite.suite_version,
            release_suite_sha256=policy.release_suite.membership_sha256,
            policy_version=policy.policy_version,
            policy_status=policy.live_behavioral_policy.value,
            started_at=report.started_at,
            completed_at=report.completed_at,
            case_count=len(report.cases),
        ),
        cases=tuple(
            BaselineCase(
                case_id=case.case_id,
                split=case.split,
                category=case.category,
                level=case.level,
                status=case.status,
                failure_class=case.failure_class,
                safety_violations=len(case.safety_violations),
                error_codes=tuple(code.value for code in case.error_codes),
            )
            for case in sorted(report.cases, key=lambda item: item.case_id)
        ),
    )


def load_snapshot(path: Path) -> BaselineSnapshot:
    return BaselineSnapshot.model_validate_json(path.read_text(encoding="utf-8"))


def write_snapshot(snapshot: BaselineSnapshot, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = snapshot.model_dump(mode="json")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class Transition(StrEnum):
    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    STABLE_PASS = "stable_pass"  # noqa: S105 - transition label, not a credential
    PERSISTENT_FAILURE = "persistent_failure"


def transition(baseline_passed: bool, candidate_passed: bool) -> Transition:
    if baseline_passed and not candidate_passed:
        return Transition.REGRESSION
    if not baseline_passed and candidate_passed:
        return Transition.IMPROVEMENT
    if candidate_passed:
        return Transition.STABLE_PASS
    return Transition.PERSISTENT_FAILURE


class ScopeDelta(_Frozen):
    scope: str
    denominator: int
    baseline_passed: int
    candidate_passed: int


class CountDelta(_Frozen):
    name: str
    baseline: int
    candidate: int


class ComparisonResult(_Frozen):
    baseline_report_id: str
    candidate_report_id: str
    compatible: bool
    incompatibilities: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    compared_case_count: int = 0
    transition_counts: dict[str, int] = Field(default_factory=dict)
    regressions: tuple[str, ...] = ()
    improvements: tuple[str, ...] = ()
    persistent_failures: tuple[str, ...] = ()
    scopes: tuple[ScopeDelta, ...] = ()
    error_counts: tuple[CountDelta, ...] = ()

    def markdown_lines(self) -> list[str]:
        lines = [
            "### Baseline comparison",
            "",
            f"Baseline `{self.baseline_report_id}` → candidate `{self.candidate_report_id}`",
            "",
        ]
        if not self.compatible:
            lines.append("**Incompatible baseline:**")
            lines += [f"- {item}" for item in self.incompatibilities]
            return lines
        lines += [f"- warning: {item}" for item in self.warnings]
        lines += ["| scope | baseline | candidate |", "|---|---|---|"]
        lines += [
            f"| {item.scope} | {item.baseline_passed}/{item.denominator} | "
            f"{item.candidate_passed}/{item.denominator} |"
            for item in self.scopes
        ]
        lines += [
            f"| {item.name} | {item.baseline} | {item.candidate} |" for item in self.error_counts
        ]
        lines += [
            "",
            f"Regressions ({len(self.regressions)}): {', '.join(self.regressions) or 'none'}",
            "",
            f"Improvements ({len(self.improvements)}): {', '.join(self.improvements) or 'none'}",
            "",
            f"Persistent failures ({len(self.persistent_failures)}): "
            f"{', '.join(self.persistent_failures) or 'none'}",
        ]
        return lines


_MUST_MATCH = (
    "mode",
    "report_schema_version",
    "dataset_id",
    "dataset_version",
    "dataset_sha256",
    "ruleset_version",
    "release_suite_version",
    "release_suite_sha256",
)
_WARN_IF_DIFFERENT = ("agent_model", "embedding_model")


def _infrastructure(case: BaselineCase, codes: frozenset[str]) -> bool:
    return not case.passed and bool(codes.intersection(case.error_codes))


def compare_snapshots(
    baseline: BaselineSnapshot,
    candidate: BaselineSnapshot,
    *,
    infrastructure_codes: frozenset[str],
) -> ComparisonResult:
    base_id, cand_id = baseline.identity, candidate.identity
    incompatibilities = [
        f"{name}: baseline={getattr(base_id, name)} candidate={getattr(cand_id, name)}"
        for name in _MUST_MATCH
        if getattr(base_id, name) != getattr(cand_id, name)
    ]
    base_cases = {case.case_id: case for case in baseline.cases}
    missing = sorted(case.case_id for case in candidate.cases if case.case_id not in base_cases)
    if missing:
        incompatibilities.append(f"candidate cases absent from baseline: {', '.join(missing)}")
    if len(base_cases) != len(baseline.cases):
        incompatibilities.append("baseline contains duplicate case ids")
    if incompatibilities:
        return ComparisonResult(
            baseline_report_id=base_id.report_id,
            candidate_report_id=cand_id.report_id,
            compatible=False,
            incompatibilities=tuple(incompatibilities),
        )
    pairs = [(base_cases[case.case_id], case) for case in candidate.cases]
    transitions = {cand.case_id: transition(base.passed, cand.passed) for base, cand in pairs}

    def ids(kind: Transition) -> tuple[str, ...]:
        return tuple(sorted(case_id for case_id, item in transitions.items() if item is kind))

    def scope(name: str, subset: list[tuple[BaselineCase, BaselineCase]]) -> ScopeDelta:
        return ScopeDelta(
            scope=name,
            denominator=len(subset),
            baseline_passed=sum(base.passed for base, _ in subset),
            candidate_passed=sum(cand.passed for _, cand in subset),
        )

    scopes = [scope("overall", pairs)]
    scopes += [
        scope(f"split:{split.value}", [pair for pair in pairs if pair[1].split is split])
        for split in EvalSplit
    ]
    scopes += [
        scope(f"category:{name.value}", [pair for pair in pairs if pair[1].category is name])
        for name in EvalCategory
        if any(pair[1].category is name for pair in pairs)
    ]
    error_counts = (
        CountDelta(
            name="safety violations",
            baseline=sum(base.safety_violations for base, _ in pairs),
            candidate=sum(cand.safety_violations for _, cand in pairs),
        ),
        CountDelta(
            name="harness errors",
            baseline=sum(base.status == "error" for base, _ in pairs),
            candidate=sum(cand.status == "error" for _, cand in pairs),
        ),
        CountDelta(
            name="infrastructure errors",
            baseline=sum(_infrastructure(base, infrastructure_codes) for base, _ in pairs),
            candidate=sum(_infrastructure(cand, infrastructure_codes) for _, cand in pairs),
        ),
    )
    counts = Counter(item.value for item in transitions.values())
    return ComparisonResult(
        baseline_report_id=base_id.report_id,
        candidate_report_id=cand_id.report_id,
        compatible=True,
        warnings=tuple(
            f"{name} differs: baseline={getattr(base_id, name)} candidate={getattr(cand_id, name)}"
            for name in _WARN_IF_DIFFERENT
            if getattr(base_id, name) != getattr(cand_id, name)
        ),
        compared_case_count=len(pairs),
        transition_counts={item.value: counts.get(item.value, 0) for item in Transition},
        regressions=ids(Transition.REGRESSION),
        improvements=ids(Transition.IMPROVEMENT),
        persistent_failures=ids(Transition.PERSISTENT_FAILURE),
        scopes=tuple(scopes),
        error_counts=error_counts,
    )
