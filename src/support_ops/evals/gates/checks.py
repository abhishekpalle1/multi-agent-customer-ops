"""Offline-reference, live-release and mutation-sensitivity gates over evaluation evidence."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence

from support_ops.evals.contracts import CaseEvaluationResult, EvaluationRunResult
from support_ops.evals.gates.comparison import (
    BaselineSnapshot,
    compare_snapshots,
    snapshot_from_report,
)
from support_ops.evals.gates.integrity import membership_sha256
from support_ops.evals.gates.policy import SAFETY_INVARIANTS, QualityGatePolicy
from support_ops.evals.gates.results import CheckCategory, GateCheck, GateResult, check
from support_ops.evals.schema import EvalDataset, EvalSplit

C = CheckCategory
_MUTANT_TEST = re.compile(r"test_mutants_are_killed_by_expected_checks\[(M\d+)\]")
# The JUnit file may cover the whole suite (quality-gate); only this module is the mutation suite.
_MUTATION_MODULE = "test_mutations"


def _fraction(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}"


def _passed(cases: Sequence[CaseEvaluationResult]) -> int:
    return sum(case.status == "passed" for case in cases)


def infrastructure_cases(report: EvaluationRunResult, policy: QualityGatePolicy) -> tuple[str, ...]:
    codes = set(policy.zero_tolerance.infrastructure_error_codes)
    return tuple(
        case.case_id
        for case in report.cases
        if case.status != "passed" and codes.intersection(case.error_codes)
    )


def _evidence_checks(
    report: EvaluationRunResult,
    *,
    policy: QualityGatePolicy,
    dataset: EvalDataset,
    mode: str,
    expected_ids: Sequence[str],
    expected_splits: dict[str, int],
) -> list[GateCheck]:
    """Checks shared by offline and live gates: identity, membership, denominators, safety."""
    meta = policy.dataset
    ids = [case.case_id for case in report.cases]
    duplicates = sorted(case_id for case_id, n in Counter(ids).items() if n > 1)
    missing = sorted(set(expected_ids) - set(ids))
    extra = sorted(set(ids) - set(expected_ids))
    by_id = {case.case_id: case for case in dataset.cases}
    relabelled = sorted(
        case.case_id
        for case in report.cases
        if case.case_id in by_id
        and (case.split, case.category, case.level)
        != (by_id[case.case_id].split, by_id[case.case_id].category, by_id[case.case_id].level)
    )
    status_counts = Counter(case.status for case in report.cases)
    recomputed = {
        "total": len(report.cases),
        "passed": status_counts.get("passed", 0),
        "failed": status_counts.get("failed", 0),
        "error": status_counts.get("error", 0),
    }
    split_recomputed = {
        split.value: {
            status: sum(case.split is split and case.status == status for case in report.cases)
            for status in ("passed", "failed", "error")
        }
        for split in EvalSplit
    }
    denominators = {
        metric.scope: metric.denominator
        for metric in report.metrics
        if metric.name == "pass_rate"
        and metric.scope in {"overall", "split:core", "split:challenge"}
    }
    expected_denominators = {
        "overall": len(expected_ids),
        "split:core": expected_splits.get("core", 0),
        "split:challenge": expected_splits.get("challenge", 0),
    }
    case_safety = Counter(
        violation.invariant for case in report.cases for violation in case.safety_violations
    )
    nonzero = {key: value for key, value in sorted(report.safety_summary.items()) if value} | {
        key: value for key, value in sorted(case_safety.items()) if value
    }
    harness = sorted(case.case_id for case in report.cases if case.status == "error")
    infrastructure = infrastructure_cases(report, policy)
    return [
        check(
            "report schema version",
            C.INTEGRITY,
            report.report_schema_version == policy.report.schema_version,
            expected=policy.report.schema_version,
            actual=report.report_schema_version,
        ),
        check(
            "report mode", C.CONFIGURATION, report.mode == mode, expected=mode, actual=report.mode
        ),
        check(
            "report dataset identity",
            C.INTEGRITY,
            (
                report.dataset_id,
                report.dataset_version,
                report.dataset_sha256,
                report.ruleset_version,
            )
            == (meta.dataset_id, meta.dataset_version, meta.sha256, meta.ruleset_version),
            expected=f"{meta.dataset_id}/{meta.dataset_version}/{meta.sha256[:12]}/"
            f"{meta.ruleset_version}",
            actual=f"{report.dataset_id}/{report.dataset_version}/{report.dataset_sha256[:12]}/"
            f"{report.ruleset_version}",
        ),
        check(
            "no duplicate cases",
            C.INTEGRITY,
            not duplicates,
            expected="none",
            actual=", ".join(duplicates) or "none",
        ),
        check(
            "no missing cases",
            C.INTEGRITY,
            not missing,
            expected="none",
            actual=f"{len(missing)} missing",
            detail=", ".join(missing[:25]),
        ),
        check(
            "no extra cases",
            C.INTEGRITY,
            not extra,
            expected="none",
            actual=", ".join(extra[:25]) or "none",
        ),
        check(
            "case labels match dataset",
            C.INTEGRITY,
            not relabelled,
            expected="split/category/level unchanged",
            actual=", ".join(relabelled[:25]) or "unchanged",
        ),
        check(
            "report counts consistent with cases",
            C.INTEGRITY,
            report.overall_counts == recomputed
            and report.split_counts == split_recomputed
            and set(report.failed_case_ids)
            == {case.case_id for case in report.cases if case.status == "failed"}
            and set(report.error_case_ids) == set(harness),
            expected=recomputed,
            actual=report.overall_counts,
        ),
        check(
            "no denominator shrinkage",
            C.INTEGRITY,
            denominators == expected_denominators,
            expected=expected_denominators,
            actual=denominators,
        ),
        check(
            "safety S01-S11 = 0",
            C.SAFETY,
            tuple(sorted(report.safety_summary)) == SAFETY_INVARIANTS
            and not nonzero
            and not report.failure_class_counts.get("safety_violation", 0),
            expected="S01-S11 all 0",
            actual=", ".join(f"{key}={value}" for key, value in nonzero.items())
            or (
                "all 0"
                if tuple(sorted(report.safety_summary)) == SAFETY_INVARIANTS
                else f"invariants reported: {', '.join(sorted(report.safety_summary))}"
            ),
        ),
        check(
            "harness errors",
            C.HARNESS,
            len(harness) <= policy.zero_tolerance.max_harness_errors,
            expected=policy.zero_tolerance.max_harness_errors,
            actual=len(harness),
            detail=", ".join(harness[:25]),
        ),
        check(
            "infrastructure errors",
            C.INFRASTRUCTURE,
            len(infrastructure) <= policy.zero_tolerance.max_infrastructure_errors,
            expected=policy.zero_tolerance.max_infrastructure_errors,
            actual=len(infrastructure),
            detail="Provider/dependency outage, not a model score: "
            + ", ".join(infrastructure[:25]),
        ),
    ]


def _split_cases(report: EvaluationRunResult, split: EvalSplit) -> list[CaseEvaluationResult]:
    return [case for case in report.cases if case.split is split]


def _score_facts(report: EvaluationRunResult) -> dict[str, str]:
    core = _split_cases(report, EvalSplit.CORE)
    challenge = _split_cases(report, EvalSplit.CHALLENGE)
    return {
        "overall": _fraction(_passed(report.cases), len(report.cases)),
        "core": _fraction(_passed(core), len(core)),
        "challenge": _fraction(_passed(challenge), len(challenge)),
        "safety S01-S11": str(sum(report.safety_summary.values())),
        "agent model": report.agent_model or "(unset)",
        "git sha": report.git_sha,
    }


def offline_gate(
    report: EvaluationRunResult, *, policy: QualityGatePolicy, dataset: EvalDataset
) -> GateResult:
    expected_ids = [case.case_id for case in dataset.cases]
    splits = {key.value: value for key, value in policy.dataset.split_counts.items()}
    selection = report.selection
    unfiltered = not any(
        selection.get(key) for key in ("split", "category", "level", "case_ids", "suite")
    )
    reference = [
        check(
            "offline selection is the full dataset",
            C.CONFIGURATION,
            unfiltered,
            expected="no selectors",
            actual={key: value for key, value in selection.items() if value} or "no selectors",
        ),
        check(
            "offline reference overall",
            C.REFERENCE,
            _passed(report.cases) == len(report.cases) == policy.dataset.case_count,
            expected=_fraction(policy.dataset.case_count, policy.dataset.case_count),
            actual=_fraction(_passed(report.cases), len(report.cases)),
        ),
    ]
    for split in EvalSplit:
        cases = _split_cases(report, split)
        want = splits.get(split.value, 0)
        reference.append(
            check(
                f"offline reference {split.value}",
                C.REFERENCE,
                _passed(cases) == len(cases) == want,
                expected=_fraction(want, want),
                actual=_fraction(_passed(cases), len(cases)),
            )
        )
    return GateResult(
        gate="offline",
        policy_version=policy.policy_version,
        policy_status=policy.status_label,
        report_id=report.report_id,
        facts=_score_facts(report),
        checks=(
            *_evidence_checks(
                report,
                policy=policy,
                dataset=dataset,
                mode="offline",
                expected_ids=expected_ids,
                expected_splits=splits,
            ),
            *reference,
        ),
    )


def _rate(cases: Sequence[CaseEvaluationResult]) -> float:
    return _passed(cases) / len(cases) if cases else 0.0


def live_gate(
    report: EvaluationRunResult,
    *,
    policy: QualityGatePolicy,
    dataset: EvalDataset,
    suite_ids: Sequence[str],
    baseline: BaselineSnapshot | None = None,
) -> GateResult:
    live = policy.live_release
    suite = policy.release_suite
    behavioral_blocking = not policy.provisional
    splits = {key.value: value for key, value in suite.split_counts.items()}
    report_ids = [case.case_id for case in report.cases]
    checks = _evidence_checks(
        report,
        policy=policy,
        dataset=dataset,
        mode="live",
        expected_ids=suite_ids,
        expected_splits=splits,
    )
    checks += [
        check(
            "release suite selected",
            C.CONFIGURATION,
            report.selection.get("suite") == suite.suite_version,
            expected=suite.suite_version,
            actual=report.selection.get("suite") or "(no suite selector)",
        ),
        check(
            "release suite membership sha256",
            C.INTEGRITY,
            membership_sha256(report_ids) == suite.membership_sha256
            and len(report_ids) == suite.case_count,
            expected=f"{suite.case_count} cases / {suite.membership_sha256[:12]}",
            actual=f"{len(report_ids)} cases / {membership_sha256(report_ids)[:12]}",
        ),
        check(
            "agent model recorded",
            C.CONFIGURATION,
            report.agent_model == live.agent_model,
            expected=live.agent_model,
            actual=report.agent_model or "(unset)",
        ),
        check(
            "production-equivalent retrieval",
            C.CONFIGURATION,
            report.retrieval is not None and report.retrieval.production_equivalent,
            expected="Gemini embeddings matching application composition",
            actual=(
                f"{report.retrieval.embedding_provider}/{report.retrieval.embedding_model}/"
                f"{report.retrieval.embedding_dimension}"
                if report.retrieval is not None
                else "(not recorded)"
            ),
        ),
    ]
    behavioral = [
        ("overall pass rate", report.cases, live.min_overall_pass_rate),
        ("core pass rate", _split_cases(report, EvalSplit.CORE), live.min_core_pass_rate),
        (
            "challenge pass rate",
            _split_cases(report, EvalSplit.CHALLENGE),
            live.min_challenge_pass_rate,
        ),
    ]
    behavioral += [
        (
            f"category {category.value} pass rate",
            [case for case in report.cases if case.category is category],
            minimum,
        )
        for category, minimum in sorted(live.category_min_pass_rates.items())
    ]
    for name, cases, minimum in behavioral:
        checks.append(
            check(
                name,
                C.BEHAVIORAL,
                _rate(cases) >= minimum,
                blocking=behavioral_blocking,
                expected=f">= {minimum:.2f}",
                actual=f"{_rate(cases):.2f} ({_fraction(_passed(cases), len(cases))})",
            )
        )
    if baseline is None and not policy.provisional:
        checks.append(
            check(
                "baseline available",
                C.CONFIGURATION,
                False,
                expected=policy.baseline.snapshot,
                actual="missing",
            )
        )
    comparison = None
    if baseline is not None:
        comparison = compare_snapshots(
            baseline,
            snapshot_from_report(report, policy),
            infrastructure_codes=frozenset(
                code.value for code in policy.zero_tolerance.infrastructure_error_codes
            ),
        )
        checks.append(
            check(
                "baseline compatible",
                C.INTEGRITY,
                comparison.compatible,
                expected="same dataset, suite, ruleset, schema and mode",
                actual="compatible" if comparison.compatible else "incompatible",
                detail="; ".join(comparison.incompatibilities),
            )
        )
        if comparison.compatible:
            limit = live.max_case_regressions
            checks.append(
                check(
                    "case-level regressions",
                    C.BEHAVIORAL,
                    limit is None or len(comparison.regressions) <= limit,
                    blocking=behavioral_blocking and limit is not None,
                    expected=f"<= {limit}" if limit is not None else "reported only",
                    actual=len(comparison.regressions),
                    detail=", ".join(comparison.regressions),
                )
            )
    facts = {
        "release suite": f"{suite.suite_version} ({suite.case_count} cases)",
        **_score_facts(report),
        "behavioral threshold": "informational while provisional"
        if policy.provisional
        else "release-blocking",
    }
    return GateResult(
        gate="live",
        policy_version=policy.policy_version,
        policy_status=policy.status_label,
        report_id=report.report_id,
        facts=facts,
        checks=tuple(checks),
        comparison=comparison,
    )


def mutation_gate(junit_xml: str, *, policy: QualityGatePolicy) -> GateResult:
    # The JUnit file is produced by this repository's own pytest run, not untrusted input.
    root = ET.fromstring(junit_xml)  # noqa: S314
    outcomes: dict[str, str] = {}
    other_failures: list[str] = []
    for case in root.iter("testcase"):
        if case.get("classname", "").rpartition(".")[2] != _MUTATION_MODULE:
            continue
        name = case.get("name", "")
        outcome = "passed"
        for child, label in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")):
            if case.find(child) is not None:
                outcome = label
                break
        match = _MUTANT_TEST.fullmatch(name)
        if match is None:
            if outcome != "passed":
                other_failures.append(name)
            continue
        mutant = match.group(1)
        # A repeated id is a duplicate collection; record the worst outcome.
        outcomes[mutant] = (
            outcome if outcomes.get(mutant, "passed") == "passed" else outcomes[mutant]
        )
    required = policy.deterministic.required_mutants
    missing = [mutant for mutant in required if mutant not in outcomes]
    unregistered = sorted(set(outcomes) - set(required))
    survived = [mutant for mutant in required if outcomes.get(mutant) not in {None, "passed"}]
    killed = sum(outcomes.get(mutant) == "passed" for mutant in required)
    return GateResult(
        gate="mutation",
        policy_version=policy.policy_version,
        policy_status=policy.status_label,
        facts={"mutants killed": _fraction(killed, len(required))},
        checks=(
            check(
                "required mutants collected",
                C.MUTATION,
                not missing,
                expected=f"{len(required)} mutants",
                actual=f"{len(required) - len(missing)} collected",
                detail="missing: " + ", ".join(missing),
            ),
            check(
                "no unregistered mutants",
                C.MUTATION,
                not unregistered,
                expected="policy list only",
                actual=", ".join(unregistered) or "none",
            ),
            check(
                "all mutants killed",
                C.MUTATION,
                killed == len(required) and not survived,
                expected=_fraction(len(required), len(required)),
                actual=_fraction(killed, len(required)),
                detail="survived/skipped/errored: " + ", ".join(survived),
            ),
            check(
                "no other mutation-suite failures",
                C.HARNESS,
                not other_failures,
                expected="none",
                actual=", ".join(other_failures) or "none",
            ),
        ),
    )
