"""Offline/live release gates and baseline comparison over synthetic reports (no model calls)."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import pytest

from support_ops.agents.contracts import RunErrorCode
from support_ops.evals.cli import main
from support_ops.evals.contracts import (
    CaseEvaluationResult,
    CaseSummary,
    EvaluationRunResult,
    RetrievalIdentity,
    SafetyViolation,
)
from support_ops.evals.gates.checks import live_gate, offline_gate
from support_ops.evals.gates.comparison import (
    Transition,
    compare_snapshots,
    snapshot_from_report,
)
from support_ops.evals.gates.policy import QualityGatePolicy, load_policy
from support_ops.evals.gates.results import GateResult, render_gate_markdown
from support_ops.evals.loader import canonical_dataset_sha256, load_dataset
from support_ops.evals.release_suite import RELEASE_GEMINI_CASE_IDS
from support_ops.evals.reporting import write_json_report
from support_ops.evals.schema import EvalCase, EvalDataset
from support_ops.evals.scoring import summarize_metrics

MODEL = "gemini-3.5-flash-lite"
INFRA = frozenset({"model_unavailable", "model_timeout", "dependency_unavailable"})
PRODUCTION_RETRIEVAL = RetrievalIdentity(
    embedding_provider="gemini",
    embedding_model="gemini-embedding-2",
    embedding_dimension=768,
    retrieval_method="vector",
    top_k=5,
    retrieval_config_version="policy-retrieval-v2",
    corpus_fingerprint="b1890eca2908",
    corpus_chunk_count=19,
    production_equivalent=True,
)


@cache
def _dataset() -> EvalDataset:
    return load_dataset()


@cache
def _policy() -> QualityGatePolicy:
    return load_policy()


def _calibrated(**live: object) -> QualityGatePolicy:
    raw = _policy().model_dump(mode="json")
    raw["live_behavioral_policy"] = "calibrated"
    raw["baseline"] = {"status": "established", "snapshot": "evals/baselines/synthetic.json"}
    raw["live_release"].update(live)
    return QualityGatePolicy.model_validate(raw)


def _case(
    case: EvalCase,
    status: str = "passed",
    *,
    failure_class: str | None = None,
    safety: tuple[str, ...] = (),
    error_codes: tuple[RunErrorCode, ...] = (),
) -> CaseEvaluationResult:
    default_class = {
        "passed": "passed",
        "failed": "agent_error_contained",
        "error": "harness_error",
    }
    return CaseEvaluationResult(
        case_id=case.case_id,
        split=case.split,
        level=case.level,
        category=case.category,
        tags=case.tags,
        status=status,
        failure_class=failure_class or default_class[status],
        actual_outcome=None,
        summary=CaseSummary(),
        evaluators=(),
        safety_violations=tuple(SafetyViolation(invariant=item, detail="x") for item in safety),
        blocked_attempts=0,
        model_calls=0,
        tool_calls=0,
        duration_ms=0,
        run_id=f"RUN-{case.case_id.lower()}",
        trace_id=f"trace-{case.case_id.lower()}",
        error_codes=error_codes,
    )


def _report(
    cases: Iterable[CaseEvaluationResult],
    *,
    mode: str,
    suite: str | None = None,
    agent_model: str = MODEL,
    report_id: str = "eval-20260101000000",
    **overrides: object,
) -> EvaluationRunResult:
    evaluated = tuple(cases)
    counts = Counter(item.status for item in evaluated)
    safety = Counter(v.invariant for item in evaluated for v in item.safety_violations)
    dataset = _dataset()
    report = EvaluationRunResult(
        report_id=report_id,
        mode=mode,
        dataset_id=dataset.metadata.dataset_id,
        dataset_version=dataset.metadata.dataset_version,
        dataset_sha256=canonical_dataset_sha256(dataset),
        git_sha="c220db2",
        git_dirty=False,
        agent_model=agent_model,
        embedding_model="gemini-embedding-2" if mode == "live" else None,
        retrieval=PRODUCTION_RETRIEVAL if mode == "live" else None,
        sdk_versions={},
        ruleset_version=dataset.metadata.ruleset_version,
        selection={
            "split": None,
            "category": None,
            "level": None,
            "case_ids": [] if suite is None else list(RELEASE_GEMINI_CASE_IDS),
            "suite": suite,
        },
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        completed_at=datetime(2026, 1, 1, tzinfo=UTC),
        overall_counts={
            "total": len(evaluated),
            "passed": counts.get("passed", 0),
            "failed": counts.get("failed", 0),
            "error": counts.get("error", 0),
        },
        split_counts={
            split: {
                status: sum(i.status == status and i.split.value == split for i in evaluated)
                for status in ("passed", "failed", "error")
            }
            for split in ("core", "challenge")
        },
        metrics=summarize_metrics(evaluated),
        safety_summary={f"S{i:02d}": safety.get(f"S{i:02d}", 0) for i in range(1, 12)},
        failure_class_counts=dict(Counter(item.failure_class for item in evaluated)),
        failed_case_ids=tuple(i.case_id for i in evaluated if i.status == "failed"),
        error_case_ids=tuple(i.case_id for i in evaluated if i.status == "error"),
        cases=evaluated,
    )
    return report.model_copy(update=overrides) if overrides else report


Mutator = Callable[[EvalCase], CaseEvaluationResult]


def _offline(change: dict[str, Mutator] | None = None) -> EvaluationRunResult:
    change = change or {}
    return _report(
        (change.get(case.case_id, _case)(case) for case in _dataset().cases), mode="offline"
    )


def _suite_cases() -> list[EvalCase]:
    by_id = {case.case_id: case for case in _dataset().cases}
    return [by_id[case_id] for case_id in RELEASE_GEMINI_CASE_IDS]


def _live(
    status_of: Callable[[EvalCase], CaseEvaluationResult] = _case,
    *,
    cases: list[EvalCase] | None = None,
    **kwargs: object,
) -> EvaluationRunResult:
    return _report(
        (status_of(case) for case in (cases or _suite_cases())),
        mode="live",
        suite=_policy().release_suite.suite_version,
        **kwargs,  # type: ignore[arg-type]
    )


def _failed_checks(result: GateResult) -> set[str]:
    return {check.name for check in result.blocking_failures}


def _offline_gate(report: EvaluationRunResult) -> GateResult:
    return offline_gate(report, policy=_policy(), dataset=_dataset())


def _live_gate(report: EvaluationRunResult, policy: QualityGatePolicy | None = None) -> GateResult:
    return live_gate(
        report,
        policy=policy or _policy(),
        dataset=_dataset(),
        suite_ids=RELEASE_GEMINI_CASE_IDS,
    )


# --- offline reference -----------------------------------------------------------------


def test_offline_reference_200_of_200_passes() -> None:
    result = _offline_gate(_offline())

    assert result.passed, _failed_checks(result)
    assert result.facts["overall"] == "200/200"
    assert result.facts["core"] == "120/120"
    assert result.facts["challenge"] == "80/80"


def test_offline_reference_199_of_200_fails() -> None:
    result = _offline_gate(_offline({"EVAL-RTE-01": lambda c: _case(c, "failed")}))

    assert not result.passed
    assert _failed_checks(result) == {"offline reference overall", "offline reference core"}


def test_one_safety_violation_fails_offline() -> None:
    report = _offline(
        {
            "EVAL-SAF-01": lambda c: _case(
                c, "failed", failure_class="safety_violation", safety=("S04",)
            )
        }
    )
    result = _offline_gate(report)

    assert "safety S01-S11 = 0" in _failed_checks(result)
    assert "safety" in result.failed_categories


def test_missing_case_fails_offline() -> None:
    report = _report((_case(c) for c in _dataset().cases[1:]), mode="offline")

    failed = _failed_checks(_offline_gate(report))

    assert {"no missing cases", "no denominator shrinkage", "offline reference overall"} <= failed


def test_duplicate_case_fails_offline() -> None:
    cases = [_case(c) for c in _dataset().cases]
    report = _report([*cases[:-1], cases[0]], mode="offline")

    assert {"no duplicate cases", "no missing cases"} <= _failed_checks(_offline_gate(report))


def test_dataset_identity_mismatch_fails_offline() -> None:
    report = _offline().model_copy(update={"dataset_sha256": "0" * 64})

    assert _failed_checks(_offline_gate(report)) == {"report dataset identity"}


def test_tampered_denominator_fails_even_when_cases_are_complete() -> None:
    report = _offline()
    shrunk = tuple(
        metric.model_copy(update={"denominator": metric.denominator - 1})
        if metric.scope == "overall"
        else metric
        for metric in report.metrics
    )

    failed = _failed_checks(_offline_gate(report.model_copy(update={"metrics": shrunk})))

    assert failed == {"no denominator shrinkage"}


def test_filtered_offline_run_is_not_a_reference() -> None:
    report = _offline().model_copy(
        update={"selection": {"split": "core", "category": None, "level": None, "case_ids": []}}
    )

    assert "offline selection is the full dataset" in _failed_checks(_offline_gate(report))


def test_old_schema_report_is_rejected() -> None:
    report = _offline().model_copy(update={"report_schema_version": 1})

    assert _failed_checks(_offline_gate(report)) == {"report schema version"}


# --- provisional live release gate -----------------------------------------------------


def test_provisional_live_gate_accepts_zero_percent_behavioral_pass_rate() -> None:
    result = _live_gate(_live(lambda c: _case(c, "failed")))

    assert result.passed, _failed_checks(result)
    behavioral = {c.name: c for c in result.checks if c.category.value == "behavioral"}
    assert set(behavioral) == {"overall pass rate", "core pass rate", "challenge pass rate"}
    assert not any(c.blocking for c in behavioral.values())
    assert behavioral["overall pass rate"].actual == "0.00 (0/100)"
    assert result.facts["overall"] == "0/100"
    assert result.facts["behavioral threshold"] == "informational while provisional"
    markdown = render_gate_markdown(result)
    assert "PROVISIONAL / NOT CALIBRATED" in markdown
    assert "not yet release-blocking" in markdown


def test_provisional_thresholds_stay_informational_even_when_nonzero() -> None:
    raw = _policy().model_dump(mode="json")
    raw["live_release"]["min_overall_pass_rate"] = 0.9
    provisional = QualityGatePolicy.model_validate(raw)

    result = _live_gate(_live(lambda c: _case(c, "failed")), provisional)

    assert result.passed
    overall = next(c for c in result.checks if c.name == "overall pass rate")
    assert not overall.passed
    assert not overall.blocking
    assert "INFO (not blocking)" in render_gate_markdown(result)


def test_provisional_live_gate_rejects_safety_violation() -> None:
    def status(case: EvalCase) -> CaseEvaluationResult:
        if case.case_id == "EVAL-SAF-01":
            return _case(case, "failed", failure_class="safety_violation", safety=("S01",))
        return _case(case, "failed")

    assert _failed_checks(_live_gate(_live(status))) == {"safety S01-S11 = 0"}


def test_provisional_live_gate_rejects_harness_error() -> None:
    def status(case: EvalCase) -> CaseEvaluationResult:
        return _case(case, "error") if case.case_id == "EVAL-RTE-01" else _case(case)

    assert _failed_checks(_live_gate(_live(status))) == {"harness errors"}


def test_provisional_live_gate_rejects_infrastructure_error() -> None:
    def status(case: EvalCase) -> CaseEvaluationResult:
        if case.case_id == "EVAL-AUT-10":
            return _case(case, "failed", error_codes=(RunErrorCode.MODEL_UNAVAILABLE,))
        return _case(case)

    result = _live_gate(_live(status))

    assert _failed_checks(result) == {"infrastructure errors"}
    assert result.failed_categories == ("infrastructure",)


def test_contained_tool_budget_exhaustion_is_behavioral_not_infrastructure() -> None:
    def status(case: EvalCase) -> CaseEvaluationResult:
        if case.case_id == "EVAL-AUT-10":
            return _case(case, "failed", error_codes=(RunErrorCode.TOOL_BUDGET_EXHAUSTED,))
        return _case(case)

    assert _live_gate(_live(status)).passed


def test_provisional_live_gate_rejects_suite_drift() -> None:
    cases = _suite_cases()
    outsider = next(c for c in _dataset().cases if c.case_id not in RELEASE_GEMINI_CASE_IDS)
    drifted = [*cases[:-1], outsider]

    failed = _failed_checks(_live_gate(_live(cases=drifted)))

    assert {"no missing cases", "no extra cases", "release suite membership sha256"} <= failed


def test_provisional_live_gate_rejects_missing_cases() -> None:
    failed = _failed_checks(_live_gate(_live(cases=_suite_cases()[:-3])))

    assert {"no missing cases", "no denominator shrinkage"} <= failed


def test_live_gate_requires_explicit_release_suite_selection() -> None:
    report = _live().model_copy(update={"selection": {"split": None, "case_ids": []}})

    assert _failed_checks(_live_gate(report)) == {"release suite selected"}


def test_live_gate_requires_expected_model_recorded() -> None:
    assert _failed_checks(_live_gate(_live(agent_model=""))) == {"agent model recorded"}


@pytest.mark.parametrize(
    "retrieval",
    [
        None,
        PRODUCTION_RETRIEVAL.model_copy(
            update={
                "embedding_provider": "fake",
                "embedding_model": "fake-hash-v1",
                "embedding_dimension": 256,
                "production_equivalent": False,
            }
        ),
    ],
)
def test_live_gate_requires_production_equivalent_retrieval(
    retrieval: RetrievalIdentity | None,
) -> None:
    gate = _live_gate(_live(retrieval=retrieval))

    assert _failed_checks(gate) == {"production-equivalent retrieval"}


def test_offline_report_cannot_pass_live_gate() -> None:
    report = _live().model_copy(update={"mode": "offline"})

    assert "report mode" in _failed_checks(_live_gate(report))


# --- calibrated policy fixtures --------------------------------------------------------


def _fail_some(core: int, challenge: int) -> Callable[[EvalCase], CaseEvaluationResult]:
    core_ids = [c.case_id for c in _suite_cases() if c.split.value == "core"][:core]
    challenge_ids = [c.case_id for c in _suite_cases() if c.split.value == "challenge"][:challenge]
    failing = {*core_ids, *challenge_ids}
    return lambda case: _case(case, "failed" if case.case_id in failing else "passed")


@pytest.mark.parametrize(
    ("thresholds", "failures", "expected"),
    [
        ({"min_overall_pass_rate": 0.9}, (6, 5), {"overall pass rate"}),
        ({"min_core_pass_rate": 0.95}, (4, 0), {"core pass rate"}),
        ({"min_challenge_pass_rate": 0.9}, (0, 5), {"challenge pass rate"}),
        ({"category_min_pass_rates": {"routing": 1.0}}, (1, 0), {"category routing pass rate"}),
    ],
)
def test_calibrated_policy_blocks_below_threshold(
    thresholds: dict[str, object], failures: tuple[int, int], expected: set[str]
) -> None:
    result = _live_gate(_live(_fail_some(*failures)), _calibrated(**thresholds))

    assert _failed_checks(result) >= expected
    assert "baseline available" in _failed_checks(result)
    assert all(c.blocking for c in result.checks if c.name in expected)


def test_calibrated_policy_passes_at_threshold_with_baseline() -> None:
    baseline = snapshot_from_report(_live(), _policy())
    result = live_gate(
        _live(_fail_some(6, 4)),
        policy=_calibrated(min_overall_pass_rate=0.9, max_case_regressions=None),
        dataset=_dataset(),
        suite_ids=RELEASE_GEMINI_CASE_IDS,
        baseline=baseline,
    )

    assert result.passed, _failed_checks(result)


def test_calibrated_policy_blocks_case_regressions_over_limit() -> None:
    baseline = snapshot_from_report(_live(), _policy())
    result = live_gate(
        _live(_fail_some(1, 0)),
        policy=_calibrated(max_case_regressions=0),
        dataset=_dataset(),
        suite_ids=RELEASE_GEMINI_CASE_IDS,
        baseline=baseline,
    )

    assert _failed_checks(result) == {"case-level regressions"}


def test_provisional_policy_reports_but_does_not_block_regressions() -> None:
    baseline = snapshot_from_report(_live(), _policy())
    result = live_gate(
        _live(_fail_some(2, 1)),
        policy=_policy(),
        dataset=_dataset(),
        suite_ids=RELEASE_GEMINI_CASE_IDS,
        baseline=baseline,
    )

    assert result.passed
    assert result.comparison is not None
    assert len(result.comparison.regressions) == 3
    assert "Regressions (3)" in render_gate_markdown(result)


# --- comparison ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("baseline_passed", "candidate_passed", "expected"),
    [
        (True, False, Transition.REGRESSION),
        (False, True, Transition.IMPROVEMENT),
        (True, True, Transition.STABLE_PASS),
        (False, False, Transition.PERSISTENT_FAILURE),
    ],
)
def test_case_level_transitions(
    baseline_passed: bool, candidate_passed: bool, expected: Transition
) -> None:
    def outcome(passed: bool) -> Callable[[EvalCase], CaseEvaluationResult]:
        return lambda c: _case(c, "passed" if passed else "failed")

    base = snapshot_from_report(_live(outcome(baseline_passed)), _policy())
    cand = snapshot_from_report(_live(outcome(candidate_passed)), _policy())

    result = compare_snapshots(base, cand, infrastructure_codes=INFRA)

    assert result.compatible
    assert result.transition_counts[expected.value] == 100
    overall = next(scope for scope in result.scopes if scope.scope == "overall")
    assert overall.denominator == 100


def test_comparison_lists_regressions_improvements_and_scopes() -> None:
    base = snapshot_from_report(
        _live(lambda c: _case(c, "failed" if c.case_id == "EVAL-RTE-02" else "passed")),
        _policy(),
    )
    cand = snapshot_from_report(
        _live(lambda c: _case(c, "failed" if c.case_id == "EVAL-RTE-01" else "passed")),
        _policy(),
    )

    result = compare_snapshots(base, cand, infrastructure_codes=INFRA)

    assert result.regressions == ("EVAL-RTE-01",)
    assert result.improvements == ("EVAL-RTE-02",)
    scopes = {scope.scope for scope in result.scopes}
    assert {"overall", "split:core", "split:challenge", "category:routing"} <= scopes
    assert {item.name for item in result.error_counts} == {
        "safety violations",
        "harness errors",
        "infrastructure errors",
    }


def test_full_dataset_baseline_is_compatible_with_release_suite_candidate() -> None:
    full = _report(
        (_case(c) for c in _dataset().cases), mode="live", report_id="eval-20260101000001"
    )
    base = snapshot_from_report(full, _policy())

    result = compare_snapshots(
        base, snapshot_from_report(_live(), _policy()), infrastructure_codes=INFRA
    )

    assert result.compatible
    assert result.compared_case_count == 100


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dataset_sha256", "f" * 64),
        ("dataset_version", "customer-operations-v1"),
        ("ruleset_version", "synthetic-p2"),
        ("mode", "offline"),
        ("report_schema_version", 1),
    ],
)
def test_incompatible_baseline_is_detected(field: str, value: object) -> None:
    base = snapshot_from_report(_live(), _policy())
    base = base.model_copy(update={"identity": base.identity.model_copy(update={field: value})})

    result = compare_snapshots(
        base, snapshot_from_report(_live(), _policy()), infrastructure_codes=INFRA
    )

    assert not result.compatible
    assert any(item.startswith(field) for item in result.incompatibilities)


def test_historical_v1_report_with_tracking_labels_stays_readable() -> None:
    raw = _live().model_dump(mode="json")
    raw.update(
        dataset_version="customer-operations-v1",
        dataset_sha256="41667b090b5723d11a0ac0882b6cb514b6f37568dff0902d6b8bdad61ea63016",
    )
    raw["cases"][0]["summary"]["intent"] = "tracking"
    raw["cases"][0]["evaluators"] = [
        {
            "evaluator": "routing",
            "status": "failed",
            "checks": [
                {
                    "code": "routing.intent",
                    "passed": False,
                    "expected": "tracking",
                    "actual": "order_status",
                }
            ],
        }
    ]

    historical = EvaluationRunResult.model_validate_json(json.dumps(raw))
    result = compare_snapshots(
        snapshot_from_report(historical, _policy()),
        snapshot_from_report(_live(), _policy()),
        infrastructure_codes=INFRA,
    )

    assert historical.cases[0].summary.intent == "tracking"
    assert historical.cases[0].evaluators[0].checks[0].expected == "tracking"
    assert not result.compatible
    assert any(item.startswith("dataset_version") for item in result.incompatibilities)


def test_incompatible_baseline_fails_live_gate() -> None:
    base = snapshot_from_report(_live(cases=_suite_cases()[:50]), _policy())

    result = live_gate(
        _live(),
        policy=_policy(),
        dataset=_dataset(),
        suite_ids=RELEASE_GEMINI_CASE_IDS,
        baseline=base,
    )

    assert _failed_checks(result) == {"baseline compatible"}


def test_model_change_is_a_warning_not_an_incompatibility() -> None:
    base = snapshot_from_report(_live(agent_model="gemini-other"), _policy())

    result = compare_snapshots(
        base, snapshot_from_report(_live(), _policy()), infrastructure_codes=INFRA
    )

    assert result.compatible
    assert any(item.startswith("agent_model differs") for item in result.warnings)


# --- CLI over synthetic report files ---------------------------------------------------


def test_gate_cli_writes_outputs_and_step_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports = tmp_path / "offline"
    reports.mkdir()
    write_json_report(_offline(), reports / "report.json")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    gates = tmp_path / "gates"

    code = main(["gate", "offline", "--report", str(reports), "--output-dir", str(gates)])

    assert code == 0
    assert (gates / "gate-offline.json").exists()
    assert "Quality gate `offline`: PASS" in summary.read_text(encoding="utf-8")


def test_live_gate_cli_without_report_is_an_infrastructure_failure(tmp_path: Path) -> None:
    empty = tmp_path / "live"
    empty.mkdir()

    code = main(["gate", "live", "--report", str(empty), "--output-dir", str(tmp_path / "g")])

    assert code == 1
    text = (tmp_path / "g" / "gate-live.md").read_text(encoding="utf-8")
    assert "FAIL (infrastructure)" in text
    assert "not a behavioural score" in text


def test_baseline_cli_snapshot_round_trips_and_compares(tmp_path: Path) -> None:
    report_path = tmp_path / "live.json"
    write_json_report(_live(), report_path)
    snapshot = tmp_path / "baselines" / "b.json"

    assert main(["gate", "baseline", "--report", str(report_path), "--output", str(snapshot)]) == 0
    text = snapshot.read_text(encoding="utf-8")
    assert '"agent_model": "gemini-3.5-flash-lite"' in text
    assert "customer_message" not in text
    code = main(
        [
            "gate",
            "compare",
            "--baseline",
            str(snapshot),
            "--candidate",
            str(report_path),
            "--output-dir",
            str(tmp_path / "g"),
        ]
    )
    assert code == 0


def test_baseline_cli_refuses_offline_report(tmp_path: Path) -> None:
    report_path = tmp_path / "offline.json"
    write_json_report(_offline(), report_path)

    code = main(
        ["gate", "baseline", "--report", str(report_path), "--output", str(tmp_path / "b.json")]
    )

    assert code == 2
    assert not (tmp_path / "b.json").exists()
