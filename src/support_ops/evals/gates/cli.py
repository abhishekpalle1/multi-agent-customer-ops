"""`python -m support_ops.evals gate ...` subcommands (no model calls, no secrets printed)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from support_ops.config import (
    DatabaseConfigError,
    Settings,
    get_settings,
    resolve_test_database_url,
)
from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.contracts import EvaluationRunResult
from support_ops.evals.gates.checks import live_gate, mutation_gate, offline_gate
from support_ops.evals.gates.comparison import (
    BaselineSnapshot,
    compare_snapshots,
    snapshot_from_report,
    write_snapshot,
)
from support_ops.evals.gates.integrity import (
    dataset_checks,
    integrity_gate,
    release_suite_checks,
)
from support_ops.evals.gates.policy import (
    POLICY_PATH,
    BaselineStatus,
    QualityGatePolicy,
    load_policy,
)
from support_ops.evals.gates.results import (
    CheckCategory,
    GateCheck,
    GateResult,
    append_step_summary,
    check,
    render_gate_markdown,
    write_gate_outputs,
)
from support_ops.evals.loader import load_dataset
from support_ops.evals.release_suite import RELEASE_GEMINI_CASE_IDS

DEFAULT_GATE_DIR = Path("evals") / "reports" / "gates"
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_INPUT = 2


class GateInputError(Exception):
    """Evidence file missing, ambiguous or unreadable."""


def add_gate_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    gate = sub.add_parser("gate", help="Phase 9 quality gates (deterministic; no model calls)")
    gate.add_argument("--policy", type=Path, default=POLICY_PATH)
    commands = gate.add_subparsers(dest="gate_command", required=True)

    def with_output(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        parser.add_argument("--output-dir", type=Path, default=DEFAULT_GATE_DIR)
        return parser

    with_output(commands.add_parser("integrity", help="dataset + release-suite integrity"))
    with_output(commands.add_parser("preflight", help="live release configuration, pre-spend"))
    offline = with_output(commands.add_parser("offline", help="200-case offline reference"))
    offline.add_argument("--report", type=Path, required=True)
    live = with_output(commands.add_parser("live", help="fixed live release suite"))
    live.add_argument("--report", type=Path, required=True)
    live.add_argument("--baseline", type=Path)
    mutation = with_output(commands.add_parser("mutation", help="mutation sensitivity JUnit"))
    mutation.add_argument("--junit", type=Path, required=True)
    compare = with_output(commands.add_parser("compare", help="baseline vs candidate"))
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    baseline = commands.add_parser("baseline", help="snapshot a live report as a baseline")
    baseline.add_argument("--report", type=Path, required=True)
    baseline.add_argument("--output", type=Path, required=True)
    show = commands.add_parser("policy", help="print the policy or one dotted field")
    show.add_argument("--field")


def resolve_report(path: Path) -> Path:
    """A report file, or a directory holding exactly one report JSON."""
    if path.is_file():
        return path
    if path.is_dir():
        reports = sorted(path.glob("*.json"))
        if len(reports) == 1:
            return reports[0]
        raise GateInputError(f"expected exactly one report JSON in {path}, found {len(reports)}")
    raise GateInputError(f"report not found: {path}")


def load_report(path: Path) -> EvaluationRunResult:
    resolved = resolve_report(path)
    try:
        return EvaluationRunResult.model_validate_json(resolved.read_text(encoding="utf-8"))
    except (ValidationError, ValueError) as exc:
        raise GateInputError(f"unreadable evaluation report {resolved.name}") from exc


def _load_snapshot_or_report(path: Path, policy: QualityGatePolicy) -> BaselineSnapshot:
    resolved = resolve_report(path)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "snapshot_schema_version" in raw:
        return BaselineSnapshot.model_validate(raw)
    return snapshot_from_report(load_report(resolved), policy)


def _input_failure(
    gate: str, policy: QualityGatePolicy, name: str, category: CheckCategory, detail: str
) -> GateResult:
    return GateResult(
        gate=gate,
        policy_version=policy.policy_version,
        policy_status=policy.status_label,
        checks=(check(name, category, False, expected="present", actual="missing", detail=detail),),
    )


def _emit(result: GateResult, output_dir: Path) -> int:
    write_gate_outputs(result, output_dir)
    markdown = render_gate_markdown(result)
    print(markdown)
    append_step_summary(markdown)
    return EXIT_PASS if result.passed else EXIT_FAIL


def preflight_checks(settings_factory: Callable[[], Settings]) -> list[GateCheck]:
    """Configuration needed before any paid call; never reveals secret values."""
    cfg = CheckCategory.CONFIGURATION
    try:
        settings = settings_factory()
    except ValidationError as exc:
        return [
            check(
                "settings valid",
                cfg,
                False,
                expected="valid environment",
                actual=f"{exc.error_count()} invalid settings",
                detail=", ".join(str(err["loc"][0]) for err in exc.errors() if err["loc"]),
            )
        ]
    key = settings.gemini_api_key
    checks = [
        check(
            "GEMINI_API_KEY present",
            cfg,
            key is not None and bool(key.get_secret_value().strip()),
            expected="set (value never printed)",
            actual="set" if key is not None and key.get_secret_value().strip() else "missing",
        ),
        check(
            "tracing disabled",
            cfg,
            not settings.tracing_enabled,
            expected="TRACING_ENABLED=false",
            actual=f"TRACING_ENABLED={str(settings.tracing_enabled).lower()}",
        ),
    ]
    try:
        resolve_test_database_url(settings)
    except (DatabaseConfigError, ValueError) as exc:
        database_ok, database_state = False, type(exc).__name__
    else:
        database_ok, database_state = True, "ok"
    checks.append(
        check(
            "TEST_DATABASE_URL configured",
            cfg,
            database_ok,
            expected="set and distinct from DATABASE_URL (value never printed)",
            actual=database_state,
        )
    )
    return checks


def preflight_gate(
    policy: QualityGatePolicy, settings_factory: Callable[[], Settings] = get_settings
) -> GateResult:
    checks = preflight_checks(settings_factory)
    try:
        model = settings_factory().agent_model
    except ValidationError:
        model = None
    checks.append(
        check(
            "AGENT_MODEL matches policy",
            CheckCategory.CONFIGURATION,
            model == policy.live_release.agent_model,
            expected=policy.live_release.agent_model,
            actual=model or "(unset)",
        )
    )
    dataset = load_dataset()
    checks += dataset_checks(dataset, policy, load_ground_truth())
    checks += release_suite_checks(dataset, policy, RELEASE_GEMINI_CASE_IDS)
    suite = policy.release_suite
    return GateResult(
        gate="preflight",
        policy_version=policy.policy_version,
        policy_status=policy.status_label,
        facts={
            "agent model": model or "(unset)",
            "release suite": suite.suite_version,
            "expected cases": str(suite.case_count),
            "expected split": ", ".join(
                f"{key.value} {value}" for key, value in suite.split_counts.items()
            ),
            "paid model calls": "only after this preflight passes",
        },
        checks=tuple(checks),
    )


def _policy_field(policy: QualityGatePolicy, field: str | None) -> str:
    value: object = policy.model_dump(mode="json")
    for part in field.split(".") if field else ():
        if not isinstance(value, dict) or part not in value:
            raise GateInputError(f"unknown policy field: {field}")
        value = value[part]
    if isinstance(value, str | int | float | bool):
        return str(value)
    return json.dumps(value, indent=2, sort_keys=True)


def _live(args: argparse.Namespace, policy: QualityGatePolicy) -> GateResult:
    try:
        report = load_report(args.report)
    except GateInputError as exc:
        return _input_failure(
            "live",
            policy,
            "report generated",
            CheckCategory.INFRASTRUCTURE,
            f"{exc}. The run did not complete; this is not a behavioural score.",
        )
    baseline_path: Path | None = args.baseline
    if baseline_path is None and policy.baseline.status is BaselineStatus.ESTABLISHED:
        baseline_path = policy.baseline.snapshot_path()
    baseline = None
    if baseline_path is not None:
        try:
            baseline = _load_snapshot_or_report(baseline_path, policy)
        except (GateInputError, ValidationError, ValueError, OSError):
            return _input_failure(
                "live",
                policy,
                "baseline available",
                CheckCategory.CONFIGURATION,
                f"baseline snapshot unreadable: {baseline_path}",
            )
    return live_gate(
        report,
        policy=policy,
        dataset=load_dataset(),
        suite_ids=RELEASE_GEMINI_CASE_IDS,
        baseline=baseline,
    )


def _compare(args: argparse.Namespace, policy: QualityGatePolicy) -> GateResult:
    baseline = _load_snapshot_or_report(args.baseline, policy)
    candidate = _load_snapshot_or_report(args.candidate, policy)
    comparison = compare_snapshots(
        baseline,
        candidate,
        infrastructure_codes=frozenset(
            code.value for code in policy.zero_tolerance.infrastructure_error_codes
        ),
    )
    limit = policy.live_release.max_case_regressions
    checks = [
        check(
            "baseline compatible",
            CheckCategory.INTEGRITY,
            comparison.compatible,
            expected="same dataset, suite, ruleset, schema and mode",
            actual="compatible" if comparison.compatible else "incompatible",
            detail="; ".join(comparison.incompatibilities),
        )
    ]
    if comparison.compatible:
        checks.append(
            check(
                "case-level regressions",
                CheckCategory.BEHAVIORAL,
                limit is None or len(comparison.regressions) <= limit,
                blocking=not policy.provisional and limit is not None,
                expected=f"<= {limit}" if limit is not None else "reported only",
                actual=len(comparison.regressions),
                detail=", ".join(comparison.regressions),
            )
        )
    return GateResult(
        gate="compare",
        policy_version=policy.policy_version,
        policy_status=policy.status_label,
        report_id=candidate.identity.report_id,
        checks=tuple(checks),
        comparison=comparison,
    )


def _baseline(args: argparse.Namespace, policy: QualityGatePolicy) -> int:
    report = load_report(args.report)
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
    if problems:
        print("refusing baseline snapshot: " + "; ".join(problems))
        return EXIT_INPUT
    snapshot = snapshot_from_report(report, policy)
    write_snapshot(snapshot, args.output)
    passed = sum(case.passed for case in snapshot.cases)
    print(
        f"baseline snapshot {args.output}: {report.report_id} {report.agent_model} "
        f"{passed}/{len(snapshot.cases)} passed (git {report.git_sha})"
    )
    return EXIT_PASS


def run_gate(args: argparse.Namespace) -> int:
    try:
        policy = load_policy(args.policy)
    except (OSError, ValidationError, ValueError) as exc:
        print(f"invalid quality-gate policy {args.policy}: {exc}")
        return EXIT_INPUT
    command = args.gate_command
    try:
        if command == "policy":
            print(_policy_field(policy, args.field))
            return EXIT_PASS
        if command == "baseline":
            return _baseline(args, policy)
        if command == "integrity":
            dataset = load_dataset()
            result = integrity_gate(
                policy=policy,
                dataset=dataset,
                ground_truth=load_ground_truth(),
                suite_ids=RELEASE_GEMINI_CASE_IDS,
            )
        elif command == "preflight":
            result = preflight_gate(policy)
        elif command == "offline":
            try:
                report = load_report(args.report)
            except GateInputError as exc:
                result = _input_failure(
                    "offline", policy, "report generated", CheckCategory.HARNESS, str(exc)
                )
            else:
                result = offline_gate(report, policy=policy, dataset=load_dataset())
        elif command == "live":
            result = _live(args, policy)
        elif command == "mutation":
            try:
                xml = args.junit.read_text(encoding="utf-8")
            except OSError:
                result = _input_failure(
                    "mutation",
                    policy,
                    "mutation JUnit report",
                    CheckCategory.HARNESS,
                    f"JUnit report not found: {args.junit}",
                )
            else:
                result = mutation_gate(xml, policy=policy)
        else:
            result = _compare(args, policy)
    except GateInputError as exc:
        print(f"gate input error: {exc}")
        return EXIT_INPUT
    return _emit(result, args.output_dir)
