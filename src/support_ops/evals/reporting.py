"""JSON/Markdown report rendering."""

from __future__ import annotations

import json
from pathlib import Path

from support_ops.evals.contracts import EvaluationRunResult


def write_json_report(result: EvaluationRunResult, path: Path) -> None:
    path.write_text(
        json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def render_markdown(result: EvaluationRunResult, *, include_text: bool = False) -> str:
    _ = include_text
    core_counts = result.split_counts.get("core", {})
    challenge_counts = result.split_counts.get("challenge", {})
    core = core_counts.get("passed", 0)
    challenge = challenge_counts.get("passed", 0)
    core_total = core + core_counts.get("failed", 0) + core_counts.get("error", 0)
    challenge_total = (
        challenge + challenge_counts.get("failed", 0) + challenge_counts.get("error", 0)
    )
    total_passed = result.overall_counts.get("passed", 0)
    total_cases = result.overall_counts.get("total", 0)
    lines = [
        f"# Evaluation report {result.report_id}",
        "",
        (
            f"Core {core}/{core_total} · Challenge {challenge}/{challenge_total} · "
            f"Overall {total_passed}/{total_cases}"
        ),
        "",
        "## Failed cases",
        "",
        "| case | split | failed evaluators | expected → actual | class |",
        "|---|---|---|---|---|",
    ]
    for case in result.cases:
        if case.status == "passed":
            continue
        failed_evaluators = ",".join(
            evaluator.evaluator for evaluator in case.evaluators if evaluator.status == "fail"
        )
        checks = []
        for evaluator in case.evaluators:
            for check in evaluator.checks:
                if not check.passed:
                    checks.append(f"{check.code}: {check.expected} → {check.actual}")
        lines.append(
            f"| {case.case_id} | {case.split.value} | {failed_evaluators or '-'} | "
            f"{'; '.join(checks[:3]) or '-'} | {case.failure_class} |"
        )
    return "\n".join(lines) + "\n"


def write_markdown_report(result: EvaluationRunResult, path: Path) -> None:
    path.write_text(render_markdown(result), encoding="utf-8")
