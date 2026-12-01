"""Gate check/result contracts and privacy-safe JSON/Markdown/step-summary rendering."""

from __future__ import annotations

import json
import os
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from support_ops.evals.gates.comparison import ComparisonResult

PROVISIONAL_NOTICE = (
    "Live behavioral thresholds are PROVISIONAL / NOT CALIBRATED. "
    "Behavioral pass rate is recorded but is not yet release-blocking. "
    "Safety, suite integrity, harness integrity and infrastructure remain release-blocking."
)


class CheckCategory(StrEnum):
    CONFIGURATION = "configuration"
    INTEGRITY = "integrity"
    REFERENCE = "reference"
    SAFETY = "safety"
    MUTATION = "mutation"
    HARNESS = "harness"
    INFRASTRUCTURE = "infrastructure"
    BEHAVIORAL = "behavioral"


class GateCheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    category: CheckCategory
    passed: bool
    blocking: bool = True
    expected: str = ""
    actual: str = ""
    detail: str = ""


class GateResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    gate: str
    policy_version: str
    policy_status: str
    report_id: str | None = None
    facts: dict[str, str] = Field(default_factory=dict)
    checks: tuple[GateCheck, ...]
    comparison: ComparisonResult | None = None

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks if check.blocking)

    @property
    def blocking_failures(self) -> tuple[GateCheck, ...]:
        return tuple(check for check in self.checks if check.blocking and not check.passed)

    @property
    def failed_categories(self) -> tuple[str, ...]:
        return tuple(sorted({check.category.value for check in self.blocking_failures}))


def check(
    name: str,
    category: CheckCategory,
    passed: bool,
    *,
    expected: object = "",
    actual: object = "",
    detail: str = "",
    blocking: bool = True,
) -> GateCheck:
    return GateCheck(
        name=name,
        category=category,
        passed=passed,
        blocking=blocking,
        expected=str(expected),
        actual=str(actual),
        detail=detail,
    )


def _verdict(result: GateResult) -> str:
    if result.passed:
        return "PASS"
    return f"FAIL ({', '.join(result.failed_categories)})"


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _outcome(item: GateCheck) -> str:
    if item.passed:
        return "PASS"
    return "FAIL" if item.blocking else "INFO (not blocking)"


def render_gate_markdown(result: GateResult) -> str:
    lines = [
        f"## Quality gate `{result.gate}`: {_verdict(result)}",
        "",
        f"**Policy** {result.policy_version} — live behavioral policy **{result.policy_status}**",
        "",
    ]
    if result.policy_status != "CALIBRATED" and result.gate in {"live", "preflight", "compare"}:
        lines += [f"> {PROVISIONAL_NOTICE}", ""]
    if result.report_id:
        lines += [f"Report `{result.report_id}`", ""]
    if result.facts:
        lines += ["| fact | value |", "|---|---|"]
        lines += [f"| {_cell(key)} | {_cell(value)} |" for key, value in result.facts.items()]
        lines.append("")
    lines += ["| check | category | result | expected | actual |", "|---|---|---|---|---|"]
    for item in result.checks:
        lines.append(
            f"| {_cell(item.name)} | {item.category.value} | {_outcome(item)} | "
            f"{_cell(item.expected)} | {_cell(item.actual)} |"
        )
    details = [item for item in result.checks if not item.passed and item.detail]
    if details:
        lines += ["", "### Failure detail", ""]
        lines += [f"- **{item.name}**: {_cell(item.detail)}" for item in details]
    if result.comparison is not None:
        lines += ["", *result.comparison.markdown_lines()]
    return "\n".join(lines) + "\n"


def write_gate_outputs(result: GateResult, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"gate-{result.gate}.json"
    md_path = output_dir / f"gate-{result.gate}.md"
    payload = result.model_dump(mode="json")
    payload["passed"] = result.passed
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_gate_markdown(result), encoding="utf-8")
    return json_path, md_path


def append_step_summary(markdown: str) -> None:
    """Append to the GitHub Actions job summary when running under Actions."""
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if not target:
        return
    with Path(target).open("a", encoding="utf-8") as handle:
        handle.write(markdown + "\n")
