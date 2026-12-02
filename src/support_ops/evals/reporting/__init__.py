"""JSON (machine-readable source) and Markdown (human diagnostic view) evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path

from support_ops.evals.contracts import EvaluationRunResult
from support_ops.evals.reporting.context import (
    DatasetJoin,
    JoinStatus,
    ReportContext,
    resolve_report_context,
)
from support_ops.evals.reporting.markdown import render
from support_ops.evals.schema import EvalDataset

__all__ = [
    "DatasetJoin",
    "JoinStatus",
    "ReportContext",
    "render_markdown",
    "resolve_report_context",
    "write_json_report",
    "write_markdown_report",
]


def write_json_report(result: EvaluationRunResult, path: Path) -> None:
    path.write_text(
        json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def render_markdown(
    result: EvaluationRunResult,
    *,
    include_text: bool = False,
    context: ReportContext | None = None,
    dataset_path: Path | None = None,
) -> str:
    # The report stores no model/customer-facing text, so include_text has nothing to add; it
    # stays accepted for CLI compatibility.
    _ = include_text
    resolved = context or resolve_report_context(result, dataset_path=dataset_path)
    return render(result, resolved)


def write_markdown_report(
    result: EvaluationRunResult, path: Path, *, dataset: EvalDataset | None = None
) -> None:
    context = resolve_report_context(result, dataset=dataset)
    path.write_text(render(result, context), encoding="utf-8")
