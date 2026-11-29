"""CLI for support_ops.evals."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from support_ops.config import get_settings
from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.loader import DATASET_PATH, load_dataset
from support_ops.evals.reporting import render_markdown
from support_ops.evals.runner import RunSelection, run_evaluation
from support_ops.evals.schema import EvalCategory, EvalLevel, EvalSplit
from support_ops.evals.validation import validate_dataset
from support_ops.observability.tracing import tracing_session


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m support_ops.evals")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate")
    validate.add_argument("--dataset", type=Path, default=DATASET_PATH)

    run = sub.add_parser("run")
    run.add_argument("--mode", choices=("offline", "live"), required=True)
    run.add_argument("--split", choices=[item.value for item in EvalSplit])
    run.add_argument("--category", choices=[item.value for item in EvalCategory])
    run.add_argument("--level", choices=[item.value for item in EvalLevel])
    run.add_argument("--case", action="append", dest="case_ids", default=[])
    run.add_argument("--all", action="store_true")
    run.add_argument("--output-dir", type=Path, default=Path("evals") / "reports")

    report = sub.add_parser("report")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--include-text", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        dataset = load_dataset(args.dataset)
        issues = validate_dataset(dataset, load_ground_truth())
        if issues:
            for issue in issues:
                location = issue.case_id or "dataset"
                print(f"{issue.code} [{location}] {issue.detail}", file=sys.stderr)
            return 2
        print(
            f"validated {dataset.metadata.dataset_version}: {len(dataset.cases)} cases "
            "("
            f"{dataset.metadata.split_counts['core']} core / "
            f"{dataset.metadata.split_counts['challenge']} challenge"
            ")"
        )
        return 0
    if args.command == "run":
        if args.mode == "live":
            settings = get_settings()
            if not args.all and not any((args.split, args.category, args.level, args.case_ids)):
                print("live run requires --all or at least one selector", file=sys.stderr)
                return 3
            if settings.gemini_api_key is None:
                print("GEMINI_API_KEY is required for live runs", file=sys.stderr)
                return 3
        selection = RunSelection(
            split=EvalSplit(args.split) if args.split else None,
            category=EvalCategory(args.category) if args.category else None,
            level=EvalLevel(args.level) if args.level else None,
            case_ids=tuple(args.case_ids),
        )
        with tracing_session(get_settings()):
            report = run_evaluation(mode=args.mode, selection=selection, output_dir=args.output_dir)
        print(
            f"{report.mode} run complete: {report.overall_counts['passed']}/"
            f"{report.overall_counts['total']} passed"
        )
        return 0
    if args.command == "report":
        from support_ops.evals.contracts import EvaluationRunResult

        result = EvaluationRunResult.model_validate_json(args.input.read_text(encoding="utf-8"))
        print(render_markdown(result, include_text=args.include_text))
        return 0
    return 1
