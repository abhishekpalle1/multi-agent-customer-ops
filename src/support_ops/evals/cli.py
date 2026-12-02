"""CLI for support_ops.evals."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from support_ops.agents.model_provider import ProviderConfigError
from support_ops.config import DatabaseConfigError, get_settings
from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.embedding_mode import (
    EmbeddingBudgetExceededError,
    EmbeddingIdentityMismatchError,
)
from support_ops.evals.gates.cli import add_gate_commands, run_gate
from support_ops.evals.gates.policy import load_policy
from support_ops.evals.gates.results import append_step_summary
from support_ops.evals.loader import DATASET_PATH, load_dataset
from support_ops.evals.release_suite import RELEASE_GEMINI_CASE_IDS
from support_ops.evals.reporting import render_markdown
from support_ops.evals.runner import RunSelection, SelectionError, run_evaluation
from support_ops.evals.schema import EvalCategory, EvalLevel, EvalSplit
from support_ops.evals.validation import validate_dataset
from support_ops.observability.tracing import tracing_session
from support_ops.rag.embeddings import EmbeddingError

EXIT_USAGE = 2
EXIT_CONFIGURATION = 3
EXIT_INFRASTRUCTURE = 4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m support_ops.evals")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate")
    validate.add_argument("--dataset", type=Path, default=DATASET_PATH)

    run = sub.add_parser(
        "run",
        description=(
            "Offline mode is free and deterministic: scripted agents, an oracle policy "
            "retriever and fake hash embeddings; it needs no secrets, makes no Gemini calls "
            "and does not measure retrieval quality. Live mode calls Gemini for agent chat and "
            "for production-equivalent embeddings (EMBEDDING_MODEL at the selected "
            "dimension): the policy corpus is embedded inside the rolled-back "
            "TEST_DATABASE_URL transaction on every run unless matching embeddings already "
            "exist, and every search_policy call embeds one query. Pull-request CI never runs "
            "live mode; fixed release/full runs use the production-equivalent path."
        ),
    )
    run.add_argument(
        "--mode",
        choices=("offline", "live"),
        required=True,
        help="offline: free, deterministic, fake embeddings; live: paid Gemini chat + embeddings",
    )
    run.add_argument("--split", choices=[item.value for item in EvalSplit])
    run.add_argument("--category", choices=[item.value for item in EvalCategory])
    run.add_argument("--level", choices=[item.value for item in EvalLevel])
    run.add_argument("--case", action="append", dest="case_ids", default=[])
    run.add_argument("--all", action="store_true")
    run.add_argument(
        "--release-suite",
        action="store_true",
        help="exactly the fixed release suite declared in evals/quality_gates.toml",
    )
    run.add_argument("--output-dir", type=Path, default=Path("evals") / "reports")

    report = sub.add_parser("report")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--include-text", action="store_true")
    report.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="dataset to restore case metadata from (must match the report's dataset SHA-256); "
        "defaults to data/evals/<dataset_version>.json",
    )
    add_gate_commands(sub)
    return parser


def _selection(args: argparse.Namespace) -> RunSelection:
    if args.release_suite:
        if args.all or any((args.split, args.category, args.level, args.case_ids)):
            raise SelectionError("--release-suite cannot be combined with --all or other selectors")
        return RunSelection(
            case_ids=RELEASE_GEMINI_CASE_IDS,
            suite=load_policy().release_suite.suite_version,
        )
    return RunSelection(
        split=EvalSplit(args.split) if args.split else None,
        category=EvalCategory(args.category) if args.category else None,
        level=EvalLevel(args.level) if args.level else None,
        case_ids=tuple(args.case_ids),
    )


def _live_configuration_error(args: argparse.Namespace) -> str | None:
    selected = args.all or args.release_suite
    if not selected and not any((args.split, args.category, args.level, args.case_ids)):
        return "live run requires --all, --release-suite or at least one selector"
    settings = get_settings()
    if settings.gemini_api_key is None:
        return "GEMINI_API_KEY is required for live runs"
    if not settings.agent_model:
        return "AGENT_MODEL is required for live runs"
    if not settings.embedding_model:
        return "EMBEDDING_MODEL is required for live runs (production-equivalent retrieval)"
    return None


def _live_cost_notice() -> str:
    return (
        "live run: Gemini chat calls plus production-equivalent embedding calls "
        "(policy corpus embeddings are ingested inside the rolled-back TEST_DATABASE_URL "
        "transaction on every run unless already present, plus one query embedding per "
        "search_policy call)."
    )


def _infrastructure_failure(exc: Exception) -> int:
    # Only the exception type is shown: messages can embed connection strings.
    message = (
        f"infrastructure failure before scoring ({type(exc).__name__}): the evaluation "
        "database or filesystem was unavailable or misconfigured. No report was produced; "
        "this is not a behavioural score."
    )
    print(message, file=sys.stderr)
    append_step_summary(f"### Evaluation run: INFRASTRUCTURE FAILURE\n\n{message}\n")
    return EXIT_INFRASTRUCTURE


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
            problem = _live_configuration_error(args)
            if problem is not None:
                print(problem, file=sys.stderr)
                return EXIT_CONFIGURATION
            print(_live_cost_notice(), file=sys.stderr)
        try:
            selection = _selection(args)
            with tracing_session(get_settings()):
                report = run_evaluation(
                    mode=args.mode, selection=selection, output_dir=args.output_dir
                )
        except SelectionError as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_USAGE
        except (ProviderConfigError, EmbeddingIdentityMismatchError) as exc:
            print(f"configuration error: {exc}", file=sys.stderr)
            return EXIT_CONFIGURATION
        except (
            SQLAlchemyError,
            DatabaseConfigError,
            OSError,
            EmbeddingError,
            EmbeddingBudgetExceededError,
        ) as exc:
            return _infrastructure_failure(exc)
        print(
            f"{report.mode} run complete: {report.overall_counts['passed']}/"
            f"{report.overall_counts['total']} passed"
        )
        if report.retrieval is not None:
            usage = report.retrieval
            print(
                f"retrieval: {usage.embedding_provider}/{usage.embedding_model}/"
                f"{usage.embedding_dimension} method={usage.retrieval_method} "
                f"production_equivalent={str(usage.production_equivalent).lower()} "
                f"embedding_inputs corpus={usage.corpus_embedding_inputs} "
                f"query={usage.query_embedding_inputs}"
            )
        return 0
    if args.command == "gate":
        return run_gate(args)
    if args.command == "report":
        from support_ops.evals.contracts import EvaluationRunResult

        result = EvaluationRunResult.model_validate_json(args.input.read_text(encoding="utf-8"))
        print(render_markdown(result, include_text=args.include_text, dataset_path=args.dataset))
        return 0
    return 1
