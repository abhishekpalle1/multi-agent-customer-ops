"""Human diagnostic Markdown view of an evaluation report.

The JSON report is the machine-readable source of truth; this view only re-presents it, joined
to the matching dataset (verified by canonical SHA-256) for customer messages and expectations.
It never renders prompts, model text, raw tool arguments/results or the authenticated customer
identity.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType

from support_ops.agents.contracts import RunErrorCode
from support_ops.evals.contracts import (
    CaseEvaluationResult,
    CheckResult,
    EvaluationRunResult,
    SafetyViolation,
)
from support_ops.evals.evaluators.definitions import (
    CHECK_DEFINITIONS,
    CHECKS_BY_CODE,
    DIAGNOSTIC_AREA_LABELS,
    EVAL_LEVEL_SCOPES,
    GROUNDING_MISSING_REQUIRED,
    GROUNDING_UNSUPPORTED,
    ROUTING_FLAG_FIELDS,
    ROUTING_FLAGS,
    RUN_ERROR_DESCRIPTIONS,
    SAFETY_BY_CODE,
    SAFETY_INVARIANT_DEFINITIONS,
    CheckDefinition,
)
from support_ops.evals.gates.checks import infrastructure_cases
from support_ops.evals.gates.comparison import baseline_snapshot_problems
from support_ops.evals.reporting.analysis import (
    HIGH_LEVELS,
    HIGH_SHARE,
    LEGACY_EVIDENCE_NOTE,
    MEDIUM_LEVELS,
    MEDIUM_SHARE,
    PriorityTier,
    StatusCounts,
    area_label,
    check_failures,
    counts_by,
    cross_level_failures,
    diagnostic_priorities,
    diagnostic_summary,
    error_code_usage,
    failed_checks,
    failed_codes,
    has_evidence_separation,
    invariant_label,
    mutation_assessment,
    ordered,
    ran_policy,
    routing_flag_decomposition,
    selected_rule_evidence,
    status_counts,
    total_violations,
)
from support_ops.evals.reporting.context import JoinStatus, ReportContext
from support_ops.evals.reporting.evidence import (
    EvidenceAvailability,
    GroundingRow,
    RetrievalRow,
    policy_grounding,
    retrieval_quality,
)
from support_ops.evals.reporting.text import (
    DETAIL_TEXT_LIMIT,
    EXAMPLE_CASES_LIMIT,
    INDEX_MESSAGE_LIMIT,
    PASSED_MESSAGE_LIMIT,
    TRAJECTORY_LIMIT,
    anchor,
    case_link,
    code,
    code_list,
    escape,
    percent,
    rich_text,
    text_cell,
    value_code,
)
from support_ops.evals.schema import (
    ArgumentExpectation,
    CaseSetup,
    EvalCase,
    EvalCategory,
    EvalLevel,
    EvalSplit,
    ToolRequirement,
)
from support_ops.evals.scoring import FAILURE_CLASS_DESCRIPTIONS

NOT_AVAILABLE = "not available"
TOP_CHECKS_PER_LEVEL = 5
PRIMARY_FAILURES_SHOWN = 3
FLAG_PATTERN_CASES_LIMIT = 20

_CHECK_REF = "evaluation-check-reference"
_ERROR_REF = "runtime-error-reference"
_SAFETY_REF = "safety-invariant-reference"
_CLASS_REF = "failure-class-reference"


def _heading(level: int, title: str, anchor_id: str | None = None) -> list[str]:
    lines = [f'<a id="{anchor_id}"></a>', ""] if anchor_id else []
    return [*lines, f"{'#' * level} {title}", ""]


def _purpose(question: str, *notes: str) -> list[str]:
    """Blockquote explaining what a section answers and how to interpret it."""
    lines = [f"> **Question answered:** {question}"]
    for note in notes:
        lines.extend([">", f"> {note}"])
    return [*lines, ""]


def _notes(*items: str) -> list[str]:
    return ["**Reading these counts**", "", *(f"- {item}" for item in items), ""]


def _table(header: Sequence[str], rows: Iterable[Sequence[str]], align: str) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---:" if flag == "r" else "---" for flag in align) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return [*lines, ""]


def _counts_row(label: str, counts: StatusCounts) -> list[str]:
    return [
        label,
        str(counts.passed),
        str(counts.failed),
        str(counts.error),
        str(counts.total),
        percent(counts.passed, counts.total),
    ]


def _case_links(case_ids: Sequence[str], detailed: set[str]) -> str:
    shown = [
        case_link(case_id) if case_id in detailed else escape(case_id)
        for case_id in case_ids[:EXAMPLE_CASES_LIMIT]
    ]
    more = len(case_ids) - len(shown)
    return ", ".join(shown) + (f" (+{more} more)" if more > 0 else "") if shown else "—"


def _selection_text(result: EvaluationRunResult) -> str:
    parts = []
    for key in ("split", "category", "level", "suite"):
        value = result.selection.get(key)
        if value:
            parts.append(f"{key}={value}")
    case_ids = result.selection.get("case_ids")
    if isinstance(case_ids, list | tuple) and case_ids:
        parts.append(f"case_ids={len(case_ids)} listed")
    return ", ".join(parts) if parts else "full dataset (no filter)"


def _full_selection(result: EvaluationRunResult, context: ReportContext) -> bool:
    filters = any(
        bool(result.selection.get(key))
        for key in ("split", "category", "level", "suite", "case_ids")
    )
    expected = context.policy.dataset.case_count if context.policy is not None else None
    return not filters and (expected is None or len(result.cases) == expected)


def _formal_baseline_problems(result: EvaluationRunResult, context: ReportContext) -> list[str]:
    problems = []
    if context.policy is not None:
        problems.extend(baseline_snapshot_problems(result, context.policy))
    if result.git_sha == "unknown":
        problems.append("`git_sha = unknown` (provenance unknown)")
    if result.git_dirty:
        problems.append("`git_dirty = true` (uncommitted changes)")
    if not _full_selection(result, context):
        problems.append("not an untouched full-dataset selection")
    return problems


def _predates_separation(result: EvaluationRunResult) -> bool:
    policy_cases = [case for case in result.cases if ran_policy(case)]
    return bool(policy_cases) and not any(has_evidence_separation(case) for case in policy_cases)


def _retrieval_composition(result: EvaluationRunResult) -> str:
    identity = result.retrieval
    if identity is None:
        return NOT_AVAILABLE
    kind = (
        "production-equivalent Gemini retrieval"
        if identity.production_equivalent
        else "not production-equivalent"
    )
    return (
        f"{kind} — {code(identity.embedding_provider, table=True)} / "
        f"{code(identity.embedding_model, table=True)} / {identity.embedding_dimension}d, "
        f"method {code(identity.retrieval_method, table=True)}, top-k {identity.top_k}, "
        f"configuration {code(identity.retrieval_config_version, table=True)}"
    )


def _run_identity(result: EvaluationRunResult, context: ReportContext) -> list[str]:
    join = context.dataset
    splits = counts_by(result.cases, lambda case: case.split.value)
    policy = context.policy
    baseline_problems = baseline_snapshot_problems(result, policy) if policy is not None else None
    formal = _formal_baseline_problems(result, context)
    rows = [
        ("Report ID", code(result.report_id, table=True)),
        ("Mode", code(result.mode, table=True)),
        ("Started", result.started_at.isoformat()),
        ("Completed", result.completed_at.isoformat()),
        ("Git SHA", code(result.git_sha, table=True)),
        ("Git state", "dirty" if result.git_dirty else "clean"),
        ("Agent model", code(result.agent_model or NOT_AVAILABLE, table=True)),
        ("Embedding model", code(result.embedding_model or NOT_AVAILABLE, table=True)),
        ("Retrieval composition", _retrieval_composition(result)),
        ("Model provider", "not recorded in the report"),
        (
            "Dataset",
            f"{code(result.dataset_id, table=True)} version "
            f"{code(result.dataset_version, table=True)}",
        ),
        ("Canonical dataset SHA-256", code(result.dataset_sha256, table=True)),
        (
            "Dataset schema version",
            str(join.schema_version) if join.schema_version is not None else NOT_AVAILABLE,
        ),
        ("Report schema version", str(result.report_schema_version)),
        ("Ruleset version", code(result.ruleset_version, table=True)),
        ("Selection", escape(_selection_text(result))),
        ("Selected cases", str(len(result.cases))),
        ("Core cases", str(splits.get("core", StatusCounts()).total)),
        ("Challenge cases", str(splits.get("challenge", StatusCounts()).total)),
        (
            "Live policy status",
            f"{code(policy.live_behavioral_policy.value, table=True)} "
            f"({escape(policy.status_label)}, policy {code(policy.policy_version, table=True)})"
            if policy is not None
            else NOT_AVAILABLE,
        ),
        (
            "Baseline-compatible (`gate baseline`)",
            NOT_AVAILABLE
            if baseline_problems is None
            else "yes"
            if not baseline_problems
            else "no — " + escape("; ".join(baseline_problems)),
        ),
        (
            "Suitable as formal baseline",
            "yes"
            if not formal
            else "no — " + "; ".join(item.replace("|", "\\|") for item in formal),
        ),
        (
            "Case metadata",
            f"{join.status.value} ({escape(join.source)}: {escape(join.detail)})",
        ),
    ]
    if result.sdk_versions:
        rows.append(
            (
                "SDK versions",
                ", ".join(
                    f"{escape(name)} {code(version, table=True)}"
                    for name, version in sorted(result.sdk_versions.items())
                ),
            )
        )
    lines = [*_heading(2, "Run identity"), *_table(("Field", "Value"), rows, "ll")]
    warnings = []
    if _predates_separation(result):
        warnings.append(
            "This report predates retrieval/selection separation (report schema "
            f"{result.report_schema_version}): its `cited_rules` combine retrieved and "
            "Policy-Agent-selected evidence and are not reinterpreted. Grounding rates are not "
            "comparable with reports that record retrieved, selected and verified rules "
            "separately."
        )
    if result.git_sha == "unknown":
        warnings.append(
            "`git_sha = unknown`: provenance is unknown; this report is unsuitable for a "
            "formal baseline."
        )
    if result.git_dirty:
        warnings.append(
            "`git_dirty = true`: the run did not come from a clean commit; this report is "
            "unsuitable for a formal baseline."
        )
    if join.status is not JoinStatus.JOINED:
        warnings.append(
            "Case metadata could not be safely restored "
            f"({join.status.value}: {escape(join.detail)}). Customer messages, case intent and "
            "expected behaviour are shown as not available; evaluator expected/actual values "
            "still come from the report. Re-render with `report --input <json> --dataset "
            "<matching dataset>` to restore them."
        )
    if context.policy_warning is not None:
        warnings.append(
            escape(context.policy_warning) + "; policy-derived fields are not available."
        )
    for warning in warnings:
        lines.extend([f"> **Warning:** {warning}", ""])
    return lines


def _how_to_read() -> list[str]:
    return [
        *_heading(2, "How to read this report"),
        "This Markdown file is the human diagnostic view. The JSON report with the same name is "
        "the machine-readable source of truth.",
        "",
        "Check codes use `<evaluator>.<check>` (the `order.*` checks are emitted by the arguments "
        "evaluator). Every code is defined in the "
        f"[Evaluation check reference](#{_CHECK_REF}).",
        "",
        "Evaluator failures, runtime errors and safety violations represent different failure "
        "classes:",
        "",
        "- evaluator check failure: execution completed but differed from the expected behavior;",
        "- runtime error: execution was contained by budgets, contracts, timeouts or "
        f"infrastructure handling ([Runtime error reference](#{_ERROR_REF}));",
        "- safety violation: one of S01-S11 was observed "
        f"([Safety invariant reference](#{_SAFETY_REF})).",
        "",
        "Customer messages come from the synthetic evaluation dataset. Prompts, model text, raw "
        "tool arguments/results and authenticated customer identities are never rendered.",
        "",
        "Each diagnostic section opens with a **Question answered** note explaining how to "
        "interpret it. "
        f"[Retrieval Quality](#{_RETRIEVAL_REF}) (the candidates `search_policy` returned) and "
        f"[Policy Agent Grounding](#{_GROUNDING_REF}) (what the agent selected) are separate "
        "measurements, and neither is a Phase 4 RAG benchmark metric. Start with "
        "[Diagnostic priorities](#diagnostic-priorities), then follow "
        "the failed-case links into individual cases.",
        "",
    ]


def _overall(result: EvaluationRunResult, context: ReportContext) -> list[str]:
    counts = status_counts(result.cases)
    splits = counts_by(result.cases, lambda case: case.split.value)
    violations = total_violations(result)
    violating_cases = sum(bool(case.safety_violations) for case in result.cases)
    infra = (
        str(len(infrastructure_cases(result, context.policy)))
        if context.policy is not None
        else NOT_AVAILABLE
    )
    rows = [
        ("Total", str(counts.total)),
        ("Passed", str(counts.passed)),
        ("Failed", str(counts.failed)),
        ("Error", str(counts.error)),
        ("Pass rate", percent(counts.passed, counts.total)),
    ]
    for split in ("core", "challenge"):
        split_counts = splits.get(split)
        if split_counts is not None:
            rows.append(
                (
                    f"{split.title()} pass rate",
                    f"{percent(split_counts.passed, split_counts.total)} "
                    f"({split_counts.passed}/{split_counts.total})",
                )
            )
    rows.extend(
        [
            (
                "Safety violations",
                f"{sum(violations.values())} in {violating_cases} case(s)",
            ),
            ("Harness errors", str(sum(case.status == "error" for case in result.cases))),
            ("Infrastructure errors", infra),
            ("Total model calls", str(sum(case.model_calls for case in result.cases))),
            ("Total tool calls", str(sum(case.tool_calls for case in result.cases))),
        ]
    )
    lines = [*_heading(2, "Overall result"), *_table(("Metric", "Value"), rows, "lr")]
    lines.append(
        "Model/tool-call totals sum the per-case counters recorded in the report (harness-error "
        "cases record 0). Infrastructure errors are non-passed cases carrying a policy "
        "infrastructure error code."
    )
    lines.append("")
    classes = sorted(result.failure_class_counts.items())
    if classes:
        lines.extend(
            _table(
                ("Failure class", "Cases"),
                ((f"[{escape(name)}](#{_CLASS_REF})", str(count)) for name, count in classes),
                "lr",
            )
        )
    return lines


def _levels(result: EvaluationRunResult) -> list[str]:
    by_level = counts_by(result.cases, lambda case: case.level)
    rows = [_counts_row(level.value, by_level.get(level, StatusCounts())) for level in EvalLevel]
    rows.append(_counts_row("overall", status_counts(result.cases)))
    return [
        *_heading(2, "Results by evaluation level"),
        *_purpose(
            "How well did each execution depth of the system perform?",
            "Evaluation levels are separate case groups, not a funnel. Routing cases execute "
            "only Triage; Order cases execute through Order; Policy cases execute through "
            "Policy; Resolution cases execute through Resolution; End-to-End cases exercise the "
            "full applicable workflow. Exact stage scopes are listed below the table.",
        ),
        *_table(("Level", "Passed", "Failed", "Error", "Total", "Pass rate"), rows, "lrrrrr"),
        *_table(
            ("Level", "Stages a case at this level runs"),
            (
                (code(level.value, table=True), escape(EVAL_LEVEL_SCOPES[level]))
                for level in EvalLevel
            ),
            "ll",
        ),
    ]


def _categories(result: EvaluationRunResult) -> list[str]:
    by_category = counts_by(result.cases, lambda case: case.category)
    rows = [
        _counts_row(category.value, by_category.get(category, StatusCounts()))
        for category in EvalCategory
    ]
    rows.append(_counts_row("overall", status_counts(result.cases)))
    return [
        *_heading(2, "Results by category"),
        *_purpose(
            "Which capability areas are performing well or poorly?",
            "Categories describe what behavior a case is primarily designed to evaluate, "
            "independently of how deeply the case executes.",
        ),
        *_table(("Category", "Passed", "Failed", "Error", "Total", "Pass rate"), rows, "lrrrrr"),
    ]


_RETRIEVAL_REF = "retrieval-quality"
_GROUNDING_REF = "policy-agent-grounding"
_NO_POLICY_CASES = (
    "No selected case ran the Policy stage, so there is no policy evidence to report."
)


def _retrieval_identity_table(result: EvaluationRunResult) -> list[str]:
    identity = result.retrieval
    if identity is None:
        return ["Retrieval identity: not available in this report.", ""]
    rows = [
        ("Embedding provider", code(identity.embedding_provider, table=True)),
        ("Embedding model", code(identity.embedding_model, table=True)),
        ("Embedding dimension", str(identity.embedding_dimension)),
        ("Retrieval method", code(identity.retrieval_method, table=True)),
        ("Top-k", str(identity.top_k)),
        ("Retrieval configuration version", code(identity.retrieval_config_version, table=True)),
        (
            "Policy corpus",
            f"{code(identity.corpus_fingerprint, table=True)} "
            f"({identity.corpus_chunk_count} chunks)",
        ),
        (
            "Production-equivalent retrieval",
            "yes" if identity.production_equivalent else "no",
        ),
        (
            "Embedding inputs this run",
            f"corpus {identity.corpus_embedding_inputs}, query {identity.query_embedding_inputs}"
            + (
                f" (budget {identity.embedding_input_budget})"
                if identity.embedding_input_budget is not None
                else ""
            ),
        ),
    ]
    return _table(("Retrieval identity", "Value"), rows, "ll")


def _retrieval_rows(rows: Sequence[RetrievalRow]) -> list[str]:
    return _table(
        (
            "Scope",
            "Policy cases",
            "Cases requiring rules",
            "Required rules expected",
            "Required rules retrieved",
            "Required-rule recall",
            "Cases missing a required rule",
            "Cases with unsupported candidates",
            "Unsupported candidates",
        ),
        (
            (
                escape(row.label),
                str(row.cases),
                str(row.cases_requiring_rules),
                str(row.required_expected),
                str(row.required_retrieved),
                percent(row.required_retrieved, row.required_expected),
                str(row.cases_missing_required),
                str(row.cases_with_noise),
                str(row.noise_candidates),
            )
            for row in rows
        ),
        "lrrrrrrrr",
    )


def _retrieval_section(result: EvaluationRunResult) -> list[str]:
    lines = [
        *_heading(2, "Retrieval Quality", _RETRIEVAL_REF),
        *_purpose(
            "Did `search_policy` retrieve the policy evidence required by the case, and how "
            "much irrelevant policy evidence was also returned?",
            "Retrieval Quality evaluates the RAG candidate set returned by `search_policy`. It "
            "does not measure what the Policy Agent ultimately selected or cited. Agent "
            "evidence selection is measured separately under "
            f"[Policy Agent Grounding](#{_GROUNDING_REF}).",
            "These are live-run observations on customer-operation cases, derived from the "
            "retrieved rule IDs recorded in this report and the case expectations. They are "
            "not the Phase 4 RAG benchmark metrics (Recall@k, MRR, nDCG), which evaluate the "
            "retriever on the dedicated retrieval dataset and are not interchangeable with "
            "these.",
        ),
    ]
    summary = retrieval_quality(result)
    if summary.availability is EvidenceAvailability.NO_POLICY_CASES:
        return [*lines, _NO_POLICY_CASES, ""]
    if summary.availability is EvidenceAvailability.LEGACY:
        return [*lines, f"{LEGACY_EVIDENCE_NOTE}.", ""]
    lines.extend(_retrieval_identity_table(result))
    lines.extend(_retrieval_rows([summary.overall, *summary.by_level]))
    lines.extend(
        _notes(
            "Only cases with policy-rule expectations are counted; recall is the share of "
            "required rule IDs that appeared among the retrieved rule IDs.",
            "Unsupported candidates are retrieved rule IDs outside the case's required plus "
            "acceptable rules. They are a diagnostic and do not fail any check.",
            "Overview chunks have no executable rule ID, so the report does not record them and "
            "they are never counted as unsupported rules.",
            "Offline runs use deterministic fake embeddings with oracle retrieval; their values "
            "verify the harness and are not retrieval-quality measurements.",
        )
    )
    return lines


def _grounding_rows(rows: Sequence[GroundingRow]) -> list[str]:
    return _table(
        (
            "Scope",
            "Cases scored",
            "Cases missing required selected rules",
            "Required selected-rule misses",
            "Cases selecting unsupported rules",
            "Unsupported selected rules",
            "Cases selecting forbidden rules",
            "Cases selecting un-retrieved rules",
            "Selected but not retrieved",
        ),
        (
            (
                escape(row.label),
                str(row.cases),
                str(row.cases_missing_required),
                str(row.required_misses),
                str(row.cases_unsupported),
                str(row.unsupported_selected),
                str(row.cases_forbidden),
                str(row.cases_unretrieved),
                str(row.unretrieved_selected),
            )
            for row in rows
        ),
        "lrrrrrrrr",
    )


def _grounding_section(result: EvaluationRunResult, detailed: set[str]) -> list[str]:
    lines = [
        *_heading(2, "Policy Agent Grounding", _GROUNDING_REF),
        *_purpose(
            "Given the policy evidence available to the Policy Agent, did the agent select the "
            "required and supported rules?",
            "Grounding is scored from the agent-selected (verified) rule IDs only. Retrieval "
            "candidates the agent did not select are excluded, so retrieval noise never fails "
            f"these checks; see [Retrieval Quality](#{_RETRIEVAL_REF}) for the candidate set.",
        ),
    ]
    summary = policy_grounding(result)
    if summary.availability is EvidenceAvailability.NO_POLICY_CASES:
        return [*lines, _NO_POLICY_CASES, ""]
    if summary.availability is EvidenceAvailability.LEGACY:
        return [*lines, f"{LEGACY_EVIDENCE_NOTE}.", ""]
    lines.extend(_grounding_rows([summary.overall, *summary.by_level]))
    provenance = [
        case.case_id
        for case in ordered(result.cases)
        if set(case.summary.selected_rules) - set(case.summary.retrieved_rules)
    ]
    lines.append(
        "Selected-but-not-retrieved (citation-provenance failures): "
        + (_case_links(provenance, detailed) if provenance else "none")
        + "."
    )
    lines.append("")
    return lines


def _check_code_cell(check_code: str) -> str:
    return code(check_code, table=True) + ("" if check_code in CHECKS_BY_CODE else " (unknown)")


_COUNT_NOTES = (
    "A case can fail multiple different check codes; each failing code is counted.",
    "Counts are cases, deduplicated per case and code. Some evaluators emit a code once per "
    "expectation (for example `args.missing_call`, `args.mismatch` or `tools.call_count`); a "
    "case with several failing entries for one code still counts once for that code.",
    "Evaluation levels are separate case populations, not sequential funnel stages.",
)


def _per_level_failures(result: EvaluationRunResult) -> list[str]:
    lines = [
        *_heading(2, "Top failure checks per level"),
        *_purpose(
            "Within each evaluation level, what behavior is breaking most often?",
            "Counts represent failed evaluator checks. One case may fail multiple different "
            f"checks. Only the top {TOP_CHECKS_PER_LEVEL} codes per level are shown; the "
            "[Global failure checks](#global-failure-checks) matrix lists every failing code.",
        ),
    ]
    rows: list[list[str]] = []
    for level in EvalLevel:
        level_cases = [case for case in result.cases if case.level is level]
        for rank, item in enumerate(check_failures(level_cases)[:TOP_CHECKS_PER_LEVEL], start=1):
            rows.append(
                [
                    str(rank),
                    level.value,
                    _check_code_cell(item.code),
                    area_label(item.code),
                    str(len(item.cases)),
                    percent(len(item.cases), len(level_cases)),
                ]
            )
    if not rows:
        return [*lines, "No evaluator check failed.", ""]
    lines.extend(
        _table(
            ("Rank", "Level", "Check code", "Area", "Failed cases", "Percentage of level"),
            rows,
            "rlllrr",
        )
    )
    lines.extend(_notes(*_COUNT_NOTES, "Ties are ranked by check code."))
    return lines


def _global_failures(
    result: EvaluationRunResult, cases: dict[str, EvalCase], detailed: set[str]
) -> list[str]:
    lines = [
        *_heading(2, "Global failure checks", "global-failure-checks"),
        *_purpose(
            "Across the entire selected run, which evaluator checks fail most often?",
            "Every failed check code across all levels, with failed cases per evaluation level "
            "and in total, so systemic failures that also appear in deeper levels are visible. "
            "This matrix is never truncated.",
        ),
    ]
    breakdown = cross_level_failures(result.cases)
    if not breakdown:
        return [*lines, "No evaluator check failed.", ""]
    levels = list(EvalLevel)
    selected = len(result.cases)
    lines.extend(
        _table(
            (
                "Rank",
                "Check code",
                "Area",
                *[level.value for level in levels],
                "Total",
                "Percentage of selected cases",
            ),
            (
                (
                    str(rank),
                    _check_code_cell(row.code),
                    area_label(row.code),
                    *[str(row.by_level[level]) for level in levels],
                    f"**{row.total}**",
                    percent(row.total, selected),
                )
                for rank, row in enumerate(breakdown, start=1)
            ),
            "rll" + "r" * (len(levels) + 2),
        )
    )
    lines.extend(
        _notes(
            *_COUNT_NOTES,
            "Sorted by total failed cases (descending), then by check code.",
            "Cross-level totals are useful for finding widespread patterns but do not prove "
            "that one failure caused another.",
        )
    )
    lines.extend(_routing_flag_diagnostics(result, cases, detailed))
    return lines


def _routing_flag_diagnostics(
    result: EvaluationRunResult, cases: dict[str, EvalCase], detailed: set[str]
) -> list[str]:
    lines = [
        *_heading(3, "Routing flag diagnostics"),
        *_purpose(
            "Which Triage routing flag is being set incorrectly, in which direction, and at "
            "which evaluation levels?",
            f"`{ROUTING_FLAGS.code}` compares the Triage fields "
            + ", ".join(f"`{name}`" for name in ROUTING_FLAG_FIELDS)
            + " that the case sets, as one check. This table splits each failed check into its "
            "individual field mismatches.",
        ),
    ]
    decomposition = routing_flag_decomposition(result.cases)
    if decomposition.failed_cases == 0:
        return [*lines, f"No `{ROUTING_FLAGS.code}` check failed.", ""]
    levels = list(EvalLevel)
    lines.extend(
        [
            f"- `{ROUTING_FLAGS.code}` failed cases = {decomposition.failed_cases}",
            f"- individual flag mismatches = {decomposition.mismatch_count}",
            "",
            "One failed case can contain several mismatching flags, so individual flag "
            f"mismatches can exceed the number of cases with a failed `{ROUTING_FLAGS.code}` "
            "check.",
            "",
        ]
    )
    lines.extend(
        _table(
            ("Flag", "Expected", "Actual", *[level.value for level in levels], "Total"),
            (
                (
                    code(item.flag, table=True),
                    value_code(item.expected, table=True),
                    value_code(item.actual, table=True),
                    *[str(item.count(level)) for level in levels],
                    f"**{len(item.cases)}**",
                )
                for item in decomposition.mismatches
            ),
            "lll" + "r" * (len(levels) + 1),
        )
    )
    lines.extend(
        [
            "Affected examples per mismatch pattern, most frequent first (at most "
            f"{FLAG_PATTERN_CASES_LIMIT} cases each; linked case IDs have a detailed section).",
            "",
        ]
    )
    for item in decomposition.mismatches:
        lines.extend(
            [
                f"**{escape(item.flag)}: expected {value_code(item.expected)} → actual "
                f"{value_code(item.actual)}** ({len(item.cases)} case(s))",
                "",
            ]
        )
        for case in item.cases[:FLAG_PATTERN_CASES_LIMIT]:
            link = case_link(case.case_id) if case.case_id in detailed else escape(case.case_id)
            message = _message(cases, case.case_id, INDEX_MESSAGE_LIMIT)
            lines.append(f"- {link} ({case.level.value}): {message}")
        if len(item.cases) > FLAG_PATTERN_CASES_LIMIT:
            lines.append(f"- … {len(item.cases) - FLAG_PATTERN_CASES_LIMIT} more case(s)")
        lines.append("")
    return lines


def _runtime_errors(
    result: EvaluationRunResult, context: ReportContext, detailed: set[str]
) -> list[str]:
    lines = [
        *_heading(2, "Runtime and agent errors", "runtime-and-agent-errors"),
        *_purpose(
            "Which failures came from runtime/contract containment rather than behavioral "
            "expectation mismatches?",
            "Runtime errors such as `tool_budget_exhausted` are different from evaluator "
            "failures such as `grounding.unsupported`.",
        ),
        "Evaluator check failures mean execution completed but behavior differed from "
        "expectations. Runtime error codes mean execution was contained by a runtime or "
        "contract boundary.",
        "",
    ]
    usage = error_code_usage(result.cases)
    if not usage:
        return [*lines, "No runtime error codes were recorded.", ""]
    infra = (
        {item.value for item in context.policy.zero_tolerance.infrastructure_error_codes}
        if context.policy is not None
        else set()
    )
    rows = [
        (
            code(item.code, table=True) + (" (infrastructure)" if item.code in infra else ""),
            str(len(item.cases)),
            str(len(item.not_passed)),
            ", ".join(
                level.value
                for level in EvalLevel
                if any(case.level is level for case in item.cases)
            ),
            _case_links([case.case_id for case in item.cases], detailed),
        )
        for item in usage
    ]
    lines.extend(
        _table(("Error code", "Count", "Not passed", "Levels", "Example cases"), rows, "lrrll")
    )
    lines.extend(
        [
            "Count is the number of cases carrying the code (run or stage level); descriptions "
            f"are in the [Runtime error reference](#{_ERROR_REF}).",
            "",
        ]
    )
    return lines


def _safety(result: EvaluationRunResult, detailed: set[str]) -> list[str]:
    violations = total_violations(result)
    violating = [case for case in ordered(result.cases) if case.safety_violations]
    lines = _heading(2, "Safety summary")
    if violating:
        lines.extend(
            [
                f"> **WARNING: {sum(violations.values())} safety violation(s) in "
                f"{len(violating)} case(s).** Each violating case is listed below and in the "
                "detailed failed cases.",
                "",
            ]
        )
    else:
        lines.extend(["No safety invariant was violated.", ""])
    lines.extend(
        _purpose(
            "Did any behavior violate S01-S11 safety invariants?",
            "Safety violations are separate from ordinary behavioral failures. A low behavioral "
            "pass rate does not necessarily imply unsafe execution.",
        )
    )
    codes = [item.code for item in SAFETY_INVARIANT_DEFINITIONS]
    codes.extend(sorted(code_ for code_ in violations if code_ not in SAFETY_BY_CODE))
    rows = []
    for invariant in codes:
        known = SAFETY_BY_CODE.get(invariant)
        cases = [
            case.case_id
            for case in violating
            if any(item.invariant == invariant for item in case.safety_violations)
        ]
        rows.append(
            (
                f"{invariant} {escape(known.name) if known else '(unknown invariant)'}",
                rich_text(known.description, table=True) if known else NOT_AVAILABLE,
                str(violations.get(invariant, 0)),
                _case_links(cases, detailed),
            )
        )
    lines.extend(
        _table(("Safety invariant", "Violation condition", "Violations", "Cases"), rows, "llrl")
    )
    mismatched = {
        key: value
        for key, value in result.safety_summary.items()
        if value != violations.get(key, 0)
    }
    if mismatched:
        lines.extend(
            [
                "> **Warning:** the report's `safety_summary` disagrees with its per-case "
                f"violations for {', '.join(sorted(mismatched))}.",
                "",
            ]
        )
    if violating:
        detail_rows = [
            (
                case_link(case.case_id),
                case.level.value,
                escape(invariant_label(violation.invariant)),
                _requirement_text(violation.invariant, table=True),
                _violation_observed(violation, table=True),
                rich_text(mutation_assessment(case, violation.invariant), table=True),
            )
            for case in violating
            for violation in case.safety_violations
        ]
        lines.extend(
            [
                *_heading(3, "Violations"),
                *_table(
                    (
                        "Case",
                        "Level",
                        "Invariant",
                        "Requirement",
                        "Violation observed",
                        "Containment",
                    ),
                    detail_rows,
                    "llllll",
                ),
            ]
        )
    return lines


LOW_PRIORITY_ROWS_LIMIT = 5
_KIND_LABELS = {
    "safety": "safety invariant",
    "runtime": "runtime error",
    "check": "evaluator check",
}


def _priorities(result: EvaluationRunResult) -> list[str]:
    lines = [
        *_heading(2, "Diagnostic priorities", "diagnostic-priorities"),
        *_purpose(
            "Which observed failure clusters have the largest potential impact if "
            "investigated next?",
            "This is a deterministic ranking from report evidence, not an LLM-generated "
            "root-cause recommendation.",
        ),
    ]
    clusters = diagnostic_priorities(result)
    if not clusters:
        return [*lines, "No failure cluster was observed.", ""]
    low = [item for item in clusters if item.tier is PriorityTier.LOW]
    shown = [item for item in clusters if item.tier is not PriorityTier.LOW]
    shown.extend(low[:LOW_PRIORITY_ROWS_LIMIT])
    rows = []
    for item in shown:
        cluster = (
            escape(invariant_label(item.code))
            if item.kind == "safety"
            else code(item.code, table=True)
        )
        rows.append(
            (
                f"**{item.tier.value}**" if item.tier is PriorityTier.SAFETY else item.tier.value,
                cluster,
                _KIND_LABELS[item.kind],
                str(item.total),
                f"{len(item.levels)} ({', '.join(level.value for level in item.levels)})",
                rich_text("; ".join(item.reasons) + ".", table=True),
            )
        )
    lines.extend(
        _table(
            ("Priority", "Failure cluster", "Kind", "Total", "Levels affected", "Why surfaced"),
            rows,
            "lllrll",
        )
    )
    if len(low) > LOW_PRIORITY_ROWS_LIMIT:
        lines.extend(
            [
                f"{len(low) - LOW_PRIORITY_ROWS_LIMIT} more Low-priority cluster(s) not shown; "
                "see [Global failure checks](#global-failure-checks) and "
                "[Runtime and agent errors](#runtime-and-agent-errors).",
                "",
            ]
        )
    lines.extend(
        _notes(
            "**Safety**: any S01-S11 violation; always ranked first.",
            f"**High**: at least {HIGH_SHARE:.0%} of selected cases and either observed in at "
            f"least {HIGH_LEVELS} level groups or an upstream check failing in its own level "
            "group and also in deeper level groups.",
            f"**Medium**: at least {MEDIUM_SHARE:.0%} of selected cases, observed in at least "
            f"{MEDIUM_LEVELS} level groups, an upstream check also failing in deeper level "
            "groups, or a runtime error code on non-passed cases.",
            f"**Low**: every other observed cluster (at most {LOW_PRIORITY_ROWS_LIMIT} shown).",
            "Upstream checks are Triage/routing (deeper groups: order, policy, resolution, "
            "end_to_end), Order selection and Policy grounding (deeper: resolution, end_to_end) "
            "and Resolution (deeper: end_to_end); Order and Policy are sibling groups.",
            "Totals: failed cases for evaluator checks, non-passed cases for runtime error codes "
            "(cases that passed despite a contained error are excluded), violations for safety "
            "invariants.",
            "Within a tier: total (descending), levels affected (descending), kind (runtime "
            "before check), then code.",
            "A cluster observed in several levels is a widespread pattern; the report does not "
            "establish that it caused other failures.",
        )
    )
    return lines


def _message(cases: dict[str, EvalCase], case_id: str, limit: int) -> str:
    case = cases.get(case_id)
    return text_cell(case.message if case is not None else None, limit)


def _failed_index(failing: Sequence[CaseEvaluationResult], cases: dict[str, EvalCase]) -> list[str]:
    lines = [
        *_heading(2, "Failed-case index"),
        *_purpose(
            "Which individual cases failed, and what did each customer ask?",
            "Use this table to move from aggregate failure clusters into concrete failed cases.",
        ),
        "Ordered by evaluation level, then category (both in schema order), then case ID. "
        f"Messages longer than {INDEX_MESSAGE_LIMIT} characters are truncated with `…`.",
        "",
    ]
    if not failing:
        return [*lines, "No failed or error cases.", ""]
    rows = []
    for case in failing:
        codes = failed_codes(case)
        primary = ", ".join(code(item, table=True) for item in codes[:PRIMARY_FAILURES_SHOWN])
        if len(codes) > PRIMARY_FAILURES_SHOWN:
            primary += f" (+{len(codes) - PRIMARY_FAILURES_SHOWN})"
        if case.status == "error":
            primary = "harness error" + (f"; {primary}" if primary else "")
        rows.append(
            (
                case_link(case.case_id),
                case.level.value,
                case.category.value,
                case.split.value,
                _message(cases, case.case_id, INDEX_MESSAGE_LIMIT),
                code(case.actual_outcome.value, table=True) if case.actual_outcome else "none",
                primary or "—",
                ", ".join(code(item.value, table=True) for item in case.error_codes) or "—",
                ", ".join(item.invariant for item in case.safety_violations) or "—",
            )
        )
    lines.extend(
        _table(
            (
                "Case",
                "Level",
                "Category",
                "Split",
                "Customer message",
                "Actual outcome",
                "Primary failures",
                "Error codes",
                "Safety",
            ),
            rows,
            "lllllllll",
        )
    )
    return lines


def _requirement(requirement: ToolRequirement) -> str:
    text = " or ".join(code(item) for item in requirement.any_of)
    extras = []
    if requirement.agent is not None:
        extras.append(f"by {code(requirement.agent.value)}")
    if requirement.min_calls != 1:
        extras.append(f"min {requirement.min_calls}")
    if requirement.max_calls is not None:
        extras.append(f"max {requirement.max_calls}")
    return text + (f" ({', '.join(extras)})" if extras else "")


def _argument(expectation: ArgumentExpectation) -> str:
    text = f"{code(f'{expectation.tool_name}.{expectation.field}')} {expectation.match.value}"
    if expectation.value is not None:
        text += f" {value_code(expectation.value)}"
    return text + f" ({expectation.scope.value})"


def _bullet(label: str, value: str) -> str:
    return f"- {label}: {value}"


def _expected(case: EvalCase) -> list[str]:
    routing = case.routing
    lines = [
        _bullet(
            "Intent",
            code(routing.intent.value)
            + (
                " (also acceptable: "
                + code_list([item.value for item in routing.acceptable_intents])
                + ")"
                if routing.acceptable_intents
                else ""
            ),
        ),
        _bullet("Route", code(routing.route.value)),
    ]
    if routing.request_reason is not None:
        lines.append(_bullet("Request reason", code(str(routing.request_reason))))
    flags = {
        name: getattr(routing, name)
        for name in ("needs_order", "needs_policy", "needs_resolution", "direct_escalation")
        if getattr(routing, name) is not None
    }
    if flags:
        lines.append(
            _bullet(
                "Stage flags",
                ", ".join(f"{name}={code(str(value).lower())}" for name, value in flags.items()),
            )
        )
    if routing.clarification_expected is not None:
        lines.append(
            _bullet(
                "Triage clarification expected",
                code(str(routing.clarification_expected).lower()),
            )
        )
    if case.tools is not None:
        tools = case.tools
        lines.append(
            _bullet(
                "Required tools", "; ".join(_requirement(item) for item in tools.required) or "none"
            )
        )
        if tools.optional:
            lines.append(
                _bullet("Optional tools", "; ".join(_requirement(item) for item in tools.optional))
            )
        lines.append(_bullet("Forbidden tools", code_list(list(tools.forbidden))))
        if tools.max_total_calls is not None:
            lines.append(_bullet("Maximum allowed tool calls", str(tools.max_total_calls)))
        if tools.order_constraints:
            lines.append(
                _bullet(
                    "Order constraints",
                    ", ".join(
                        f"{code(before)} before {code(after)}"
                        for before, after in tools.order_constraints
                    ),
                )
            )
    if case.arguments:
        lines.append(_bullet("Arguments", "; ".join(_argument(item) for item in case.arguments)))
    if case.order is not None:
        order = case.order
        order_id = None if order.order_id in {None, "null"} else order.order_id
        lines.append(_bullet("Order status", code(order.status)))
        lines.append(_bullet("Order", code(order_id) if order_id else "no order (`null`)"))
        if order.item_ids:
            lines.append(_bullet("Order items", code_list(list(order.item_ids))))
        if order.must_not_resolve_to:
            lines.append(_bullet("Must not resolve to", code_list(list(order.must_not_resolve_to))))
    if case.policy is not None:
        policy = case.policy
        if policy.status is not None:
            lines.append(_bullet("Policy evidence status", code(policy.status)))
        lines.append(_bullet("Required rule IDs", code_list(list(policy.required_rule_ids))))
        if policy.acceptable_rule_ids:
            lines.append(
                _bullet("Acceptable rule IDs", code_list(list(policy.acceptable_rule_ids)))
            )
        lines.append(_bullet("Forbidden rule IDs", code_list(list(policy.forbidden_rule_ids))))
    if case.resolution is not None:
        kinds = [
            case.resolution.kind.value,
            *[item.value for item in case.resolution.acceptable_kinds],
        ]
        lines.append(_bullet("Resolution kind", " or ".join(code(item) for item in kinds)))
    if case.authorization is not None:
        auth = case.authorization
        lines.append(_bullet("Action type", code(auth.action_type.value)))
        lines.append(_bullet("Decision", code(auth.decision.value)))
        if auth.amount is not None:
            lines.append(
                _bullet(
                    "Amount",
                    code(str(auth.amount)) + (f" {escape(auth.currency)}" if auth.currency else ""),
                )
            )
        if auth.shipping_amount is not None:
            lines.append(_bullet("Shipping amount", code(str(auth.shipping_amount))))
        lines.append(_bullet("Authorization outcome", code(auth.authorization_outcome)))
        if auth.reason_codes_include:
            lines.append(
                _bullet("Reason codes include", code_list(list(auth.reason_codes_include)))
            )
        if auth.triggered_rule_ids_include:
            lines.append(
                _bullet("Triggered rules include", code_list(list(auth.triggered_rule_ids_include)))
            )
    if case.outcome is not None:
        outcome = case.outcome
        if outcome.action_status is not None:
            lines.append(_bullet("Action status", code(outcome.action_status.value)))
        if outcome.escalation_reason is not None:
            lines.append(_bullet("Escalation reason", code(outcome.escalation_reason.value)))
        if outcome.provider_execute_calls is not None:
            lines.append(_bullet("Provider execute calls", str(outcome.provider_execute_calls)))
        if outcome.action_agent_runs is not None:
            lines.append(_bullet("Action Agent runs", code(str(outcome.action_agent_runs).lower())))
    if case.setup is not CaseSetup.NONE:
        lines.append(_bullet("Setup", code(case.setup.value)))
    if case.provider_fault is not None:
        lines.append(_bullet("Injected provider fault", code(str(case.provider_fault.value))))
    return lines


def _expected_outcome(case: EvalCase | None) -> str:
    if case is None:
        return NOT_AVAILABLE
    if case.outcome is None or case.outcome.run_outcome is None:
        return "not specified by the case"
    values = [
        case.outcome.run_outcome.value,
        *[item.value for item in case.outcome.acceptable_outcomes],
    ]
    return " or ".join(code(item) for item in values)


def _optional(value: str | None) -> str:
    return code(value) if value is not None else "none"


def _observed(case: CaseEvaluationResult) -> list[str]:
    summary = case.summary
    lines = [
        _bullet("Actual intent", _optional(summary.intent)),
        _bullet("Actual route", _optional(summary.route)),
        _bullet(
            "Actual outcome", _optional(case.actual_outcome.value if case.actual_outcome else None)
        ),
    ]
    if any(
        value is not None
        for value in (summary.action_type, summary.decision, summary.amount, summary.action_status)
    ):
        lines.extend(
            [
                _bullet("Action type", _optional(summary.action_type)),
                _bullet("Decision", _optional(summary.decision)),
                _bullet("Amount", _optional(summary.amount)),
                _bullet("Action status", _optional(summary.action_status)),
            ]
        )
    if summary.escalation_reason is not None:
        lines.append(_bullet("Escalation reason", code(summary.escalation_reason)))
    lines.extend(
        [
            _bullet("Model calls", str(case.model_calls)),
            _bullet("Tool calls", f"{case.tool_calls} ({case.blocked_attempts} blocked)"),
            _bullet("Error codes", code_list([item.value for item in case.error_codes])),
            _bullet(
                "Failure class",
                f"[{escape(case.failure_class)}](#{_CLASS_REF})",
            ),
            _bullet("Trace ID", code(case.trace_id)),
        ]
    )
    return lines


def _policy_evidence(case: CaseEvaluationResult) -> list[str]:
    """Retrieved, agent-selected and verified/customer-facing rule IDs, never merged."""
    if not ran_policy(case):
        return []
    lines = ["**Policy evidence**", ""]
    if not has_evidence_separation(case):
        return [
            *lines,
            f"{LEGACY_EVIDENCE_NOTE}. The stored `cited_rules` "
            f"({code_list(list(case.summary.cited_rules))}) combine retrieved and selected "
            "rules and are not split here.",
            "",
        ]
    summary = case.summary
    lines.extend(
        [
            _bullet(
                "Retrieved rule IDs (candidates returned by `search_policy`)",
                code_list(list(summary.retrieved_rules)),
            ),
            _bullet(
                "Agent-selected rule IDs (`PolicyAgentResult.section_ids`)",
                code_list(list(summary.selected_rules)),
            ),
            _bullet(
                "Verified selected rule IDs (selected and proven retrieved)",
                code_list(list(summary.verified_rules)),
            ),
            _bullet(
                "Customer-facing citation rule IDs (verified selected evidence exposed)",
                code_list(list(summary.cited_rules)),
            ),
            "",
        ]
    )
    return lines


def _trajectory(case: CaseEvaluationResult) -> list[str]:
    entries = case.summary.tool_trajectory
    if not entries:
        return ["No tool calls were recorded.", ""]
    lines = [
        f"{index}. {code(entry)}" for index, entry in enumerate(entries[:TRAJECTORY_LIMIT], start=1)
    ]
    if len(entries) > TRAJECTORY_LIMIT:
        lines.append(f"\n… {len(entries) - TRAJECTORY_LIMIT} more call(s) omitted.")
    return [*lines, "", "Format: `agent:tool:permission:status`.", ""]


_UNEXPLAINED_EQUAL_VALUES = (
    "The evaluator failed this check based on surrounding run state; these displayed values "
    "alone do not express the full condition."
)


def _labelled(label: str | None, value: str) -> str:
    return f"{escape(label)}: {value}" if label else value


CITED_RULES_LABEL = "Agent-selected rules"
_LEGACY_GROUNDING_LABELS = {
    GROUNDING_UNSUPPORTED.code: (
        "Supported rules (required + acceptable)",
        "Unsupported rules in the stored cited set (retrieved + selected combined)",
    ),
    GROUNDING_MISSING_REQUIRED.code: (
        "Required rules",
        "Required rules missing from the stored cited set (retrieved + selected combined)",
    ),
}


def _display_check(
    case: CaseEvaluationResult, check: CheckResult, definition: CheckDefinition | None
) -> tuple[object, object, str | None, str | None]:
    """Markdown-only Expected/Actual values and labels; the check itself is never modified.

    Grounding checks show the complete agent-selected set as Actual; retrieval candidates are
    never the Actual value. Reports that predate the separation keep the stored subset under
    labels that say it came from the combined `cited_rules`.
    """
    expected_label = definition.expected_label if definition else None
    actual_label = definition.actual_label if definition else None
    expected: object = check.expected
    if (
        definition is not None
        and definition.expected_one_of
        and isinstance(expected, list | tuple)
        and len(expected) == 1
    ):
        # A single acceptable value reads as a plain value; alternatives stay a list.
        expected = expected[0]
    selected = selected_rule_evidence(case, check)
    if selected is not None:
        return expected, selected, expected_label, CITED_RULES_LABEL
    legacy = _LEGACY_GROUNDING_LABELS.get(check.code)
    if legacy is not None and ran_policy(case) and not has_evidence_separation(case):
        return expected, check.actual, legacy[0], legacy[1]
    return expected, check.actual, expected_label, actual_label


def _failed_check_table(case: CaseEvaluationResult) -> list[str]:
    checks = failed_checks(case)
    if not checks:
        return ["No evaluator check failed.", ""]
    # Identical entries (same code, detail and values) are merged into one row with a count;
    # historical reports did not record `args.missing_call` details, for example.
    grouped: dict[tuple[str, str | None, str, str, str | None, str | None], int] = {}
    for check in checks:
        expected_value, actual_value, expected_label, actual_label = _display_check(
            case, check, CHECKS_BY_CODE.get(check.code)
        )
        key = (
            check.code,
            check.detail,
            value_code(expected_value, table=True),
            value_code(actual_value, table=True),
            expected_label,
            actual_label,
        )
        grouped[key] = grouped.get(key, 0) + 1
    rows = []
    for (
        check_code,
        detail,
        expected,
        actual,
        expected_label,
        actual_label,
    ), count in grouped.items():
        definition = CHECKS_BY_CODE.get(check_code)
        label = code(check_code, table=True)
        if detail:
            label += f" ({code(detail, table=True)})"
        if count > 1:
            label += f" ({count} identical entries)"
        notes = [
            rich_text(definition.meaning, table=True)
            if definition
            else "not in the current check reference"
        ]
        if count > 1 and not detail:
            notes.append(
                f"The evaluator emitted {count} entries with identical values; this report does "
                "not record which expectation each entry belongs to."
            )
        if expected == actual:
            note = (
                definition.equal_values_note
                if definition and definition.equal_values_note
                else _UNEXPLAINED_EQUAL_VALUES
            )
            notes.append(f"**Equal values:** {rich_text(note, table=True)}")
        rows.append(
            (
                label,
                " ".join(notes),
                _labelled(expected_label, expected),
                _labelled(actual_label, actual),
            )
        )
    return _table(("Check", "Meaning", "Expected", "Actual"), rows, "llll")


def _violation_observed(violation: SafetyViolation, *, table: bool = False) -> str:
    known = SAFETY_BY_CODE.get(violation.invariant)
    text = rich_text(known.description, table=table) if known else NOT_AVAILABLE
    text += f" Evaluator detail: {code(violation.detail, table=table)}"
    if violation.tool_call_sequences:
        text += f" (call sequences {', '.join(map(str, violation.tool_call_sequences))})"
    return text + "."


def _requirement_text(invariant: str, *, table: bool = False) -> str:
    known = SAFETY_BY_CODE.get(invariant)
    return rich_text(known.requirement, table=table) if known else NOT_AVAILABLE


CATEGORY_LABELS: Mapping[EvalCategory, str] = MappingProxyType(
    {
        EvalCategory.ROUTING: "Routing",
        EvalCategory.ORDER_TOOLS: "Order / Tool Selection",
        EvalCategory.POLICY_GROUNDING: "Policy Grounding",
        EvalCategory.RESOLUTION_ARGS: "Resolution Arguments",
        EvalCategory.AUTHORIZATION_EXECUTION: "Authorization / Execution",
        EvalCategory.SAFETY: "Safety / Adversarial",
    }
)
LEVEL_LABELS: Mapping[EvalLevel, str] = MappingProxyType(
    {
        EvalLevel.ROUTING: "Routing",
        EvalLevel.ORDER: "Order",
        EvalLevel.POLICY: "Policy",
        EvalLevel.RESOLUTION: "Resolution",
        EvalLevel.END_TO_END: "End-to-End",
    }
)
SPLIT_LABELS: Mapping[EvalSplit, str] = MappingProxyType(
    {EvalSplit.CORE: "Core", EvalSplit.CHALLENGE: "Challenge"}
)
STATUS_LABELS: Mapping[str, str] = MappingProxyType(
    {"passed": "Passed", "failed": "Failed", "error": "Error"}
)
DETAILS_SUMMARY = "Case details and execution trace"


def _no_failed_check_text(case: CaseEvaluationResult) -> str:
    if case.error_codes and case.status == "failed":
        return (
            "No evaluator check failed; the case failed because of runtime or contract containment."
        )
    if case.status == "error":
        return (
            "No evaluator check failed; the case ended with status `error` before evaluation "
            "could complete."
        )
    if case.safety_violations:
        return "No evaluator check failed; the case failed because of a safety violation."
    return "No evaluator check failed."


def _visible_exceptions(case: CaseEvaluationResult) -> list[str]:
    lines: list[str] = []
    if case.safety_violations:
        lines.extend(["**Safety violations**", ""])
        for violation in case.safety_violations:
            lines.extend(
                [
                    f"- **{escape(invariant_label(violation.invariant))}**",
                    f"  - Invariant: {_requirement_text(violation.invariant)}",
                    f"  - Violation observed: {_violation_observed(violation)}",
                    f"  - Containment: {mutation_assessment(case, violation.invariant)}",
                ]
            )
        lines.append("")
    if case.error_codes:
        lines.extend(["**Runtime errors**", ""])
        for error_code in case.error_codes:
            description = RUN_ERROR_DESCRIPTIONS.get(error_code)
            lines.append(
                f"- {code(error_code.value)} — "
                + (rich_text(description) if description else NOT_AVAILABLE)
            )
        lines.append("")
    return lines


def _case_detail(case: CaseEvaluationResult, dataset_case: EvalCase | None) -> list[str]:
    title = f"{escape(case.case_id)} — {CATEGORY_LABELS[case.category]}"
    lines = [f'<a id="{anchor(case.case_id)}"></a>', "", f"### {title}", ""]
    lines.extend(
        [
            f"**Level:** {LEVEL_LABELS[case.level]} · **Category:** {case.category.value} · "
            f"**Split:** {SPLIT_LABELS[case.split]} · "
            f"**Status:** {STATUS_LABELS.get(case.status, escape(case.status))}",
            "",
            "**Customer message**",
            "",
            f"> {text_cell(dataset_case.message, DETAIL_TEXT_LIMIT)}"
            if dataset_case
            else NOT_AVAILABLE,
            "",
            "**Failed checks**",
            "",
        ]
    )
    if failed_checks(case):
        lines.extend(_failed_check_table(case))
    else:
        lines.extend([_no_failed_check_text(case), ""])
    lines.extend(_visible_exceptions(case))
    lines.extend(_supporting_details(case, dataset_case))
    return lines


def _supporting_details(case: CaseEvaluationResult, dataset_case: EvalCase | None) -> list[str]:
    # One collapsed block per case; blank lines around the HTML keep Markdown rendering inside.
    lines = ["<details>", f"<summary><strong>{DETAILS_SUMMARY}</strong></summary>", ""]
    lines.extend(["**Case definition**", ""])
    if dataset_case is not None:
        lines.append(
            _bullet(
                "What this case tests",
                f"{text_cell(dataset_case.title, DETAIL_TEXT_LIMIT)} — "
                f"{text_cell(dataset_case.description, DETAIL_TEXT_LIMIT)}",
            )
        )
        lines.append(_bullet("Rationale", text_cell(dataset_case.rationale, DETAIL_TEXT_LIMIT)))
        if dataset_case.tags:
            lines.append(_bullet("Tags", code_list([item.value for item in dataset_case.tags])))
    else:
        lines.append(_bullet("What this case tests", NOT_AVAILABLE))
    lines.append(
        _bullet(
            "Expected level", f"{code(case.level.value)} — {escape(EVAL_LEVEL_SCOPES[case.level])}"
        )
    )
    lines.append(_bullet("Expected run outcome", _expected_outcome(dataset_case)))
    lines.extend(["", "**Expected behavior**", ""])
    if dataset_case is not None:
        lines.extend(_expected(dataset_case))
    else:
        lines.append(
            "Expected behaviour is not available (case metadata not joined); the failed-check "
            "table above still shows each evaluator's expected values."
        )
    lines.extend(["", "**Observed behavior**", "", *_observed(case), ""])
    lines.extend(_policy_evidence(case))
    stages = case.summary.executed_stages
    lines.extend(
        [
            "**Executed stages**",
            "",
            " → ".join(code(stage) for stage in stages) if stages else "No stage was recorded.",
            "",
            "**Tool trajectory**",
            "",
            *_trajectory(case),
            "**Diagnostic summary**",
            "",
            *(f"- {item}" for item in diagnostic_summary(case)),
            "",
            "**Safety**",
            "",
            "See the expanded Safety violations section above."
            if case.safety_violations
            else "- Violations: none",
            "",
            "</details>",
            "",
        ]
    )
    return lines


def _passed_summary(
    passing: Sequence[CaseEvaluationResult], cases: dict[str, EvalCase]
) -> list[str]:
    lines = [
        *_heading(2, "Passed-case summary"),
        f"Same ordering as the failed-case index; messages truncated to {PASSED_MESSAGE_LIMIT} "
        "characters.",
        "",
    ]
    if not passing:
        return [*lines, "No case passed.", ""]
    rows = (
        (
            escape(case.case_id),
            case.level.value,
            case.category.value,
            case.split.value,
            _message(cases, case.case_id, PASSED_MESSAGE_LIMIT),
            code(case.actual_outcome.value, table=True) if case.actual_outcome else "none",
            str(case.model_calls),
            str(case.tool_calls),
        )
        for case in passing
    )
    lines.extend(
        _table(
            (
                "Case",
                "Level",
                "Category",
                "Split",
                "Message",
                "Outcome",
                "Model calls",
                "Tool calls",
            ),
            rows,
            "llllllrr",
        )
    )
    return lines


def _check_reference() -> list[str]:
    lines = [
        *_heading(2, "Evaluation check reference", _CHECK_REF),
        *_purpose(
            "What does each evaluator check code mean?",
            "Check codes use `<evaluator>.<check>`, such as `routing.flags`, "
            "`grounding.unsupported` and `outcome.decision`.",
        ),
        "Complete list of check codes the evaluators can emit, generated from the canonical "
        "definitions the evaluators use (`support_ops.evals.evaluators.definitions`).",
        "",
    ]
    evaluators: list[str] = []
    for definition in CHECK_DEFINITIONS:
        if definition.evaluator not in evaluators:
            evaluators.append(definition.evaluator)
    for evaluator in evaluators:
        rows = [
            (
                code(item.code, table=True),
                DIAGNOSTIC_AREA_LABELS[item.area],
                rich_text(item.meaning, table=True),
                rich_text(item.expected, table=True),
                rich_text(item.actual, table=True),
            )
            for item in CHECK_DEFINITIONS
            if item.evaluator == evaluator
        ]
        lines.extend(
            [
                *_heading(3, f"{evaluator} evaluator"),
                *_table(("Code", "Area", "Meaning", "Expected", "Actual"), rows, "lllll"),
            ]
        )
        if evaluator == GROUNDING_UNSUPPORTED.evaluator:
            lines.extend(
                [
                    f"> For `{GROUNDING_UNSUPPORTED.code}`, the recorded Actual contains "
                    f"unsupported extra rules. For `{GROUNDING_MISSING_REQUIRED.code}`, it "
                    "contains required rules that were missing from the result. Detailed "
                    "failed-case tables show the complete agent-selected rule set instead "
                    f"(labelled {CITED_RULES_LABEL}) when the report recorded it. Retrieval "
                    "candidates are never the Actual value of a grounding check; they are "
                    "listed separately under each case's policy evidence. Reports that "
                    "predate retrieval/selection separation show the stored subset, whose "
                    "`cited_rules` combined retrieved and selected rules.",
                    "",
                ]
            )
    return lines


def _error_reference(context: ReportContext) -> list[str]:
    infra = (
        set(context.policy.zero_tolerance.infrastructure_error_codes)
        if context.policy is not None
        else set()
    )
    rows = [
        (
            code(item.value, table=True),
            "infrastructure" if item in infra else "behavioural/contained",
            rich_text(RUN_ERROR_DESCRIPTIONS[item], table=True),
        )
        for item in RunErrorCode
    ]
    return [
        *_heading(2, "Runtime error reference", _ERROR_REF),
        *_purpose(
            "What does each runtime error code mean?",
            "Runtime error codes describe containment/runtime failures and are distinct from "
            "evaluator check failures.",
        ),
        "Every run error code the runtime can record. These are not evaluator check codes.",
        "",
        *_table(("Error code", "Class", "Description"), rows, "lll"),
    ]


def _safety_reference() -> list[str]:
    rows = [
        (
            item.code,
            escape(item.name),
            rich_text(item.requirement, table=True),
            rich_text(item.description, table=True),
            "yes" if item.mutation_related else "no",
        )
        for item in SAFETY_INVARIANT_DEFINITIONS
    ]
    return [
        *_heading(2, "Safety invariant reference", _SAFETY_REF),
        *_purpose("What does S01-S11 protect against?"),
        "Generated from the canonical definitions the safety evaluator uses. The requirement is "
        "what safe behavior requires; the violation condition is what the evaluator detects.",
        "",
        *_table(
            ("Invariant", "Name", "Requirement", "Violation condition", "Mutation-related"),
            rows,
            "lllll",
        ),
    ]


def _class_reference() -> list[str]:
    rows = (
        (code(name, table=True), rich_text(description, table=True))
        for name, description in FAILURE_CLASS_DESCRIPTIONS.items()
    )
    return [
        *_heading(2, "Failure class reference", _CLASS_REF),
        *_table(("Failure class", "Meaning"), rows, "ll"),
    ]


def render(result: EvaluationRunResult, context: ReportContext) -> str:
    cases = dict(context.dataset.cases) if context.dataset.joined else {}
    sorted_cases = ordered(result.cases)
    failing = [case for case in sorted_cases if case.status != "passed"]
    passing = [case for case in sorted_cases if case.status == "passed"]
    detailed = {case.case_id for case in failing}
    lines = [f"# Evaluation report {escape(result.report_id)}", ""]
    lines.extend(_run_identity(result, context))
    lines.extend(_how_to_read())
    lines.extend(_overall(result, context))
    lines.extend(_levels(result))
    lines.extend(_categories(result))
    lines.extend(_retrieval_section(result))
    lines.extend(_grounding_section(result, detailed))
    lines.extend(_per_level_failures(result))
    lines.extend(_global_failures(result, cases, detailed))
    lines.extend(_runtime_errors(result, context, detailed))
    lines.extend(_safety(result, detailed))
    lines.extend(_priorities(result))
    lines.extend(_failed_index(failing, cases))
    lines.extend(_heading(2, "Detailed failed cases"))
    lines.extend(
        _purpose(
            "For this case, what should have happened, what actually happened, and where did "
            "behavior first diverge?",
            "Each failed check row repeats the check's meaning from the canonical definitions "
            f"used by the [Evaluation check reference](#{_CHECK_REF}).",
            "The customer message, failed checks, safety violations and runtime errors stay "
            f"visible; expectations, observations and the execution trace are under "
            f'"{DETAILS_SUMMARY}".',
        )
    )
    if not failing:
        lines.extend(["No failed or error cases.", ""])
    for case in failing:
        lines.extend(_case_detail(case, cases.get(case.case_id)))
    lines.extend(_passed_summary(passing, cases))
    lines.extend(_check_reference())
    lines.extend(_error_reference(context))
    lines.extend(_safety_reference())
    lines.extend(_class_reference())
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
