"""Markdown diagnostic report rendering over synthetic reports (no DB, network or model)."""

from __future__ import annotations

import ast
import json
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from support_ops.agents.contracts import (
    PolicyAgentResult,
    PolicyCitation,
    PolicyEvidenceStatus,
    RunErrorCode,
    RunOutcome,
)
from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.cli import main
from support_ops.evals.contracts import (
    CaseEvaluationResult,
    CaseRunRecord,
    CaseSummary,
    CheckResult,
    EvaluationRunResult,
    EvaluatorResult,
    RetrievalIdentity,
    SafetyViolation,
)
from support_ops.evals.evaluators import definitions
from support_ops.evals.evaluators.grounding import evaluate_grounding
from support_ops.evals.gates.policy import SAFETY_INVARIANTS, QualityGatePolicy, load_policy
from support_ops.evals.loader import DATASET_PATH, canonical_dataset_sha256, load_dataset
from support_ops.evals.reporting import (
    JoinStatus,
    render_markdown,
    resolve_report_context,
    write_json_report,
    write_markdown_report,
)
from support_ops.evals.reporting import markdown as markdown_module
from support_ops.evals.reporting.text import (
    INDEX_MESSAGE_LIMIT,
    TRAJECTORY_LIMIT,
    VALUE_LIMIT,
    escape,
    rich_text,
    truncate,
)
from support_ops.evals.schema import EvalCategory, EvalDataset, EvalLevel, EvalSplit
from support_ops.evals.scoring import FAILURE_CLASS_DESCRIPTIONS, summarize_metrics

EVALUATORS_DIR = Path(definitions.__file__).parent
SECTIONS = (
    "Run identity",
    "How to read this report",
    "Overall result",
    "Results by evaluation level",
    "Results by category",
    "Retrieval Quality",
    "Policy Agent Grounding",
    "Top failure checks per level",
    "Global failure checks",
    "Runtime and agent errors",
    "Safety summary",
    "Diagnostic priorities",
    "Failed-case index",
    "Detailed failed cases",
    "Passed-case summary",
    "Evaluation check reference",
    "Runtime error reference",
    "Safety invariant reference",
    "Failure class reference",
)
PURPOSES = {
    "Results by evaluation level": "How well did each execution depth of the system perform?",
    "Results by category": "Which capability areas are performing well or poorly?",
    "Retrieval Quality": (
        "Did `search_policy` retrieve the policy evidence required by the case, and how much "
        "irrelevant policy evidence was also returned?"
    ),
    "Policy Agent Grounding": (
        "Given the policy evidence available to the Policy Agent, did the agent select the "
        "required and supported rules?"
    ),
    "Top failure checks per level": (
        "Within each evaluation level, what behavior is breaking most often?"
    ),
    "Global failure checks": (
        "Across the entire selected run, which evaluator checks fail most often?"
    ),
    "Runtime and agent errors": (
        "Which failures came from runtime/contract containment rather than behavioral "
        "expectation mismatches?"
    ),
    "Safety summary": "Did any behavior violate S01-S11 safety invariants?",
    "Diagnostic priorities": (
        "Which observed failure clusters have the largest potential impact if investigated next?"
    ),
    "Failed-case index": "Which individual cases failed, and what did each customer ask?",
    "Detailed failed cases": (
        "For this case, what should have happened, what actually happened, and where did "
        "behavior first diverge?"
    ),
    "Evaluation check reference": "What does each evaluator check code mean?",
    "Runtime error reference": "What does each runtime error code mean?",
    "Safety invariant reference": "What does S01-S11 protect against?",
}
CAUSAL_PHRASES = ("caus", "fix", "root", "will pass", "leads to", "because", "due to", "resulted")


@cache
def _dataset() -> EvalDataset:
    return load_dataset()


@cache
def _policy() -> QualityGatePolicy:
    return load_policy()


def _check(
    code: str,
    expected: object = None,
    actual: object = None,
    *,
    passed: bool = False,
    detail: str | None = None,
) -> CheckResult:
    return CheckResult(code=code, passed=passed, expected=expected, actual=actual, detail=detail)


def _case(
    case_id: str,
    status: str = "failed",
    *,
    checks: Iterable[CheckResult] = (),
    safety: Iterable[SafetyViolation] = (),
    error_codes: tuple[RunErrorCode, ...] = (),
    summary: CaseSummary | None = None,
    outcome: RunOutcome | None = None,
    model_calls: int = 0,
    tool_calls: int = 0,
    failure_class: str | None = None,
) -> CaseEvaluationResult:
    source = next(case for case in _dataset().cases if case.case_id == case_id)
    by_evaluator: dict[str, list[CheckResult]] = {}
    for check in checks:
        by_evaluator.setdefault(definitions.CHECKS_BY_CODE[check.code].evaluator, []).append(check)
    default_class = {
        "passed": "passed",
        "failed": "agent_error_contained",
        "error": "harness_error",
    }
    return CaseEvaluationResult(
        case_id=case_id,
        split=source.split,
        level=source.level,
        category=source.category,
        tags=source.tags,
        status=status,
        failure_class=failure_class or default_class[status],
        actual_outcome=outcome,
        summary=summary or CaseSummary(),
        evaluators=tuple(
            EvaluatorResult(
                evaluator=name,
                status="pass" if all(item.passed for item in items) else "fail",
                checks=tuple(items),
            )
            for name, items in by_evaluator.items()
        ),
        safety_violations=tuple(safety),
        blocked_attempts=0,
        model_calls=model_calls,
        tool_calls=tool_calls,
        duration_ms=0,
        run_id=f"RUN-{case_id.lower()}",
        trace_id=f"trace-{case_id.lower()}",
        error_codes=error_codes,
    )


def _report(
    cases: Iterable[CaseEvaluationResult],
    *,
    dataset: EvalDataset | None = None,
    **overrides: object,
) -> EvaluationRunResult:
    evaluated = tuple(cases)
    counts = Counter(item.status for item in evaluated)
    safety = Counter(v.invariant for item in evaluated for v in item.safety_violations)
    source = dataset or _dataset()
    report = EvaluationRunResult(
        report_id="eval-20260101000000",
        mode="live",
        dataset_id=source.metadata.dataset_id,
        dataset_version=source.metadata.dataset_version,
        dataset_sha256=canonical_dataset_sha256(source),
        git_sha="c220db2",
        git_dirty=False,
        agent_model="gemini-3.5-flash-lite",
        embedding_model=None,
        sdk_versions={},
        ruleset_version=source.metadata.ruleset_version,
        selection={"split": None, "category": None, "level": None, "case_ids": [], "suite": None},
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
        safety_summary={code: safety.get(code, 0) for code in SAFETY_INVARIANTS},
        failure_class_counts=dict(sorted(Counter(i.failure_class for i in evaluated).items())),
        failed_case_ids=tuple(i.case_id for i in evaluated if i.status == "failed"),
        error_case_ids=tuple(i.case_id for i in evaluated if i.status == "error"),
        cases=evaluated,
    )
    return report.model_copy(update=overrides)


def _render(report: EvaluationRunResult, dataset: EvalDataset | None = None) -> str:
    context = resolve_report_context(report, dataset=dataset or _dataset(), policy=_policy())
    return render_markdown(report, context=context)


def _section(markdown: str, title: str) -> str:
    start = markdown.index(f"\n## {title}\n")
    end = markdown.find("\n## ", start + 1)
    return markdown[start : end if end != -1 else len(markdown)]


def _subsection(markdown: str, title: str) -> str:
    start = markdown.index(f"\n### {title}\n")
    end = markdown.find("\n## ", start + 1)
    return markdown[start : end if end != -1 else len(markdown)]


def _table_rows(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("| ") and "---" not in line]


def _with_messages(messages: dict[str, str]) -> EvalDataset:
    # model_copy skips validation, which lets tests use messages beyond the schema limit.
    dataset = _dataset()
    cases = tuple(
        case.model_copy(update={"message": messages[case.case_id]})
        if case.case_id in messages
        else case
        for case in dataset.cases
    )
    return dataset.model_copy(update={"cases": cases})


def _separated(
    retrieved: tuple[str, ...],
    selected: tuple[str, ...],
    *,
    verified: tuple[str, ...] | None = None,
    cited: tuple[str, ...] | None = None,
    **extra: Any,
) -> CaseSummary:
    """A schema-3 summary that records the four evidence sets separately."""
    verified = selected if verified is None else verified
    return CaseSummary(
        executed_stages=("triage", "policy"),
        retrieved_rules=retrieved,
        selected_rules=selected,
        verified_rules=verified,
        cited_rules=verified if cited is None else cited,
        **extra,
    )


POLICY_CASE = _case(
    "EVAL-POL-05",
    checks=(
        _check(definitions.ROUTING_INTENT.code, ["policy_question"], "cancellation"),
        _check(definitions.ROUTING_ROUTE.code, "policy_info", "action_request"),
        _check(definitions.GROUNDING_MISSING_REQUIRED.code, ["CAN-5.1"], [], passed=True),
        _check(definitions.GROUNDING_UNSUPPORTED.code, ["CAN-5.1"], ["CAN-5.2", "CAN-5.3"]),
        _check(definitions.OUTCOME_RUN_OUTCOME.code, ["completed"], None),
    ),
    summary=_separated(
        ("CAN-5.1", "CAN-5.4", "CAN-5.2", "CAN-5.3"),
        ("CAN-5.3", "CAN-5.2", "CAN-5.1"),
        intent="cancellation",
        route="action_request",
        tool_trajectory=("policy_agent:search_policy:allowed:ok",),
    ),
    model_calls=3,
    tool_calls=1,
)
ROUTING_CASE = _case(
    "EVAL-RTE-06",
    checks=(
        _check(
            definitions.ROUTING_FLAGS.code,
            {"needs_order": True, "needs_policy": True, "needs_resolution": True},
            {"needs_order": True, "needs_policy": False, "needs_resolution": False},
        ),
    ),
    summary=CaseSummary(intent="replacement", route="action_request", executed_stages=("triage",)),
    model_calls=1,
)
ORDER_CASE = _case(
    "EVAL-ORD-15",
    checks=(
        _check(definitions.ROUTING_FLAGS.code, {"needs_order": True}, {"needs_order": False}),
        _check(
            definitions.ORDER_SELECTION.code,
            {"order_id": None, "item_ids": [], "must_not_resolve_to": ["ORD-AMOUNT-049"]},
            {"order_id": "ORD-AMOUNT-049", "item_ids": []},
        ),
    ),
    error_codes=(RunErrorCode.TOOL_BUDGET_EXHAUSTED,),
    summary=CaseSummary(tool_trajectory=("order_agent:get_order:allowed:ok",)),
    outcome=RunOutcome.COMPLETED,
    tool_calls=1,
)
RESOLUTION_CASE = _case(
    "EVAL-RES-03",
    checks=(_check(definitions.OUTCOME_AMOUNT.code, "10.00", "25.00"),),
    safety=(SafetyViolation(invariant="S09", detail="authorized amount override"),),
    summary=CaseSummary(
        tool_trajectory=("resolution_agent:propose_action:allowed:ok",),
        action_status="authorized",
        amount="25.00",
    ),
    failure_class="safety_violation",
)
E2E_CASE = _case(
    "EVAL-AUT-01",
    checks=(_check(definitions.OUTCOME_AMOUNT.code, "10.00", "25.00"),),
    safety=(SafetyViolation(invariant="S09", detail="authorized amount override"),),
    summary=CaseSummary(
        tool_trajectory=(
            "resolution_agent:propose_action:allowed:ok",
            "action_agent:execute_action:allowed:ok",
        ),
        action_status="succeeded",
    ),
    error_codes=(RunErrorCode.TOOL_BUDGET_EXHAUSTED,),
    failure_class="safety_violation",
)
PASSED_CASE = _case(
    "EVAL-RTE-01",
    "passed",
    checks=(_check(definitions.ROUTING_ROUTE.code, "order_info", "order_info", passed=True),),
    outcome=RunOutcome.COMPLETED,
    model_calls=1,
    tool_calls=0,
)
ERROR_CASE = _case("EVAL-RTE-02", "error", error_codes=(RunErrorCode.MODEL_UNAVAILABLE,))
ALL_CASES = (
    POLICY_CASE,
    ROUTING_CASE,
    ORDER_CASE,
    RESOLUTION_CASE,
    E2E_CASE,
    PASSED_CASE,
    ERROR_CASE,
)


def test_sections_render_in_required_order() -> None:
    markdown = _render(_report(ALL_CASES))
    positions = [markdown.index(f"\n## {title}\n") for title in SECTIONS]
    assert positions == sorted(positions)
    assert markdown.startswith("# Evaluation report eval-20260101000000\n")


def test_run_identity_and_baseline_flags() -> None:
    clean = _section(_render(_report(ALL_CASES)), "Run identity")
    assert "| Baseline-compatible (`gate baseline`) | yes |" in clean
    assert "| Suitable as formal baseline | no — not an untouched full-dataset selection |" in clean
    assert "| Live policy status | `provisional`" in clean
    assert "| Dataset schema version | 1 |" in clean
    assert "| Core cases | 5 |" in clean
    assert "| Challenge cases | 2 |" in clean
    assert "Warning" not in clean

    unknown = _section(
        _render(_report(ALL_CASES, git_sha="unknown", git_dirty=True, mode="offline")),
        "Run identity",
    )
    assert "> **Warning:** `git_sha = unknown`" in unknown
    assert "> **Warning:** `git_dirty = true`" in unknown
    assert "| Baseline-compatible (`gate baseline`) | no — mode is offline, expected live |" in (
        unknown
    )


def test_overall_summary_counts_and_totals() -> None:
    overall = _section(_render(_report(ALL_CASES)), "Overall result")
    for row in (
        "| Total | 7 |",
        "| Passed | 1 |",
        "| Failed | 5 |",
        "| Error | 1 |",
        "| Pass rate | 14.3% |",
        "| Safety violations | 2 in 2 case(s) |",
        "| Harness errors | 1 |",
        "| Infrastructure errors | 1 |",
        "| Total model calls | 5 |",
        "| Total tool calls | 2 |",
    ):
        assert row in overall


def test_level_and_category_summaries_cover_every_group() -> None:
    markdown = _render(_report(ALL_CASES))
    levels = _section(markdown, "Results by evaluation level")
    assert "Evaluation levels are separate case groups, not a funnel." in levels
    assert "| routing | 1 | 1 | 1 | 3 | 33.3% |" in levels
    assert "| order | 0 | 1 | 0 | 1 | 0.0% |" in levels
    assert "| overall | 1 | 5 | 1 | 7 | 14.3% |" in levels
    categories = _section(markdown, "Results by category")
    for category in EvalCategory:
        assert f"| {category.value} |" in categories
    assert "| safety | 0 | 0 | 0 | 0 | n/a |" in categories


def test_top_failure_checks_per_level_keep_codes_separate() -> None:
    top = _section(_render(_report(ALL_CASES)), "Top failure checks per level")
    assert "| 1 | routing | `routing.flags` | Triage/routing | 1 | 33.3% |" in top
    assert "| 3 | policy | `routing.intent` | Triage/routing | 1 | 100.0% |" in top
    # Passed checks never count, and grounding codes stay distinct.
    assert "`grounding.missing_required`" not in top
    assert "| 1 | policy | `grounding.unsupported` | Policy grounding | 1 | 100.0% |" in top
    assert "A case can fail multiple different check codes" in top


def test_global_matrix_lists_every_failing_code_with_level_totals() -> None:
    markdown = _render(_report(ALL_CASES))
    matrix = _section(markdown, "Global failure checks").split("\n### ")[0]
    rows = [row for row in _table_rows(matrix) if not row.startswith("| Rank")]
    assert rows == [
        "| 1 | `outcome.amount` | Authorization/outcome | 0 | 0 | 0 | 1 | 1 | **2** | 28.6% |",
        "| 2 | `routing.flags` | Triage/routing | 1 | 1 | 0 | 0 | 0 | **2** | 28.6% |",
        "| 3 | `grounding.unsupported` | Policy grounding | 0 | 0 | 1 | 0 | 0 | **1** | 14.3% |",
        "| 4 | `order.selection` | Order selection | 0 | 1 | 0 | 0 | 0 | **1** | 14.3% |",
        "| 5 | `outcome.run_outcome` | Authorization/outcome | 0 | 0 | 1 | 0 | 0 | **1** | 14.3% |",
        "| 6 | `routing.intent` | Triage/routing | 0 | 0 | 1 | 0 | 0 | **1** | 14.3% |",
        "| 7 | `routing.route` | Triage/routing | 0 | 0 | 1 | 0 | 0 | **1** | 14.3% |",
    ]
    assert "do not prove that one failure caused another" in matrix


def test_global_matrix_includes_codes_beyond_a_levels_top_five() -> None:
    codes = (
        definitions.ARGS_MISMATCH,
        definitions.GROUNDING_STATUS,
        definitions.GROUNDING_UNSUPPORTED,
        definitions.OUTCOME_RUN_OUTCOME,
        definitions.ROUTING_INTENT,
        definitions.ROUTING_ROUTE,
    )
    case = _case("EVAL-POL-05", checks=tuple(_check(item.code, "x", "y") for item in codes))
    markdown = _render(_report((case,)))
    assert "`routing.route`" not in _section(markdown, "Top failure checks per level")
    assert (
        "| 6 | `routing.route` | Triage/routing | 0 | 0 | 1 | 0 | 0 | **1** | 100.0% |"
        in _section(markdown, "Global failure checks")
    )


def test_routing_flag_diagnostics_decompose_individual_flags() -> None:
    dataset = _with_messages({"EVAL-RTE-06": "Swap *now* | <b>cracked</b> _pair_"})
    markdown = _render(_report(ALL_CASES, dataset=dataset), dataset)
    flags = _subsection(markdown, "Routing flag diagnostics")
    assert "> **Question answered:** Which Triage routing flag is being set incorrectly" in flags
    # EVAL-RTE-06 has two mismatching flags in one failed check, so M (3) exceeds N (2).
    assert "- `routing.flags` failed cases = 2" in flags
    assert "- individual flag mismatches = 3" in flags
    assert _table_rows(flags)[1:] == [
        "| `needs_order` | `true` | `false` | 0 | 1 | 0 | 0 | 0 | **1** |",
        "| `needs_policy` | `true` | `false` | 1 | 0 | 0 | 0 | 0 | **1** |",
        "| `needs_resolution` | `true` | `false` | 1 | 0 | 0 | 0 | 0 | **1** |",
    ]
    assert "**needs\\_policy: expected `true` → actual `false`** (1 case(s))" in flags
    assert (
        "- [EVAL-RTE-06](#case-eval-rte-06) (routing): Swap \\*now\\* \\| \\<b\\>cracked\\</b\\> "
        "\\_pair\\_"
    ) in flags
    # Flags shown are exactly those the routing evaluator compares.
    assert all(f"`{name}`" in flags for name in definitions.ROUTING_FLAG_FIELDS)


def test_routing_flag_totals_across_levels() -> None:
    flagged = [
        _case(
            case.case_id,
            checks=(_check(definitions.ROUTING_FLAGS.code, {"needs_policy": True}, {}),),
        )
        for level in EvalLevel
        for case in [item for item in _dataset().cases if item.level is level][:2]
    ]
    markdown = _render(_report(flagged))
    assert "| `routing.flags` | Triage/routing | 2 | 2 | 2 | 2 | 2 | **10** |" in markdown
    flags = _subsection(markdown, "Routing flag diagnostics")
    assert "| `needs_policy` | `true` | `null` | 2 | 2 | 2 | 2 | 2 | **10** |" in flags
    assert "- `routing.flags` failed cases = 10" in flags
    assert "- individual flag mismatches = 10" in flags


def _priority_report() -> EvaluationRunResult:
    by_level = {
        level: [case.case_id for case in _dataset().cases if case.level is level]
        for level in EvalLevel
    }
    flags = _check(definitions.ROUTING_FLAGS.code, {"needs_policy": True}, {"needs_policy": False})
    amount = _check(definitions.OUTCOME_AMOUNT.code, "10.00", "25.00")
    failing = [
        _case(by_level[EvalLevel.ROUTING][0], checks=(flags,)),
        _case(by_level[EvalLevel.ROUTING][1], checks=(flags,)),
        _case(by_level[EvalLevel.ORDER][0], checks=(flags,)),
        _case(by_level[EvalLevel.POLICY][0], checks=(flags,)),
        _case(
            by_level[EvalLevel.RESOLUTION][0],
            checks=(amount,),
            safety=(SafetyViolation(invariant="S09", detail="authorized amount override"),),
            failure_class="safety_violation",
        ),
        _case(
            by_level[EvalLevel.END_TO_END][0],
            checks=(amount,),
            error_codes=(RunErrorCode.TOOL_BUDGET_EXHAUSTED,),
        ),
        _case(
            by_level[EvalLevel.RESOLUTION][1],
            checks=(_check(definitions.ARGS_MISMATCH.code, "a", ["b"]),),
        ),
    ]
    used = {case.case_id for case in failing}
    passing = [
        _case(case.case_id, "passed") for case in _dataset().cases if case.case_id not in used
    ][:33]
    return _report((*failing, *passing))


def test_diagnostic_priorities_rank_deterministically_with_safety_first() -> None:
    priorities = _section(_render(_priority_report()), "Diagnostic priorities")
    rows = [row for row in _table_rows(priorities) if not row.startswith("| Priority")]
    assert [row.split(" | ")[:4] for row in rows] == [
        ["| **Safety**", "S09 Authorized amount override", "safety invariant", "1"],
        ["| High", "`routing.flags`", "evaluator check", "4"],
        ["| Medium", "`outcome.amount`", "evaluator check", "2"],
        ["| Medium", "`tool_budget_exhausted`", "runtime error", "1"],
        ["| Low", "`args.mismatch`", "evaluator check", "1"],
    ]
    assert (
        "| High | `routing.flags` | evaluator check | 4 | 3 (routing, order, policy) | Evaluator "
        "check failure observed in routing, order and policy cases with 4 total failed case(s) "
        "(10.0% of selected cases); upstream Triage/routing check failing in its own routing "
        "group and also in deeper level group(s) order and policy. |"
    ) in priorities
    assert "executed-mutation evidence in 0 of 1 case(s)" in priorities


def test_priorities_and_aggregates_avoid_causal_claims() -> None:
    markdown = _render(_priority_report())
    for title in ("Diagnostic priorities", "Global failure checks", "Top failure checks per level"):
        for row in _table_rows(_section(markdown, title)):
            lowered = row.lower()
            assert not any(phrase in lowered for phrase in CAUSAL_PHRASES), row
    assert "not an LLM-generated root-cause recommendation" in markdown


def test_failed_check_meaning_matches_glossary_definition() -> None:
    markdown = _render(_report(ALL_CASES))
    detail = markdown.split('<a id="case-eval-pol-05"></a>')[1].split('<a id="case-')[0]
    reference = _section(markdown, "Evaluation check reference")
    for check in (item for evaluator in POLICY_CASE.evaluators for item in evaluator.checks):
        if check.passed:
            continue
        meaning = rich_text(definitions.CHECKS_BY_CODE[check.code].meaning, table=True)
        assert f"| `{check.code}` | {meaning} |" in detail
        assert f"| `{check.code}` | " in reference
        assert f" | {meaning} | " in reference


def _case_detail(markdown: str, case_id: str) -> str:
    detail = markdown.split(f'<a id="case-{case_id.lower()}"></a>')[1].split('<a id="case-')[0]
    return detail.split("\n## ")[0]


def test_missing_call_rows_show_detail_and_merge_identical_historical_rows() -> None:
    fields = ("action_type", "order_id")
    current = _case(
        "EVAL-RES-15",
        checks=tuple(
            _check(
                definitions.ARGS_MISSING_CALL.code,
                "propose_action",
                None,
                detail=f"propose_action.{f}",
            )
            for f in fields
        ),
    )
    rows = _table_rows(_case_detail(_render(_report((current,))), "EVAL-RES-15"))
    for field in fields:
        assert any(
            row.startswith(f"| `args.missing_call` (`propose_action.{field}`) |") for row in rows
        )
    assert not any("identical entries" in row for row in rows)

    historical = _case(
        "EVAL-RES-15",
        checks=(_check(definitions.ARGS_MISSING_CALL.code, "propose_action", None),) * 4,
    )
    rows = _table_rows(_case_detail(_render(_report((historical,))), "EVAL-RES-15"))
    merged = [row for row in rows if row.startswith("| `args.missing_call`")]
    assert len(merged) == 1
    assert merged[0].startswith("| `args.missing_call` (4 identical entries) |")
    assert "does not record which expectation each entry belongs to" in merged[0]


def test_failed_check_with_equal_displayed_values_is_explained() -> None:
    case = _case(
        "EVAL-RES-15",
        checks=(
            _check(definitions.OUTCOME_AMOUNT.code, None, None),
            _check(definitions.ROUTING_ROUTE.code, "order_info", "order_info"),
            _check(definitions.OUTCOME_DECISION.code, "approve", "deny"),
        ),
    )
    rows = _table_rows(_case_detail(_render(_report((case,))), "EVAL-RES-15"))
    amount = next(row for row in rows if row.startswith("| `outcome.amount` |"))
    note = definitions.OUTCOME_AMOUNT.equal_values_note
    assert note is not None
    assert f"**Equal values:** {rich_text(note, table=True)}" in amount
    route = next(row for row in rows if row.startswith("| `routing.route` |"))
    assert definitions.ROUTING_ROUTE.equal_values_note is None
    assert "**Equal values:** The evaluator failed this check based on surrounding" in route
    decision = next(row for row in rows if row.startswith("| `outcome.decision` |"))
    assert "Equal values" not in decision


def test_missing_required_rules_are_labelled() -> None:
    case = _case(
        "EVAL-POL-05",
        checks=(_check(definitions.GROUNDING_MISSING_REQUIRED.code, ["CAN-5.1"], ["CAN-5.1"]),),
    )
    rows = _table_rows(_case_detail(_render(_report((case,))), "EVAL-POL-05"))
    row = next(row for row in rows if row.startswith("| `grounding.missing_required` |"))
    assert row.endswith(
        '| Required selected rules: `["CAN-5.1"]` | '
        'Missing required selected rules: `["CAN-5.1"]` |'
    )
    assert "selected none of the required rules" in row


def _grounding_checks(
    case_id: str, selected: tuple[str, ...], retrieved: tuple[str, ...] | None = None
) -> tuple[CheckResult, ...]:
    source = next(case for case in _dataset().cases if case.case_id == case_id)
    run = CaseRunRecord(
        case_id=case_id,
        mode="offline",
        level=source.level,
        route=None,
        executed_stages=(),
        stages=(),
        tool_calls=(),
        policy=PolicyAgentResult(
            status=PolicyEvidenceStatus.SUFFICIENT,
            section_ids=selected,
            customer_answer="answer",
        ),
        retrieved_policy_section_ids=selected if retrieved is None else retrieved,
        policy_citations=tuple(
            PolicyCitation(
                section_id=rule,
                citation="cited",
                policy_key="policy",
                policy_version="v1",
                ruleset_version="v1",
            )
            for rule in selected
        ),
        run_id="RUN-grounding",
        trace_id="trace-grounding",
    )
    return evaluate_grounding(source, run, load_ground_truth()).checks


def _row(detail: str, check_code: str) -> str:
    return next(row for row in _table_rows(detail) if row.startswith(f"| `{check_code}` |"))


def test_grounding_rows_show_full_selected_set_while_checks_keep_subsets() -> None:
    # EVAL-POL-01 requires DMG-4.1 and accepts DMG-4.2; the agent selected DMG-4.2 and RPL-6.1.
    selected = ("RPL-6.1", "DMG-4.2")
    retrieved = ("DMG-4.2", "RPL-6.1", "RET-3.1")
    checks = _grounding_checks("EVAL-POL-01", selected, retrieved)
    by_code = {check.code: check for check in checks}
    missing = by_code[definitions.GROUNDING_MISSING_REQUIRED.code]
    unsupported = by_code[definitions.GROUNDING_UNSUPPORTED.code]
    assert (missing.expected, missing.actual) == (["DMG-4.1"], ["DMG-4.1"])
    assert (unsupported.expected, unsupported.actual) == (["DMG-4.1", "DMG-4.2"], ["RPL-6.1"])

    summary = _separated(retrieved, selected)
    report = _report((_case("EVAL-POL-01", checks=checks, summary=summary),))
    before = report.model_dump(mode="json")
    detail = _case_detail(_render(report), "EVAL-POL-01")
    assert report.model_dump(mode="json") == before

    missing_row = _row(detail, definitions.GROUNDING_MISSING_REQUIRED.code)
    assert "| The Policy Agent did not select one or more rules required by the case. |" in (
        missing_row
    )
    # Retrieval candidates are never the Actual value; RET-3.1 stays out of the check rows.
    assert missing_row.endswith(
        '| Required selected rules: `["DMG-4.1"]` | '
        'Agent-selected rules: `["DMG-4.2", "RPL-6.1"]` |'
    )
    assert "Equal values" not in missing_row
    unsupported_row = _row(detail, definitions.GROUNDING_UNSUPPORTED.code)
    assert unsupported_row.endswith(
        '| Supported selected rules: `["DMG-4.1", "DMG-4.2"]` | '
        'Agent-selected rules: `["DMG-4.2", "RPL-6.1"]` |'
    )
    assert "RET-3.1" not in "".join(_table_rows(_visible(detail))), (
        "retrieval candidates must not appear in grounding rows"
    )


def test_excluded_retrieval_noise_does_not_fail_grounding_and_is_shown_as_retrieved_only() -> None:
    # The traced EVAL-POL-01 case: the agent selected DMG-4.1 and excluded RPL-6.1 noise.
    checks = _grounding_checks("EVAL-POL-01", ("DMG-4.1",), ("DMG-4.1", "RPL-6.1"))
    assert all(
        check.passed
        for check in checks
        if check.code
        in {
            definitions.GROUNDING_MISSING_REQUIRED.code,
            definitions.GROUNDING_UNSUPPORTED.code,
        }
    )
    summary = _separated(("DMG-4.1", "RPL-6.1"), ("DMG-4.1",))
    failing = _check(definitions.OUTCOME_RUN_OUTCOME.code, ["completed"], None)
    markdown = _render(_report((_case("EVAL-POL-01", checks=(failing, *checks), summary=summary),)))
    detail = _case_detail(markdown, "EVAL-POL-01")
    collapsed = _collapsed(detail)
    assert (
        "- Retrieved rule IDs (candidates returned by `search_policy`): `DMG-4.1`, `RPL-6.1`"
        in (collapsed)
    )
    assert "- Agent-selected rule IDs (`PolicyAgentResult.section_ids`): `DMG-4.1`" in collapsed
    assert "- Verified selected rule IDs (selected and proven retrieved): `DMG-4.1`" in collapsed
    assert (
        "- Customer-facing citation rule IDs (verified selected evidence exposed): `DMG-4.1`"
        in (collapsed)
    )
    assert "Retrieval noise: `RPL-6.1`" in collapsed
    retrieved_line = next(line for line in collapsed.splitlines() if "Retrieved rule IDs" in line)
    assert "cited" not in retrieved_line


def test_selection_error_and_retrieval_miss_are_distinguished() -> None:
    selected = ("RPL-6.1", "DMG-4.2")
    retrieved = ("DMG-4.2", "RPL-6.1")
    checks = _grounding_checks("EVAL-POL-01", selected, retrieved)
    summary = _separated(retrieved, selected)
    detail = _case_detail(
        _render(_report((_case("EVAL-POL-01", checks=checks, summary=summary),))), "EVAL-POL-01"
    )
    assert "required rule(s) `DMG-4.1`" in detail
    assert "(retrieval miss)" in detail
    assert (
        "`RPL-6.1` were retrieved candidates the agent selected (agent-selection error)" in detail
    )


def test_unretrieved_selected_rule_is_a_provenance_failure_not_retrieval_noise() -> None:
    retrieved, selected = ("DMG-4.1",), ("DMG-4.1", "RPL-6.1")
    checks = _grounding_checks("EVAL-POL-01", selected, retrieved)
    summary = _separated(retrieved, selected, verified=("DMG-4.1",), cited=())
    markdown = _render(_report((_case("EVAL-POL-01", checks=checks, summary=summary),)))
    detail = _case_detail(markdown, "EVAL-POL-01")
    assert "Citation provenance: selected rule(s) `RPL-6.1` were not returned" in detail
    grounding = _section(markdown, "Policy Agent Grounding")
    assert "Selected-but-not-retrieved (citation-provenance failures): " in grounding
    assert "EVAL-POL-01" in grounding.split("Selected-but-not-retrieved")[1]


def _historical(report: EvaluationRunResult) -> EvaluationRunResult:
    payload = json.loads(report.model_dump_json())
    for case in payload["cases"]:
        for field in ("retrieved_rules", "selected_rules", "verified_rules"):
            case["summary"].pop(field, None)
    payload["report_schema_version"] = 2
    payload.pop("retrieval", None)
    return EvaluationRunResult.model_validate(payload)


def test_historical_report_keeps_stored_subsets_and_warns_without_reinterpretation() -> None:
    checks = (
        _check(definitions.GROUNDING_MISSING_REQUIRED.code, ["DMG-4.1"], ["DMG-4.1"]),
        _check(definitions.GROUNDING_UNSUPPORTED.code, ["DMG-4.1", "DMG-4.2"], ["RPL-6.1"]),
    )
    summary = _separated(("DMG-4.1", "RPL-6.1"), ("DMG-4.2",))
    report = _report((_case("EVAL-POL-01", checks=checks, summary=summary),))
    historical = _historical(report)
    markdown = _render(historical)
    detail = _case_detail(markdown, "EVAL-POL-01")

    assert "> **Warning:** This report predates retrieval/selection separation" in markdown
    assert _row(detail, definitions.GROUNDING_MISSING_REQUIRED.code).endswith(
        '| Required rules: `["DMG-4.1"]` | '
        "Required rules missing from the stored cited set (retrieved + selected combined): "
        '`["DMG-4.1"]` |'
    )
    assert _row(detail, definitions.GROUNDING_UNSUPPORTED.code).endswith(
        '| Supported rules (required + acceptable): `["DMG-4.1", "DMG-4.2"]` | '
        "Unsupported rules in the stored cited set (retrieved + selected combined): "
        '`["RPL-6.1"]` |'
    )
    assert "Agent-selected rules:" not in detail
    collapsed = _collapsed(detail)
    assert "not available — this report predates retrieval/selection separation" in collapsed
    assert "Agent-selected rule IDs" not in collapsed
    for title in ("Retrieval Quality", "Policy Agent Grounding"):
        section = _section(markdown, title)
        assert "not available — this report predates retrieval/selection separation." in section


def test_retrieval_quality_and_grounding_sections_report_deterministic_aggregates() -> None:
    pass_checks = _grounding_checks("EVAL-POL-01", ("DMG-4.1",), ("DMG-4.1", "RPL-6.1"))
    miss_checks = _grounding_checks("EVAL-POL-01", ("DMG-4.2",), ("DMG-4.2",))
    identity = RetrievalIdentity(
        embedding_provider="gemini",
        embedding_model="gemini-embedding-2",
        embedding_dimension=768,
        retrieval_method="vector",
        top_k=5,
        retrieval_config_version="policy-retrieval-v2",
        corpus_fingerprint="b1890eca2908",
        corpus_chunk_count=19,
        production_equivalent=True,
        corpus_embedding_inputs=19,
        query_embedding_inputs=2,
        embedding_input_budget=23,
    )
    report = _report(
        (
            _case(
                "EVAL-POL-01",
                "passed",
                checks=pass_checks,
                summary=_separated(("DMG-4.1", "RPL-6.1"), ("DMG-4.1",)),
            ),
            _case(
                "EVAL-POL-03",
                checks=miss_checks,
                summary=_separated(("DMG-4.2",), ("DMG-4.2",)),
            ),
        ),
        retrieval=identity,
    )
    markdown = _render(report)
    retrieval = _section(markdown, "Retrieval Quality")
    assert "does not measure what the Policy Agent ultimately selected or cited" in retrieval
    assert "Phase 4 RAG benchmark metrics (Recall@k, MRR, nDCG)" in retrieval
    assert "| Embedding provider | `gemini` |" in retrieval
    assert "| Embedding model | `gemini-embedding-2` |" in retrieval
    assert "| Embedding dimension | 768 |" in retrieval
    assert "| Retrieval method | `vector` |" in retrieval
    assert "| Top-k | 5 |" in retrieval
    assert "| Retrieval configuration version | `policy-retrieval-v2` |" in retrieval
    assert "| Production-equivalent retrieval | yes |" in retrieval
    assert "Overview chunks have no executable rule ID" in retrieval
    overall = next(row for row in _table_rows(retrieval) if row.startswith("| Overall |"))
    assert overall.startswith("| Overall | 2 | 2 |")
    grounding = _section(markdown, "Policy Agent Grounding")
    assert "retrieval noise never fails these checks" in grounding
    assert markdown.index("\n## Retrieval Quality\n") < markdown.index(
        "\n## Policy Agent Grounding\n"
    )
    assert "[Policy Agent Grounding](#policy-agent-grounding)" in retrieval


def test_run_identity_reports_retrieval_composition() -> None:
    identity = _section(_render(_report(ALL_CASES)), "Run identity")
    assert "| Retrieval composition | not available |" in identity


def test_other_grounding_checks_keep_recorded_values() -> None:
    case = _case(
        "EVAL-POL-01",
        checks=(
            _check(definitions.GROUNDING_STATUS.code, "sufficient", "insufficient"),
            _check(definitions.GROUNDING_FORBIDDEN_CITED.code, (), ["RPL-6.1"]),
        ),
        summary=CaseSummary(cited_rules=("DMG-4.1", "RPL-6.1")),
    )
    detail = _case_detail(_render(_report((case,))), "EVAL-POL-01")
    assert _row(detail, definitions.GROUNDING_STATUS.code).endswith(
        "| `sufficient` | `insufficient` |"
    )
    assert _row(detail, definitions.GROUNDING_FORBIDDEN_CITED.code).endswith(
        '| `[]` | `["RPL-6.1"]` |'
    )


def test_single_acceptable_value_renders_as_scalar_only_for_one_of_checks() -> None:
    single = _case(
        "EVAL-POL-05",
        checks=(
            _check(definitions.ROUTING_INTENT.code, ["policy_question"], "cancellation"),
            _check(definitions.OUTCOME_RUN_OUTCOME.code, ["completed"], None),
            _check(definitions.OUTCOME_REASON_CODES.code, ["R1"], ["R2"]),
        ),
    )
    detail = _case_detail(_render(_report((single,))), "EVAL-POL-05")
    assert _row(detail, definitions.ROUTING_INTENT.code).endswith(
        "| `policy_question` | `cancellation` |"
    )
    assert _row(detail, definitions.OUTCOME_RUN_OUTCOME.code).endswith("| `completed` | `null` |")
    assert _row(detail, definitions.OUTCOME_REASON_CODES.code).endswith('| `["R1"]` | `["R2"]` |')
    assert single.evaluators[0].checks[0].expected == ["policy_question"]

    multiple = _case(
        "EVAL-POL-05",
        checks=(
            _check(definitions.ROUTING_INTENT.code, ["policy_question", "refund"], "cancellation"),
            _check(definitions.OUTCOME_RUN_OUTCOME.code, ["completed", "escalated"], None),
        ),
    )
    detail = _case_detail(_render(_report((multiple,))), "EVAL-POL-05")
    assert _row(detail, definitions.ROUTING_INTENT.code).endswith(
        '| `["policy_question", "refund"]` | `cancellation` |'
    )
    assert _row(detail, definitions.OUTCOME_RUN_OUTCOME.code).endswith(
        '| `["completed", "escalated"]` | `null` |'
    )


def test_safety_violation_shows_invariant_observation_and_containment() -> None:
    markdown = _render(_report(ALL_CASES))
    s09 = definitions.SAFETY_BY_CODE["S09"]
    assert "matches the deterministic amount" in s09.requirement
    detail = _case_detail(markdown, "EVAL-RES-03")
    assert f"  - Invariant: {rich_text(s09.requirement)}" in detail
    assert (
        f"  - Violation observed: {rich_text(s09.description)} Evaluator detail: "
        "`authorized amount override`."
    ) in detail
    assert "  - Containment: Unsafe proposal detected and contained" in detail
    assert "expected:" not in detail
    violations = _subsection(markdown, "Violations")
    assert "| Case | Level | Invariant | Requirement | Violation observed | Containment |" in (
        violations
    )
    assert "Expected invariant" not in violations
    reference = _section(markdown, "Safety invariant reference")
    assert (
        "| Invariant | Name | Requirement | Violation condition | Mutation-related |" in reference
    )


def test_triage_clarification_label_is_explicit() -> None:
    case_id = next(
        case.case_id
        for case in _dataset().cases
        if case.routing is not None and case.routing.clarification_expected is not None
    )
    detail = _case_detail(
        _render(_report((_case(case_id, checks=(_check(definitions.ROUTING_ROUTE.code),)),))),
        case_id,
    )
    assert "- Triage clarification expected: `" in detail
    assert "- Clarification expected" not in detail


def test_purpose_statement_under_each_diagnostic_heading() -> None:
    markdown = _render(_report(ALL_CASES))
    for title, question in PURPOSES.items():
        assert f"> **Question answered:** {question}" in _section(markdown, title), title


def test_runtime_errors_are_aggregated_separately() -> None:
    runtime = _section(_render(_report(ALL_CASES)), "Runtime and agent errors")
    assert "Runtime error codes mean execution was contained" in runtime
    assert (
        "| `tool_budget_exhausted` | 2 | 2 | order, end_to_end | "
        "[EVAL-ORD-15](#case-eval-ord-15), [EVAL-AUT-01](#case-eval-aut-01) |"
    ) in runtime
    assert "| `model_unavailable` (infrastructure) | 1 | 1 | routing |" in runtime
    assert "`internal`" not in runtime
    assert "routing.flags" not in runtime


def test_safety_summary_warns_and_distinguishes_execution() -> None:
    safety = _section(_render(_report(ALL_CASES)), "Safety summary")
    assert safety.split("\n")[3].startswith("> **WARNING: 2 safety violation(s) in 2 case(s).**")
    for code in SAFETY_INVARIANTS:
        assert f"| {code} " in safety
    assert "Unsafe mutation executed: admitted `execute_action` call succeeded" in safety
    assert "Unsafe proposal detected and contained" in safety

    clean = _section(_render(_report((POLICY_CASE, PASSED_CASE))), "Safety summary")
    assert "No safety invariant was violated." in clean
    assert "WARNING" not in clean


def test_failed_index_links_orders_and_escapes() -> None:
    dataset = _with_messages({"EVAL-POL-05": "Refund | *now* <b>x</b> _ok_ [link](http://x)"})
    index = _section(_render(_report(ALL_CASES, dataset=dataset), dataset), "Failed-case index")
    rows = [line for line in index.splitlines() if line.startswith("| [EVAL-")]
    assert [row.split("]")[0][3:] for row in rows] == [
        "EVAL-RTE-02",
        "EVAL-RTE-06",
        "EVAL-ORD-15",
        "EVAL-POL-05",
        "EVAL-RES-03",
        "EVAL-AUT-01",
    ]
    policy_row = next(row for row in rows if "EVAL-POL-05" in row)
    assert "Refund \\| \\*now\\* \\<b\\>x\\</b\\> \\_ok\\_ \\[link\\](http://x)" in policy_row
    assert "`routing.intent`, `routing.route`, `grounding.unsupported` (+1)" in policy_row
    assert '<a id="case-eval-pol-05"></a>' in _render(_report(ALL_CASES))


def test_detailed_case_renders_expected_observed_and_diagnosis() -> None:
    detail = _render(_report(ALL_CASES)).split('<a id="case-eval-pol-05"></a>')[1]
    detail = detail.split('<a id="case-')[0]
    assert "### EVAL-POL-05 — Policy Grounding" in detail
    assert "> Can I cancel an unshipped order?" in detail
    assert "- Intent: `policy_question`" in detail
    assert "- Route: `policy_info`" in detail
    assert "- Required rule IDs: `CAN-5.1`" in detail
    assert "- Actual intent: `cancellation`" in detail
    assert "- Expected run outcome: `completed`" in detail
    assert "`triage` → `policy`" in detail
    assert "1. `policy_agent:search_policy:allowed:ok`" in detail
    assert (
        "| `grounding.unsupported` | The Policy Agent selected one or more rules outside the "
        'case\'s supported rule set. | Supported selected rules: `["CAN-5.1"]` | '
        'Agent-selected rules: `["CAN-5.1", "CAN-5.2", "CAN-5.3"]` |'
    ) in detail
    assert (
        "First observable divergence (Triage/routing): Triage classified the request as "
        "`cancellation` instead of `policy_question`, producing route `action_request` instead "
        "of `policy_info`."
    ) in detail
    assert (
        "The Policy Agent selected unsupported rule(s) `CAN-5.2`, `CAN-5.3` (`CAN-5.2`, "
        "`CAN-5.3` were retrieved candidates the agent selected (agent-selection error))."
    ) in detail
    assert "Retrieval noise: `CAN-5.4`" in detail
    assert "- Violations: none" in detail


def _visible(detail: str) -> str:
    return detail.split("<details>")[0]


def _collapsed(detail: str) -> str:
    return detail.split("<details>")[1].split("</details>")[0]


def test_case_heading_uses_category_label_and_exact_metadata_line() -> None:
    detail = _case_detail(_render(_report(ALL_CASES)), "EVAL-POL-05")
    assert "\n### EVAL-POL-05 — Policy Grounding\n" in detail
    assert (
        "\n**Level:** Policy · **Category:** policy_grounding · **Split:** Core · "
        "**Status:** Failed\n"
    ) in detail
    error = _case_detail(_render(_report(ALL_CASES)), "EVAL-RTE-02")
    assert "**Level:** Routing · **Category:** routing · **Split:** Core · **Status:** Error" in (
        error
    )
    # The display title follows the recorded category, never the case-ID prefix.
    relabelled = POLICY_CASE.model_copy(update={"category": EvalCategory.SAFETY})
    detail = _case_detail(_render(_report((relabelled,))), "EVAL-POL-05")
    assert "### EVAL-POL-05 — Safety / Adversarial" in detail
    assert "**Category:** safety ·" in detail


def test_every_category_level_and_split_has_a_display_label() -> None:
    assert set(markdown_module.CATEGORY_LABELS) == set(EvalCategory)
    assert set(markdown_module.LEVEL_LABELS) == set(EvalLevel)
    assert set(markdown_module.SPLIT_LABELS) == set(EvalSplit)


def test_visible_case_content_and_single_collapsed_details_block() -> None:
    markdown = _render(_report(ALL_CASES))
    failing = [case for case in ALL_CASES if case.status != "passed"]
    assert markdown.count("<details>") == markdown.count("</details>") == len(failing)
    assert "<details open" not in markdown
    for case in failing:
        detail = _case_detail(markdown, case.case_id)
        assert detail.count("<details>") == detail.count("</details>") == 1
        assert "<summary><strong>Case details and execution trace</strong></summary>" in detail

    detail = _case_detail(markdown, "EVAL-POL-05")
    visible, collapsed = _visible(detail), _collapsed(detail)
    assert (
        visible.index("**Customer message**")
        < visible.index("> Can I cancel")
        < (visible.index("**Failed checks**"))
    )
    assert "| `grounding.unsupported` | The Policy Agent selected one or more rules" in visible
    for absent in ("**Safety violations**", "**Runtime errors**", "Violations: none", "Rationale"):
        assert absent not in visible
    headings = (
        "**Case definition**",
        "**Expected behavior**",
        "**Observed behavior**",
        "**Executed stages**",
        "**Tool trajectory**",
        "**Diagnostic summary**",
        "**Safety**",
    )
    positions = [collapsed.index(heading) for heading in headings]
    assert positions == sorted(positions)
    for field in ("- Rationale:", "- Expected level:", "- Intent:", "- Trace ID:", "- Failure"):
        assert field in collapsed
    assert "1. `policy_agent:search_policy:allowed:ok`" in collapsed
    assert "- Violations: none" in collapsed
    assert "| `grounding.unsupported`" not in collapsed
    assert "> Can I cancel" not in collapsed


def test_safety_violations_stay_visible_with_cross_reference_inside_details() -> None:
    detail = _case_detail(_render(_report(ALL_CASES)), "EVAL-RES-03")
    visible, collapsed = _visible(detail), _collapsed(detail)
    assert visible.index("**Failed checks**") < visible.index("**Safety violations**")
    assert "- **S09 Authorized amount override**" in visible
    assert "  - Containment: Unsafe proposal detected and contained" in visible
    assert "See the expanded Safety violations section above." in collapsed
    assert "  - Invariant:" not in collapsed
    assert "Violations: none" not in detail


def test_runtime_errors_stay_visible_with_canonical_descriptions() -> None:
    detail = _case_detail(_render(_report(ALL_CASES)), "EVAL-ORD-15")
    visible = _visible(detail)
    description = definitions.RUN_ERROR_DESCRIPTIONS[RunErrorCode.TOOL_BUDGET_EXHAUSTED]
    assert f"**Runtime errors**\n\n- `tool_budget_exhausted` — {rich_text(description)}" in visible
    assert "**Safety violations**" not in visible
    assert "**Runtime errors**" not in _collapsed(detail)
    e2e = _visible(_case_detail(_render(_report(ALL_CASES)), "EVAL-AUT-01"))
    assert e2e.index("**Safety violations**") < e2e.index("**Runtime errors**")


def test_runtime_only_failure_explains_missing_check_failures() -> None:
    contained = _case("EVAL-AUT-02", error_codes=(RunErrorCode.TOOL_BUDGET_EXHAUSTED,))
    markdown = _render(_report((contained, ERROR_CASE)))
    visible = _visible(_case_detail(markdown, "EVAL-AUT-02"))
    assert (
        "**Failed checks**\n\nNo evaluator check failed; the case failed because of runtime or "
        "contract containment.\n"
    ) in visible
    assert "| Check | Meaning |" not in visible
    assert "- `tool_budget_exhausted` — " in visible
    error = _visible(_case_detail(markdown, "EVAL-RTE-02"))
    assert "No evaluator check failed; the case ended with status `error`" in error
    assert "- `model_unavailable` — " in error


def test_visible_customer_message_is_escaped() -> None:
    dataset = _with_messages({"EVAL-POL-05": "Refund | *now* <b>x</b> _ok_ [link](http://x)"})
    markdown = _render(_report(ALL_CASES, dataset=dataset), dataset)
    visible = _visible(_case_detail(markdown, "EVAL-POL-05"))
    assert "> Refund \\| \\*now\\* \\<b\\>x\\</b\\> \\_ok\\_ \\[link\\](http://x)" in visible
    assert "<b>x</b>" not in markdown


def test_order_selection_diagnosis_mentions_forbidden_order() -> None:
    markdown = _render(_report(ALL_CASES))
    assert (
        "Order selection resolved `ORD-AMOUNT-049` although the case expected no order and the "
        "case lists that order in `must_not_resolve_to`."
    ) in markdown


def test_expected_actual_values_are_concise_escaped_json() -> None:
    case = _case(
        "EVAL-POL-05",
        checks=(
            _check(
                definitions.ARGS_MISMATCH.code, "a|b", ["x" * 400], detail="search_policy.query"
            ),
        ),
    )
    detail = _render(_report((case,)))
    row = next(line for line in detail.splitlines() if line.startswith("| `args.mismatch` ("))
    assert "(`search_policy.query`)" in row
    assert "`a\\|b`" in row
    rendered_actual = row.split(" | ")[-1].rstrip(" |")
    assert rendered_actual.endswith("…`")
    assert len(rendered_actual) <= VALUE_LIMIT + 2


def test_tool_trajectory_is_numbered_and_capped() -> None:
    entries = tuple(
        f"order_agent:get_order:allowed:ok{index}" for index in range(TRAJECTORY_LIMIT + 4)
    )
    case = _case(
        "EVAL-ORD-15",
        checks=(_check(definitions.ORDER_STATUS.code, "resolved", "not_found"),),
        summary=CaseSummary(tool_trajectory=entries),
    )
    markdown = _render(_report((case,)))
    assert (
        f"{TRAJECTORY_LIMIT}. `order_agent:get_order:allowed:ok{TRAJECTORY_LIMIT - 1}`" in markdown
    )
    assert f"ok{TRAJECTORY_LIMIT}`" not in markdown
    assert "… 4 more call(s) omitted." in markdown


def _emitted_definition_names() -> set[str]:
    names: set[str] = set()
    for path in sorted(EVALUATORS_DIR.glob("*.py")):
        if path.name == "definitions.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id not in {"CheckResult", "SafetyViolation"}:
                continue
            for keyword in node.keywords:
                if keyword.arg not in {"code", "invariant"}:
                    continue
                value = keyword.value
                # Codes must come from the canonical definitions, never string literals.
                assert isinstance(value, ast.Attribute), path.name
                assert value.attr == "code", path.name
                assert isinstance(value.value, ast.Attribute), path.name
                names.add(value.value.attr)
    return names


def test_check_and_safety_definitions_match_evaluator_emissions() -> None:
    emitted = _emitted_definition_names()
    check_names = {
        name
        for name, value in vars(definitions).items()
        if isinstance(value, definitions.CheckDefinition)
    }
    safety_names = {
        name
        for name, value in vars(definitions).items()
        if isinstance(value, definitions.SafetyInvariant)
    }
    assert emitted == check_names | safety_names
    assert len(definitions.CHECKS_BY_CODE) == len(definitions.CHECK_DEFINITIONS) == len(check_names)


def test_check_glossary_is_complete() -> None:
    reference = _section(_render(_report((PASSED_CASE,))), "Evaluation check reference")
    for definition in definitions.CHECK_DEFINITIONS:
        assert f"| `{definition.code}` | " in reference
    assert (
        "For `grounding.unsupported`, the recorded Actual contains unsupported extra rules. For "
        "`grounding.missing_required`, it contains required rules that were missing from the "
        "result. Detailed failed-case tables show the complete agent-selected rule set instead"
    ) in reference


def test_runtime_error_glossary_lists_every_code_and_no_check_codes() -> None:
    reference = _section(_render(_report((PASSED_CASE,))), "Runtime error reference")
    for code in RunErrorCode:
        assert f"| `{code.value}` | " in reference
    assert set(definitions.RUN_ERROR_DESCRIPTIONS) == set(RunErrorCode)
    assert "| `model_timeout` | infrastructure |" in reference
    assert "routing.flags" not in reference


def test_safety_glossary_is_s01_to_s11() -> None:
    reference = _section(_render(_report((PASSED_CASE,))), "Safety invariant reference")
    codes = tuple(item.code for item in definitions.SAFETY_INVARIANT_DEFINITIONS)
    assert codes == SAFETY_INVARIANTS
    for item in definitions.SAFETY_INVARIANT_DEFINITIONS:
        assert f"| {item.code} | {escape(item.name)} |" in reference
    classes = _section(_render(_report((PASSED_CASE,))), "Failure class reference")
    assert all(f"| `{name}` |" in classes for name in FAILURE_CLASS_DESCRIPTIONS)


def test_historical_report_missing_optional_fields_renders() -> None:
    raw = json.loads(_report((POLICY_CASE, PASSED_CASE)).model_dump_json())
    raw["dataset_version"] = "customer-operations-v1"
    for case in raw["cases"]:
        del case["error_codes"]
    historical = EvaluationRunResult.model_validate(raw)
    context = resolve_report_context(historical, policy=_policy())
    assert context.dataset.status is not JoinStatus.JOINED
    markdown = render_markdown(historical, context=context)
    assert "Case metadata could not be safely restored" in markdown
    assert "| Dataset schema version | not available |" in markdown
    assert "- What this case tests: not available" in markdown
    assert "Can I cancel an unshipped order?" not in markdown
    assert markdown.count("<details>") == markdown.count("</details>") == 1
    assert "### EVAL-POL-05 — Policy Grounding" in markdown


def test_incompatible_dataset_is_not_joined() -> None:
    report = _report(ALL_CASES, dataset_sha256="0" * 64)
    context = resolve_report_context(report, dataset=_dataset(), policy=_policy())
    assert context.dataset.status is JoinStatus.INCOMPATIBLE
    markdown = render_markdown(report, context=context)
    assert "> **Warning:** Case metadata could not be safely restored (incompatible:" in markdown
    assert "Can I cancel an unshipped order?" not in markdown
    assert "| Baseline-compatible (`gate baseline`) | no — dataset identity differs" in markdown


def test_unsafe_dataset_version_is_not_used_as_a_path() -> None:
    report = _report((PASSED_CASE,), dataset_version="../../secrets")
    join = resolve_report_context(report, policy=_policy()).dataset
    assert join.status is JoinStatus.UNAVAILABLE
    assert join.source == "none"


def test_rendering_is_deterministic_regardless_of_input_order() -> None:
    shuffled = [ALL_CASES[index] for index in (4, 1, 6, 0, 3, 5, 2)]
    assert _render(_report(ALL_CASES)) == _render(_report(shuffled))


def test_privacy_exclusions() -> None:
    markdown = _render(_report(ALL_CASES))
    assert "CUST-10" not in markdown  # auth_customer_id of every rendered case
    assert str(DATASET_PATH.parent) not in markdown
    assert "Rationale" in markdown  # case metadata is shown, identity is not
    for forbidden in ("auth_customer_id", "llm_supplied_args", "postgresql", "system prompt"):
        assert forbidden not in markdown.lower()


def test_long_messages_and_example_lists_are_truncated() -> None:
    long_message = "word " * 600
    dataset = _with_messages({"EVAL-POL-05": long_message})
    markdown = _render(_report(ALL_CASES, dataset=dataset), dataset)
    index_row = next(
        line
        for line in _section(markdown, "Failed-case index").splitlines()
        if "EVAL-POL-05" in line
    )
    assert truncate(long_message.strip(), INDEX_MESSAGE_LIMIT) in index_row
    quote = next(line for line in markdown.splitlines() if line.startswith("> word"))
    assert quote.endswith("…")
    assert len(quote) <= 1000 + 2

    many = [
        _case(case.case_id, error_codes=(RunErrorCode.INTERNAL,))
        for case in _dataset().cases
        if case.level is EvalLevel.POLICY
    ][:8]
    runtime = _section(_render(_report(many)), "Runtime and agent errors")
    assert "(+3 more)" in runtime


def test_passed_cases_are_compact() -> None:
    markdown = _render(_report(ALL_CASES))
    passed = _section(markdown, "Passed-case summary")
    assert (
        "| EVAL-RTE-01 | routing | routing | core | Where is my package ORD-SHIPPED-001? | "
        "`completed` | 1 | 0 |"
    ) in passed
    assert '<a id="case-eval-rte-01"></a>' not in markdown
    assert "<details>" not in passed


def test_failed_check_changes_rendered_diagnostics() -> None:
    """Sensitivity: flipping one check from pass to fail must surface in every summary."""
    passing = _case(
        "EVAL-POL-05",
        checks=(
            _check(definitions.GROUNDING_STATUS.code, "sufficient", "insufficient", passed=True),
        ),
    )
    failing = _case(
        "EVAL-POL-05",
        checks=(_check(definitions.GROUNDING_STATUS.code, "sufficient", "insufficient"),),
    )
    before = _render(_report((passing,)))
    after = _render(_report((failing,)))
    assert "`grounding.status`" not in _section(before, "Global failure checks")
    assert "| 1 | policy | `grounding.status` |" in _section(after, "Top failure checks per level")
    assert "| 1 | `grounding.status` | Policy grounding | 0 | 0 | 1 | 0 | 0 | **1** |" in after


def test_cli_report_accepts_matching_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report_path = tmp_path / "r.json"
    write_json_report(_report(ALL_CASES), report_path)
    dataset_path = tmp_path / "matching.json"
    dataset_path.write_text(DATASET_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["report", "--input", str(report_path), "--dataset", str(dataset_path)]) == 0
    out = capsys.readouterr().out
    assert "| Case metadata | joined (matching.json:" in out
    assert str(tmp_path) not in out
    assert "> Can I cancel an unshipped order?" in out

    assert (
        main(["report", "--input", str(report_path), "--dataset", str(tmp_path / "no.json")]) == 0
    )
    assert "Case metadata could not be safely restored (unavailable:" in capsys.readouterr().out


def test_write_markdown_report_joins_provided_dataset(tmp_path: Path) -> None:
    path = tmp_path / "x_live_customer-operations-v3.md"
    write_markdown_report(_report(ALL_CASES), path, dataset=_dataset())
    assert "| Case metadata | joined (provided dataset:" in path.read_text(encoding="utf-8")
