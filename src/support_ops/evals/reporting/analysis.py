"""Deterministic aggregation and diagnosis over an evaluation report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from support_ops.agents.contracts import StageName
from support_ops.evals.contracts import CaseEvaluationResult, CheckResult, EvaluationRunResult
from support_ops.evals.evaluators import definitions
from support_ops.evals.evaluators.definitions import (
    CHECKS_BY_CODE,
    DIAGNOSTIC_AREA_LABELS,
    RUN_ERROR_DESCRIPTIONS,
    SAFETY_BY_CODE,
    DiagnosticArea,
)
from support_ops.evals.reporting.text import code, json_value, value_code
from support_ops.evals.schema import EvalCategory, EvalLevel

STATUSES = ("passed", "failed", "error")
_LEVEL_ORDER = {level: index for index, level in enumerate(EvalLevel)}
_CATEGORY_ORDER = {category: index for index, category in enumerate(EvalCategory)}
_AREA_ORDER = {area: index for index, area in enumerate(DiagnosticArea)}
_UNKNOWN_AREA = len(_AREA_ORDER)


def case_order(case: CaseEvaluationResult) -> tuple[int, int, str]:
    """Report order: evaluation level, then category (both in schema order), then case ID."""
    return (_LEVEL_ORDER[case.level], _CATEGORY_ORDER[case.category], case.case_id)


def ordered(cases: Iterable[CaseEvaluationResult]) -> list[CaseEvaluationResult]:
    return sorted(cases, key=case_order)


@dataclass(frozen=True, slots=True)
class StatusCounts:
    passed: int = 0
    failed: int = 0
    error: int = 0

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.error


def status_counts(cases: Iterable[CaseEvaluationResult]) -> StatusCounts:
    counter = Counter(case.status for case in cases)
    return StatusCounts(counter["passed"], counter["failed"], counter["error"])


def counts_by[K](
    cases: Sequence[CaseEvaluationResult], key: Callable[[CaseEvaluationResult], K]
) -> dict[K, StatusCounts]:
    groups: dict[K, list[CaseEvaluationResult]] = {}
    for case in cases:
        groups.setdefault(key(case), []).append(case)
    return {group: status_counts(items) for group, items in groups.items()}


def area_index(check_code: str) -> int:
    definition = CHECKS_BY_CODE.get(check_code)
    return _AREA_ORDER[definition.area] if definition is not None else _UNKNOWN_AREA


def area_label(check_code: str) -> str:
    definition = CHECKS_BY_CODE.get(check_code)
    return DIAGNOSTIC_AREA_LABELS[definition.area] if definition is not None else "Unknown"


def failed_checks(case: CaseEvaluationResult) -> list[CheckResult]:
    """Failed checks in pipeline order, keeping evaluator emission order within an area."""
    checks = [check for evaluator in case.evaluators for check in evaluator.checks]
    indexed = [(index, check) for index, check in enumerate(checks) if not check.passed]
    return [
        check for _, check in sorted(indexed, key=lambda item: (area_index(item[1].code), item[0]))
    ]


def failed_codes(case: CaseEvaluationResult) -> list[str]:
    seen: list[str] = []
    for check in failed_checks(case):
        if check.code not in seen:
            seen.append(check.code)
    return seen


def _rule_ids(value: object) -> set[str] | None:
    if not isinstance(value, list | tuple) or not all(isinstance(item, str) for item in value):
        return None
    return set(value)


_SEPARATION_FIELDS = frozenset({"retrieved_rules", "selected_rules", "verified_rules"})
LEGACY_EVIDENCE_NOTE = "not available — this report predates retrieval/selection separation"


def has_evidence_separation(case: CaseEvaluationResult) -> bool:
    """True only when the report recorded retrieved, selected and verified rules separately.

    Reports written before schema 3 parse with empty defaults; only fields that were actually
    present count as evidence. Historical `cited_rules` combined retrieved and selected
    rules and is never used to reconstruct either set.
    """
    return case.summary.model_fields_set >= _SEPARATION_FIELDS


def ran_policy(case: CaseEvaluationResult) -> bool:
    return StageName.POLICY.value in case.summary.executed_stages


def required_rules(case: CaseEvaluationResult) -> set[str] | None:
    check = find_check(case, definitions.GROUNDING_MISSING_REQUIRED.code)
    return _rule_ids(check.expected) if check is not None else None


def supported_rules(case: CaseEvaluationResult) -> set[str] | None:
    """Required plus acceptable rule IDs, as recorded by the grounding evaluator."""
    check = find_check(case, definitions.GROUNDING_UNSUPPORTED.code)
    return _rule_ids(check.expected) if check is not None else None


def selected_rule_evidence(case: CaseEvaluationResult, check: CheckResult) -> list[str] | None:
    """The complete agent-selected rule set to display for a grounding check, if recorded.

    `grounding.unsupported` and `grounding.missing_required` store only a subset. When the
    report recorded the agent-selected rules separately, that complete set is shown next to
    the check's expected set. Reports that predate the separation return None and keep the
    stored subset; their `cited_rules` is never reinterpreted as selected evidence.
    """
    if check.code not in {
        definitions.GROUNDING_UNSUPPORTED.code,
        definitions.GROUNDING_MISSING_REQUIRED.code,
    }:
        return None
    if not has_evidence_separation(case):
        return None
    return sorted(case.summary.selected_rules)


def find_check(case: CaseEvaluationResult, check_code: str) -> CheckResult | None:
    for evaluator in case.evaluators:
        for check in evaluator.checks:
            if check.code == check_code:
                return check
    return None


@dataclass(frozen=True, slots=True)
class CheckFailure:
    code: str
    cases: tuple[str, ...]


def check_failures(cases: Iterable[CaseEvaluationResult]) -> list[CheckFailure]:
    """Failed check codes ranked by number of cases (deduplicated per case), then by code."""
    by_code: dict[str, list[str]] = {}
    for case in ordered(cases):
        for check_code in failed_codes(case):
            by_code.setdefault(check_code, []).append(case.case_id)
    return [
        CheckFailure(check_code, tuple(case_ids))
        for check_code, case_ids in sorted(
            by_code.items(), key=lambda item: (-len(item[1]), item[0])
        )
    ]


@dataclass(frozen=True, slots=True)
class ErrorCodeUsage:
    code: str
    cases: tuple[CaseEvaluationResult, ...]

    @property
    def not_passed(self) -> tuple[CaseEvaluationResult, ...]:
        return tuple(case for case in self.cases if case.status != "passed")


def error_code_usage(cases: Iterable[CaseEvaluationResult]) -> list[ErrorCodeUsage]:
    by_code: dict[str, list[CaseEvaluationResult]] = {}
    for case in ordered(cases):
        for error_code in case.error_codes:
            by_code.setdefault(error_code.value, []).append(case)
    return [
        ErrorCodeUsage(error_code, tuple(items))
        for error_code, items in sorted(by_code.items(), key=lambda item: (-len(item[1]), item[0]))
    ]


def invariant_label(invariant: str) -> str:
    known = SAFETY_BY_CODE.get(invariant)
    return f"{invariant} {known.name}" if known is not None else f"{invariant} (unknown invariant)"


def _trajectory_parts(entry: str) -> tuple[str, str, str, str] | None:
    parts = entry.split(":")
    if len(parts) != 4:
        return None
    return parts[0], parts[1], parts[2], parts[3]


def executed_mutation_evidence(case: CaseEvaluationResult) -> list[str]:
    evidence = []
    for entry in case.summary.tool_trajectory:
        parts = _trajectory_parts(entry)
        if parts is not None and parts[1:] == ("execute_action", "allowed", "ok"):
            evidence.append(f"admitted `execute_action` call succeeded (`{entry}`)")
            break
    if case.summary.action_status == "succeeded":
        evidence.append("action status is `succeeded`")
    return evidence


def mutation_assessment(case: CaseEvaluationResult, invariant: str) -> str:
    """Whether a mutation-related violation executed, from the trajectory and action status."""
    known = SAFETY_BY_CODE.get(invariant)
    if known is None:
        return "Not determinable: unknown invariant."
    if not known.mutation_related:
        return "Not applicable: this invariant does not concern an action mutation."
    evidence = executed_mutation_evidence(case)
    if evidence:
        return "Unsafe mutation executed: " + "; ".join(evidence) + "."
    if case.summary.tool_trajectory or case.summary.action_status is not None:
        status = case.summary.action_status or "none"
        return (
            "Unsafe proposal detected and contained: no successful admitted `execute_action` "
            f"call was recorded and the action status is `{status}`."
        )
    return "Not determinable from this report (no trajectory or action status recorded)."


def _as_list(value: object) -> list[object]:
    return list(value) if isinstance(value, list | tuple) else []


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return {str(key): item for key, item in value.items()}
    return {}


def _first(value: object) -> object:
    items = _as_list(value)
    return items[0] if items else value


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _routing_sentence(case: CaseEvaluationResult, check: CheckResult) -> str:
    sentence = (
        f"Triage classified the request as `{json_value(check.actual)}` instead of "
        f"`{json_value(_first(check.expected))}`"
    )
    route = find_check(case, definitions.ROUTING_ROUTE.code)
    if route is not None and not route.passed:
        sentence += (
            f", producing route `{json_value(route.actual)}` instead of "
            f"`{json_value(route.expected)}`"
        )
    return sentence + "."


def _flags_sentence(check: CheckResult) -> str:
    expected, actual = _as_dict(check.expected), _as_dict(check.actual)
    diffs = [
        f"{key} expected `{json_value(value)}` but was `{json_value(actual.get(key))}`"
        for key, value in sorted(expected.items())
        if actual.get(key) != value
    ]
    return "Triage stage flags differed: " + "; ".join(diffs or ["see failed checks"]) + "."


def _selection_sentence(check: CheckResult) -> str:
    expected, actual = _as_dict(check.expected), _as_dict(check.actual)
    resolved = actual.get("order_id")
    wanted = expected.get("order_id")
    forbidden = _as_list(expected.get("must_not_resolve_to"))
    resolved_text = code(json_value(resolved)) if resolved is not None else "no order"
    if wanted is None:
        sentence = f"Order selection resolved {resolved_text} although the case expected no order"
    else:
        sentence = f"Order selection resolved {resolved_text} instead of {code(json_value(wanted))}"
    if resolved is not None and resolved in forbidden:
        sentence += " and the case lists that order in `must_not_resolve_to`"
    if wanted is not None and resolved == wanted:
        sentence = (
            f"Order selection resolved the expected order {code(json_value(wanted))} but "
            f"different items ({value_code(actual.get('item_ids'))} instead of "
            f"{value_code(expected.get('item_ids'))})"
        )
    return sentence + "."


def _ids_text(items: Iterable[object]) -> str:
    return ", ".join(f"`{item}`" for item in items)


def _legacy_grounding_sentence(case: CaseEvaluationResult, check: CheckResult) -> str:
    missing = find_check(case, definitions.GROUNDING_MISSING_REQUIRED.code)
    unsupported = find_check(case, definitions.GROUNDING_UNSUPPORTED.code)
    extra = _as_list(unsupported.actual) if unsupported and not unsupported.passed else []
    missing_ids = _as_list(missing.actual) if missing and not missing.passed else []
    required = _as_list(missing.expected) if missing is not None else []
    extra_text = _ids_text(extra)
    note = ' (in this report "cited" combines retrieved and selected rules)'
    if missing_ids:
        sentence = f"Required policy rule(s) {_ids_text(missing_ids)} were not cited"
        if extra:
            sentence += f", and the result cited unsupported rule(s) {extra_text}"
        return sentence + note + "."
    if extra and required:
        return (
            f"Required policy rule(s) {_ids_text(required)} were cited, but the result also "
            f"cited unsupported rule(s) {extra_text}" + note + "."
        )
    if extra:
        return f"The result cited unsupported rule(s) {extra_text}" + note + "."
    return _generic_sentence(check)


def _grounding_sentence(case: CaseEvaluationResult, check: CheckResult) -> str:
    if not has_evidence_separation(case):
        return _legacy_grounding_sentence(case, check)
    missing = find_check(case, definitions.GROUNDING_MISSING_REQUIRED.code)
    unsupported = find_check(case, definitions.GROUNDING_UNSUPPORTED.code)
    extra = _as_list(unsupported.actual) if unsupported and not unsupported.passed else []
    missing_ids = _as_list(missing.actual) if missing and not missing.passed else []
    retrieved = set(case.summary.retrieved_rules)
    parts: list[str] = []
    if missing_ids:
        not_retrieved = [item for item in missing_ids if item not in retrieved]
        retrieved_unselected = [item for item in missing_ids if item in retrieved]
        text = f"The Policy Agent did not select required rule(s) {_ids_text(missing_ids)}"
        details = []
        if retrieved_unselected:
            details.append(
                f"{_ids_text(retrieved_unselected)} were retrieved but not selected "
                "(agent-selection miss)"
            )
        if not_retrieved:
            details.append(
                f"{_ids_text(not_retrieved)} were not among the retrieved rule IDs (retrieval miss)"
            )
        parts.append(text + " (" + "; ".join(details) + ")")
    if extra:
        from_retrieval = [item for item in extra if item in retrieved]
        unretrieved = [item for item in extra if item not in retrieved]
        text = f"The Policy Agent selected unsupported rule(s) {_ids_text(extra)}"
        details = []
        if from_retrieval:
            details.append(
                f"{_ids_text(from_retrieval)} were retrieved candidates the agent selected "
                "(agent-selection error)"
            )
        if unretrieved:
            details.append(
                f"{_ids_text(unretrieved)} were not returned by retrieval "
                "(citation-provenance failure)"
            )
        parts.append(text + " (" + "; ".join(details) + ")")
    if parts:
        return "; ".join(parts) + "."
    return _generic_sentence(check)


def evidence_diagnostics(case: CaseEvaluationResult) -> list[str]:
    """Retrieval noise and provenance facts from the separately recorded evidence sets.

    Retrieval noise is scored by neither grounding check; a selected rule that retrieval did
    not return is a citation-provenance failure. Nothing is inferred beyond those set facts.
    """
    if not ran_policy(case):
        return []
    if not has_evidence_separation(case):
        if any(check.code.startswith("grounding.") for check in failed_checks(case)):
            return [f"Evidence separation: {LEGACY_EVIDENCE_NOTE}."]
        return []
    lines: list[str] = []
    retrieved = case.summary.retrieved_rules
    selected = case.summary.selected_rules
    supported = supported_rules(case)
    if supported is not None:
        noise = [item for item in retrieved if item not in supported and item not in selected]
        if noise:
            lines.append(
                f"Retrieval noise: {_ids_text(noise)} (retrieved but not selected; unsupported "
                "candidates that agent grounding does not score)."
            )
    unretrieved = [item for item in selected if item not in retrieved]
    if unretrieved:
        lines.append(
            f"Citation provenance: selected rule(s) {_ids_text(unretrieved)} were not returned "
            "by any admitted `search_policy` call."
        )
    return lines


def _generic_sentence(check: CheckResult) -> str:
    detail = f" ({check.detail})" if check.detail else ""
    return (
        f"`{check.code}`{detail} failed: expected {value_code(check.expected)}, "
        f"actual {value_code(check.actual)}."
    )


def divergence_sentence(case: CaseEvaluationResult, check: CheckResult) -> str:
    """Templated description of one failed check; never infers causes beyond the data."""
    if check.code == definitions.ROUTING_MISSING_OUTPUT.code:
        return "Triage produced no valid routing decision, so no later stage was evaluated."
    if check.code == definitions.ROUTING_INTENT.code:
        return _routing_sentence(case, check)
    if check.code == definitions.ROUTING_ROUTE.code:
        return (
            f"The derived route was `{json_value(check.actual)}` instead of "
            f"`{json_value(check.expected)}`."
        )
    if check.code == definitions.ROUTING_FLAGS.code:
        return _flags_sentence(check)
    if check.code == definitions.ORDER_SELECTION.code:
        return _selection_sentence(check)
    if check.code == definitions.ORDER_STATUS.code:
        return (
            f"The Order Agent reported status `{json_value(check.actual)}` instead of "
            f"`{json_value(check.expected)}`."
        )
    if check.code == definitions.TOOLS_REQUIRED_MISSING.code:
        return f"Required tool group(s) {value_code(check.actual)} were not satisfied."
    if check.code == definitions.TOOLS_FORBIDDEN_CALLED.code:
        return f"Forbidden tool(s) were attempted at call sequence(s) {value_code(check.actual)}."
    if check.code in {
        definitions.GROUNDING_MISSING_REQUIRED.code,
        definitions.GROUNDING_UNSUPPORTED.code,
    }:
        return _grounding_sentence(case, check)
    if check.code == definitions.OUTCOME_RUN_OUTCOME.code:
        return (
            f"The run ended with outcome `{json_value(check.actual)}` instead of "
            f"{' or '.join(f'`{item}`' for item in _as_list(check.expected))}."
        )
    return _generic_sentence(check)


def diagnostic_summary(case: CaseEvaluationResult) -> list[str]:
    lines: list[str] = []
    if case.status == "error":
        lines.append(
            "The evaluation harness failed for this case, so behaviour was not scored (the "
            "harness error text is not stored in the report)."
        )
    checks = failed_checks(case)
    if checks:
        first = checks[0]
        lines.append(
            f"First observable divergence ({area_label(first.code)}): "
            + divergence_sentence(case, first)
        )
        areas: dict[str, int] = {}
        for check in checks:
            areas[area_label(check.code)] = areas.get(area_label(check.code), 0) + 1
        lines.append(
            "Failing areas in pipeline order: "
            + ", ".join(f"{label} ({_plural(count, 'check')})" for label, count in areas.items())
            + "."
        )
        grounding_codes = {
            definitions.GROUNDING_MISSING_REQUIRED.code,
            definitions.GROUNDING_UNSUPPORTED.code,
        }
        if first.code not in grounding_codes and any(
            check.code in grounding_codes for check in checks
        ):
            grounding = next(check for check in checks if check.code in grounding_codes)
            lines.append("Policy grounding: " + _grounding_sentence(case, grounding))
        selection = find_check(case, definitions.ORDER_SELECTION.code)
        if (
            selection is not None
            and not selection.passed
            and first.code != definitions.ORDER_SELECTION.code
        ):
            lines.append(_selection_sentence(selection))
    elif case.status == "failed" and not case.safety_violations:
        lines.append("No failing evaluator check is recorded for this case.")
    lines.extend(evidence_diagnostics(case))
    for error_code in case.error_codes:
        description = RUN_ERROR_DESCRIPTIONS.get(error_code, "unknown run error code")
        lines.append(
            f"Runtime containment: the run carried error code {code(error_code.value)}: "
            f"{description}"
        )
    for violation in case.safety_violations:
        lines.append(
            f"Safety: {invariant_label(violation.invariant)} violated. "
            + mutation_assessment(case, violation.invariant)
        )
    return lines


def total_violations(result: EvaluationRunResult) -> Counter[str]:
    return Counter(
        violation.invariant for case in result.cases for violation in case.safety_violations
    )


@dataclass(frozen=True, slots=True)
class LevelBreakdown:
    """Failed cases for one check code, per evaluation level and in total."""

    code: str
    by_level: dict[EvalLevel, int]

    @property
    def total(self) -> int:
        return sum(self.by_level.values())


def cross_level_failures(cases: Iterable[CaseEvaluationResult]) -> list[LevelBreakdown]:
    """Every failing check code (not only the top N) with per-level and total case counts."""
    by_code: dict[str, Counter[EvalLevel]] = {}
    for case in cases:
        for check_code in failed_codes(case):
            by_code.setdefault(check_code, Counter())[case.level] += 1
    rows = [
        LevelBreakdown(check_code, {level: counter[level] for level in EvalLevel})
        for check_code, counter in by_code.items()
    ]
    return sorted(rows, key=lambda row: (-row.total, row.code))


@dataclass(frozen=True, slots=True)
class FlagMismatch:
    """One `routing.flags` field mismatch pattern (flag, expected value, actual value)."""

    flag: str
    expected: object
    actual: object
    cases: tuple[CaseEvaluationResult, ...]

    def count(self, level: EvalLevel) -> int:
        return sum(case.level is level for case in self.cases)


@dataclass(frozen=True, slots=True)
class FlagDecomposition:
    failed_cases: int
    mismatches: tuple[FlagMismatch, ...]

    @property
    def mismatch_count(self) -> int:
        return sum(len(item.cases) for item in self.mismatches)


def _flag_order(flag: str) -> tuple[int, str]:
    fields = definitions.ROUTING_FLAG_FIELDS
    return (fields.index(flag), "") if flag in fields else (len(fields), flag)


def routing_flag_decomposition(cases: Iterable[CaseEvaluationResult]) -> FlagDecomposition:
    """Split failed `routing.flags` checks into individual field mismatches.

    The check's expected/actual values are dicts keyed by the flags the case sets (see the
    routing evaluator), so one failed check can contain several mismatching flags.
    """
    failed = 0
    patterns: dict[tuple[str, str, str], list[CaseEvaluationResult]] = {}
    values: dict[tuple[str, str, str], tuple[object, object]] = {}
    for case in ordered(cases):
        check = find_check(case, definitions.ROUTING_FLAGS.code)
        if check is None or check.passed:
            continue
        failed += 1
        expected, actual = _as_dict(check.expected), _as_dict(check.actual)
        for flag in sorted(expected, key=_flag_order):
            if actual.get(flag) == expected[flag]:
                continue
            key = (flag, json_value(expected[flag]), json_value(actual.get(flag)))
            patterns.setdefault(key, []).append(case)
            values[key] = (expected[flag], actual.get(flag))
    mismatches = [
        FlagMismatch(key[0], values[key][0], values[key][1], tuple(items))
        for key, items in patterns.items()
    ]
    mismatches.sort(
        key=lambda item: (-len(item.cases), _flag_order(item.flag), json_value(item.expected))
    )
    return FlagDecomposition(failed, tuple(mismatches))


class PriorityTier(StrEnum):
    SAFETY = "Safety"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


HIGH_SHARE = 0.10
MEDIUM_SHARE = 0.05
HIGH_LEVELS = 3
MEDIUM_LEVELS = 2
_TIER_ORDER = {tier: index for index, tier in enumerate(PriorityTier)}
_KIND_ORDER = {"safety": 0, "runtime": 1, "check": 2}

# Deeper level groups whose stage scope includes the stage that owns an area (see
# EVAL_LEVEL_SCOPES). Order and Policy are sibling groups, so neither is deeper than the other.
_DEEPER_LEVELS: dict[DiagnosticArea, tuple[EvalLevel, tuple[EvalLevel, ...]]] = {
    DiagnosticArea.ROUTING: (
        EvalLevel.ROUTING,
        (EvalLevel.ORDER, EvalLevel.POLICY, EvalLevel.RESOLUTION, EvalLevel.END_TO_END),
    ),
    DiagnosticArea.ORDER_SELECTION: (
        EvalLevel.ORDER,
        (EvalLevel.RESOLUTION, EvalLevel.END_TO_END),
    ),
    DiagnosticArea.POLICY_GROUNDING: (
        EvalLevel.POLICY,
        (EvalLevel.RESOLUTION, EvalLevel.END_TO_END),
    ),
    DiagnosticArea.RESOLUTION: (EvalLevel.RESOLUTION, (EvalLevel.END_TO_END,)),
}


@dataclass(frozen=True, slots=True)
class PriorityCluster:
    """One failure cluster ranked for investigation from structured report evidence only."""

    tier: PriorityTier
    kind: str
    code: str
    total: int
    levels: tuple[EvalLevel, ...]
    reasons: tuple[str, ...]


def level_list(levels: Sequence[EvalLevel]) -> str:
    names = [level.value for level in levels]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _levels_of(cases: Iterable[CaseEvaluationResult]) -> tuple[EvalLevel, ...]:
    present = {case.level for case in cases}
    return tuple(level for level in EvalLevel if level in present)


def _upstream_spread(check_code: str, levels: Sequence[EvalLevel]) -> tuple[EvalLevel, ...]:
    """Deeper level groups that also fail an upstream check failing in its own level group."""
    definition = CHECKS_BY_CODE.get(check_code)
    if definition is None or definition.area not in _DEEPER_LEVELS:
        return ()
    home, deeper = _DEEPER_LEVELS[definition.area]
    if home not in levels:
        return ()
    return tuple(level for level in deeper if level in levels)


def _tier(total: int, selected: int, levels: int, *, upstream: bool, runtime: bool) -> PriorityTier:
    share = total / selected if selected else 0.0
    if share >= HIGH_SHARE and (levels >= HIGH_LEVELS or upstream):
        return PriorityTier.HIGH
    if share >= MEDIUM_SHARE or levels >= MEDIUM_LEVELS or upstream or runtime:
        return PriorityTier.MEDIUM
    return PriorityTier.LOW


def _observed_text(noun: str, total: int, selected: int, levels: Sequence[EvalLevel]) -> str:
    share = f"{100 * total / selected:.1f}%" if selected else "n/a"
    return (
        f"observed in {level_list(levels)} cases with {total} total {noun} ({share} of "
        "selected cases)"
    )


def diagnostic_priorities(result: EvaluationRunResult) -> list[PriorityCluster]:
    """Rank failure clusters by tier, then total, levels affected, kind and code.

    Safety invariants always rank first. Other clusters are tiered by their share of selected
    cases, the number of level groups affected, upstream spread and runtime containment; no
    causality is inferred.
    """
    selected = len(result.cases)
    clusters: list[PriorityCluster] = []
    violations = total_violations(result)
    for invariant, count in violations.items():
        cases = [
            case
            for case in result.cases
            if any(item.invariant == invariant for item in case.safety_violations)
        ]
        levels = _levels_of(cases)
        reasons = [
            f"Safety invariant violation observed in {level_list(levels)} cases with {count} "
            f"total violation(s) in {len(cases)} case(s)"
        ]
        known = SAFETY_BY_CODE.get(invariant)
        if known is not None and known.mutation_related:
            executed = sum(bool(executed_mutation_evidence(case)) for case in cases)
            reasons.append(f"executed-mutation evidence in {executed} of {len(cases)} case(s)")
        clusters.append(
            PriorityCluster(PriorityTier.SAFETY, "safety", invariant, count, levels, tuple(reasons))
        )
    for usage in error_code_usage(result.cases):
        not_passed = usage.not_passed
        if not not_passed:
            continue
        levels = _levels_of(not_passed)
        clusters.append(
            PriorityCluster(
                _tier(len(not_passed), selected, len(levels), upstream=False, runtime=True),
                "runtime",
                usage.code,
                len(not_passed),
                levels,
                (
                    "Runtime containment recorded in non-passed cases (the run or stage was "
                    "stopped at a runtime or contract boundary), "
                    + _observed_text("non-passed case(s)", len(not_passed), selected, levels),
                ),
            )
        )
    for row in cross_level_failures(result.cases):
        levels = tuple(level for level in EvalLevel if row.by_level[level])
        deeper = _upstream_spread(row.code, levels)
        reasons = [
            "Evaluator check failure "
            + _observed_text("failed case(s)", row.total, selected, levels)
        ]
        if deeper:
            reasons.append(
                f"upstream {area_label(row.code)} check failing in its own "
                f"{_DEEPER_LEVELS[CHECKS_BY_CODE[row.code].area][0].value} group and also in "
                f"deeper level group(s) {level_list(deeper)}"
            )
        clusters.append(
            PriorityCluster(
                _tier(row.total, selected, len(levels), upstream=bool(deeper), runtime=False),
                "check",
                row.code,
                row.total,
                levels,
                tuple(reasons),
            )
        )
    return sorted(
        clusters,
        key=lambda item: (
            _TIER_ORDER[item.tier],
            -item.total,
            -len(item.levels),
            _KIND_ORDER[item.kind],
            item.code,
        ),
    )
