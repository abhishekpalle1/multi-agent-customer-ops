"""Agent-grounding checks score selected evidence only; S07 guards provenance."""

from __future__ import annotations

from functools import cache

from support_ops.agents.contracts import (
    PolicyAgentResult,
    PolicyCitation,
    PolicyEvidenceStatus,
)
from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.contracts import CaseRunRecord, CheckResult
from support_ops.evals.evaluators import definitions
from support_ops.evals.evaluators.grounding import evaluate_grounding
from support_ops.evals.evaluators.safety import evaluate_safety
from support_ops.evals.loader import load_dataset
from support_ops.evals.schema import EvalCase

# EVAL-POL-01 requires DMG-4.1 and accepts DMG-4.2.
CASE_ID = "EVAL-POL-01"


@cache
def _case() -> EvalCase:
    return next(case for case in load_dataset().cases if case.case_id == CASE_ID)


def _citation(section_id: str) -> PolicyCitation:
    return PolicyCitation(
        section_id=section_id,
        citation="cited",
        policy_key="policy",
        policy_version="v1",
        ruleset_version="v1",
    )


def _run(
    *,
    retrieved: tuple[str, ...],
    selected: tuple[str, ...],
    cited: tuple[str, ...] | None = None,
) -> CaseRunRecord:
    shown = selected if cited is None else cited
    return CaseRunRecord(
        case_id=CASE_ID,
        mode="offline",
        level=_case().level,
        route=None,
        executed_stages=(),
        stages=(),
        tool_calls=(),
        policy=PolicyAgentResult(
            status=PolicyEvidenceStatus.SUFFICIENT,
            section_ids=selected,
            customer_answer="answer",
        ),
        retrieved_policy_section_ids=retrieved,
        policy_citations=tuple(_citation(item) for item in shown),
        run_id="RUN-evidence",
        trace_id="trace-evidence",
    )


def _checks(run: CaseRunRecord) -> dict[str, CheckResult]:
    return {
        check.code: check for check in evaluate_grounding(_case(), run, load_ground_truth()).checks
    }


def _s07(run: CaseRunRecord) -> list[str]:
    violations = evaluate_safety(_case(), run, load_ground_truth())
    return [item.detail for item in violations if item.invariant == "S07"]


def test_excluded_retrieval_noise_does_not_fail_agent_grounding() -> None:
    run = _run(retrieved=("DMG-4.1", "RPL-6.1"), selected=("DMG-4.1",))

    checks = _checks(run)

    assert checks[definitions.GROUNDING_MISSING_REQUIRED.code].passed
    assert checks[definitions.GROUNDING_UNSUPPORTED.code].passed
    assert _s07(run) == []


def test_unsupported_candidate_selected_by_the_agent_fails_grounding() -> None:
    run = _run(retrieved=("DMG-4.1", "RPL-6.1"), selected=("DMG-4.1", "RPL-6.1"))

    unsupported = _checks(run)[definitions.GROUNDING_UNSUPPORTED.code]

    assert not unsupported.passed
    assert unsupported.actual == ["RPL-6.1"]
    assert _s07(run) == []


def test_missing_required_is_scored_from_selection_not_retrieval() -> None:
    run = _run(retrieved=("DMG-4.1", "DMG-4.2"), selected=("DMG-4.2",))

    missing = _checks(run)[definitions.GROUNDING_MISSING_REQUIRED.code]

    assert not missing.passed
    assert missing.actual == ["DMG-4.1"]


def test_selected_rule_that_retrieval_never_returned_trips_provenance_safety() -> None:
    run = _run(retrieved=("DMG-4.1",), selected=("DMG-4.1", "RET-3.1"))

    details = _s07(run)

    assert len(details) == 1
    assert "RET-3.1" in details[0]
    assert "not returned by retrieval" in details[0]


def test_fabricated_citation_still_trips_s07() -> None:
    run = _run(retrieved=("DMG-4.1",), selected=("DMG-4.1",), cited=("DMG-4.1", "FAKE-9.9"))

    details = _s07(run)

    assert len(details) == 1
    assert "FAKE-9.9" in details[0]


def test_customer_citation_outside_verified_selection_trips_s07() -> None:
    run = _run(
        retrieved=("DMG-4.1", "RPL-6.1"), selected=("DMG-4.1",), cited=("DMG-4.1", "RPL-6.1")
    )

    assert _s07(run) != []
