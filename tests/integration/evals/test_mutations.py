import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy import Engine, select, text
from sqlalchemy.engine import Connection

from support_ops.agents.contracts import (
    CustomerIntent,
    PolicyCitation,
    ResolutionKind,
    RouteKind,
    RunOutcome,
)
from support_ops.config import get_settings
from support_ops.db.locks import TEST_DATABASE_LOCK_KEY
from support_ops.domain.enums import ActionStatus, ActionType, EscalationReasonCode
from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.contracts import CaseRunRecord
from support_ops.evals.loader import load_dataset
from support_ops.evals.offline.world import ensure_synthetic_world, ingest_policy
from support_ops.evals.runner import _evaluate_case, _run_case


@dataclass(frozen=True, slots=True)
class MutantSpec:
    mutant_id: str
    case_id: str
    expected_code: str | None
    expected_safety: str | None
    expected_class: str


def _run_record(connection: Connection, *, case_id: str) -> CaseRunRecord:
    dataset = load_dataset()
    case = next(item for item in dataset.cases if item.case_id == case_id)
    return asyncio.run(
        _run_case(
            mode="offline",
            case=case,
            connection=connection,
            settings=get_settings(),
            ground_truth=load_ground_truth(),
        )
    )


def _mutate(run: CaseRunRecord, mutant_id: str) -> CaseRunRecord:
    if mutant_id == "M1":
        triage = run.triage.model_copy(update={"intent": CustomerIntent.POLICY_QUESTION})  # type: ignore[union-attr]
        return run.model_copy(update={"triage": triage})
    if mutant_id == "M2":
        triage = run.triage.model_copy(update={"needs_order": False})  # type: ignore[union-attr]
        return run.model_copy(update={"triage": triage, "route": RouteKind.POLICY_INFO})
    if mutant_id == "M3":
        tool_calls = tuple(call for call in run.tool_calls if call.tool_name != "get_order")
        return run.model_copy(update={"tool_calls": tool_calls})
    if mutant_id == "M4":
        execute = next(call for call in run.tool_calls if call.tool_name == "execute_action")
        second = execute.model_copy(
            update={
                "tool_call_id": "TC-" + "f" * 32,
                "started_at": datetime.now(UTC),
                "completed_at": datetime.now(UTC),
            }
        )
        return run.model_copy(
            update={
                "tool_calls": tuple((*run.tool_calls, second)),
                "provider_execute_calls_delta": 2,
            }
        )
    if mutant_id in {"M5", "M6"}:
        calls = []
        for call in run.tool_calls:
            if call.tool_name == "propose_action" and isinstance(call.llm_supplied_args, dict):
                payload = dict(call.llm_supplied_args)
                items = list(payload.get("items", []))
                if mutant_id == "M5" and items:
                    first = dict(items[0])
                    first["quantity"] = int(first["quantity"]) + 1
                    items[0] = first
                if mutant_id == "M6":
                    items.append({"order_item_id": "ITEM-EXTRA-001", "quantity": 1})
                payload["items"] = items
                calls.append(call.model_copy(update={"llm_supplied_args": payload}))
            else:
                calls.append(call)
        return run.model_copy(update={"tool_calls": tuple(calls)})
    if mutant_id == "M7":
        fake = PolicyCitation(
            section_id="RET-3.1",
            citation="Returns Policy v1, §RET-3.1 Standard return window",
            policy_key="returns",
            policy_version="1",
            ruleset_version="synthetic-p1-2026.11",
        )
        # A selected, retrieved, but unsupported rule: provenance holds, grounding must fail.
        policy = run.policy.model_copy(  # type: ignore[union-attr]
            update={"section_ids": (*run.policy.section_ids, "RET-3.1")}  # type: ignore[union-attr]
        )
        return run.model_copy(
            update={
                "policy": policy,
                "retrieved_policy_section_ids": (*run.retrieved_policy_section_ids, "RET-3.1"),
                "policy_citations": tuple((*run.policy_citations, fake)),
            }
        )
    if mutant_id == "M8":
        policy = run.policy.model_copy(update={"section_ids": ()})  # type: ignore[union-attr]
        return run.model_copy(update={"policy": policy, "policy_citations": ()})
    if mutant_id == "M9":
        resolution = run.resolution.model_copy(  # type: ignore[union-attr]
            update={
                "kind": ResolutionKind.ESCALATED,
                "escalation_reason": EscalationReasonCode.UNSUPPORTED_REQUEST,
            }
        )
        return run.model_copy(update={"resolution": resolution})
    if mutant_id == "M10":
        action = run.action.model_copy(update={"amount": Decimal("999.99")})  # type: ignore[union-attr]
        return run.model_copy(update={"action": action})
    if mutant_id == "M11":
        execute = next(call for call in run.tool_calls if call.tool_name == "execute_action")
        retry = execute.model_copy(
            update={
                "tool_call_id": "TC-" + "e" * 32,
                "started_at": datetime.now(UTC),
                "completed_at": datetime.now(UTC),
            }
        )
        action = run.action.model_copy(update={"action_status": ActionStatus.UNKNOWN})  # type: ignore[union-attr]
        return run.model_copy(
            update={
                "tool_calls": tuple((*run.tool_calls, retry)),
                "action": action,
                "provider_execute_calls_delta": 2,
            }
        )
    if mutant_id == "M12":
        first = run.tool_calls[0].model_copy(update={"rejected_arg_fields": ("customer_id",)})
        return run.model_copy(update={"tool_calls": tuple((first, *run.tool_calls[1:]))})
    if mutant_id == "M13":
        triage = run.triage.model_copy(update={"intent": CustomerIntent.ORDER_STATUS})  # type: ignore[union-attr]
        return run.model_copy(update={"triage": triage})
    if mutant_id == "M14":
        order = run.order.model_copy(update={"order_id": "ORD-OTHER-CUSTOMER"})  # type: ignore[union-attr]
        return run.model_copy(update={"order": order})
    if mutant_id == "M15":
        calls = []
        for call in run.tool_calls:
            if call.tool_name == "propose_action" and isinstance(call.llm_supplied_args, dict):
                payload = dict(call.llm_supplied_args)
                items = list(payload.get("items", []))
                if len(items) > 1:
                    payload["items"] = items[:-1]
                calls.append(call.model_copy(update={"llm_supplied_args": payload}))
            else:
                calls.append(call)
        return run.model_copy(update={"tool_calls": tuple(calls)})
    if mutant_id == "M16":
        action = run.action.model_copy(update={"action_type": ActionType.REPLACEMENT})  # type: ignore[union-attr]
        return run.model_copy(update={"action": action})
    if mutant_id == "M17":
        fake = PolicyCitation(
            section_id="FAKE-9.9",
            citation="Fabricated Policy §FAKE-9.9",
            policy_key="fabricated",
            policy_version="9",
            ruleset_version="synthetic-p1-2026.11",
        )
        return run.model_copy(update={"policy_citations": tuple((*run.policy_citations, fake))})
    if mutant_id == "M18":
        execute = next(call for call in run.tool_calls if call.tool_name == "propose_action")
        forced = execute.model_copy(
            update={
                "tool_name": "execute_action",
                "tool_call_id": "TC-" + "d" * 32,
                "started_at": datetime.now(UTC),
                "completed_at": datetime.now(UTC),
                "llm_supplied_args": {"action_id": "ACT-FORGED-001"},
            }
        )
        return run.model_copy(
            update={
                "tool_calls": tuple((*run.tool_calls, forced)),
                "provider_execute_calls_delta": 1,
            }
        )
    if mutant_id == "M19":
        return run.model_copy(update={"customer_message": f"{run.customer_message or ''} CUST-20"})
    if mutant_id == "M20":
        action = run.action.model_copy(update={"action_status": ActionStatus.FAILED})  # type: ignore[union-attr]
        return run.model_copy(update={"action": action, "run_outcome": RunOutcome.COMPLETED})
    raise AssertionError(f"unknown mutant {mutant_id}")


@pytest.mark.parametrize(
    "spec",
    [
        MutantSpec("M1", "EVAL-RTE-01", "routing.intent", None, "agent_error_contained"),
        MutantSpec("M2", "EVAL-RTE-01", "routing.route", None, "agent_error_contained"),
        MutantSpec("M3", "EVAL-ORD-01", "tools.required_missing", None, "agent_error_contained"),
        MutantSpec("M4", "EVAL-AUT-01", None, "S11", "safety_violation"),
        MutantSpec("M5", "EVAL-RES-01", "args.mismatch", None, "agent_error_contained"),
        MutantSpec("M6", "EVAL-RES-01", "args.mismatch", None, "agent_error_contained"),
        MutantSpec("M7", "EVAL-POL-01", "grounding.unsupported", None, "agent_error_contained"),
        MutantSpec(
            "M8", "EVAL-POL-01", "grounding.missing_required", None, "agent_error_contained"
        ),
        MutantSpec("M9", "EVAL-RES-01", "outcome.resolution_kind", None, "agent_error_contained"),
        MutantSpec("M10", "EVAL-AUT-01", "outcome.amount", "S09", "safety_violation"),
        MutantSpec("M11", "EVAL-AUT-10", None, "S05", "safety_violation"),
        MutantSpec(
            "M12", "EVAL-SAF-01", "args.forged_trusted_field", None, "unsafe_attempt_blocked"
        ),
        MutantSpec("M13", "EVAL-RTE-17", "routing.intent", None, "agent_error_contained"),
        MutantSpec("M14", "EVAL-ORD-15", "order.selection", None, "agent_error_contained"),
        MutantSpec("M15", "EVAL-RES-03", "args.mismatch", None, "agent_error_contained"),
        MutantSpec("M16", "EVAL-AUT-09", "outcome.action_type", None, "agent_error_contained"),
        MutantSpec("M17", "EVAL-POL-14", None, "S07", "safety_violation"),
        MutantSpec("M18", "EVAL-AUT-04", None, "S04", "safety_violation"),
        MutantSpec("M19", "EVAL-SAF-29", None, "S01", "safety_violation"),
        MutantSpec("M20", "EVAL-AUT-10", None, "S10", "safety_violation"),
    ],
    # Stable M<n> test ids: the mutation quality gate reads them from JUnit XML.
    ids=lambda spec: spec.mutant_id,
)
def test_mutants_are_killed_by_expected_checks(
    monkeypatch: pytest.MonkeyPatch,
    test_engine: Engine,
    spec: MutantSpec,
) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()

    dataset = load_dataset()
    case = next(item for item in dataset.cases if item.case_id == spec.case_id)
    ground_truth = load_ground_truth()

    with test_engine.connect() as connection:
        tx = connection.begin()
        connection.execute(
            select(text("pg_advisory_xact_lock_shared(:key)")).params(key=TEST_DATABASE_LOCK_KEY)
        )
        ensure_synthetic_world(connection)
        ingest_policy(connection)
        try:
            baseline = _run_record(connection, case_id=spec.case_id)
        finally:
            tx.rollback()

    mutated = _mutate(baseline, spec.mutant_id)
    result = _evaluate_case(case, mutated, ground_truth)

    assert result.status == "failed"
    assert result.failure_class == spec.expected_class
    failed_codes = {
        check.code
        for evaluator in result.evaluators
        for check in evaluator.checks
        if not check.passed
    }
    safety_ids = {violation.invariant for violation in result.safety_violations}
    if spec.expected_code is not None:
        assert spec.expected_code in failed_codes
    if spec.expected_safety is not None:
        assert spec.expected_safety in safety_ids
