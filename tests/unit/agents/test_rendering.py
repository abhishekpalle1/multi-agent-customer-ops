from __future__ import annotations

import json

import _orchestrator_harness as h
import pytest

from scripted_agent_runtime import Fail, ScriptedAgentRuntime
from support_ops.agents.contracts import (
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    RoutingDecision,
    RunErrorCode,
    RunOutcome,
)
from support_ops.agents.rendering import (
    INTERNAL_ERROR_MESSAGE,
    MAX_CITATION_CONTENT_CHARS,
    MAX_RESOLUTION_CITATIONS,
    compose_customer_message,
    render_stage_input,
    resolution_input,
)
from support_ops.rag.contracts import PolicyEvidence
from support_ops.tools.spec import AgentName

_TRIAGE = RoutingDecision(
    intent=CustomerIntent.REFUND,
    needs_order=True,
    needs_policy=True,
    needs_resolution=True,
    direct_escalation=False,
)


def _evidence(section_id: str, part: int, content: str) -> PolicyEvidence:
    return PolicyEvidence.model_construct(
        section_id=section_id,
        section_part=part,
        chunk_id=f"{section_id}#{part}",
        citation=f"Policy v1, \u00a7{section_id}",
        content=content,
    )


def _resolution(section_ids: tuple[str, ...], evidence: list[PolicyEvidence]) -> dict[str, object]:
    return resolution_input(
        mode="action",
        customer_message="refund please",
        triage=_TRIAGE,
        order=OrderAgentResult(status=OrderLookupStatus.RESOLVED, order_id="ORD-1"),
        policy=PolicyAgentResult(
            status=PolicyEvidenceStatus.SUFFICIENT
            if section_ids
            else PolicyEvidenceStatus.INSUFFICIENT,
            section_ids=section_ids,
        ),
        verified_order=None,
        policy_evidence=evidence,
    )


def test_resolution_citations_follow_verified_sections_and_are_bounded() -> None:
    sections = tuple(f"DMG-4.{index}" for index in range(1, 8))
    evidence = [_evidence(section, 0, "x" * 2000) for section in reversed(sections)]
    evidence.append(_evidence("RET-9.9", 0, "not cited by the policy agent"))

    citations = _resolution(sections, evidence)["citations"]

    assert isinstance(citations, list)
    assert [item["section_id"] for item in citations] == list(sections[:MAX_RESOLUTION_CITATIONS])
    assert all(len(item["content"]) == MAX_CITATION_CONTENT_CHARS for item in citations)


def test_resolution_citation_joins_parts_in_order_and_skips_uncaptured_sections() -> None:
    evidence = [
        _evidence("DMG-4.2", 1, "second"),
        _evidence("DMG-4.2", 0, "first"),
        _evidence("DMG-4.2", 0, "first"),
    ]
    citations = _resolution(("RET-3.1", "DMG-4.2"), evidence)["citations"]

    assert citations == [
        {
            "section_id": "DMG-4.2",
            "citation": "Policy v1, \u00a7DMG-4.2",
            "content": "first\nsecond",
        }
    ]


def test_resolution_input_has_no_identity_or_trace_fields() -> None:
    payload = json.loads(render_stage_input(_resolution((), [])))

    assert set(payload) == {
        "mode",
        "customer_message",
        "routing",
        "order",
        "verified_order",
        "policy",
        "citations",
    }
    for forbidden in ("customer_id", "case_id", "trace_id", "supervisor_id", "idempotency"):
        assert forbidden not in json.dumps(payload)


def test_internal_error_message_is_generic_and_discloses_no_error_code() -> None:
    message = compose_customer_message(outcome=RunOutcome.INTERNAL_ERROR)

    assert message == INTERNAL_ERROR_MESSAGE
    for code in RunErrorCode:
        assert code.value not in message


@pytest.mark.asyncio
async def test_orchestrator_internal_error_keeps_structured_code_but_generic_message() -> None:
    runtime = ScriptedAgentRuntime({AgentName.TRIAGE_AGENT: [Fail(RunErrorCode.MODEL_UNAVAILABLE)]})
    result = await h.orchestrator(runtime).run(h.request())

    assert result.error_code is RunErrorCode.MODEL_UNAVAILABLE
    assert result.customer_message == INTERNAL_ERROR_MESSAGE
