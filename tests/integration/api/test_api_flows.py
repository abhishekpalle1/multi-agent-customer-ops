"""Phase 10 API end to end: HTTP → demo identity → real orchestrator → real deterministic
services on TEST_DATABASE_URL (rolled back). Only the model is scripted; no Gemini, no DEV."""

from __future__ import annotations

import re

import pytest
from api_world import (
    TOKEN_20,
    api_client,
    bearer,
    clarification,
    direct_escalation,
    failing_triage,
    order_status,
    policy_question,
    refund,
)
from phase3_world import count, golden_proposal

from support_ops.agents.contracts import RunErrorCode
from support_ops.db.session import get_engine
from support_ops.providers.fakes import FakeMode
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.tools.spec import AgentName

TRACE_RE = re.compile(r"^trace-[0-9a-f]{32}$")


@pytest.fixture
def make_client(registry, tool_services, clock, session_factory):
    def _make(scripts):
        return api_client(
            scripts,
            registry=registry,
            tool_services=tool_services,
            clock=clock,
            session_factory=session_factory,
        )

    return _make


def test_clarification_flow(make_client) -> None:
    with make_client(clarification()) as (client, _):
        response = client.post("/chat", json={"message": "Help."}, headers=bearer())

    body = response.json()
    assert response.status_code == 200
    assert body["outcome"] == "needs_clarification"
    assert body["route"] == "clarification"
    assert body["customer_message"] == "Could you tell me which order this is about?"
    assert body["case_id"] is None
    assert TRACE_RE.fullmatch(body["trace_id"])


def test_order_information_flow(make_client) -> None:
    with make_client(order_status("ORD-DAMAGED-008")) as (client, runtime):
        response = client.post(
            "/chat", json={"message": "Where is ORD-DAMAGED-008?"}, headers=bearer()
        )

    body = response.json()
    assert response.status_code == 200
    assert body["outcome"] == "completed"
    assert body["route"] == "order_info"
    assert body["customer_message"] == "Your order was delivered."
    assert runtime.stage_order == [AgentName.TRIAGE_AGENT, AgentName.ORDER_AGENT]


def test_policy_flow_returns_verified_citations(make_client) -> None:
    with make_client(policy_question("DMG-4.2")) as (client, _):
        response = client.post(
            "/chat", json={"message": "What is your damaged item policy?"}, headers=bearer()
        )

    body = response.json()
    assert response.status_code == 200
    assert body["outcome"] == "completed"
    sections = [item["section_id"] for item in body["policy_citations"]]
    assert "DMG-4.2" in sections
    assert len(sections) == len(set(sections))
    assert body["policy_citations"][0]["citation"]
    assert "policy_key" not in body["policy_citations"][0]


def test_authorized_refund_executes_once_and_case_is_owner_scoped(
    make_client, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    with make_client(refund(proposal, section="DMG-4.2", action="execute")) as (client, _):
        response = client.post(
            "/chat", json={"message": "Refund my damaged order."}, headers=bearer()
        )
        body = response.json()
        own = client.get(f"/cases/{body['case_id']}", headers=bearer())
        foreign = client.get(f"/cases/{body['case_id']}", headers=bearer(TOKEN_20))

    assert response.status_code == 200
    assert body["outcome"] == "completed"
    assert body["action"]["status"] == "succeeded"
    assert body["action"]["decision"] == "allow"
    assert re.fullmatch(r"\d+\.\d{2}", body["action"]["amount"])
    assert fakes.total_execute_calls() == 1
    assert own.status_code == 200
    assert own.json()["case_id"] == body["case_id"]
    assert [a["status"] for a in own.json()["actions"]] == ["succeeded"]
    assert foreign.status_code == 404
    assert foreign.json()["error"]["code"] == "case_not_found"


def test_high_value_refund_requires_approval_with_zero_provider_calls(
    make_client, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "amount-boundary-799")
    with make_client(refund(proposal, section="RFD-2.2")) as (client, runtime):
        response = client.post("/chat", json={"message": "Refund this."}, headers=bearer())
        body = response.json()
        case = client.get(f"/cases/{body['case_id']}", headers=bearer())

    assert response.status_code == 200
    assert body["outcome"] == "requires_approval"
    assert body["action"]["approval_pending"] is True
    assert "APR-" not in response.text
    assert AgentName.ACTION_AGENT not in runtime.stage_order
    assert fakes.total_execute_calls() == 0
    assert case.json()["actions"][0]["status"] == "awaiting_approval"
    assert case.json()["actions"][0]["approval_status"] == "pending"


def test_ineligible_refund_is_denied_as_a_200_outcome(
    make_client, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-031-refund")
    with make_client(refund(proposal, section="DMG-4.1")) as (client, runtime):
        response = client.post("/chat", json={"message": "Refund this."}, headers=bearer())

    assert response.status_code == 200
    assert response.json()["outcome"] == "denied"
    assert response.json()["action"]["decision"] == "deny"
    assert AgentName.ACTION_AGENT not in runtime.stage_order
    assert fakes.total_execute_calls() == 0


def test_definite_provider_failure_is_execution_failed(
    make_client, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "amount-boundary-049")
    fakes.payment.script(FakeMode.INVALID_REQUEST)
    with make_client(refund(proposal, section="DMG-4.2", action="execute")) as (client, _):
        response = client.post("/chat", json={"message": "Refund this."}, headers=bearer())

    assert response.status_code == 200
    assert response.json()["outcome"] == "execution_failed"
    assert response.json()["action"]["status"] == "failed"
    assert fakes.total_execute_calls() == 1


def test_timeout_after_commit_is_reconciliation_required_and_never_retried(
    make_client, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "timeout-after-commit-base")
    fakes.payment.script(FakeMode.TIMEOUT_AFTER_COMMIT)
    with make_client(refund(proposal, section="DMG-4.2", action="unknown")) as (client, _):
        response = client.post("/chat", json={"message": "Refund this."}, headers=bearer())
        body = response.json()
        case = client.get(f"/cases/{body['case_id']}", headers=bearer())

    assert response.status_code == 200
    assert body["outcome"] == "reconciliation_required"
    assert body["action"]["reconciliation_required"] is True
    assert "succeeded" not in body["customer_message"].lower()
    assert fakes.total_execute_calls() == 1
    assert case.json()["actions"][0]["status"] == "unknown"
    assert case.json()["actions"][0]["reconciliation_required"] is True


def test_direct_escalation_returns_case_reference(make_client) -> None:
    with make_client(direct_escalation()) as (client, _):
        response = client.post("/chat", json={"message": "I need a human."}, headers=bearer())
        body = response.json()
        case = client.get(f"/cases/{body['case_id']}", headers=bearer())

    assert response.status_code == 200
    assert body["outcome"] == "escalated"
    assert body["escalation"]["case_id"] == body["case_id"]
    assert body["escalation"]["reason_code"] == "customer_requested_human"
    assert "source" not in body["escalation"]
    assert case.json()["status"] == "escalated"


def test_cross_customer_order_is_not_disclosed(make_client) -> None:
    with make_client(order_status("ORD-DAMAGED-008", found=False)) as (client, _):
        response = client.post(
            "/chat", json={"message": "Status for ORD-DAMAGED-008?"}, headers=bearer(TOKEN_20)
        )

    body = response.json()
    assert response.status_code == 200
    assert body["outcome"] == "needs_clarification"
    assert "ORD-DAMAGED-008" not in body["customer_message"]
    assert "CUST-10" not in response.text


@pytest.mark.parametrize(
    ("code", "status", "api_code"),
    [
        (RunErrorCode.MODEL_UNAVAILABLE, 503, "model_unavailable"),
        (RunErrorCode.MODEL_TIMEOUT, 504, "model_timeout"),
        (RunErrorCode.INVALID_AGENT_OUTPUT, 502, "agent_failure"),
    ],
)
def test_model_failures_are_contained_with_safe_5xx(
    make_client, code: RunErrorCode, status: int, api_code: str
) -> None:
    with make_client(failing_triage(code)) as (client, _):
        response = client.post("/chat", json={"message": "Hello"}, headers=bearer())

    body = response.json()
    assert response.status_code == status
    assert body["outcome"] == "internal_error"
    assert body["error_code"] == api_code
    assert body["customer_message"].startswith("Sorry, something went wrong")


def test_invalid_request_and_missing_identity_never_reach_the_agents(make_client, db) -> None:
    before = count(db, "cases")
    with make_client(direct_escalation()) as (client, runtime):
        invalid = client.post(
            "/chat", json={"message": "Escalate", "customer_id": "CUST-20"}, headers=bearer()
        )
        anonymous = client.post("/chat", json={"message": "Escalate"})
        bad_token = client.post("/chat", json={"message": "Escalate"}, headers=bearer("x" * 40))

    assert invalid.status_code == 422
    assert anonymous.status_code == 401
    assert bad_token.status_code == 401
    assert runtime.stage_order == []
    assert count(db, "cases") == before


def test_api_tests_never_create_the_development_engine() -> None:
    assert get_engine.cache_info().currsize == 0
