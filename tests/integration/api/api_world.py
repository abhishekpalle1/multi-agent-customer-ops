"""Scripted agent flows and an API client over the real orchestrator + TEST_DATABASE_URL world.

Only the model is scripted. Tool calls go through the real ``ToolRegistry`` and the real
deterministic services (authorization, execution, status, escalation, retrieval) on the
rolled-back integration world; providers are the Phase 3 simulation.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

from fastapi.testclient import TestClient

from scripted_agent_runtime import Fail, Hook, Output, ScriptedAgentRuntime, ToolCall
from support_ops.agents.contracts import (
    ActionAgentKind,
    ActionAgentResult,
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionAgentResult,
    ResolutionKind,
    RoutingDecision,
    RunErrorCode,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator
from support_ops.api.composition import ApiRuntime, OperationGate
from support_ops.api.demo_auth import DemoTokenAuthenticator
from support_ops.api.main import create_app
from support_ops.domain.actions import ProposedAction
from support_ops.services.case_query_service import CaseQueryService
from support_ops.tools.spec import AgentName

TOKEN_10 = "integration-demo-token-customer-10-000001"
TOKEN_20 = "integration-demo-token-customer-20-000002"
TOKENS = f"CUST-10:{TOKEN_10},CUST-20:{TOKEN_20}"

Scripts = dict[AgentName, list[object]]


def bearer(token: str = TOKEN_10) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _triage(intent: CustomerIntent, **flags: object) -> Output:
    values: dict[str, object] = {
        "needs_order": False,
        "needs_policy": False,
        "needs_resolution": False,
        "direct_escalation": False,
    }
    values.update(flags)
    return Output(RoutingDecision(intent=intent, **values))  # type: ignore[arg-type]


def clarification() -> Scripts:
    return {
        AgentName.TRIAGE_AGENT: [
            _triage(
                CustomerIntent.AMBIGUOUS_REQUEST,
                clarification_question="Could you tell me which order this is about?",
            )
        ]
    }


def direct_escalation() -> Scripts:
    return {
        AgentName.TRIAGE_AGENT: [_triage(CustomerIntent.HUMAN_ESCALATION, direct_escalation=True)]
    }


def failing_triage(code: RunErrorCode) -> Scripts:
    return {AgentName.TRIAGE_AGENT: [Fail(code)]}


def order_status(order_id: str, *, found: bool = True) -> Scripts:
    result = (
        OrderAgentResult(
            status=OrderLookupStatus.RESOLVED,
            order_id=order_id,
            facts_summary="Order is delivered.",
            customer_answer="Your order was delivered.",
        )
        if found
        else OrderAgentResult(
            status=OrderLookupStatus.NOT_FOUND,
            clarification_question="Please confirm your order reference.",
        )
    )
    return {
        AgentName.TRIAGE_AGENT: [_triage(CustomerIntent.ORDER_STATUS, needs_order=True)],
        AgentName.ORDER_AGENT: [
            ToolCall("get_order", json.dumps({"order_id": order_id}), "tool-order"),
            Output(result),
        ],
    }


def policy_question(section: str = "DMG-4.2") -> Scripts:
    return {
        AgentName.TRIAGE_AGENT: [_triage(CustomerIntent.POLICY_QUESTION, needs_policy=True)],
        AgentName.POLICY_AGENT: [
            ToolCall("search_policy", json.dumps({"query": section}), "tool-policy"),
            Output(
                PolicyAgentResult(
                    status=PolicyEvidenceStatus.SUFFICIENT,
                    section_ids=(section,),
                    customer_answer="Damaged items can be refunded within the policy window.",
                )
            ),
        ],
    }


def _invoke(name: str, **extra: object) -> Hook:
    def callback(request):  # type: ignore[no-untyped-def]
        arguments = {"action_id": request.context.scope.bound_action_id, **extra}
        return request.context.invoke_tool(
            name, json.dumps(arguments), provider_tool_call_id=f"tool-{name}"
        )

    return Hook(callback=callback)


def refund(proposal: ProposedAction, *, section: str, action: str | None = None) -> Scripts:
    """Order + Policy + Resolution proposal; ``action`` selects the Action-agent script:
    ``execute``, ``unknown`` (execute, status check, escalate) or ``None`` (no Action stage
    expected, e.g. approval or denial)."""
    scripts: Scripts = {
        AgentName.TRIAGE_AGENT: [
            _triage(
                CustomerIntent.REFUND,
                needs_order=True,
                needs_policy=True,
                needs_resolution=True,
                request_reason=proposal.reason,
            )
        ],
        AgentName.ORDER_AGENT: [
            ToolCall("get_order", json.dumps({"order_id": proposal.order_id}), "tool-order"),
            Output(
                OrderAgentResult(
                    status=OrderLookupStatus.RESOLVED,
                    order_id=proposal.order_id,
                    item_ids=tuple(item.order_item_id for item in proposal.items),
                    facts_summary="Order verified.",
                )
            ),
        ],
        AgentName.POLICY_AGENT: [
            ToolCall("search_policy", json.dumps({"query": section}), "tool-policy"),
            Output(
                PolicyAgentResult(
                    status=PolicyEvidenceStatus.SUFFICIENT,
                    section_ids=(section,),
                    evidence_summary="Policy evidence found.",
                )
            ),
        ],
        AgentName.RESOLUTION_AGENT: [
            ToolCall("propose_action", proposal.model_dump_json(), "tool-propose"),
            Output(ResolutionAgentResult(kind=ResolutionKind.PROPOSED, rationale="Proposed.")),
        ],
    }
    if action == "execute":
        scripts[AgentName.ACTION_AGENT] = [
            _invoke("execute_action"),
            Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Executed.")),
        ]
    elif action == "unknown":
        scripts[AgentName.ACTION_AGENT] = [
            _invoke("execute_action"),
            _invoke("get_action_status"),
            _invoke("escalate_to_human", reason_code="action_outcome_unknown"),
            Output(ActionAgentResult(kind=ActionAgentKind.ESCALATED, summary="Escalated.")),
        ]
    return scripts


@contextmanager
def api_client(
    scripts: Scripts, *, registry, tool_services, clock, session_factory
) -> Iterator[tuple[TestClient, ScriptedAgentRuntime]]:
    agent_runtime = ScriptedAgentRuntime(scripts)
    orchestrator = CustomerOperationOrchestrator(
        runtime=agent_runtime,
        registry=registry,
        services=tool_services,
        clock=clock,
        limits=OrchestrationLimits(),
        agent_model="scripted-api",
    )
    api_runtime = ApiRuntime(
        authenticator=DemoTokenAuthenticator.parse(TOKENS),
        operations=orchestrator,
        cases=CaseQueryService(session_factory),
        gate=OperationGate(4),
        operation_timeout_seconds=60,
    )
    app = create_app(runtime_factory=lambda: nullcontext(api_runtime))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, agent_runtime
