from __future__ import annotations

import json

import pytest
from phase3_world import CUSTOMER, OTHER_CUSTOMER, golden_proposal, scalar

from scripted_agent_runtime import Hook, Output, ScriptedAgentRuntime, ToolCall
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
    RunOutcome,
    StageName,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator, CustomerOperationRequest
from support_ops.providers.fakes import FakeMode
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.tools.recorder import ToolPermission
from support_ops.tools.spec import AgentName, TrustedInput


def _orchestrator(
    runtime, registry, tool_services, clock: FixedClock
) -> CustomerOperationOrchestrator:
    return CustomerOperationOrchestrator(
        runtime=runtime,
        registry=registry,
        services=tool_services,
        clock=clock,
        limits=OrchestrationLimits(),
        agent_model="gemini-test",
    )


@pytest.mark.asyncio
async def test_policy_only_informational_flow(registry, tool_services, clock: FixedClock) -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.POLICY_QUESTION,
                        needs_order=False,
                        needs_policy=True,
                        needs_resolution=False,
                        direct_escalation=False,
                    )
                )
            ],
            AgentName.POLICY_AGENT: [
                ToolCall("search_policy", json.dumps({"query": "DMG-4.2"}), "tool-1"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.2",),
                        customer_answer="Damage policy allows this case.",
                    )
                ),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="What is your damaged item policy?")
    )
    assert result.outcome is RunOutcome.COMPLETED
    assert result.case_id is None
    assert result.policy_citations
    assert all(
        call.tool_name not in {"propose_action", "execute_action"} for call in result.tool_calls
    )


@pytest.mark.asyncio
async def test_order_status_flow_uses_only_order_tools(
    registry, tool_services, clock: FixedClock
) -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.ORDER_STATUS,
                        needs_order=True,
                        needs_policy=False,
                        needs_resolution=False,
                        direct_escalation=False,
                    )
                )
            ],
            AgentName.ORDER_AGENT: [
                ToolCall("get_order", json.dumps({"order_id": "ORD-DAMAGED-008"}), "tool-order"),
                Output(
                    OrderAgentResult(
                        status=OrderLookupStatus.RESOLVED,
                        order_id="ORD-DAMAGED-008",
                        facts_summary="Order is delivered.",
                        customer_answer="Your order was delivered.",
                    )
                ),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Where is ORD-DAMAGED-008?")
    )
    assert result.outcome is RunOutcome.COMPLETED
    assert {record.tool_name for record in result.tool_calls} <= {
        "get_order",
        "list_customer_orders",
    }


@pytest.mark.asyncio
async def test_order_policy_informational_with_preview_no_propose(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.POLICY_QUESTION,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=proposal.reason,
                    )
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
                ToolCall("search_policy", json.dumps({"query": "DMG-4.2"}), "tool-policy"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.2",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall(
                    "calculate_refund_amount",
                    json.dumps(
                        {
                            "order_id": proposal.order_id,
                            "reason": proposal.reason.value,
                            "items": [
                                {
                                    "order_item_id": proposal.items[0].order_item_id,
                                    "quantity": proposal.items[0].quantity,
                                }
                            ],
                        }
                    ),
                    "tool-preview",
                ),
                Output(
                    ResolutionAgentResult(
                        kind=ResolutionKind.INFORMATIONAL,
                        customer_answer="Estimated refund preview complete.",
                    )
                ),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Can you preview my refund?")
    )
    assert result.outcome is RunOutcome.COMPLETED
    assert all(record.tool_name != "propose_action" for record in result.tool_calls)


@pytest.mark.asyncio
async def test_damaged_refund_allow_executed_completed(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.REFUND,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=proposal.reason,
                    )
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
                ToolCall("search_policy", json.dumps({"query": "DMG-4.2"}), "tool-policy"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.2",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall("propose_action", proposal.model_dump_json(), "tool-propose"),
                Output(
                    ResolutionAgentResult(
                        kind=ResolutionKind.PROPOSED,
                        rationale="Proposed deterministic action.",
                    )
                ),
            ],
            AgentName.ACTION_AGENT: [
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "execute_action",
                        json.dumps({"action_id": request.context.scope.bound_action_id}),
                        provider_tool_call_id="tool-exec",
                    )
                ),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Executed.")),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Refund my damaged order.")
    )
    assert result.outcome is RunOutcome.COMPLETED
    assert result.action is not None
    assert result.action.decision is not None
    assert result.action.decision.value == "allow"
    assert result.case_id is not None
    assert result.action.case_id == result.case_id
    assert fakes.total_execute_calls() == 1


@pytest.mark.asyncio
async def test_high_value_refund_requires_approval_and_skips_action(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "amount-boundary-799")
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.REFUND,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=proposal.reason,
                    )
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
                ToolCall("search_policy", json.dumps({"query": "RFD-2.2"}), "tool-policy"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("RFD-2.2",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall("propose_action", proposal.model_dump_json(), "tool-propose"),
                Output(
                    ResolutionAgentResult(
                        kind=ResolutionKind.PROPOSED,
                        rationale="Escalates for approval.",
                    )
                ),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Refund this high-value damage.")
    )
    assert result.outcome is RunOutcome.REQUIRES_APPROVAL
    assert result.action is not None
    assert result.action.approval_id is not None
    assert all(stage.stage is not StageName.ACTION for stage in result.stages)
    assert fakes.total_execute_calls() == 0


@pytest.mark.asyncio
async def test_ineligible_refund_denied_and_skips_action(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-031-refund")
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.REFUND,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=proposal.reason,
                    )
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
                ToolCall("search_policy", json.dumps({"query": "DMG-4.1"}), "tool-policy"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.1",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall("propose_action", proposal.model_dump_json(), "tool-propose"),
                Output(
                    ResolutionAgentResult(
                        kind=ResolutionKind.PROPOSED,
                        rationale="Proposal submitted.",
                    )
                ),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Refund this old damaged order.")
    )
    assert result.outcome is RunOutcome.DENIED
    assert all(stage.stage is not StageName.ACTION for stage in result.stages)


@pytest.mark.asyncio
async def test_ambiguous_request_needs_clarification_no_tools(
    registry, tool_services, clock: FixedClock
) -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.AMBIGUOUS_REQUEST,
                        needs_order=False,
                        needs_policy=False,
                        needs_resolution=False,
                        direct_escalation=False,
                        clarification_question="Could you clarify your request?",
                    )
                )
            ]
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Help.")
    )
    assert result.outcome is RunOutcome.NEEDS_CLARIFICATION
    assert result.tool_calls == ()
    assert result.case_id is None


@pytest.mark.asyncio
async def test_direct_escalation_has_deterministic_stage_and_no_tool_records(
    registry, tool_services, clock: FixedClock
) -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.HUMAN_ESCALATION,
                        needs_order=False,
                        needs_policy=False,
                        needs_resolution=False,
                        direct_escalation=True,
                    )
                )
            ]
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Need a human.")
    )
    assert result.outcome is RunOutcome.ESCALATED
    assert result.case_id is not None
    assert result.tool_calls == ()
    escalation_stage = next(stage for stage in result.stages if stage.stage is StageName.ESCALATION)
    assert escalation_stage.agent is None
    assert (
        escalation_stage.model_calls
        == escalation_stage.tool_calls
        == escalation_stage.budget_refusals
        == 0
    )


@pytest.mark.asyncio
async def test_return_flow_executes_and_creates_label(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "returnable-change-of-mind-return")
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.RETURN,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=proposal.reason,
                    )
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
                ToolCall("search_policy", json.dumps({"query": "RET-3.1"}), "tool-policy"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("RET-3.1",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall("propose_action", proposal.model_dump_json(), "tool-propose"),
                Output(
                    ResolutionAgentResult(
                        kind=ResolutionKind.PROPOSED,
                        rationale="Return proposed.",
                    )
                ),
            ],
            AgentName.ACTION_AGENT: [
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "execute_action",
                        json.dumps({"action_id": request.context.scope.bound_action_id}),
                        provider_tool_call_id="tool-exec",
                    )
                ),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Return created.")),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="I want to return this item.")
    )
    assert result.outcome is RunOutcome.COMPLETED
    assert len(fakes.return_label.execute_calls) == 1


@pytest.mark.asyncio
async def test_definite_provider_failure_execution_failed_single_call(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "amount-boundary-049")
    fakes.payment.script(FakeMode.INVALID_REQUEST)
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.REFUND,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=proposal.reason,
                    )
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
                ToolCall("search_policy", json.dumps({"query": "DMG-4.2"}), "tool-policy"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.2",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall("propose_action", proposal.model_dump_json(), "tool-propose"),
                Output(ResolutionAgentResult(kind=ResolutionKind.PROPOSED, rationale="Proposed.")),
            ],
            AgentName.ACTION_AGENT: [
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "execute_action",
                        json.dumps({"action_id": request.context.scope.bound_action_id}),
                        provider_tool_call_id="tool-exec",
                    )
                ),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Tried execute.")),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Refund this damaged item.")
    )
    assert result.outcome is RunOutcome.EXECUTION_FAILED
    assert fakes.total_execute_calls() == 1


@pytest.mark.asyncio
async def test_timeout_after_commit_reconciliation_and_guard_behavior(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "timeout-after-commit-base")
    fakes.payment.script(FakeMode.TIMEOUT_AFTER_COMMIT)
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.REFUND,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=proposal.reason,
                    )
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
                ToolCall("search_policy", json.dumps({"query": "DMG-4.2"}), "tool-policy"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.2",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall("propose_action", proposal.model_dump_json(), "tool-propose"),
                Output(ResolutionAgentResult(kind=ResolutionKind.PROPOSED, rationale="Proposed.")),
            ],
            AgentName.ACTION_AGENT: [
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "execute_action",
                        json.dumps({"action_id": request.context.scope.bound_action_id}),
                        provider_tool_call_id="tool-exec-1",
                    )
                ),
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "execute_action",
                        json.dumps({"action_id": request.context.scope.bound_action_id}),
                        provider_tool_call_id="tool-exec-2",
                    )
                ),
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "get_action_status",
                        json.dumps({"action_id": request.context.scope.bound_action_id}),
                        provider_tool_call_id="tool-status",
                    )
                ),
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "escalate_to_human",
                        json.dumps(
                            {
                                "reason_code": "action_outcome_unknown",
                                "action_id": request.context.scope.bound_action_id,
                            }
                        ),
                        provider_tool_call_id="tool-escalate",
                    )
                ),
                Output(ActionAgentResult(kind=ActionAgentKind.ESCALATED, summary="Escalated.")),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Refund this damaged order.")
    )
    assert result.outcome is RunOutcome.RECONCILIATION_REQUIRED
    denied_execute = [
        record
        for record in result.tool_calls
        if record.tool_name == "execute_action"
        and record.permission is ToolPermission.DENIED_BY_RUN_GUARD
    ]
    assert len(denied_execute) == 1
    assert denied_execute[0].guard_reason == "execute_limit_reached"
    assert any(record.tool_name == "get_action_status" for record in result.tool_calls)
    assert not any(
        record.tool_name in {"get_action_status", "escalate_to_human"}
        and record.permission is ToolPermission.DENIED_BY_RUN_GUARD
        for record in result.tool_calls
    )
    assert fakes.total_execute_calls() == 1


@pytest.mark.asyncio
async def test_security_cross_customer_no_disclosure_and_trusted_identity_not_llm_arg(
    registry, tool_services, clock: FixedClock
) -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.ORDER_STATUS,
                        needs_order=True,
                        needs_policy=False,
                        needs_resolution=False,
                        direct_escalation=False,
                    )
                )
            ],
            AgentName.ORDER_AGENT: [
                ToolCall("get_order", json.dumps({"order_id": "ORD-DAMAGED-008"}), "tool-order"),
                Output(
                    OrderAgentResult(
                        status=OrderLookupStatus.NOT_FOUND,
                        clarification_question="Please confirm your order reference.",
                    )
                ),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=OTHER_CUSTOMER, message="Status for ORD-DAMAGED-008?")
    )
    assert result.outcome is RunOutcome.NEEDS_CLARIFICATION
    assert "ORD-DAMAGED-008" not in result.customer_message
    assert all(
        "customer_id" not in (record.llm_supplied_args or {}) for record in result.tool_calls
    )
    assert all(
        TrustedInput.CUSTOMER_ID in record.trusted_injected_args for record in result.tool_calls
    )


@pytest.mark.asyncio
async def test_security_stale_authorized_action_denied_as_not_bound(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset, make_context, db
) -> None:
    stale_proposal = golden_proposal(prepared, "amount-boundary-049")
    context, _ = make_context(auth=CUSTOMER)
    stale = await registry.invoke(
        context,
        agent=AgentName.RESOLUTION_AGENT,
        tool_name="propose_action",
        arguments=stale_proposal.model_dump(mode="json"),
    )
    stale_action_id = stale.output.action_id
    before_status = scalar(
        db,
        "SELECT status FROM actions WHERE action_id = :aid",
        aid=stale_action_id,
    )

    active = golden_proposal(prepared, "damaged-day-008-refund")
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.REFUND,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=active.reason,
                    )
                )
            ],
            AgentName.ORDER_AGENT: [
                ToolCall("get_order", json.dumps({"order_id": active.order_id}), "tool-order"),
                Output(
                    OrderAgentResult(
                        status=OrderLookupStatus.RESOLVED,
                        order_id=active.order_id,
                        item_ids=tuple(item.order_item_id for item in active.items),
                        facts_summary="Order verified.",
                    )
                ),
            ],
            AgentName.POLICY_AGENT: [
                ToolCall("search_policy", json.dumps({"query": "DMG-4.2"}), "tool-policy"),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.2",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall("propose_action", active.model_dump_json(), "tool-propose"),
                Output(ResolutionAgentResult(kind=ResolutionKind.PROPOSED, rationale="Proposed.")),
            ],
            AgentName.ACTION_AGENT: [
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "execute_action",
                        json.dumps({"action_id": stale_action_id}),
                        provider_tool_call_id="tool-exec-stale",
                    )
                ),
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "execute_action",
                        json.dumps({"action_id": request.context.scope.bound_action_id}),
                        provider_tool_call_id="tool-exec-active",
                    )
                ),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Executed.")),
            ],
        }
    )
    result = await _orchestrator(runtime, registry, tool_services, clock).run(
        CustomerOperationRequest(auth=CUSTOMER, message="Refund my damaged order.")
    )
    stale_denied = next(
        record for record in result.tool_calls if record.provider_tool_call_id == "tool-exec-stale"
    )
    assert stale_denied.permission is ToolPermission.DENIED_BY_RUN_GUARD
    assert stale_denied.guard_reason == "action_not_bound"
    after_status = scalar(
        db,
        "SELECT status FROM actions WHERE action_id = :aid",
        aid=stale_action_id,
    )
    assert before_status == after_status == "authorized"
