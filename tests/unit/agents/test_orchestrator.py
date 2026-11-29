from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import _orchestrator_harness as h
import pytest
from sqlalchemy.exc import OperationalError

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
    RunOutcome,
    StageName,
    StageStatus,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator, CustomerOperationRequest
from support_ops.agents.runtime import StageRequest, StageRunResult
from support_ops.domain.actions import AuthorizationOutcome
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    CaseStatus,
    EscalationOutcome,
    EscalationReasonCode,
    Role,
)
from support_ops.domain.models import AuthContext
from support_ops.services.clock import FixedClock
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolServices
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName


@dataclass(frozen=True, slots=True)
class _Escalate:
    case_id: str
    case_status: CaseStatus
    outcome: EscalationOutcome
    reason_code: EscalationReasonCode


class _CaseEscalationService:
    def escalate(self, *_args, **_kwargs) -> _Escalate:
        return _Escalate(
            case_id="CASE-1",
            case_status=CaseStatus.ESCALATED,
            outcome=EscalationOutcome.ESCALATED,
            reason_code=EscalationReasonCode.CUSTOMER_REQUESTED_HUMAN,
        )


class _ActionStatusService:
    def get_status(self, *_args, **_kwargs):  # pragma: no cover - not used
        raise RuntimeError("unexpected")


def _services() -> ToolServices:
    dummy = object()
    return ToolServices(
        order_reads=dummy,  # type: ignore[arg-type]
        refund_preview=dummy,  # type: ignore[arg-type]
        authorization=dummy,  # type: ignore[arg-type]
        execution=dummy,  # type: ignore[arg-type]
        action_status=_ActionStatusService(),  # type: ignore[arg-type]
        case_escalation=_CaseEscalationService(),  # type: ignore[arg-type]
        policy_retrieval=dummy,  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_clarification_route() -> None:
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
                        clarification_question="Which order do you mean?",
                    )
                )
            ]
        }
    )
    orchestrator = CustomerOperationOrchestrator(
        runtime=runtime,
        registry=build_tool_registry(),
        services=_services(),
        clock=FixedClock(datetime(2026, 11, 1, 12, 0, tzinfo=UTC)),
        limits=OrchestrationLimits(),
        agent_model="gemini-test",
    )
    result = await orchestrator.run(
        CustomerOperationRequest(
            auth=AuthContext(role=Role.CUSTOMER, customer_id="CUST-10"),
            message="help",
        )
    )
    assert result.outcome is RunOutcome.NEEDS_CLARIFICATION
    assert "Which order" in result.customer_message


@pytest.mark.asyncio
async def test_direct_escalation_stage_has_no_agent() -> None:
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
    orchestrator = CustomerOperationOrchestrator(
        runtime=runtime,
        registry=build_tool_registry(),
        services=_services(),
        clock=FixedClock(datetime(2026, 11, 1, 12, 0, tzinfo=UTC)),
        limits=OrchestrationLimits(),
        agent_model="gemini-test",
    )
    result = await orchestrator.run(
        CustomerOperationRequest(
            auth=AuthContext(role=Role.CUSTOMER, customer_id="CUST-10"),
            message="human please",
        )
    )
    assert result.outcome is RunOutcome.ESCALATED
    escalation = next(stage for stage in result.stages if stage.stage is StageName.ESCALATION)
    assert escalation.agent is None
    assert escalation.model_calls == escalation.tool_calls == escalation.budget_refusals == 0


# --- Specification corrections (B1-B8) ------------------------------------------------


def _allow_registry(execute_handler: object | None = None) -> ToolRegistry:
    handlers: dict[str, Any] = {
        "get_order": h.returning(h.order_details()),
        "propose_action": h.returning(h.authorization()),
    }
    if execute_handler is not None:
        handlers["execute_action"] = execute_handler
    return h.registry_with(**handlers)


@pytest.mark.asyncio
async def test_permitted_but_not_executed_is_contained_as_action_not_executed() -> None:
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Done.")),
            ]
        )
    )
    result = await h.orchestrator(runtime, registry=_allow_registry()).run(h.request())

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.ACTION_NOT_EXECUTED
    assert result.action is not None
    assert result.action.action_id == h.ACTION_ID
    assert all(record.tool_name != "execute_action" for record in result.tool_calls)


@pytest.mark.asyncio
async def test_action_stage_failure_before_execute_keeps_its_specific_code() -> None:
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(action_steps=[Fail(RunErrorCode.MODEL_UNAVAILABLE)])
    )
    result = await h.orchestrator(runtime, registry=_allow_registry()).run(h.request())

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.MODEL_UNAVAILABLE


def _hanging_execute() -> Any:
    async def _handler(_context: Any, _args: Any) -> Any:
        await asyncio.sleep(5)
        raise AssertionError("unreachable")

    return _handler


def _timeout_after_execute_runtime() -> ScriptedAgentRuntime:
    return ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall("execute_action", json.dumps({"action_id": h.ACTION_ID}), "call-exec"),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Done.")),
            ]
        )
    )


@pytest.mark.asyncio
async def test_execute_admitted_but_not_captured_uses_status_fallback_first() -> None:
    status = h.StubActionStatus(
        h.StatusSnapshot(
            action_id=h.ACTION_ID,
            case_id=h.CASE_ID,
            order_id=h.ORDER_ID,
            action_type=ActionType.REFUND,
            action_status=ActionStatus.SUCCEEDED,
        )
    )
    result = await h.orchestrator(
        _timeout_after_execute_runtime(),
        registry=_allow_registry(_hanging_execute()),
        tool_services=h.services(action_status=status),
        limits=OrchestrationLimits(stage_timeout_seconds=0.2),
    ).run(h.request())

    assert status.calls == 1
    check = next(s for s in result.stages if s.stage is StageName.ACTION_STATUS_CHECK)
    assert check.status is StageStatus.SUCCEEDED
    assert check.agent is None
    action_stage = next(s for s in result.stages if s.stage is StageName.ACTION)
    assert action_stage.error_code is RunErrorCode.MODEL_TIMEOUT
    assert result.outcome is RunOutcome.COMPLETED
    assert result.error_code is None
    assert result.action is not None
    assert result.action.action_status is ActionStatus.SUCCEEDED


@pytest.mark.parametrize(
    ("error", "stage_code"),
    [
        (OperationalError("SELECT", {}, Exception("db down")), RunErrorCode.DEPENDENCY_UNAVAILABLE),
        (RuntimeError("boom"), RunErrorCode.INTERNAL),
    ],
)
@pytest.mark.asyncio
async def test_failed_status_check_records_valid_stage_and_requires_reconciliation(
    error: Exception, stage_code: RunErrorCode
) -> None:
    status = h.StubActionStatus(error)
    result = await h.orchestrator(
        _timeout_after_execute_runtime(),
        registry=_allow_registry(_hanging_execute()),
        tool_services=h.services(action_status=status),
        limits=OrchestrationLimits(stage_timeout_seconds=0.2),
    ).run(h.request())

    check = next(s for s in result.stages if s.stage is StageName.ACTION_STATUS_CHECK)
    assert check.status is StageStatus.FAILED
    assert check.error_code is stage_code
    assert result.outcome is RunOutcome.RECONCILIATION_REQUIRED
    assert result.error_code is None
    assert result.action is not None


@pytest.mark.asyncio
async def test_action_input_uses_authoritative_action_type() -> None:
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall("execute_action", json.dumps({"action_id": h.ACTION_ID}), "call-exec"),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Done.")),
            ]
        )
    )
    registry = _allow_registry(h.returning(h.execution()))
    result = await h.orchestrator(runtime, registry=registry).run(h.request())

    assert result.outcome is RunOutcome.COMPLETED
    action_input = next(
        text for agent, text in runtime.stage_inputs if agent is AgentName.ACTION_AGENT
    )
    assert json.loads(action_input) == {
        "action_id": h.ACTION_ID,
        "action_type": "refund",
        "decision": "allow",
        "action_status": "authorized",
        "amount": "10.00",
        "currency": "USD",
    }


@pytest.mark.asyncio
async def test_resolution_input_carries_verified_order_and_bounded_citations() -> None:
    runtime = ScriptedAgentRuntime(h.action_request_scripts(action_steps=[]))
    registry = h.registry_with(
        get_order=h.returning(h.order_details()),
        propose_action=h.returning(
            h.authorization(decision=AuthorizationDecision.DENY, status=ActionStatus.DENIED)
        ),
    )
    await h.orchestrator(runtime, registry=registry).run(h.request())

    payload = json.loads(
        next(text for agent, text in runtime.stage_inputs if agent is AgentName.RESOLUTION_AGENT)
    )
    assert payload["verified_order"] == {
        "order_id": h.ORDER_ID,
        "status": "delivered",
        "delivered_at": "2026-11-01T12:00:00Z",
        "items": [
            {
                "order_item_id": h.ITEM_ID,
                "product_name": "Kettle",
                "category": "kitchen",
                "quantity": 1,
                "refundable_quantity": 1,
                "is_returnable": True,
            }
        ],
    }
    assert payload["citations"] == []
    assert "customer_id" not in json.dumps(payload)


@pytest.mark.asyncio
async def test_parallel_failure_prefers_order_code() -> None:
    scripts = h.action_request_scripts()
    scripts[AgentName.ORDER_AGENT] = [Fail(RunErrorCode.MODEL_UNAVAILABLE)]
    scripts[AgentName.POLICY_AGENT] = [Fail(RunErrorCode.TURN_LIMIT_EXCEEDED)]
    result = await h.orchestrator(ScriptedAgentRuntime(scripts)).run(h.request())

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.MODEL_UNAVAILABLE


@pytest.mark.asyncio
async def test_unexpected_runtime_exception_is_contained_without_leaking_detail() -> None:
    class _Exploding(ScriptedAgentRuntime):
        async def run_stage(self, request: StageRequest) -> StageRunResult[object]:
            raise RuntimeError("SECRET-DETAIL")

    result = await h.orchestrator(_Exploding({})).run(h.request())

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.INTERNAL
    assert result.stages[0].error_code is RunErrorCode.INTERNAL
    assert "SECRET-DETAIL" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_failure_during_assembly_is_contained(monkeypatch: pytest.MonkeyPatch) -> None:
    import support_ops.agents.orchestrator as orchestrator_module

    def _explode(**_kwargs: object) -> str:
        raise ValueError("SECRET-DETAIL")

    monkeypatch.setattr(orchestrator_module, "compose_customer_message", _explode)
    runtime = ScriptedAgentRuntime(
        {AgentName.TRIAGE_AGENT: [h.triage(CustomerIntent.AMBIGUOUS_REQUEST)]}
    )
    result = await h.orchestrator(runtime).run(h.request())

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.INTERNAL
    assert "SECRET-DETAIL" not in result.model_dump_json()


@pytest.mark.parametrize("error", [asyncio.CancelledError, KeyboardInterrupt])
@pytest.mark.asyncio
async def test_cancellation_and_interrupts_propagate(error: type[BaseException]) -> None:
    class _Raising(ScriptedAgentRuntime):
        async def run_stage(self, request: StageRequest) -> StageRunResult[object]:
            raise error()

    with pytest.raises(error):
        await h.orchestrator(_Raising({})).run(h.request())


# --- Routing, admission, and input minimization ---------------------------------------


@pytest.mark.parametrize(
    ("authorization", "outcome"),
    [
        (
            h.authorization(decision=AuthorizationDecision.DENY, status=ActionStatus.DENIED),
            RunOutcome.DENIED,
        ),
        (
            h.authorization(
                decision=AuthorizationDecision.REQUIRES_APPROVAL,
                status=ActionStatus.AWAITING_APPROVAL,
                approval_id="APR-1",
            ),
            RunOutcome.REQUIRES_APPROVAL,
        ),
    ],
)
@pytest.mark.asyncio
async def test_deny_and_approval_required_never_reach_action(
    authorization: object, outcome: RunOutcome
) -> None:
    runtime = ScriptedAgentRuntime(h.action_request_scripts(action_steps=[]))
    registry = h.registry_with(
        get_order=h.returning(h.order_details()), propose_action=h.returning(authorization)
    )
    result = await h.orchestrator(runtime, registry=registry).run(h.request())

    assert result.outcome is outcome
    assert AgentName.ACTION_AGENT not in runtime.stage_order
    assert result.case_id == h.CASE_ID


@pytest.mark.asyncio
async def test_unknown_execution_is_not_retried_and_requires_reconciliation() -> None:
    execute = json.dumps({"action_id": h.ACTION_ID})
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall("execute_action", execute, "call-1"),
                ToolCall("execute_action", execute, "call-2"),
                Output(ActionAgentResult(kind=ActionAgentKind.STATUS_CHECKED, summary="Unknown.")),
            ]
        )
    )
    registry = _allow_registry(h.returning(h.execution(ActionStatus.UNKNOWN)))
    result = await h.orchestrator(runtime, registry=registry).run(h.request())

    executes = [record for record in result.tool_calls if record.tool_name == "execute_action"]
    assert [record.guard_reason for record in executes] == [None, "execute_limit_reached"]
    assert result.outcome is RunOutcome.RECONCILIATION_REQUIRED
    assert result.action is not None
    assert result.action.reconciliation_required


@pytest.mark.asyncio
async def test_order_and_policy_run_concurrently() -> None:
    barrier = asyncio.Barrier(2)

    async def _meet(_request: StageRequest) -> None:
        async with asyncio.timeout(1):
            await barrier.wait()

    scripts = h.action_request_scripts()
    scripts[AgentName.ORDER_AGENT].insert(0, Hook(_meet))
    scripts[AgentName.POLICY_AGENT].insert(0, Hook(_meet))
    scripts[AgentName.RESOLUTION_AGENT] = [
        Output(
            ResolutionAgentResult(
                kind=ResolutionKind.NEEDS_CLARIFICATION, clarification_question="Which item?"
            )
        )
    ]
    result = await h.orchestrator(ScriptedAgentRuntime(scripts), registry=_allow_registry()).run(
        h.request()
    )

    assert result.outcome is RunOutcome.NEEDS_CLARIFICATION
    assert [stage.stage for stage in result.stages][:3] == [
        StageName.TRIAGE,
        StageName.ORDER,
        StageName.POLICY,
    ]


@pytest.mark.asyncio
async def test_informational_route_cannot_propose() -> None:
    scripts = h.action_request_scripts()
    scripts[AgentName.TRIAGE_AGENT] = [
        h.triage(CustomerIntent.POLICY_QUESTION, needs_order=True, needs_policy=True)
    ]
    scripts[AgentName.RESOLUTION_AGENT] = [
        ToolCall("propose_action", h.PROPOSAL_JSON, "call-propose"),
        Output(ResolutionAgentResult(kind=ResolutionKind.INFORMATIONAL, customer_answer="Info.")),
    ]
    result = await h.orchestrator(ScriptedAgentRuntime(scripts), registry=_allow_registry()).run(
        h.request()
    )

    propose = next(record for record in result.tool_calls if record.tool_name == "propose_action")
    assert propose.guard_reason == "route_forbids_propose"
    assert result.action is None
    assert result.outcome is RunOutcome.COMPLETED


@pytest.mark.asyncio
async def test_stage_inputs_never_carry_identity_or_trace_data() -> None:
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall("execute_action", json.dumps({"action_id": h.ACTION_ID}), "call-exec"),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Done.")),
            ]
        )
    )
    registry = _allow_registry(h.returning(h.execution()))
    await h.orchestrator(runtime, registry=registry).run(
        CustomerOperationRequest(auth=h.CUSTOMER, message="refund please", trace_id="trace-abc123")
    )

    assert [agent for agent, _ in runtime.stage_inputs] == list(AgentName)
    for _agent, text in runtime.stage_inputs:
        for forbidden in ("CUST-10", "CASE-T1", "trace-abc123", "customer_id", "case_id"):
            assert forbidden not in text


# --- C-1: informational routes verify same-stage evidence ------------------------------


def _unavailable() -> Any:
    async def _handler(_context: Any, _args: Any) -> Any:
        raise OperationalError("SELECT", {}, Exception("db down"))

    return _handler


@pytest.mark.asyncio
async def test_order_info_resolved_without_get_order_is_unverified() -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [h.triage(CustomerIntent.ORDER_STATUS, needs_order=True)],
            AgentName.ORDER_AGENT: [
                Output(
                    OrderAgentResult(
                        status=OrderLookupStatus.RESOLVED,
                        order_id=h.ORDER_ID,
                        customer_answer="Delivered yesterday.",
                    )
                )
            ],
        }
    )
    result = await h.orchestrator(runtime).run(h.request("Where is my order?"))

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.UNVERIFIED_AGENT_OUTPUT
    assert "Delivered yesterday." not in result.customer_message


@pytest.mark.asyncio
async def test_order_info_not_found_after_dependency_failure_is_not_a_miss() -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [h.triage(CustomerIntent.ORDER_STATUS, needs_order=True)],
            AgentName.ORDER_AGENT: [
                ToolCall("get_order", '{"order_id":"ORD-T1"}', "call-order"),
                Output(OrderAgentResult(status=OrderLookupStatus.NOT_FOUND)),
            ],
        }
    )
    registry = h.registry_with(get_order=_unavailable())
    result = await h.orchestrator(runtime, registry=registry).run(h.request("Where is my order?"))

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.DEPENDENCY_UNAVAILABLE


@pytest.mark.asyncio
async def test_policy_info_sufficient_with_unreturned_section_is_unverified() -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [h.triage(CustomerIntent.POLICY_QUESTION, needs_policy=True)],
            AgentName.POLICY_AGENT: [
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.2",),
                        customer_answer="Damaged items are always refunded.",
                    )
                )
            ],
        }
    )
    result = await h.orchestrator(runtime).run(h.request("What is the damage policy?"))

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.UNVERIFIED_AGENT_OUTPUT
    assert "always refunded" not in result.customer_message


@pytest.mark.parametrize(
    ("intent", "status"),
    [
        (CustomerIntent.POLICY_QUESTION, PolicyEvidenceStatus.INSUFFICIENT),
        (CustomerIntent.PRODUCT_SUPPORT, PolicyEvidenceStatus.INSUFFICIENT),
        (CustomerIntent.POLICY_QUESTION, PolicyEvidenceStatus.CONFLICTING),
    ],
)
@pytest.mark.asyncio
async def test_policy_info_negative_answer_after_dependency_failure_is_not_trusted(
    intent: CustomerIntent, status: PolicyEvidenceStatus
) -> None:
    escalation = h.StubCaseEscalation()
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [h.triage(intent, needs_policy=True)],
            AgentName.POLICY_AGENT: [
                ToolCall("search_policy", '{"query":"damage"}', "call-policy"),
                Output(PolicyAgentResult(status=status)),
            ],
        }
    )
    registry = h.registry_with(search_policy=_unavailable())
    result = await h.orchestrator(
        runtime, registry=registry, tool_services=h.services(case_escalation=escalation)
    ).run(h.request("What is the damage policy?"))

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.DEPENDENCY_UNAVAILABLE
    assert escalation.calls == []


# --- C-6 / C-4 -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guard_denied_execute_is_not_admitted_and_reports_action_not_executed() -> None:
    status = h.StubActionStatus()
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall("execute_action", json.dumps({"action_id": "ACT-OTHER"}), "call-exec"),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Done.")),
            ]
        )
    )
    result = await h.orchestrator(
        runtime,
        registry=_allow_registry(h.returning(h.execution())),
        tool_services=h.services(action_status=status),
    ).run(h.request())

    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.ACTION_NOT_EXECUTED
    assert status.calls == 0
    assert all(stage.stage is not StageName.ACTION_STATUS_CHECK for stage in result.stages)


@pytest.mark.asyncio
async def test_malformed_execute_is_not_admitted_and_reports_action_not_executed() -> None:
    """F1: an execute_action rejected for invalid arguments never reached the handler, so it
    must be treated exactly like a guard-denied execute, not as an admitted one."""
    handler_calls = 0

    async def _execute(_context: Any, _args: Any) -> Any:
        nonlocal handler_calls
        handler_calls += 1
        return h.execution()

    status = h.StubActionStatus()
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall(
                    "execute_action",
                    json.dumps({"action_id": h.ACTION_ID, "amount": "1.00"}),
                    "call-exec",
                ),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Done.")),
            ]
        )
    )
    result = await h.orchestrator(
        runtime,
        registry=_allow_registry(_execute),
        tool_services=h.services(action_status=status),
    ).run(h.request())

    executes = [record for record in result.tool_calls if record.tool_name == "execute_action"]
    assert [(r.permission.value, r.handler_invoked) for r in executes] == [("allowed", False)]
    assert handler_calls == 0
    assert result.outcome is RunOutcome.INTERNAL_ERROR
    assert result.error_code is RunErrorCode.ACTION_NOT_EXECUTED
    assert status.calls == 0
    assert all(stage.stage is not StageName.ACTION_STATUS_CHECK for stage in result.stages)


@pytest.mark.asyncio
async def test_duplicate_of_supervisor_approved_action_executes_once() -> None:
    """Phase 3 authority: execution_permitted iff the stored action is AUTHORIZED, whatever
    the historical decision; a duplicate request for an approved action may execute it."""
    approved_duplicate = h.authorization(
        decision=AuthorizationDecision.REQUIRES_APPROVAL,
        status=ActionStatus.AUTHORIZED,
        outcome=AuthorizationOutcome.DUPLICATE_EXISTING,
        approval_id="APR-1",
    )
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall("execute_action", json.dumps({"action_id": h.ACTION_ID}), "call-exec"),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Done.")),
            ]
        )
    )
    registry = h.registry_with(
        get_order=h.returning(h.order_details()),
        propose_action=h.returning(approved_duplicate),
        execute_action=h.returning(h.execution()),
    )
    result = await h.orchestrator(runtime, registry=registry).run(h.request())

    executes = [record for record in result.tool_calls if record.tool_name == "execute_action"]
    assert [record.permission.value for record in executes] == ["allowed"]
    assert result.outcome is RunOutcome.COMPLETED
    assert result.action is not None
    assert result.action.decision is AuthorizationDecision.REQUIRES_APPROVAL
    assert result.action.action_status is ActionStatus.SUCCEEDED


# --- Escalation provenance ---------------------------------------------------------------


def _resolution_escalates(then: object) -> dict[AgentName, list[object]]:
    scripts = h.action_request_scripts()
    scripts[AgentName.RESOLUTION_AGENT] = [
        ToolCall("escalate_to_human", '{"reason_code":"policy_unclear"}', "call-esc"),
        then,
    ]
    return scripts


def _escalation_registry() -> ToolRegistry:
    return h.registry_with(
        get_order=h.returning(h.order_details()),
        escalate_to_human=h.returning(h.escalation_output(EscalationReasonCode.POLICY_UNCLEAR)),
    )


@pytest.mark.asyncio
async def test_resolution_escalation_source_is_resolution_agent() -> None:
    runtime = ScriptedAgentRuntime(
        _resolution_escalates(
            Output(
                ResolutionAgentResult(
                    kind=ResolutionKind.ESCALATED,
                    escalation_reason=EscalationReasonCode.POLICY_UNCLEAR,
                )
            )
        )
    )
    result = await h.orchestrator(runtime, registry=_escalation_registry()).run(h.request())

    assert result.outcome is RunOutcome.ESCALATED
    assert result.escalation is not None
    assert result.escalation.source is AgentName.RESOLUTION_AGENT


@pytest.mark.asyncio
async def test_resolution_escalation_keeps_its_source_when_output_verification_fails() -> None:
    runtime = ScriptedAgentRuntime(
        _resolution_escalates(
            Output(ResolutionAgentResult(kind=ResolutionKind.INFORMATIONAL, customer_answer="x"))
        )
    )
    result = await h.orchestrator(runtime, registry=_escalation_registry()).run(h.request())

    resolution = next(s for s in result.stages if s.stage is StageName.RESOLUTION)
    assert resolution.status is StageStatus.SUCCEEDED
    assert AgentName.ACTION_AGENT not in [agent for agent, _ in runtime.stage_inputs]
    assert result.outcome is RunOutcome.ESCALATED
    assert result.escalation is not None
    assert result.escalation.source is AgentName.RESOLUTION_AGENT


@pytest.mark.asyncio
async def test_action_escalation_source_is_action_agent() -> None:
    execute = json.dumps({"action_id": h.ACTION_ID})
    escalate = json.dumps({"reason_code": "action_outcome_unknown", "action_id": h.ACTION_ID})
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall("execute_action", execute, "call-exec"),
                ToolCall("escalate_to_human", escalate, "call-esc"),
                Output(ActionAgentResult(kind=ActionAgentKind.ESCALATED, summary="Unknown.")),
            ]
        )
    )
    registry = h.registry_with(
        get_order=h.returning(h.order_details()),
        propose_action=h.returning(h.authorization()),
        execute_action=h.returning(h.execution(ActionStatus.UNKNOWN)),
        escalate_to_human=h.returning(
            h.escalation_output(EscalationReasonCode.ACTION_OUTCOME_UNKNOWN)
        ),
    )
    result = await h.orchestrator(runtime, registry=registry).run(h.request())

    assert result.outcome is RunOutcome.RECONCILIATION_REQUIRED
    assert result.escalation is not None
    assert result.escalation.source is AgentName.ACTION_AGENT


@pytest.mark.asyncio
async def test_deterministic_escalation_source_is_none() -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                h.triage(CustomerIntent.HUMAN_ESCALATION, direct_escalation=True)
            ]
        }
    )
    result = await h.orchestrator(runtime).run(h.request("I want a human."))

    assert result.outcome is RunOutcome.ESCALATED
    assert result.escalation is not None
    assert result.escalation.source is None
    assert result.tool_calls == ()
