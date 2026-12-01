"""L4: StageRunner and orchestrator tracing is derived, non-authoritative and private."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import _orchestrator_harness as h
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy.exc import OperationalError

from scripted_agent_runtime import Fail, Output, ScriptedAgentRuntime, ToolCall
from span_capture import attrs, exported_text, finished, is_error, is_unset, one, parent_of
from support_ops.agents.contracts import (
    ActionAgentKind,
    ActionAgentResult,
    CustomerIntent,
    CustomerOperationResult,
    OrderAgentResult,
    OrderLookupStatus,
    RunErrorCode,
    RunOutcome,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationRequest
from support_ops.agents.runtime import StageRequest, StageRunResult
from support_ops.domain.enums import ActionStatus, ActionType, AuthorizationDecision
from support_ops.observability.tracing import capture_spans
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName

_EXECUTE = json.dumps({"action_id": h.ACTION_ID})


def _executing_runtime() -> ScriptedAgentRuntime:
    return ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[
                ToolCall("execute_action", _EXECUTE, "call-exec"),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Done.")),
            ]
        )
    )


def _allow_registry(execute: Any = None) -> ToolRegistry:
    return h.registry_with(
        get_order=h.returning(h.order_details()),
        propose_action=h.returning(h.authorization()),
        execute_action=execute or h.returning(h.execution()),
    )


async def _traced(
    runtime: ScriptedAgentRuntime,
    request: CustomerOperationRequest | None = None,
    **kwargs: Any,
) -> tuple[CustomerOperationResult, InMemorySpanExporter]:
    with capture_spans() as exporter:
        result = await h.orchestrator(runtime, **kwargs).run(request or h.request())
    return result, exporter


def _comparable(result: CustomerOperationResult) -> dict[str, Any]:
    data = result.model_dump(mode="json", exclude={"run_id", "trace_id"})
    for call in data["tool_calls"]:
        for volatile in ("tool_call_id", "trace_id", "started_at", "completed_at", "duration_ms"):
            call.pop(volatile)
    return data


@pytest.mark.asyncio
async def test_action_request_span_tree_mirrors_the_workflow() -> None:
    result, exporter = await _traced(_executing_runtime(), registry=_allow_registry())

    root = one(exporter, "customer_operation")
    assert root.parent is None
    triage = one(exporter, "agent.triage")
    parallel = one(exporter, "order_policy_parallel")
    order = one(exporter, "agent.order")
    policy = one(exporter, "agent.policy")
    resolution = one(exporter, "agent.resolution")
    action = one(exporter, "agent.action")
    for child in (triage, parallel, resolution, action):
        assert parent_of(exporter, child) is root
    assert parent_of(exporter, order) is parallel
    assert parent_of(exporter, policy) is parallel
    assert parent_of(exporter, one(exporter, "tool.get_order")) is order
    assert parent_of(exporter, one(exporter, "tool.propose_action")) is resolution
    assert parent_of(exporter, one(exporter, "tool.execute_action")) is action
    assert all(is_unset(span) for span in finished(exporter))

    assert attrs(root) == {
        "openinference.span.kind": "CHAIN",
        "support.trace_id": result.trace_id,
        "support.route": "action_request",
        "support.outcome": "completed",
        "support.agent_model": "gemini-test",
        "support.execution_admitted": True,
        "support.stage_count": 5,
        "support.tool_call_count": 3,
        "support.model_call_count": 5,
        "support.citation_count": 0,
        "support.order_present": True,
        "support.action_present": True,
        "support.approval_present": False,
        "support.escalation_present": False,
        "support.action.type": ActionType.REFUND.value,
        "support.action.status": ActionStatus.SUCCEEDED.value,
    }
    assert attrs(action) == {
        "openinference.span.kind": "AGENT",
        "support.stage": "action",
        "support.agent": "action_agent",
        "support.stage.status": "succeeded",
        "support.stage.model_calls": 1,
        "support.stage.tool_calls": 1,
        "support.stage.budget_refusals": 0,
    }


@pytest.mark.asyncio
async def test_tracing_never_changes_the_authoritative_result() -> None:
    untraced = await h.orchestrator(_executing_runtime(), registry=_allow_registry()).run(
        h.request()
    )
    traced, _ = await _traced(_executing_runtime(), registry=_allow_registry())

    assert _comparable(traced) == _comparable(untraced)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("authorization", "outcome", "approval"),
    [
        (
            h.authorization(decision=AuthorizationDecision.DENY, status=ActionStatus.DENIED),
            "denied",
            False,
        ),
        (
            h.authorization(
                decision=AuthorizationDecision.REQUIRES_APPROVAL,
                status=ActionStatus.AWAITING_APPROVAL,
                approval_id="APR-SENTINEL-1",
            ),
            "requires_approval",
            True,
        ),
    ],
)
async def test_negative_business_outcomes_stay_unset(
    authorization: object, outcome: str, approval: bool
) -> None:
    registry = h.registry_with(
        get_order=h.returning(h.order_details()), propose_action=h.returning(authorization)
    )
    _, exporter = await _traced(
        ScriptedAgentRuntime(h.action_request_scripts(action_steps=[])), registry=registry
    )

    root = one(exporter, "customer_operation")
    assert is_unset(root)
    assert attrs(root)["support.outcome"] == outcome
    assert attrs(root)["support.approval_present"] is approval
    assert all(is_unset(span) for span in finished(exporter))
    text = exported_text(finished(exporter))
    for secret in ("APR-SENTINEL-1", h.ACTION_ID, h.CASE_ID, h.ORDER_ID, "10.00", "CUST-10"):
        assert secret not in text


@pytest.mark.asyncio
async def test_operational_stage_failure_marks_stage_and_root_error() -> None:
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(action_steps=[Fail(RunErrorCode.MODEL_UNAVAILABLE)])
    )
    _, exporter = await _traced(runtime, registry=_allow_registry())

    action = one(exporter, "agent.action")
    root = one(exporter, "customer_operation")
    assert is_error(action)
    assert attrs(action)["error.type"] == "model_unavailable"
    assert attrs(action)["support.stage.error_code"] == "model_unavailable"
    assert is_error(root)
    assert root.status.description is None
    assert attrs(root)["error.type"] == "model_unavailable"


@pytest.mark.asyncio
async def test_expected_run_error_is_unset_with_error_code_attribute() -> None:
    runtime = ScriptedAgentRuntime(
        h.action_request_scripts(
            action_steps=[Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="x"))]
        )
    )
    result, exporter = await _traced(runtime, registry=_allow_registry())

    root = one(exporter, "customer_operation")
    assert result.error_code is RunErrorCode.ACTION_NOT_EXECUTED
    assert is_unset(root)
    assert attrs(root)["support.error_code"] == "action_not_executed"
    assert "error.type" not in attrs(root)


@pytest.mark.asyncio
async def test_contained_exception_exports_only_its_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import support_ops.agents.orchestrator as orchestrator_module

    def _explode(**_kwargs: object) -> str:
        raise ValueError("SECRET-EXCEPTION-DETAIL")

    monkeypatch.setattr(orchestrator_module, "compose_customer_message", _explode)
    runtime = ScriptedAgentRuntime(
        {AgentName.TRIAGE_AGENT: [h.triage(CustomerIntent.AMBIGUOUS_REQUEST)]}
    )
    result, exporter = await _traced(runtime)

    root = one(exporter, "customer_operation")
    assert result.error_code is RunErrorCode.INTERNAL
    assert is_error(root)
    assert attrs(root)["error.type"] == "ValueError"
    assert "SECRET-EXCEPTION-DETAIL" not in exported_text(finished(exporter))


@pytest.mark.asyncio
async def test_cancellation_propagates_and_marks_spans_cancelled() -> None:
    class _Cancelling(ScriptedAgentRuntime):
        async def run_stage(self, request: StageRequest) -> StageRunResult[object]:
            raise asyncio.CancelledError()

    with capture_spans() as exporter, pytest.raises(asyncio.CancelledError):
        await h.orchestrator(_Cancelling({})).run(h.request())

    for name in ("customer_operation", "agent.triage"):
        span = one(exporter, name)
        assert is_error(span)
        assert attrs(span)["error.type"] == "cancelled"


@pytest.mark.asyncio
async def test_verification_failure_adds_event_on_operation_span() -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [h.triage(CustomerIntent.ORDER_STATUS, needs_order=True)],
            AgentName.ORDER_AGENT: [
                Output(
                    OrderAgentResult(
                        status=OrderLookupStatus.RESOLVED,
                        order_id=h.ORDER_ID,
                        customer_answer="Delivered SENTINEL-ANSWER.",
                    )
                )
            ],
        }
    )
    _, exporter = await _traced(runtime, h.request("Where is my order SENTINEL-MESSAGE?"))

    root = one(exporter, "customer_operation")
    (event,) = root.events
    assert event.name == "support.verification_failed"
    assert dict(event.attributes or {}) == {
        "support.stage": "order",
        "support.error_code": "unverified_agent_output",
    }
    assert is_unset(root)
    text = exported_text(finished(exporter))
    assert "SENTINEL" not in text


@pytest.mark.asyncio
async def test_budget_refusal_adds_closed_event_on_agent_span() -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                ToolCall("get_order", '{"order_id":"ORD-SENTINEL"}', "call-SENTINEL"),
                ToolCall("made_up_SENTINEL_tool", "{}", "call-SENTINEL-2"),
                h.triage(CustomerIntent.AMBIGUOUS_REQUEST),
            ]
        }
    )
    _, exporter = await _traced(runtime)

    triage = one(exporter, "agent.triage")
    assert [event.name for event in triage.events] == ["support.budget_refused"]
    assert dict(triage.events[0].attributes or {}) == {"tool.name": "get_order"}
    assert attrs(triage)["support.stage.budget_refusals"] == 1
    assert "SENTINEL" not in exported_text(finished(exporter))


@pytest.mark.asyncio
async def test_deterministic_escalation_is_a_chain_span_without_agent() -> None:
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                h.triage(CustomerIntent.HUMAN_ESCALATION, direct_escalation=True)
            ]
        }
    )
    _, exporter = await _traced(runtime)

    escalation = one(exporter, "orchestration.escalation")
    assert parent_of(exporter, escalation) is one(exporter, "customer_operation")
    assert attrs(escalation)["openinference.span.kind"] == "CHAIN"
    assert attrs(escalation)["support.stage"] == "escalation"
    assert "support.agent" not in attrs(escalation)
    assert attrs(one(exporter, "customer_operation"))["support.escalation.reason_code"]


@pytest.mark.asyncio
async def test_failed_status_check_is_error_but_reconciliation_outcome_is_unset() -> None:
    async def _hanging(_context: Any, _args: Any) -> Any:
        await asyncio.sleep(5)

    status = h.StubActionStatus(OperationalError("SELECT", {}, Exception("SENTINEL-DB")))
    result, exporter = await _traced(
        _executing_runtime(),
        registry=_allow_registry(_hanging),
        tool_services=h.services(action_status=status),
        limits=OrchestrationLimits(stage_timeout_seconds=0.2),
    )

    check = one(exporter, "orchestration.action_status_check")
    assert result.outcome is RunOutcome.RECONCILIATION_REQUIRED
    assert is_error(check)
    assert attrs(check)["error.type"] == "dependency_unavailable"
    assert is_error(one(exporter, "agent.action"))
    assert attrs(one(exporter, "agent.action"))["error.type"] == "model_timeout"
    root = one(exporter, "customer_operation")
    assert is_unset(root)
    assert attrs(root)["support.outcome"] == "reconciliation_required"
    assert attrs(root)["support.execution_admitted"] is True
    assert "SENTINEL" not in exported_text(finished(exporter))


@pytest.mark.asyncio
async def test_caller_trace_ids_are_omitted_and_generated_ids_exported() -> None:
    runtime = ScriptedAgentRuntime(
        {AgentName.TRIAGE_AGENT: [h.triage(CustomerIntent.AMBIGUOUS_REQUEST)]}
    )
    caller = CustomerOperationRequest(auth=h.CUSTOMER, message="hi", trace_id="caller-SENTINEL")
    result, exporter = await _traced(runtime, caller)

    assert result.trace_id == "caller-SENTINEL"
    assert "support.trace_id" not in attrs(one(exporter, "customer_operation"))
    assert "SENTINEL" not in exported_text(finished(exporter))
