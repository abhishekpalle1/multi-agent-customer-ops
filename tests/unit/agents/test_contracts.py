from datetime import UTC, datetime

import pytest
from agents.strict_schema import ensure_strict_json_schema

from support_ops.agents.contracts import (
    ActionAgentResult,
    ActionRef,
    AgentOutputs,
    CustomerOperationResult,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionAgentResult,
    ResolutionKind,
    RouteKind,
    RoutingDecision,
    RunOutcome,
    StageName,
    StageRecord,
    StageStatus,
)
from support_ops.domain.enums import ActionStatus, AuthorizationDecision, Role
from support_ops.domain.models import AuthContext
from support_ops.tools.recorder import ToolCallRecord, ToolCallStatus, ToolPermission
from support_ops.tools.spec import AgentName


def _stage(stage: StageName, agent: AgentName | None) -> StageRecord:
    now = datetime(2026, 11, 1, tzinfo=UTC)
    return StageRecord(
        stage=stage,
        agent=agent,
        status=StageStatus.SUCCEEDED,
        started_at=now,
        completed_at=now,
        duration_ms=0,
    )


def test_stage_record_agent_rules() -> None:
    _stage(StageName.ESCALATION, None)
    with pytest.raises(ValueError, match="Deterministic stages"):
        _stage(StageName.ESCALATION, AgentName.ACTION_AGENT)
    with pytest.raises(ValueError, match="matching agent name"):
        _stage(StageName.ORDER, AgentName.POLICY_AGENT)


def test_output_contract_schemas_are_strict() -> None:
    for model in (
        RoutingDecision,
        OrderAgentResult,
        PolicyAgentResult,
        ResolutionAgentResult,
        ActionAgentResult,
    ):
        ensure_strict_json_schema(model.model_json_schema())


def test_routing_intent_schema_has_single_order_information_intent() -> None:
    schema = ensure_strict_json_schema(RoutingDecision.model_json_schema())
    intents = schema["$defs"]["CustomerIntent"]["enum"]
    assert "order_status" in intents
    assert "tracking" not in intents
    payload = (
        '{"intent":"%s","needs_order":true,"needs_policy":false,"needs_resolution":false,'
        '"direct_escalation":false,"clarification_question":null,"request_reason":null}'
    )
    assert RoutingDecision.model_validate_json(payload % "order_status").intent == "order_status"
    with pytest.raises(ValueError, match="intent"):
        RoutingDecision.model_validate_json(payload % "tracking")


def test_order_policy_resolution_validators() -> None:
    with pytest.raises(ValueError, match="requires order_id"):
        OrderAgentResult(status=OrderLookupStatus.RESOLVED)
    with pytest.raises(ValueError, match="requires section_ids"):
        PolicyAgentResult(status=PolicyEvidenceStatus.SUFFICIENT)
    with pytest.raises(ValueError, match="requires escalation_reason"):
        ResolutionAgentResult(kind=ResolutionKind.ESCALATED)


def test_customer_operation_result_validators() -> None:
    now = datetime(2026, 11, 1, tzinfo=UTC)
    record = ToolCallRecord(
        tool_call_id="TC-0123456789abcdef0123456789abcdef",
        provider_tool_call_id=None,
        trace_id="trace-1",
        case_id=None,
        sequence=1,
        agent_name=AgentName.ORDER_AGENT,
        tool_name="get_order",
        tool_class=None,
        side_effect=None,
        permission=ToolPermission.ALLOWED,
        handler_invoked=True,
        llm_supplied_args={"order_id": "ORD-1"},
        rejected_arg_fields=(),
        trusted_injected_args=(),
        status=ToolCallStatus.OK,
        error_code=None,
        error_type=None,
        result_metadata={},
        started_at=now,
        completed_at=now,
        duration_ms=0,
    )
    ok = CustomerOperationResult(
        run_id="RUN-deadbeef",
        trace_id="trace-1",
        agent_model="gemini-model",
        outcome=RunOutcome.COMPLETED,
        route=RouteKind.ORDER_INFO,
        action=ActionRef(
            action_id="ACT-1",
            decision=AuthorizationDecision.ALLOW,
            action_status=ActionStatus.SUCCEEDED,
        ),
        agent_outputs=AgentOutputs(),
        stages=(_stage(StageName.TRIAGE, AgentName.TRIAGE_AGENT),),
        tool_calls=(record,),
        customer_message="ok",
        started_at=now,
        completed_at=now,
    )
    assert ok.outcome is RunOutcome.COMPLETED

    with pytest.raises(ValueError, match="INTERNAL_ERROR iff error_code is set"):
        CustomerOperationResult(
            run_id="RUN-deadbeef",
            trace_id="trace-1",
            agent_model="gemini-model",
            outcome=RunOutcome.INTERNAL_ERROR,
            route=RouteKind.ORDER_INFO,
            agent_outputs=AgentOutputs(),
            stages=(_stage(StageName.TRIAGE, AgentName.TRIAGE_AGENT),),
            tool_calls=(record,),
            customer_message="x",
            started_at=now,
            completed_at=now,
        )


def test_request_auth_shape() -> None:
    with pytest.raises(ValueError, match="requires customer_id"):
        AuthContext(role=Role.CUSTOMER, supervisor_id="SUP-1")
