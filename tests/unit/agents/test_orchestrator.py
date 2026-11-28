from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from scripted_agent_runtime import Output, ScriptedAgentRuntime
from support_ops.agents.contracts import (
    CustomerIntent,
    RoutingDecision,
    RunOutcome,
    StageName,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator, CustomerOperationRequest
from support_ops.domain.enums import CaseStatus, EscalationOutcome, EscalationReasonCode, Role
from support_ops.domain.models import AuthContext
from support_ops.services.clock import FixedClock
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolServices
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
