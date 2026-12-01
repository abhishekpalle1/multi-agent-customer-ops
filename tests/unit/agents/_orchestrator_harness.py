"""In-memory orchestration harness: real catalog specs, stubbed handlers and services."""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from scripted_agent_runtime import Output, ScriptedAgentRuntime, ToolCall
from support_ops.agents.contracts import (
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionAgentResult,
    ResolutionKind,
    RoutingDecision,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator, CustomerOperationRequest
from support_ops.domain.actions import AuthorizationOutcome, AuthorizationResult, ExecutionOutcome
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    AuthorizationReasonCode,
    CaseStatus,
    Currency,
    EscalationOutcome,
    EscalationReasonCode,
    OrderStatus,
    PaymentStatus,
    RequestReason,
    Role,
)
from support_ops.domain.models import AuthContext
from support_ops.services.clock import FixedClock
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolServices
from support_ops.tools.contracts import (
    EscalateToHumanOutput,
    ExecuteActionOutput,
    OrderDetails,
    OrderItemDetails,
    OrderPaymentDetails,
)
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
CUSTOMER = AuthContext(role=Role.CUSTOMER, customer_id="CUST-10")
ORDER_ID = "ORD-T1"
ITEM_ID = "OI-T1"
ACTION_ID = "ACT-T1"
CASE_ID = "CASE-T1"

Handler = Callable[[Any, Any], Awaitable[Any]]


def registry_with(**handlers: Handler) -> ToolRegistry:
    base = build_tool_registry()
    specs = []
    for name in base.names():
        spec = base.get(name)
        assert spec is not None
        if name in handlers:
            spec = dataclasses.replace(spec, handler=handlers[name])
        specs.append(spec)
    return ToolRegistry(tuple(specs))


@dataclasses.dataclass
class StatusSnapshot:
    action_id: str
    case_id: str
    order_id: str
    action_type: ActionType
    action_status: ActionStatus
    authorization_decision: AuthorizationDecision | None = AuthorizationDecision.ALLOW
    approval_status: Any = None
    amount: Decimal | None = Decimal("10.00")
    shipping_amount: Decimal | None = None
    currency: Currency | None = Currency.USD
    failure_code: Any = None
    decided_at: datetime | None = None
    execution_started_at: datetime | None = None


class StubActionStatus:
    def __init__(self, result: StatusSnapshot | Exception | None = None) -> None:
        self.result = result
        self.calls = 0

    def get_status(self, *_args: object, **_kwargs: object) -> StatusSnapshot:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        if self.result is None:
            raise RuntimeError("unexpected status read")
        return self.result


@dataclasses.dataclass(frozen=True, slots=True)
class _Escalation:
    case_id: str
    case_status: CaseStatus
    outcome: EscalationOutcome
    reason_code: EscalationReasonCode


class StubCaseEscalation:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict[str, object]] = []

    def escalate(self, *_args: object, **kwargs: object) -> _Escalation:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        reason = kwargs.get("reason_code", EscalationReasonCode.CUSTOMER_REQUESTED_HUMAN)
        assert isinstance(reason, EscalationReasonCode)
        return _Escalation(
            case_id=CASE_ID,
            case_status=CaseStatus.ESCALATED,
            outcome=EscalationOutcome.ESCALATED,
            reason_code=reason,
        )


def services(
    *,
    action_status: StubActionStatus | None = None,
    case_escalation: StubCaseEscalation | None = None,
) -> ToolServices:
    dummy: Any = object()
    return ToolServices(
        order_reads=dummy,
        refund_preview=dummy,
        authorization=dummy,
        execution=dummy,
        action_status=action_status or StubActionStatus(),  # type: ignore[arg-type]
        case_escalation=case_escalation or StubCaseEscalation(),  # type: ignore[arg-type]
        policy_retrieval=dummy,
    )


def orchestrator(
    runtime: ScriptedAgentRuntime,
    *,
    registry: ToolRegistry | None = None,
    tool_services: ToolServices | None = None,
    limits: OrchestrationLimits | None = None,
) -> CustomerOperationOrchestrator:
    return CustomerOperationOrchestrator(
        runtime=runtime,
        registry=registry or registry_with(),
        services=tool_services or services(),
        clock=FixedClock(NOW),
        limits=limits or OrchestrationLimits(),
        agent_model="gemini-test",
    )


def request(message: str = "I want a refund for my damaged item.") -> CustomerOperationRequest:
    return CustomerOperationRequest(auth=CUSTOMER, message=message)


def triage(intent: CustomerIntent, **flags: object) -> Output:
    values: dict[str, object] = {
        "needs_order": False,
        "needs_policy": False,
        "needs_resolution": False,
        "direct_escalation": False,
    }
    values.update(flags)
    return Output(RoutingDecision(intent=intent, **values))  # type: ignore[arg-type]


def order_details() -> OrderDetails:
    return OrderDetails(
        order_id=ORDER_ID,
        status=OrderStatus.DELIVERED,
        currency=Currency.USD,
        placed_at=NOW,
        shipped_at=NOW,
        delivered_at=NOW,
        shipping_amount=Decimal("0.00"),
        shipping_refunded_amount=Decimal("0.00"),
        items=(
            OrderItemDetails(
                order_item_id=ITEM_ID,
                product_id="PROD-1",
                product_name="Kettle",
                category="kitchen",
                is_returnable=True,
                quantity=1,
                unit_price=Decimal("10.00"),
                discount_amount=Decimal("0.00"),
                tax_amount=Decimal("0.00"),
                refunded_quantity=0,
                refunded_amount=Decimal("0.00"),
                refundable_quantity=1,
            ),
        ),
        payment=OrderPaymentDetails(
            status=PaymentStatus.CAPTURED,
            amount=Decimal("10.00"),
            amount_refunded=Decimal("0.00"),
            captured_at=NOW,
        ),
        shipment=None,
        refunds=(),
        returns=(),
        replacements=(),
    )


def authorization(
    *,
    decision: AuthorizationDecision = AuthorizationDecision.ALLOW,
    status: ActionStatus = ActionStatus.AUTHORIZED,
    outcome: AuthorizationOutcome = AuthorizationOutcome.CREATED,
    case_id: str | None = CASE_ID,
    approval_id: str | None = None,
) -> AuthorizationResult:
    if outcome is AuthorizationOutcome.REFUSED_UNPERSISTED:
        return AuthorizationResult(
            outcome=outcome,
            decision=AuthorizationDecision.DENY,
            reason_codes=(AuthorizationReasonCode.ORDER_NOT_FOUND_OR_NOT_OWNED,),
            summary="refused",
            approval_required=False,
            execution_permitted=False,
            duplicate_of_existing=False,
            reconciliation_required=False,
            authorization_policy_version="v1",
        )
    reason = {
        AuthorizationDecision.ALLOW: AuthorizationReasonCode.WITHIN_AUTOMATIC_LIMIT,
        AuthorizationDecision.DENY: AuthorizationReasonCode.POLICY_INELIGIBLE,
        AuthorizationDecision.REQUIRES_APPROVAL: (
            AuthorizationReasonCode.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT
        ),
    }[decision]
    if outcome is AuthorizationOutcome.DUPLICATE_EXISTING:
        reason = AuthorizationReasonCode.DUPLICATE_AUTHORIZED
    return AuthorizationResult(
        outcome=outcome,
        decision=decision,
        reason_codes=(reason,),
        summary="decided",
        action_id=ACTION_ID,
        action_status=status,
        case_id=case_id,
        approval_id=approval_id,
        amount=Decimal("10.00"),
        currency=Currency.USD,
        approval_required=decision is AuthorizationDecision.REQUIRES_APPROVAL,
        execution_permitted=status is ActionStatus.AUTHORIZED,
        duplicate_of_existing=outcome is AuthorizationOutcome.DUPLICATE_EXISTING,
        reconciliation_required=status is ActionStatus.UNKNOWN,
        authorization_policy_version="v1",
    )


def execution(status: ActionStatus = ActionStatus.SUCCEEDED) -> ExecuteActionOutput:
    outcome = {
        ActionStatus.SUCCEEDED: ExecutionOutcome.SUCCEEDED,
        ActionStatus.FAILED: ExecutionOutcome.FAILED,
        ActionStatus.UNKNOWN: ExecutionOutcome.UNKNOWN,
    }[status]
    return ExecuteActionOutput(
        action_id=ACTION_ID,
        outcome=outcome,
        action_status=status,
        failure_code=None,
        refund_id=None,
        reconciliation_required=status is ActionStatus.UNKNOWN,
    )


def escalation_output(reason: EscalationReasonCode) -> EscalateToHumanOutput:
    return EscalateToHumanOutput(
        case_id=CASE_ID,
        case_status=CaseStatus.ESCALATED,
        outcome=EscalationOutcome.ESCALATED,
        reason_code=reason,
    )


def returning(value: object) -> Handler:
    async def _handler(_context: Any, _args: Any) -> Any:
        return value

    return _handler


PROPOSAL_JSON = (
    '{"action_type":"refund","order_id":"ORD-T1","reason":"damaged_item",'
    '"items":[{"order_item_id":"OI-T1","quantity":1}]}'
)


def action_request_scripts(
    *, action_steps: list[object] | None = None
) -> dict[AgentName, list[object]]:
    """Triage -> ACTION_REQUEST; Order verified; Policy insufficient; Resolution proposes."""
    scripts: dict[AgentName, list[object]] = {
        AgentName.TRIAGE_AGENT: [
            triage(
                CustomerIntent.REFUND,
                needs_order=True,
                needs_policy=True,
                request_reason=RequestReason.DAMAGED_ITEM,
            )
        ],
        AgentName.ORDER_AGENT: [
            ToolCall("get_order", '{"order_id":"ORD-T1"}', "call-order"),
            Output(
                OrderAgentResult(
                    status=OrderLookupStatus.RESOLVED,
                    order_id=ORDER_ID,
                    item_ids=(ITEM_ID,),
                    facts_summary="Delivered order.",
                )
            ),
        ],
        AgentName.POLICY_AGENT: [
            Output(PolicyAgentResult(status=PolicyEvidenceStatus.INSUFFICIENT)),
        ],
        AgentName.RESOLUTION_AGENT: [
            ToolCall("propose_action", PROPOSAL_JSON, "call-propose"),
            Output(ResolutionAgentResult(kind=ResolutionKind.PROPOSED, rationale="Damaged.")),
        ],
    }
    if action_steps is not None:
        scripts[AgentName.ACTION_AGENT] = action_steps
    return scripts
