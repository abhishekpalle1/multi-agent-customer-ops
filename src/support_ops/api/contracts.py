"""Phase 10 API contracts: the minimal request and the safe projection of results.

The response is a deliberate projection of ``CustomerOperationResult``, not the full
internal record. It never carries agent outputs, stages, tool-call records, prompts, the
model name, approval IDs, reason codes, triggered rules, provider references, or
idempotency keys. ``customer_message`` is the orchestrator's deterministic customer text.

HTTP semantics: every business outcome (including DENIED, REQUIRES_APPROVAL, ESCALATED,
EXECUTION_FAILED and RECONCILIATION_REQUIRED) is an application-level result and returns
200 with an explicit ``outcome``. Only a contained ``INTERNAL_ERROR`` maps to a 5xx status
derived from its closed error code; its body is still the safe projection.
"""

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, StringConstraints

from support_ops.agents.contracts import (
    CustomerOperationResult,
    PolicyCitation,
    RouteKind,
    RunErrorCode,
    RunOutcome,
)
from support_ops.domain.actions import CaseActionFacts
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    ApprovalStatus,
    AuthorizationDecision,
    CaseStatus,
    Currency,
    EscalationOutcome,
    EscalationReasonCode,
)
from support_ops.services.case_query_service import CaseSnapshot

MAX_MESSAGE_CHARS: Final = 2000


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChatRequest(_ApiModel):
    """Only the customer's message. Identity comes from authentication, never the body;
    unknown fields (``customer_id``, ``amount``, ``role`` ...) are rejected with 422."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    message: Annotated[str, StringConstraints(min_length=1, max_length=MAX_MESSAGE_CHARS)]


class OperationErrorCode(StrEnum):
    MODEL_UNAVAILABLE = "model_unavailable"
    MODEL_TIMEOUT = "model_timeout"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    AGENT_FAILURE = "agent_failure"
    INTERNAL_ERROR = "internal_error"


_OPERATION_ERRORS: Final[Mapping[RunErrorCode, tuple[OperationErrorCode, int]]] = {
    RunErrorCode.MODEL_UNAVAILABLE: (OperationErrorCode.MODEL_UNAVAILABLE, 503),
    RunErrorCode.MODEL_TIMEOUT: (OperationErrorCode.MODEL_TIMEOUT, 504),
    RunErrorCode.DEPENDENCY_UNAVAILABLE: (OperationErrorCode.DEPENDENCY_UNAVAILABLE, 503),
    RunErrorCode.INVALID_AGENT_OUTPUT: (OperationErrorCode.AGENT_FAILURE, 502),
    RunErrorCode.TURN_LIMIT_EXCEEDED: (OperationErrorCode.AGENT_FAILURE, 502),
    RunErrorCode.TOOL_BUDGET_EXHAUSTED: (OperationErrorCode.AGENT_FAILURE, 502),
    RunErrorCode.UNVERIFIED_AGENT_OUTPUT: (OperationErrorCode.AGENT_FAILURE, 502),
    RunErrorCode.AGENT_CONTRACT_VIOLATION: (OperationErrorCode.AGENT_FAILURE, 502),
    RunErrorCode.ACTION_NOT_EXECUTED: (OperationErrorCode.AGENT_FAILURE, 502),
    RunErrorCode.INTERNAL: (OperationErrorCode.INTERNAL_ERROR, 500),
}


class ActionSummary(_ApiModel):
    action_type: ActionType | None
    status: ActionStatus | None
    decision: AuthorizationDecision | None
    amount: Decimal | None
    shipping_amount: Decimal | None
    currency: Currency | None
    approval_pending: bool
    reconciliation_required: bool


class EscalationSummary(_ApiModel):
    case_id: str
    reason_code: EscalationReasonCode
    outcome: EscalationOutcome


class CitationView(_ApiModel):
    section_id: str
    citation: str
    policy_version: str


class ChatResponse(_ApiModel):
    run_id: str
    trace_id: str
    outcome: RunOutcome
    route: RouteKind
    customer_message: str
    case_id: str | None
    action: ActionSummary | None
    escalation: EscalationSummary | None
    policy_citations: tuple[CitationView, ...]
    error_code: OperationErrorCode | None


class CaseActionView(_ApiModel):
    action_type: ActionType
    status: ActionStatus
    decision: AuthorizationDecision | None
    approval_status: ApprovalStatus | None
    amount: Decimal | None
    shipping_amount: Decimal | None
    currency: Currency | None
    reconciliation_required: bool
    created_at: datetime
    updated_at: datetime


class CaseView(_ApiModel):
    case_id: str
    status: CaseStatus
    order_id: str | None
    actions: tuple[CaseActionView, ...]


def operation_error(code: RunErrorCode) -> tuple[OperationErrorCode, int]:
    return _OPERATION_ERRORS[code]


def http_status_for(result: CustomerOperationResult) -> int:
    if result.outcome is not RunOutcome.INTERNAL_ERROR:
        return 200
    return operation_error(result.error_code or RunErrorCode.INTERNAL)[1]


def project_result(result: CustomerOperationResult) -> ChatResponse:
    action = result.action
    escalation = result.escalation
    error_code = (
        operation_error(result.error_code)[0]
        if result.outcome is RunOutcome.INTERNAL_ERROR and result.error_code is not None
        else None
    )
    return ChatResponse(
        run_id=result.run_id,
        trace_id=result.trace_id,
        outcome=result.outcome,
        route=result.route,
        customer_message=result.customer_message,
        case_id=result.case_id,
        action=(
            ActionSummary(
                action_type=action.action_type,
                status=action.action_status,
                decision=action.decision,
                amount=action.amount,
                shipping_amount=action.shipping_amount,
                currency=action.currency,
                approval_pending=action.action_status is ActionStatus.AWAITING_APPROVAL,
                reconciliation_required=action.reconciliation_required,
            )
            if action is not None
            else None
        ),
        escalation=(
            EscalationSummary(
                case_id=escalation.case_id,
                reason_code=escalation.reason_code,
                outcome=escalation.outcome,
            )
            if escalation is not None
            else None
        ),
        policy_citations=tuple(_citation(item) for item in result.policy_citations),
        error_code=error_code,
    )


def _citation(citation: PolicyCitation) -> CitationView:
    return CitationView(
        section_id=citation.section_id,
        citation=citation.citation,
        policy_version=citation.policy_version,
    )


def project_case(snapshot: CaseSnapshot) -> CaseView:
    return CaseView(
        case_id=snapshot.case_id,
        status=snapshot.status,
        order_id=snapshot.order_id,
        actions=tuple(_case_action(item) for item in snapshot.actions),
    )


def _case_action(item: CaseActionFacts) -> CaseActionView:
    return CaseActionView(
        action_type=item.action_type,
        status=item.status,
        decision=item.authorization_decision,
        approval_status=item.approval_status,
        amount=item.amount,
        shipping_amount=item.shipping_amount,
        currency=item.currency,
        reconciliation_required=item.status is ActionStatus.UNKNOWN,
        created_at=item.created_at,
        updated_at=item.updated_at,
    )
