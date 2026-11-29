"""Contracts: the strict typed boundaries between agents and deterministic orchestration.

Owns the agent output models, stage records, action/escalation/citation references, and the
top-level ``CustomerOperationResult``. These models define data shape and invariants only;
they make no business decisions and execute nothing.
"""

from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, StringConstraints, model_validator

from support_ops.domain.actions import ExecutionOutcome
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    Currency,
    EscalationOutcome,
    EscalationReasonCode,
    ExecutionFailureCode,
    RequestReason,
)
from support_ops.domain.models import CaseId, DomainModel, OrderId, OrderItemId, UtcDatetime
from support_ops.rag.documents import RuleSectionId
from support_ops.tools.recorder import ToolCallRecord
from support_ops.tools.spec import AgentName


class CustomerIntent(StrEnum):
    TRACKING = "tracking"
    ORDER_STATUS = "order_status"
    POLICY_QUESTION = "policy_question"
    REFUND = "refund"
    RETURN = "return"
    REPLACEMENT = "replacement"
    CANCELLATION = "cancellation"
    PRODUCT_SUPPORT = "product_support"
    HUMAN_ESCALATION = "human_escalation"
    AMBIGUOUS_REQUEST = "ambiguous_request"


class RoutingDecision(DomainModel):
    intent: CustomerIntent
    needs_order: bool
    needs_policy: bool
    needs_resolution: bool
    direct_escalation: bool
    clarification_question: Annotated[str, StringConstraints(max_length=300)] | None = None
    request_reason: RequestReason | None = None

    @model_validator(mode="after")
    def _direct_escalation_shape(self) -> Self:
        if self.direct_escalation and self.clarification_question is not None:
            raise ValueError("direct_escalation requires clarification_question to be null.")
        return self


class OrderLookupStatus(StrEnum):
    RESOLVED = "resolved"
    NEEDS_CLARIFICATION = "needs_clarification"
    NOT_FOUND = "not_found"


class OrderAgentResult(DomainModel):
    status: OrderLookupStatus
    order_id: OrderId | None = None
    item_ids: Annotated[tuple[OrderItemId, ...], Field(max_length=20)] = ()
    facts_summary: Annotated[str, StringConstraints(max_length=600)] | None = None
    clarification_question: Annotated[str, StringConstraints(max_length=300)] | None = None
    customer_answer: Annotated[str, StringConstraints(max_length=800)] | None = None

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError("item_ids must be unique.")
        if self.status is OrderLookupStatus.RESOLVED:
            if self.order_id is None:
                raise ValueError("RESOLVED requires order_id.")
            if self.clarification_question is not None:
                raise ValueError("RESOLVED cannot include clarification_question.")
        if (
            self.status is OrderLookupStatus.NEEDS_CLARIFICATION
            and self.clarification_question is None
        ):
            raise ValueError("NEEDS_CLARIFICATION requires clarification_question.")
        if self.status is OrderLookupStatus.NOT_FOUND and self.order_id is not None:
            raise ValueError("NOT_FOUND requires order_id to be null.")
        return self


class PolicyEvidenceStatus(StrEnum):
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"


class PolicyAgentResult(DomainModel):
    status: PolicyEvidenceStatus
    section_ids: Annotated[tuple[RuleSectionId, ...], Field(max_length=8)] = ()
    evidence_summary: Annotated[str, StringConstraints(max_length=800)] | None = None
    customer_answer: Annotated[str, StringConstraints(max_length=800)] | None = None

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if len(set(self.section_ids)) != len(self.section_ids):
            raise ValueError("section_ids must be unique.")
        if self.status is PolicyEvidenceStatus.SUFFICIENT and not self.section_ids:
            raise ValueError("SUFFICIENT requires section_ids.")
        return self


class ResolutionKind(StrEnum):
    INFORMATIONAL = "informational"
    NEEDS_CLARIFICATION = "needs_clarification"
    ESCALATED = "escalated"
    PROPOSED = "proposed"


class ResolutionAgentResult(DomainModel):
    kind: ResolutionKind
    customer_answer: Annotated[str, StringConstraints(max_length=800)] | None = None
    clarification_question: Annotated[str, StringConstraints(max_length=300)] | None = None
    escalation_reason: EscalationReasonCode | None = None
    rationale: Annotated[str, StringConstraints(max_length=600)] | None = None

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.kind is ResolutionKind.INFORMATIONAL and self.customer_answer is None:
            raise ValueError("INFORMATIONAL requires customer_answer.")
        if self.kind is ResolutionKind.NEEDS_CLARIFICATION and self.clarification_question is None:
            raise ValueError("NEEDS_CLARIFICATION requires clarification_question.")
        if self.kind is ResolutionKind.ESCALATED and self.escalation_reason is None:
            raise ValueError("ESCALATED requires escalation_reason.")
        if self.kind is ResolutionKind.PROPOSED and self.rationale is None:
            raise ValueError("PROPOSED requires rationale.")
        return self


class ActionAgentKind(StrEnum):
    EXECUTED = "executed"
    STATUS_CHECKED = "status_checked"
    ESCALATED = "escalated"


class ActionAgentResult(DomainModel):
    kind: ActionAgentKind
    summary: Annotated[str, StringConstraints(max_length=400)]


class RouteKind(StrEnum):
    DIRECT_ESCALATION = "direct_escalation"
    CLARIFICATION = "clarification"
    ORDER_INFO = "order_info"
    POLICY_INFO = "policy_info"
    ORDER_POLICY_INFO = "order_policy_info"
    ACTION_REQUEST = "action_request"


class StageName(StrEnum):
    TRIAGE = "triage"
    ORDER = "order"
    POLICY = "policy"
    RESOLUTION = "resolution"
    ACTION = "action"
    ESCALATION = "escalation"
    ACTION_STATUS_CHECK = "action_status_check"


class StageStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class RunOutcome(StrEnum):
    COMPLETED = "completed"
    NEEDS_CLARIFICATION = "needs_clarification"
    ESCALATED = "escalated"
    DENIED = "denied"
    REQUIRES_APPROVAL = "requires_approval"
    EXECUTION_FAILED = "execution_failed"
    RECONCILIATION_REQUIRED = "reconciliation_required"
    INTERNAL_ERROR = "internal_error"


class RunErrorCode(StrEnum):
    MODEL_UNAVAILABLE = "model_unavailable"
    MODEL_TIMEOUT = "model_timeout"
    INVALID_AGENT_OUTPUT = "invalid_agent_output"
    TURN_LIMIT_EXCEEDED = "turn_limit_exceeded"
    TOOL_BUDGET_EXHAUSTED = "tool_budget_exhausted"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    UNVERIFIED_AGENT_OUTPUT = "unverified_agent_output"
    AGENT_CONTRACT_VIOLATION = "agent_contract_violation"
    ACTION_NOT_EXECUTED = "action_not_executed"
    INTERNAL = "internal"


class ActionRef(DomainModel):
    action_id: str | None = None
    case_id: CaseId | None = None
    action_type: ActionType | None = None
    decision: AuthorizationDecision | None = None
    authorization_outcome: str | None = None
    action_status: ActionStatus | None = None
    approval_id: str | None = None
    amount: Decimal | None = None
    shipping_amount: Decimal | None = None
    currency: Currency | None = None
    reason_codes: tuple[str, ...] = ()
    triggered_rule_ids: tuple[str, ...] = ()
    execution_outcome: ExecutionOutcome | None = None
    failure_code: ExecutionFailureCode | None = None
    reconciliation_required: bool = False


class EscalationRef(DomainModel):
    case_id: CaseId
    reason_code: EscalationReasonCode
    outcome: EscalationOutcome
    source: AgentName | None


class PolicyCitation(DomainModel):
    section_id: RuleSectionId
    citation: Annotated[str, StringConstraints(max_length=300)]
    policy_key: Annotated[str, StringConstraints(max_length=64)]
    policy_version: Annotated[str, StringConstraints(max_length=64)]
    ruleset_version: Annotated[str, StringConstraints(max_length=64)]


class StageRecord(DomainModel):
    stage: StageName
    agent: AgentName | None
    status: StageStatus
    error_code: RunErrorCode | None = None
    started_at: UtcDatetime
    completed_at: UtcDatetime
    duration_ms: Annotated[int, Field(ge=0)]
    model_calls: Annotated[int, Field(ge=0)] = 0
    tool_calls: Annotated[int, Field(ge=0)] = 0
    budget_refusals: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def _shape(self) -> Self:
        deterministic = {
            StageName.ESCALATION,
            StageName.ACTION_STATUS_CHECK,
        }
        if self.stage in deterministic:
            if self.agent is not None:
                raise ValueError("Deterministic stages must not set agent.")
            if self.model_calls or self.tool_calls or self.budget_refusals:
                raise ValueError("Deterministic stages must keep model/tool/budget counts at 0.")
        else:
            expected = {
                StageName.TRIAGE: AgentName.TRIAGE_AGENT,
                StageName.ORDER: AgentName.ORDER_AGENT,
                StageName.POLICY: AgentName.POLICY_AGENT,
                StageName.RESOLUTION: AgentName.RESOLUTION_AGENT,
                StageName.ACTION: AgentName.ACTION_AGENT,
            }[self.stage]
            if self.agent is not expected:
                raise ValueError("Agent stage must carry the matching agent name.")
        if (self.status is StageStatus.FAILED) != (self.error_code is not None):
            raise ValueError("FAILED iff error_code is set.")
        return self


class AgentOutputs(DomainModel):
    triage: RoutingDecision | None = None
    order: OrderAgentResult | None = None
    policy: PolicyAgentResult | None = None
    resolution: ResolutionAgentResult | None = None
    action: ActionAgentResult | None = None


class CustomerOperationResult(DomainModel):
    run_id: Annotated[str, StringConstraints(pattern=r"^RUN-[0-9a-f]+$")]
    trace_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    agent_model: Annotated[str, StringConstraints(min_length=1, max_length=120)]
    outcome: RunOutcome
    error_code: RunErrorCode | None = None
    route: RouteKind
    case_id: CaseId | None = None
    action: ActionRef | None = None
    escalation: EscalationRef | None = None
    policy_citations: tuple[PolicyCitation, ...] = ()
    agent_outputs: AgentOutputs
    stages: tuple[StageRecord, ...]
    tool_calls: tuple[ToolCallRecord, ...]
    customer_message: Annotated[str, StringConstraints(min_length=1, max_length=1200)]
    started_at: UtcDatetime
    completed_at: UtcDatetime

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if (self.outcome is RunOutcome.INTERNAL_ERROR) != (self.error_code is not None):
            raise ValueError("INTERNAL_ERROR iff error_code is set.")
        if (
            self.outcome
            in {
                RunOutcome.DENIED,
                RunOutcome.REQUIRES_APPROVAL,
                RunOutcome.EXECUTION_FAILED,
                RunOutcome.RECONCILIATION_REQUIRED,
            }
            and self.action is None
        ):
            raise ValueError("This outcome requires action details.")
        if self.outcome is RunOutcome.REQUIRES_APPROVAL and (
            self.action is None or self.action.action_id is None or self.action.approval_id is None
        ):
            raise ValueError("REQUIRES_APPROVAL requires action_id and approval_id.")
        if self.outcome is RunOutcome.ESCALATED and self.escalation is None:
            raise ValueError("ESCALATED requires escalation details.")
        if (
            self.outcome is RunOutcome.COMPLETED
            and self.action is not None
            and self.action.action_status is not ActionStatus.SUCCEEDED
        ):
            raise ValueError("COMPLETED with an action requires action_status=SUCCEEDED.")
        previous = 0
        for record in self.tool_calls:
            if record.sequence <= previous:
                raise ValueError("Tool-call sequence numbers must be strictly increasing.")
            previous = record.sequence
        return self
