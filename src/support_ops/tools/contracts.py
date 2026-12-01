"""LLM-facing tool input/output contracts."""

from datetime import date
from decimal import Decimal
from typing import Literal, Self

from pydantic import Field, model_validator

from support_ops.domain.actions import (
    AuthorizationResult,
    ExecutionOutcome,
    ExecutionResult,
    ProposedAction,
    ProposedItem,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    ApprovalStatus,
    AuthorizationDecision,
    CaseStatus,
    Currency,
    EscalationOutcome,
    EscalationReasonCode,
    ExecutionFailureCode,
    OrderStatus,
    PaymentStatus,
    PolicyReasonCode,
    ReplacementStatus,
    RequestReason,
    ReturnStatus,
    ShipmentStatus,
)
from support_ops.domain.models import DomainModel, OrderId, RefundLineBreakdown, UtcDatetime
from support_ops.domain.refund_preview import RefundPreviewComputation
from support_ops.rag.contracts import PolicyEvidence
from support_ops.rag.documents import RuleSectionId


class ListCustomerOrdersInput(DomainModel):
    status: OrderStatus | None = None
    limit: int = Field(default=20, ge=1, le=20)


class OrderSummary(DomainModel):
    order_id: OrderId
    status: OrderStatus
    placed_at: UtcDatetime
    delivered_at: UtcDatetime | None
    currency: Currency
    amount_paid: Decimal
    line_count: int
    shipment_status: ShipmentStatus | None
    product_names: tuple[str, ...]
    """Distinct product names in line order. Names only: item IDs, prices, and quantities
    come only from ``get_order``."""


class CustomerOrderList(DomainModel):
    orders: tuple[OrderSummary, ...]
    returned_count: int
    truncated: bool


class GetOrderInput(DomainModel):
    order_id: OrderId


class OrderItemDetails(DomainModel):
    order_item_id: str
    product_id: str
    product_name: str
    category: str
    is_returnable: bool
    quantity: int
    unit_price: Decimal
    discount_amount: Decimal
    tax_amount: Decimal
    refunded_quantity: int
    refunded_amount: Decimal
    refundable_quantity: int


class OrderPaymentDetails(DomainModel):
    status: PaymentStatus
    amount: Decimal
    amount_refunded: Decimal
    captured_at: UtcDatetime


class OrderShipmentDetails(DomainModel):
    carrier: str
    tracking_number: str
    status: ShipmentStatus
    shipped_at: UtcDatetime
    estimated_delivery_date: date | None
    delivered_at: UtcDatetime | None


class OrderRefundDetails(DomainModel):
    refund_id: str
    action_id: str | None
    amount: Decimal
    shipping_amount: Decimal
    refunded_at: UtcDatetime


class OrderReturnDetails(DomainModel):
    return_id: str
    status: ReturnStatus
    reason: RequestReason
    label_code: str | None
    label_created_at: UtcDatetime | None
    created_at: UtcDatetime


class OrderReplacementDetails(DomainModel):
    replacement_id: str
    status: ReplacementStatus
    shipped_at: UtcDatetime | None
    return_id: str | None


class OrderDetails(DomainModel):
    order_id: OrderId
    status: OrderStatus
    currency: Currency
    placed_at: UtcDatetime
    shipped_at: UtcDatetime | None
    delivered_at: UtcDatetime | None
    shipping_amount: Decimal
    shipping_refunded_amount: Decimal
    items: tuple[OrderItemDetails, ...]
    payment: OrderPaymentDetails
    shipment: OrderShipmentDetails | None
    refunds: tuple[OrderRefundDetails, ...]
    returns: tuple[OrderReturnDetails, ...]
    replacements: tuple[OrderReplacementDetails, ...]


class SearchPolicyInput(DomainModel):
    query: str = Field(min_length=1, max_length=500)


class SearchPolicyOutput(DomainModel):
    evidence: tuple[PolicyEvidence, ...]
    exact_match: bool
    section_ids: tuple[RuleSectionId, ...]
    retrieval_config_version: str


class RetrievePolicySectionInput(DomainModel):
    section_id: RuleSectionId


class RetrievePolicySectionOutput(DomainModel):
    section_id: RuleSectionId
    evidence: tuple[PolicyEvidence, ...]


class CalculateRefundAmountInput(DomainModel):
    order_id: OrderId
    reason: RequestReason
    items: tuple[ProposedItem, ...] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def _unique_item_ids(self) -> Self:
        ids = tuple(item.order_item_id for item in self.items)
        if len(set(ids)) != len(ids):
            raise ValueError("Items must be unique by order_item_id.")
        return self


class RefundPreviewOutput(DomainModel):
    order_id: OrderId
    reason: RequestReason
    currency: Currency
    lines: tuple[RefundLineBreakdown, ...]
    items_refund_amount: Decimal
    shipping_refund_amount: Decimal
    shipping_included: bool
    total_refund_amount: Decimal
    any_capped: bool
    rounding_policy: str
    policy_eligible: bool
    policy_reason_codes: tuple[PolicyReasonCode, ...]
    is_preview: Literal[True]
    calculated_at: UtcDatetime

    @classmethod
    def from_computation(
        cls,
        *,
        order_id: str,
        reason: RequestReason,
        computed: RefundPreviewComputation,
        at: UtcDatetime,
    ) -> "RefundPreviewOutput":
        if computed.calculation is None:
            return cls(
                order_id=order_id,
                reason=reason,
                currency=Currency.USD,
                lines=(),
                items_refund_amount=Decimal("0.00"),
                shipping_refund_amount=Decimal("0.00"),
                shipping_included=False,
                total_refund_amount=Decimal("0.00"),
                any_capped=False,
                rounding_policy="half_up_cent",
                policy_eligible=False,
                policy_reason_codes=computed.policy_reason_codes,
                is_preview=True,
                calculated_at=at,
            )
        calc = computed.calculation
        return cls(
            order_id=order_id,
            reason=reason,
            currency=calc.currency,
            lines=calc.lines,
            items_refund_amount=calc.items_refund_total,
            shipping_refund_amount=calc.shipping_refund_amount,
            shipping_included=computed.shipping_included,
            total_refund_amount=calc.total_refund_amount,
            any_capped=calc.any_capped,
            rounding_policy=calc.rounding_policy,
            policy_eligible=computed.policy_eligible,
            policy_reason_codes=computed.policy_reason_codes,
            is_preview=True,
            calculated_at=at,
        )


class EscalateToHumanInput(DomainModel):
    reason_code: EscalationReasonCode
    order_id: OrderId | None = None
    action_id: str | None = None


class EscalateToHumanOutput(DomainModel):
    case_id: str
    case_status: CaseStatus
    outcome: EscalationOutcome
    reason_code: EscalationReasonCode


class ExecuteActionInput(DomainModel):
    action_id: str


class ExecuteActionOutput(DomainModel):
    action_id: str
    outcome: ExecutionOutcome
    action_status: ActionStatus
    failure_code: ExecutionFailureCode | None
    refund_id: str | None
    reconciliation_required: bool

    @classmethod
    def from_execution(cls, result: ExecutionResult) -> "ExecuteActionOutput":
        return cls(
            action_id=result.action_id,
            outcome=result.outcome,
            action_status=result.action_status,
            failure_code=result.failure_code,
            refund_id=result.refund_id,
            reconciliation_required=result.reconciliation_required,
        )


class GetActionStatusInput(DomainModel):
    action_id: str


class GetActionStatusOutput(DomainModel):
    action_id: str
    case_id: str
    order_id: str
    action_type: ActionType
    action_status: ActionStatus
    authorization_decision: AuthorizationDecision | None
    approval_status: ApprovalStatus | None
    amount: Decimal | None
    shipping_amount: Decimal | None
    currency: Currency | None
    failure_code: ExecutionFailureCode | None
    reconciliation_required: bool
    decided_at: UtcDatetime | None
    execution_started_at: UtcDatetime | None


ProposeActionInput = ProposedAction
ProposeActionOutput = AuthorizationResult
