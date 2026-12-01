"""Pure refund-preview pipeline that mirrors REFUND authorization amount logic."""

from typing import Literal

from pydantic import Field

from support_ops.domain.enums import ActionType, PolicyDecision, PolicyReasonCode, RequestReason
from support_ops.domain.models import (
    DomainModel,
    OrderFacts,
    OrderItemId,
    PolicyRequest,
    RefundCalculationInput,
    RefundCalculationResult,
    RefundSelection,
    UtcDatetime,
)
from support_ops.domain.policy_engine import evaluate_policy
from support_ops.domain.refund_calculator import calculate_refund


class RefundPreviewInput(DomainModel):
    order: OrderFacts
    reason: RequestReason
    items: tuple[RefundSelection, ...] = Field(min_length=1)
    in_stock_item_ids: frozenset[OrderItemId] | None = None
    evaluated_at: UtcDatetime


class RefundPreviewComputation(DomainModel):
    calculation: RefundCalculationResult | None
    policy_eligible: bool
    policy_reason_codes: tuple[PolicyReasonCode, ...]
    shipping_included: bool
    is_preview: Literal[True]


def preview_refund(request: RefundPreviewInput) -> RefundPreviewComputation:
    verdict = evaluate_policy(
        PolicyRequest(
            action_type=ActionType.REFUND,
            reason=request.reason,
            item_ids=tuple(item.order_item_id for item in request.items),
            evaluated_at=request.evaluated_at,
            order=request.order,
            in_stock_item_ids=request.in_stock_item_ids,
        )
    )
    if verdict.decision is PolicyDecision.INELIGIBLE:
        return RefundPreviewComputation(
            calculation=None,
            policy_eligible=False,
            policy_reason_codes=verdict.reason_codes,
            shipping_included=False,
            is_preview=True,
        )
    include_shipping = verdict.shipping_refundable
    calculation = calculate_refund(
        RefundCalculationInput(
            order=request.order,
            selections=request.items,
            include_shipping=include_shipping,
        )
    )
    return RefundPreviewComputation(
        calculation=calculation,
        policy_eligible=True,
        policy_reason_codes=verdict.reason_codes,
        shipping_included=include_shipping,
        is_preview=True,
    )
