"""Pure builders for Phase 3 unit tests (no database, network, or LLM)."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from support_ops.domain.actions import (
    InventoryFacts,
    LineFulfillmentFacts,
    PaymentFacts,
    ProposedAction,
    ProposedItem,
    TrustedActionFacts,
    payment_status_for,
)
from support_ops.domain.enums import ActionType, Currency, OrderStatus, RequestReason, Role
from support_ops.domain.models import AuthContext, OrderFacts, OrderLineFacts

AT = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
DELIVERED_AT = AT - timedelta(days=7)
CUSTOMER = AuthContext(role=Role.CUSTOMER, customer_id="CUST-10")
OTHER_CUSTOMER = AuthContext(role=Role.CUSTOMER, customer_id="CUST-20")
SUPERVISOR = AuthContext(role=Role.SUPERVISOR, supervisor_id="SUP-1")
ORDER_ID = "ORD-UNIT-1"


def d(value: str) -> Decimal:
    return Decimal(value)


def line(item_id: str = "ITEM-1", **overrides: Any) -> OrderLineFacts:
    values: dict[str, Any] = {
        "order_item_id": item_id,
        "product_id": f"SKU-{item_id}",
        "quantity": 1,
        "unit_price": d("100.00"),
        "discount_amount": d("0.00"),
        "tax_amount": d("0.00"),
        "refunded_quantity": 0,
        "refunded_amount": d("0.00"),
        "returnable": True,
    }
    values.update(overrides)
    return OrderLineFacts(**values)


def order(
    *lines: OrderLineFacts, status: OrderStatus = OrderStatus.DELIVERED, **overrides: Any
) -> OrderFacts:
    delivered = status is OrderStatus.DELIVERED
    shipped = status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED)
    values: dict[str, Any] = {
        "order_id": ORDER_ID,
        "customer_id": "CUST-10",
        "currency": Currency.USD,
        "status": status,
        "placed_at": DELIVERED_AT - timedelta(days=4),
        "shipped_at": DELIVERED_AT - timedelta(days=3) if shipped else None,
        "delivered_at": DELIVERED_AT if delivered else None,
        "shipping_amount": d("0.00"),
        "shipping_refunded_amount": d("0.00"),
        "lines": lines or (line(),),
    }
    values.update(overrides)
    return OrderFacts(**values)


def facts(
    order_facts: OrderFacts | None = None,
    *,
    inventory: dict[str, int] | None = None,
    returned: dict[str, int] | None = None,
    replaced: dict[str, int] | None = None,
    payment_refunded: Decimal | None = None,
) -> TrustedActionFacts:
    order_facts = order_facts or order()
    paid = sum((ln.paid_total for ln in order_facts.lines), start=d("0.00"))
    amount = paid + order_facts.shipping_amount
    refunded = (
        payment_refunded
        if payment_refunded is not None
        else sum((ln.refunded_amount for ln in order_facts.lines), start=d("0.00"))
        + order_facts.shipping_refunded_amount
    )
    stock = inventory if inventory is not None else {ln.product_id: 10 for ln in order_facts.lines}
    return TrustedActionFacts(
        actor_customer_id=order_facts.customer_id,
        order=order_facts,
        payment=PaymentFacts(
            payment_id="PAY-UNIT-1",
            order_id=order_facts.order_id,
            currency=Currency.USD,
            amount=amount,
            amount_refunded=refunded,
            status=payment_status_for(amount, refunded),
        ),
        line_fulfillment=tuple(
            LineFulfillmentFacts(
                order_item_id=ln.order_item_id,
                returned_quantity=(returned or {}).get(ln.order_item_id, 0),
                replaced_quantity=(replaced or {}).get(ln.order_item_id, 0),
            )
            for ln in order_facts.lines
        ),
        inventory=tuple(
            InventoryFacts(product_id=product, available_quantity=quantity)
            for product, quantity in sorted(stock.items())
        ),
    )


def proposal(
    action_type: ActionType = ActionType.REFUND,
    *items: tuple[str, int],
    reason: RequestReason = RequestReason.DAMAGED_ITEM,
    order_id: str = ORDER_ID,
    **overrides: Any,
) -> ProposedAction:
    if not items and action_type is not ActionType.CANCELLATION:
        items = (("ITEM-1", 1),)
    return ProposedAction(
        action_type=action_type,
        order_id=order_id,
        reason=reason,
        items=tuple(ProposedItem(order_item_id=i, quantity=q) for i, q in items),
        **overrides,
    )
