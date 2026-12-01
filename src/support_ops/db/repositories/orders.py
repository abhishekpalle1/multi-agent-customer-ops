"""Customer-scoped order reads for LLM-facing tools."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from support_ops.db.schema import (
    Order,
    OrderItem,
    Payment,
    Product,
    Refund,
    Replacement,
    Return,
    Shipment,
)
from support_ops.domain.enums import (
    Currency,
    OrderStatus,
    PaymentStatus,
    ReplacementStatus,
    RequestReason,
    ReturnStatus,
    ShipmentStatus,
)

MAX_COLLECTION_ROWS = 50


@dataclass(frozen=True, slots=True)
class OrderListRow:
    order_id: str
    status: OrderStatus
    placed_at: datetime
    delivered_at: datetime | None
    currency: Currency
    amount_paid: Decimal
    line_count: int
    shipment_status: ShipmentStatus | None
    product_names: tuple[str, ...]
    """Distinct product names in line order; names only."""


@dataclass(frozen=True, slots=True)
class OrderItemRow:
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


@dataclass(frozen=True, slots=True)
class PaymentRow:
    status: PaymentStatus
    amount: Decimal
    amount_refunded: Decimal
    captured_at: datetime


@dataclass(frozen=True, slots=True)
class ShipmentRow:
    carrier: str
    tracking_number: str
    status: ShipmentStatus
    shipped_at: datetime
    estimated_delivery_date: date | None
    delivered_at: datetime | None


@dataclass(frozen=True, slots=True)
class RefundRow:
    refund_id: str
    action_id: str | None
    amount: Decimal
    shipping_amount: Decimal
    refunded_at: datetime


@dataclass(frozen=True, slots=True)
class ReturnRow:
    return_id: str
    status: ReturnStatus
    reason: RequestReason
    label_code: str | None
    label_created_at: datetime | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ReplacementRow:
    replacement_id: str
    status: ReplacementStatus
    shipped_at: datetime | None
    return_id: str | None


@dataclass(frozen=True, slots=True)
class OrderDetailsRow:
    order_id: str
    status: OrderStatus
    currency: Currency
    placed_at: datetime
    shipped_at: datetime | None
    delivered_at: datetime | None
    shipping_amount: Decimal
    shipping_refunded_amount: Decimal
    items: tuple[OrderItemRow, ...]
    payment: PaymentRow
    shipment: ShipmentRow | None
    refunds: tuple[RefundRow, ...]
    returns: tuple[ReturnRow, ...]
    replacements: tuple[ReplacementRow, ...]


def list_customer_orders(
    session: Session, *, customer_id: str, status: OrderStatus | None, limit: int
) -> tuple[OrderListRow, ...]:
    line_counts = (
        select(OrderItem.order_id, func.count(OrderItem.order_item_id).label("line_count"))
        .group_by(OrderItem.order_id)
        .subquery()
    )
    query = (
        select(
            Order.order_id,
            Order.status,
            Order.placed_at,
            Shipment.delivered_at,
            Order.currency,
            Payment.amount,
            line_counts.c.line_count,
            Shipment.status.label("shipment_status"),
        )
        .join(Payment, Payment.order_id == Order.order_id)
        .join(line_counts, line_counts.c.order_id == Order.order_id)
        .outerjoin(Shipment, Shipment.order_id == Order.order_id)
        .where(Order.customer_id == customer_id)
        .order_by(Order.placed_at.desc(), Order.order_id)
        .limit(limit)
    )
    if status is not None:
        query = query.where(Order.status == status)
    rows = session.execute(query).all()
    names = _product_names_by_order(session, [row.order_id for row in rows])
    return tuple(
        OrderListRow(
            order_id=row.order_id,
            status=row.status,
            placed_at=row.placed_at,
            delivered_at=row.delivered_at,
            currency=row.currency,
            amount_paid=row.amount,
            line_count=int(row.line_count),
            shipment_status=row.shipment_status,
            product_names=tuple(names.get(row.order_id, ())),
        )
        for row in rows
    )


def _product_names_by_order(session: Session, order_ids: list[str]) -> dict[str, list[str]]:
    """Distinct product names per order, in the same line order ``get_order`` uses."""
    if not order_ids:
        return {}
    lines = session.execute(
        select(OrderItem.order_id, Product.name)
        .join(Product, Product.product_id == OrderItem.product_id)
        .where(OrderItem.order_id.in_(order_ids))
        .order_by(OrderItem.order_id, OrderItem.order_item_id)
    ).all()
    names: dict[str, list[str]] = {}
    for order_id, name in lines:
        seen = names.setdefault(order_id, [])
        if name not in seen:
            seen.append(name)
    return names


def get_order_details_for_customer(
    session: Session, *, customer_id: str, order_id: str
) -> OrderDetailsRow | None:
    header = session.execute(
        select(
            Order.order_id,
            Order.status,
            Order.currency,
            Order.placed_at,
            Shipment.shipped_at,
            Shipment.delivered_at,
            Order.shipping_amount,
            Order.shipping_refunded_amount,
        )
        .outerjoin(Shipment, Shipment.order_id == Order.order_id)
        .where(Order.order_id == order_id, Order.customer_id == customer_id)
    ).one_or_none()
    if header is None:
        return None

    payment = session.execute(
        select(Payment.status, Payment.amount, Payment.amount_refunded, Payment.captured_at).where(
            Payment.order_id == order_id
        )
    ).one()
    shipment = session.execute(
        select(
            Shipment.carrier,
            Shipment.tracking_number,
            Shipment.status,
            Shipment.shipped_at,
            Shipment.estimated_delivery_date,
            Shipment.delivered_at,
        ).where(Shipment.order_id == order_id)
    ).one_or_none()
    items = session.execute(
        select(
            OrderItem.order_item_id,
            OrderItem.product_id,
            Product.name.label("product_name"),
            Product.category,
            Product.is_returnable,
            OrderItem.quantity,
            OrderItem.unit_price,
            OrderItem.discount_amount,
            OrderItem.tax_amount,
            OrderItem.refunded_quantity,
            OrderItem.refunded_amount,
        )
        .join(Product, Product.product_id == OrderItem.product_id)
        .where(OrderItem.order_id == order_id)
        .order_by(OrderItem.order_item_id)
        .limit(MAX_COLLECTION_ROWS)
    ).all()
    refunds = session.execute(
        select(
            Refund.refund_id,
            Refund.action_id,
            Refund.amount,
            Refund.shipping_amount,
            Refund.refunded_at,
        )
        .where(Refund.order_id == order_id)
        .order_by(Refund.refunded_at.desc(), Refund.refund_id)
        .limit(MAX_COLLECTION_ROWS)
    ).all()
    returns = session.execute(
        select(
            Return.return_id,
            Return.status,
            Return.reason,
            Return.label_code,
            Return.label_created_at,
            Return.created_at,
        )
        .where(Return.order_id == order_id)
        .order_by(Return.created_at.desc(), Return.return_id)
        .limit(MAX_COLLECTION_ROWS)
    ).all()
    replacements = session.execute(
        select(
            Replacement.replacement_id,
            Replacement.status,
            Replacement.shipped_at,
            Replacement.return_id,
        )
        .where(Replacement.order_id == order_id)
        .order_by(Replacement.created_at.desc(), Replacement.replacement_id)
        .limit(MAX_COLLECTION_ROWS)
    ).all()
    return OrderDetailsRow(
        order_id=header.order_id,
        status=header.status,
        currency=header.currency,
        placed_at=header.placed_at,
        shipped_at=header.shipped_at,
        delivered_at=header.delivered_at,
        shipping_amount=header.shipping_amount,
        shipping_refunded_amount=header.shipping_refunded_amount,
        items=tuple(
            OrderItemRow(
                order_item_id=row.order_item_id,
                product_id=row.product_id,
                product_name=row.product_name,
                category=row.category,
                is_returnable=row.is_returnable,
                quantity=row.quantity,
                unit_price=row.unit_price,
                discount_amount=row.discount_amount,
                tax_amount=row.tax_amount,
                refunded_quantity=row.refunded_quantity,
                refunded_amount=row.refunded_amount,
                refundable_quantity=row.quantity - row.refunded_quantity,
            )
            for row in items
        ),
        payment=PaymentRow(
            status=payment.status,
            amount=payment.amount,
            amount_refunded=payment.amount_refunded,
            captured_at=payment.captured_at,
        ),
        shipment=(
            ShipmentRow(
                carrier=shipment.carrier,
                tracking_number=shipment.tracking_number,
                status=shipment.status,
                shipped_at=shipment.shipped_at,
                estimated_delivery_date=shipment.estimated_delivery_date,
                delivered_at=shipment.delivered_at,
            )
            if shipment is not None
            else None
        ),
        refunds=tuple(
            RefundRow(
                refund_id=row.refund_id,
                action_id=row.action_id,
                amount=row.amount,
                shipping_amount=row.shipping_amount,
                refunded_at=row.refunded_at,
            )
            for row in refunds
        ),
        returns=tuple(
            ReturnRow(
                return_id=row.return_id,
                status=row.status,
                reason=row.reason,
                label_code=row.label_code,
                label_created_at=row.label_created_at,
                created_at=row.created_at,
            )
            for row in returns
        ),
        replacements=tuple(
            ReplacementRow(
                replacement_id=row.replacement_id,
                status=row.status,
                shipped_at=row.shipped_at,
                return_id=row.return_id,
            )
            for row in replacements
        ),
    )
