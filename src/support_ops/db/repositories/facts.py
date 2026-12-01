"""Trusted-fact retrieval: orders only within the authenticated customer's scope."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from sqlalchemy import exists, func, select
from sqlalchemy.orm import Session

from support_ops.db.schema import (
    Inventory,
    Order,
    OrderItem,
    Payment,
    Product,
    ReplacementItem,
    ReturnItem,
    Shipment,
)
from support_ops.domain.actions import (
    InventoryFacts,
    LineFulfillmentFacts,
    PaymentFacts,
    TrustedActionFacts,
)
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.models import OrderFacts, OrderLineFacts


@dataclass(frozen=True, slots=True)
class OrderScope:
    """Minimal facts about a locked order: owner and purchased quantity per item."""

    order_id: str
    customer_id: str
    purchased_quantities: Mapping[str, int]


def lock_owned_order(session: Session, *, customer_id: str, order_id: str) -> OrderScope | None:
    """Lock the order ``FOR UPDATE`` only if the authenticated customer owns it. A missing
    order and another customer's order are indistinguishable here."""
    row = session.execute(
        select(Order.order_id, Order.customer_id)
        .where(Order.order_id == order_id, Order.customer_id == customer_id)
        .with_for_update()
    ).one_or_none()
    if row is None:
        return None
    return _scope(session, row.order_id, row.customer_id)


def get_owned_order_scope(
    session: Session, *, customer_id: str, order_id: str
) -> OrderScope | None:
    row = session.execute(
        select(Order.order_id, Order.customer_id).where(
            Order.order_id == order_id, Order.customer_id == customer_id
        )
    ).one_or_none()
    if row is None:
        return None
    return _scope(session, row.order_id, row.customer_id)


def lock_order(session: Session, order_id: str) -> OrderScope:
    """Lock an order already reached through a stored, customer-scoped action."""
    row = session.execute(
        select(Order.order_id, Order.customer_id)
        .where(Order.order_id == order_id)
        .with_for_update()
    ).one_or_none()
    if row is None:
        raise DomainInvariantError(f"Order {order_id} of a stored action does not exist.")
    return _scope(session, row.order_id, row.customer_id)


def order_exists(session: Session, order_id: str) -> bool:
    """Internal audit detail only; never returned to a caller."""
    return bool(session.execute(select(exists().where(Order.order_id == order_id))).scalar())


def _scope(session: Session, order_id: str, customer_id: str) -> OrderScope:
    rows = session.execute(
        select(OrderItem.order_item_id, OrderItem.quantity).where(OrderItem.order_id == order_id)
    ).all()
    return OrderScope(
        order_id=order_id,
        customer_id=customer_id,
        purchased_quantities=MappingProxyType({r.order_item_id: r.quantity for r in rows}),
    )


def load_trusted_facts(
    session: Session, *, actor_customer_id: str, order_id: str, lock: bool
) -> TrustedActionFacts:
    """Assemble ``TrustedActionFacts`` from PostgreSQL. With ``lock``, item, payment, and
    inventory rows are locked ``FOR UPDATE`` in the documented order (the order row must
    already be locked by the caller). Raises ``DomainInvariantError`` or Pydantic
    ``ValidationError`` when the stored facts contradict each other."""
    # populate_existing: never trust identity-map copies after Core UPDATEs in this session.
    fresh = {"populate_existing": True}
    order = session.execute(
        select(Order).where(Order.order_id == order_id).execution_options(**fresh)
    ).scalar_one()
    item_query = (
        select(OrderItem)
        .where(OrderItem.order_id == order_id)
        .order_by(OrderItem.order_item_id)
        .execution_options(**fresh)
    )
    items = session.execute(item_query.with_for_update() if lock else item_query).scalars().all()
    shipment = session.execute(
        select(Shipment).where(Shipment.order_id == order_id).execution_options(**fresh)
    ).scalar_one_or_none()
    payment_query = select(Payment).where(Payment.order_id == order_id).execution_options(**fresh)
    payment = session.execute(
        payment_query.with_for_update() if lock else payment_query
    ).scalar_one_or_none()
    if payment is None:
        raise DomainInvariantError(f"Order {order_id} has no captured payment.")

    product_ids = sorted({item.product_id for item in items})
    returnable = dict(
        session.execute(
            select(Product.product_id, Product.is_returnable).where(
                Product.product_id.in_(product_ids)
            )
        )
        .tuples()
        .all()
    )
    inventory_query = (
        select(Inventory.product_id, Inventory.available_quantity)
        .where(Inventory.product_id.in_(product_ids))
        .order_by(Inventory.product_id)
    )
    inventory = session.execute(
        inventory_query.with_for_update() if lock else inventory_query
    ).all()
    returned = _quantities(
        session.execute(
            select(ReturnItem.order_item_id, func.sum(ReturnItem.quantity))
            .where(ReturnItem.order_id == order_id)
            .group_by(ReturnItem.order_item_id)
        ).tuples()
    )
    replaced = _quantities(
        session.execute(
            select(ReplacementItem.order_item_id, func.sum(ReplacementItem.quantity))
            .where(ReplacementItem.order_id == order_id)
            .group_by(ReplacementItem.order_item_id)
        ).tuples()
    )

    order_facts = OrderFacts(
        order_id=order.order_id,
        customer_id=order.customer_id,
        currency=order.currency,
        status=order.status,
        placed_at=order.placed_at,
        shipped_at=shipment.shipped_at if shipment is not None else None,
        delivered_at=shipment.delivered_at if shipment is not None else None,
        shipping_amount=order.shipping_amount,
        shipping_refunded_amount=order.shipping_refunded_amount,
        lines=tuple(
            OrderLineFacts(
                order_item_id=item.order_item_id,
                product_id=item.product_id,
                quantity=item.quantity,
                unit_price=item.unit_price,
                discount_amount=item.discount_amount,
                tax_amount=item.tax_amount,
                refunded_quantity=item.refunded_quantity,
                refunded_amount=item.refunded_amount,
                returnable=returnable[item.product_id],
            )
            for item in items
        ),
    )
    return TrustedActionFacts(
        actor_customer_id=actor_customer_id,
        order=order_facts,
        payment=PaymentFacts(
            payment_id=payment.payment_id,
            order_id=payment.order_id,
            currency=payment.currency,
            amount=payment.amount,
            amount_refunded=payment.amount_refunded,
            status=payment.status,
        ),
        line_fulfillment=tuple(
            LineFulfillmentFacts(
                order_item_id=item.order_item_id,
                returned_quantity=returned.get(item.order_item_id, 0),
                replaced_quantity=replaced.get(item.order_item_id, 0),
            )
            for item in items
        ),
        inventory=tuple(
            InventoryFacts(product_id=row.product_id, available_quantity=row.available_quantity)
            for row in inventory
        ),
    )


def _quantities(rows: Iterable[tuple[str, int | None]]) -> dict[str, int]:
    return {item_id: int(total or 0) for item_id, total in rows}
