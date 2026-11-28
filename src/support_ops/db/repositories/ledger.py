"""Refund ledger writes and maintained balances (one transaction, rows already locked).

Ledger rows are only ever inserted; the database triggers from ``0002`` reject UPDATE and
DELETE. Balances are written as the absolute values computed by the pure
``domain.execution.apply_refund``, which re-validated every invariant, while the affected
rows are locked by the caller.
"""

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from sqlalchemy import insert, update
from sqlalchemy.orm import Session

from support_ops.db.schema import Order, OrderItem, Payment, Refund, RefundItem
from support_ops.domain.actions import AuthorizedLine
from support_ops.domain.enums import OrderStatus
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.execution import AppliedRefund


def insert_refund(
    session: Session,
    *,
    refund_id: str,
    order_id: str,
    payment_id: str,
    action_id: str,
    amount: Decimal,
    shipping_amount: Decimal,
    refunded_at: datetime,
    lines: tuple[AuthorizedLine, ...],
) -> None:
    session.execute(
        insert(Refund).values(
            refund_id=refund_id,
            order_id=order_id,
            payment_id=payment_id,
            action_id=action_id,
            amount=amount,
            shipping_amount=shipping_amount,
            refunded_at=refunded_at,
        )
    )
    session.execute(
        insert(RefundItem),
        [
            {
                "refund_id": refund_id,
                "order_item_id": line.order_item_id,
                "order_id": order_id,
                "quantity": line.quantity,
                "amount": line.amount,
            }
            for line in lines
        ],
    )


def write_balances(session: Session, applied: AppliedRefund, *, changed_items: set[str]) -> None:
    order = applied.order
    for line in order.lines:
        if line.order_item_id in changed_items:
            _one(
                session.execute(
                    update(OrderItem)
                    .where(
                        OrderItem.order_item_id == line.order_item_id,
                        OrderItem.order_id == order.order_id,
                    )
                    .values(
                        refunded_quantity=line.refunded_quantity,
                        refunded_amount=line.refunded_amount,
                    )
                    .returning(OrderItem.order_item_id)
                ).all()
            )
    _one(
        session.execute(
            update(Order)
            .where(Order.order_id == order.order_id)
            .values(shipping_refunded_amount=order.shipping_refunded_amount)
            .returning(Order.order_id)
        ).all()
    )
    payment = applied.payment
    _one(
        session.execute(
            update(Payment)
            .where(Payment.payment_id == payment.payment_id, Payment.order_id == order.order_id)
            .values(amount_refunded=payment.amount_refunded, status=payment.status)
            .returning(Payment.payment_id)
        ).all()
    )


def set_order_status(session: Session, order_id: str, status: OrderStatus) -> None:
    _one(
        session.execute(
            update(Order)
            .where(Order.order_id == order_id)
            .values(status=status)
            .returning(Order.order_id)
        ).all()
    )


def _one(rows: Sequence[object]) -> None:
    if len(rows) != 1:
        raise DomainInvariantError("A balance update did not affect exactly one row.")
