"""Returns, replacements, and replacement inventory reservations."""

from collections.abc import Mapping
from datetime import datetime

from sqlalchemy import insert, update
from sqlalchemy.orm import Session

from support_ops.db.schema import (
    Inventory,
    Replacement,
    ReplacementItem,
    Return,
    ReturnItem,
)
from support_ops.domain.actions import AuthorizedLine
from support_ops.domain.enums import ReplacementStatus, RequestReason, ReturnStatus
from support_ops.domain.errors import DomainInvariantError


def reserve_inventory(session: Session, quantities: Mapping[str, int]) -> None:
    """Decrement available inventory (the reservation). Rows must already be locked; a
    shortfall raises instead of driving inventory negative."""
    for product_id in sorted(quantities):
        reserved = session.execute(
            update(Inventory)
            .where(
                Inventory.product_id == product_id,
                Inventory.available_quantity >= quantities[product_id],
            )
            .values(available_quantity=Inventory.available_quantity - quantities[product_id])
            .returning(Inventory.product_id)
        ).all()
        if len(reserved) != 1:
            raise DomainInvariantError(f"Inventory for {product_id} cannot cover the reservation.")


def release_inventory(session: Session, quantities: Mapping[str, int]) -> None:
    for product_id in sorted(quantities):
        released = session.execute(
            update(Inventory)
            .where(Inventory.product_id == product_id)
            .values(available_quantity=Inventory.available_quantity + quantities[product_id])
            .returning(Inventory.product_id)
        ).all()
        if len(released) != 1:
            raise DomainInvariantError(f"Inventory for {product_id} does not exist.")


def insert_return(
    session: Session,
    *,
    return_id: str,
    order_id: str,
    case_id: str,
    action_id: str,
    reason: RequestReason,
    label_code: str,
    label_created_at: datetime,
    lines: tuple[AuthorizedLine, ...],
) -> None:
    session.execute(
        insert(Return).values(
            return_id=return_id,
            order_id=order_id,
            case_id=case_id,
            action_id=action_id,
            status=ReturnStatus.LABEL_CREATED,
            reason=reason,
            label_code=label_code,
            label_created_at=label_created_at,
        )
    )
    session.execute(
        insert(ReturnItem),
        [
            {
                "return_id": return_id,
                "order_item_id": line.order_item_id,
                "order_id": order_id,
                "quantity": line.quantity,
            }
            for line in lines
        ],
    )


def insert_replacement(
    session: Session,
    *,
    replacement_id: str,
    order_id: str,
    action_id: str,
    lines: tuple[AuthorizedLine, ...],
) -> None:
    session.execute(
        insert(Replacement).values(
            replacement_id=replacement_id,
            order_id=order_id,
            action_id=action_id,
            status=ReplacementStatus.CREATED,
        )
    )
    session.execute(
        insert(ReplacementItem),
        [
            {
                "replacement_id": replacement_id,
                "order_item_id": line.order_item_id,
                "order_id": order_id,
                "quantity": line.quantity,
            }
            for line in lines
        ],
    )
