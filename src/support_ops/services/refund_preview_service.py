"""Read-only refund preview service for Resolution tools."""

from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import facts as facts_repo
from support_ops.domain.actions import ProposedItem
from support_ops.domain.enums import RequestReason
from support_ops.domain.models import RefundSelection
from support_ops.domain.refund_preview import (
    RefundPreviewComputation,
    RefundPreviewInput,
    preview_refund,
)
from support_ops.services.clock import Clock
from support_ops.services.errors import OrderNotFoundError


class RefundPreviewService:
    def __init__(self, session_factory: sessionmaker[Session], *, clock: Clock) -> None:
        self._session_factory = session_factory
        self._clock = clock

    def preview(
        self,
        *,
        customer_id: str,
        order_id: str,
        reason: RequestReason,
        items: tuple[ProposedItem, ...],
    ) -> RefundPreviewComputation:
        with self._session_factory.begin() as session:
            scope = facts_repo.get_owned_order_scope(
                session, customer_id=customer_id, order_id=order_id
            )
            if scope is None:
                raise OrderNotFoundError(order_id)
            facts = facts_repo.load_trusted_facts(
                session, actor_customer_id=customer_id, order_id=scope.order_id, lock=False
            )
            return preview_refund(
                RefundPreviewInput(
                    order=facts.order,
                    reason=reason,
                    items=tuple(
                        RefundSelection(order_item_id=item.order_item_id, quantity=item.quantity)
                        for item in items
                    ),
                    in_stock_item_ids=None,
                    evaluated_at=self._clock.now(),
                )
            )
