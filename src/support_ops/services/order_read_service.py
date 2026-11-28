"""Customer-scoped read-only order access for tool adapters."""

from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import orders as orders_repo
from support_ops.domain.enums import OrderStatus
from support_ops.services.errors import OrderNotFoundError


class OrderReadService:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def list_orders(
        self, *, customer_id: str, status: OrderStatus | None, limit: int
    ) -> tuple[orders_repo.OrderListRow, ...]:
        with self._session_factory.begin() as session:
            return orders_repo.list_customer_orders(
                session, customer_id=customer_id, status=status, limit=limit
            )

    def get_order(self, *, customer_id: str, order_id: str) -> orders_repo.OrderDetailsRow:
        with self._session_factory.begin() as session:
            found = orders_repo.get_order_details_for_customer(
                session, customer_id=customer_id, order_id=order_id
            )
        if found is None:
            raise OrderNotFoundError(order_id)
        return found
