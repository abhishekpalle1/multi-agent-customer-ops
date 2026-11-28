"""Read-only status lookup for stored actions."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import actions as actions_repo
from support_ops.db.repositories import approvals as approvals_repo
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    ApprovalStatus,
    AuthorizationDecision,
    Currency,
    ExecutionFailureCode,
    RequestReason,
    Role,
)
from support_ops.domain.models import AuthContext
from support_ops.services.errors import ActionNotFoundError


@dataclass(frozen=True, slots=True)
class ActionStatusSnapshot:
    action_id: str
    case_id: str
    order_id: str
    action_type: ActionType
    reason: RequestReason
    action_status: ActionStatus
    authorization_decision: AuthorizationDecision | None
    approval_status: ApprovalStatus | None
    amount: Decimal | None
    shipping_amount: Decimal | None
    currency: Currency | None
    failure_code: ExecutionFailureCode | None
    decided_at: datetime | None
    execution_started_at: datetime | None


class ActionStatusService:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def get_status(self, auth: AuthContext, action_id: str) -> ActionStatusSnapshot:
        with self._session_factory.begin() as session:
            plan = actions_repo.load_plan(session, action_id, lock=False)
            if plan is None or not _visible_to_customer(auth, plan.customer_id):
                raise ActionNotFoundError(action_id)
            return ActionStatusSnapshot(
                action_id=plan.action_id,
                case_id=plan.case_id,
                order_id=plan.order_id,
                action_type=plan.action_type,
                reason=plan.reason,
                action_status=plan.status,
                authorization_decision=plan.authorization_decision,
                approval_status=approvals_repo.get_approval_status_for_action(
                    session, plan.action_id
                ),
                amount=plan.amount,
                shipping_amount=plan.shipping_amount,
                currency=plan.currency,
                failure_code=plan.failure_code,
                decided_at=plan.decided_at,
                execution_started_at=plan.execution_started_at,
            )


def _visible_to_customer(auth: AuthContext, customer_id: str) -> bool:
    return (
        auth.role is Role.CUSTOMER
        and auth.customer_id is not None
        and auth.customer_id == customer_id
    )
