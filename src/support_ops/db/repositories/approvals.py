"""Approval tasks: one per action (``uq_approvals_action_id``)."""

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Select, insert, select, update
from sqlalchemy.orm import Session

from support_ops.db.schema import Action, Approval
from support_ops.domain.actions import ApprovalSummary
from support_ops.domain.enums import ApprovalStatus


@dataclass(frozen=True, slots=True)
class ApprovalRecord:
    approval_id: str
    action_id: str
    status: ApprovalStatus
    requested_at: datetime
    decided_at: datetime | None
    decided_by: str | None
    decision_reason: str | None


def insert_approval(
    session: Session, *, approval_id: str, action_id: str, requested_at: datetime
) -> None:
    session.execute(
        insert(Approval).values(
            approval_id=approval_id,
            action_id=action_id,
            status=ApprovalStatus.PENDING,
            requested_at=requested_at,
        )
    )


def get_approval(session: Session, approval_id: str, *, lock: bool) -> ApprovalRecord | None:
    query = select(
        Approval.approval_id,
        Approval.action_id,
        Approval.status,
        Approval.requested_at,
        Approval.decided_at,
        Approval.decided_by,
        Approval.decision_reason,
    ).where(Approval.approval_id == approval_id)
    row = session.execute(query.with_for_update() if lock else query).one_or_none()
    if row is None:
        return None
    return ApprovalRecord(
        approval_id=row.approval_id,
        action_id=row.action_id,
        status=row.status,
        requested_at=row.requested_at,
        decided_at=row.decided_at,
        decided_by=row.decided_by,
        decision_reason=row.decision_reason,
    )


def record_approval_decision(
    session: Session,
    approval_id: str,
    *,
    status: ApprovalStatus,
    decided_at: datetime,
    decided_by: str,
    reason: str | None,
) -> None:
    session.execute(
        update(Approval)
        .where(Approval.approval_id == approval_id)
        .values(status=status, decided_at=decided_at, decided_by=decided_by, decision_reason=reason)
    )


def _summary_query() -> Select[tuple[object, ...]]:
    return select(
        Approval.approval_id,
        Approval.action_id,
        Approval.status.label("approval_status"),
        Approval.requested_at,
        Approval.decided_at,
        Action.status.label("action_status"),
        Action.action_type,
        Action.reason,
        Action.order_id,
        Action.amount,
        Action.currency,
    ).join(Action, Action.action_id == Approval.action_id)


def list_summaries(
    session: Session, *, status: ApprovalStatus, limit: int
) -> tuple[ApprovalSummary, ...]:
    rows = session.execute(
        _summary_query()
        .where(Approval.status == status)
        .order_by(Approval.requested_at, Approval.approval_id)
        .limit(limit)
    ).all()
    return tuple(_summary(row) for row in rows)


def get_summary(session: Session, approval_id: str) -> ApprovalSummary | None:
    row = session.execute(_summary_query().where(Approval.approval_id == approval_id)).one_or_none()
    return _summary(row) if row is not None else None


def get_approval_status_for_action(session: Session, action_id: str) -> ApprovalStatus | None:
    return session.execute(
        select(Approval.status).where(Approval.action_id == action_id)
    ).scalar_one_or_none()


def _summary(row: object) -> ApprovalSummary:
    return ApprovalSummary.model_validate(row, from_attributes=True)
