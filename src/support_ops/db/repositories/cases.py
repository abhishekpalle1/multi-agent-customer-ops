"""Support-case reads and deterministic escalations."""

from datetime import datetime

from sqlalchemy import insert, select, update
from sqlalchemy.orm import Session

from support_ops.db.schema import Case
from support_ops.domain.actions import CaseFacts
from support_ops.domain.enums import CaseStatus


def get_case(session: Session, case_id: str) -> CaseFacts | None:
    row = session.execute(
        select(Case.case_id, Case.customer_id, Case.order_id, Case.status).where(
            Case.case_id == case_id
        )
    ).one_or_none()
    if row is None:
        return None
    return CaseFacts(
        case_id=row.case_id, customer_id=row.customer_id, order_id=row.order_id, status=row.status
    )


def lock_case(session: Session, case_id: str) -> CaseFacts | None:
    row = session.execute(
        select(Case.case_id, Case.customer_id, Case.order_id, Case.status)
        .where(Case.case_id == case_id)
        .with_for_update()
    ).one_or_none()
    if row is None:
        return None
    return CaseFacts(
        case_id=row.case_id, customer_id=row.customer_id, order_id=row.order_id, status=row.status
    )


def set_case_status(
    session: Session, case_id: str, *, status: CaseStatus, updated_at: datetime
) -> None:
    session.execute(
        update(Case).where(Case.case_id == case_id).values(status=status, updated_at=updated_at)
    )


def find_reusable_case(
    session: Session, *, customer_id: str, order_id: str | None
) -> CaseFacts | None:
    row = session.execute(
        select(Case.case_id, Case.customer_id, Case.order_id, Case.status)
        .where(
            Case.customer_id == customer_id,
            Case.order_id.is_not_distinct_from(order_id),
            Case.status.in_((CaseStatus.OPEN, CaseStatus.ESCALATED)),
        )
        .order_by(Case.updated_at.desc(), Case.case_id.desc())
        .limit(1)
    ).one_or_none()
    if row is None:
        return None
    return CaseFacts(
        case_id=row.case_id, customer_id=row.customer_id, order_id=row.order_id, status=row.status
    )


def insert_case(session: Session, *, case_id: str, customer_id: str, order_id: str | None) -> None:
    session.execute(
        insert(Case).values(
            case_id=case_id, customer_id=customer_id, order_id=order_id, status=CaseStatus.OPEN
        )
    )
