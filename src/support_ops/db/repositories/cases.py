"""Support cases (Phase 3 only creates and reads them; case transitions are later work)."""

from sqlalchemy import insert, select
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


def insert_case(session: Session, *, case_id: str, customer_id: str, order_id: str) -> None:
    session.execute(
        insert(Case).values(
            case_id=case_id, customer_id=customer_id, order_id=order_id, status=CaseStatus.OPEN
        )
    )
