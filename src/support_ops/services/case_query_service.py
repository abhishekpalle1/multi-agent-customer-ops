"""Read-only, ownership-scoped case status for the authenticated customer.

A case that does not exist and a case owned by someone else are indistinguishable
(``CaseNotFoundError``), so the API never discloses another customer's case. Nothing here
writes, authorizes, or executes.
"""

from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import actions as actions_repo
from support_ops.db.repositories import cases as cases_repo
from support_ops.domain.actions import CaseActionFacts
from support_ops.domain.enums import CaseStatus, Role
from support_ops.domain.models import AuthContext
from support_ops.services.errors import CaseNotFoundError


@dataclass(frozen=True, slots=True)
class CaseSnapshot:
    case_id: str
    status: CaseStatus
    order_id: str | None
    actions: tuple[CaseActionFacts, ...]


class CaseQueryService:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def get_case(self, auth: AuthContext, case_id: str) -> CaseSnapshot:
        if auth.role is not Role.CUSTOMER or auth.customer_id is None:
            raise CaseNotFoundError(case_id)
        with self._session_factory.begin() as session:
            case = cases_repo.get_case(session, case_id)
            if case is None or case.customer_id != auth.customer_id:
                raise CaseNotFoundError(case_id)
            return CaseSnapshot(
                case_id=case.case_id,
                status=case.status,
                order_id=case.order_id,
                actions=actions_repo.list_case_actions(session, case.case_id),
            )
