"""Deterministic case-escalation service."""

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.locks import ESCALATION_LOCK_NAMESPACE
from support_ops.db.repositories import actions as actions_repo
from support_ops.db.repositories import cases as cases_repo
from support_ops.db.repositories import facts as facts_repo
from support_ops.db.repositories.audit import append_audit
from support_ops.domain.actions import CaseFacts
from support_ops.domain.enums import (
    AuditActorType,
    CaseStatus,
    EscalationOutcome,
    EscalationReasonCode,
)
from support_ops.domain.events import AuditEntityType, AuditEventType, AuditRecord
from support_ops.domain.models import AuthContext
from support_ops.services.clock import Clock
from support_ops.services.errors import (
    ActionNotFoundError,
    CaseNotFoundError,
    EscalationRejectedError,
)
from support_ops.services.ids import IdGenerator


@dataclass(frozen=True, slots=True)
class EscalationResult:
    case_id: str
    case_status: CaseStatus
    outcome: EscalationOutcome
    reason_code: EscalationReasonCode


class CaseEscalationService:
    def __init__(
        self, session_factory: sessionmaker[Session], *, clock: Clock, ids: IdGenerator
    ) -> None:
        self._session_factory = session_factory
        self._clock = clock
        self._ids = ids

    def escalate(
        self,
        auth: AuthContext,
        *,
        reason_code: EscalationReasonCode,
        context_case_id: str | None,
        order_id: str | None,
        action_id: str | None,
    ) -> EscalationResult:
        if auth.customer_id is None:
            raise CaseNotFoundError("customer_auth_required")
        now = self._clock.now()
        with self._session_factory.begin() as session:
            case, created_case = self._select_case(
                session,
                customer_id=auth.customer_id,
                context_case_id=context_case_id,
                order_id=order_id,
                action_id=action_id,
            )
            if case.status is CaseStatus.ESCALATED:
                return EscalationResult(
                    case_id=case.case_id,
                    case_status=CaseStatus.ESCALATED,
                    outcome=EscalationOutcome.ALREADY_ESCALATED,
                    reason_code=reason_code,
                )
            if case.status is CaseStatus.RESOLVED:
                raise EscalationRejectedError("resolved_case_cannot_be_escalated")
            cases_repo.set_case_status(
                session, case.case_id, status=CaseStatus.ESCALATED, updated_at=now
            )
            append_audit(
                session,
                AuditRecord(
                    occurred_at=now,
                    actor_type=AuditActorType.CUSTOMER,
                    actor_id=auth.customer_id,
                    event_type=AuditEventType.CASE_ESCALATED,
                    entity_type=AuditEntityType.CASE,
                    entity_id=case.case_id,
                    case_id=case.case_id,
                    action_id=action_id,
                    details={"reason_code": reason_code.value, "created_case": created_case},
                ),
            )
            return EscalationResult(
                case_id=case.case_id,
                case_status=CaseStatus.ESCALATED,
                outcome=EscalationOutcome.ESCALATED,
                reason_code=reason_code,
            )

    def _select_case(
        self,
        session: Session,
        *,
        customer_id: str,
        context_case_id: str | None,
        order_id: str | None,
        action_id: str | None,
    ) -> tuple[CaseFacts, bool]:
        if action_id is not None:
            plan = actions_repo.load_plan(session, action_id, lock=False)
            if plan is None or plan.customer_id != customer_id:
                raise ActionNotFoundError(action_id)
            if context_case_id is not None and context_case_id != plan.case_id:
                raise EscalationRejectedError("context_case_does_not_match_action_case")
            locked = cases_repo.lock_case(session, plan.case_id)
            if locked is None:
                raise CaseNotFoundError(plan.case_id)
            return locked, False

        if context_case_id is not None:
            locked = cases_repo.lock_case(session, context_case_id)
            if locked is None or locked.customer_id != customer_id:
                raise CaseNotFoundError(context_case_id)
            if order_id is not None and locked.order_id != order_id:
                raise EscalationRejectedError("order_does_not_match_case")
            return locked, False

        if (
            order_id is not None
            and facts_repo.get_owned_order_scope(
                session, customer_id=customer_id, order_id=order_id
            )
            is None
        ):
            raise CaseNotFoundError(order_id)
        session.execute(
            select(
                func.pg_advisory_xact_lock(ESCALATION_LOCK_NAMESPACE, func.hashtext(customer_id))
            )
        )
        reusable = cases_repo.find_reusable_case(
            session, customer_id=customer_id, order_id=order_id
        )
        if reusable is not None:
            locked = cases_repo.lock_case(session, reusable.case_id)
            if locked is None:
                raise CaseNotFoundError(reusable.case_id)
            return locked, False
        case_id = f"CASE-{self._ids.new_suffix()}"
        cases_repo.insert_case(session, case_id=case_id, customer_id=customer_id, order_id=order_id)
        locked = cases_repo.lock_case(session, case_id)
        if locked is None:
            raise CaseNotFoundError(case_id)
        return locked, True
