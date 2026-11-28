"""``ApprovalService``: supervisor decisions on actions awaiting approval.

Approval authorizes the *same* stored action (``awaiting_approval -> authorized``);
rejection stops it (``-> rejected``) with no side effect. Approval never executes, never
calls a provider, and never re-runs authorization: only actions that already passed every
hard check can be awaiting approval, so approval cannot override a DENY. Mutable facts are
revalidated once, at execution time (``ActionExecutionService``), against the exact stored
calculation.
"""

from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import actions as actions_repo
from support_ops.db.repositories import approvals as approvals_repo
from support_ops.db.repositories import facts as facts_repo
from support_ops.db.repositories.audit import append_audit, append_outbox
from support_ops.domain.actions import (
    ApprovalDecision,
    ApprovalDecisionRequest,
    ApprovalDetail,
    ApprovalFactsView,
    ApprovalLineView,
    ApprovalResult,
    ApprovalSummary,
)
from support_ops.domain.enums import ActionStatus, ApprovalStatus, Role
from support_ops.domain.events import AuditEntityType, AuditEventType, AuditRecord
from support_ops.domain.models import AuthContext
from support_ops.domain.state_machine import ensure_action_transition
from support_ops.services.clock import Clock
from support_ops.services.errors import (
    ApprovalConflictError,
    ApprovalForbiddenError,
    ApprovalNotFoundError,
)
from support_ops.services.events import actor_of, status_outbox

MAX_LIST_LIMIT = 200


class ApprovalService:
    def __init__(self, session_factory: sessionmaker[Session], *, clock: Clock) -> None:
        self._session_factory = session_factory
        self._clock = clock

    def list_approvals(
        self, auth: AuthContext, *, status: ApprovalStatus = ApprovalStatus.PENDING, limit: int = 50
    ) -> tuple[ApprovalSummary, ...]:
        _require_supervisor(auth)
        bounded = max(1, min(limit, MAX_LIST_LIMIT))
        with self._session_factory.begin() as session:
            return approvals_repo.list_summaries(session, status=status, limit=bounded)

    def get_approval(self, auth: AuthContext, approval_id: str) -> ApprovalDetail:
        _require_supervisor(auth)
        with self._session_factory.begin() as session:
            summary = approvals_repo.get_summary(session, approval_id)
            record = approvals_repo.get_approval(session, approval_id, lock=False)
            if summary is None or record is None:
                raise ApprovalNotFoundError(approval_id)
            plan = actions_repo.load_plan(session, record.action_id, lock=False)
            if plan is None:  # pragma: no cover - guarded by a foreign key
                raise ApprovalNotFoundError(approval_id)
            facts = facts_repo.load_trusted_facts(
                session, actor_customer_id=plan.customer_id, order_id=plan.order_id, lock=False
            )
            requested = {line.order_item_id: line for line in plan.lines}
            return ApprovalDetail(
                approval=summary,
                shipping_amount=plan.shipping_amount,
                triggered_rule_ids=actions_repo.triggered_rule_ids(session, plan.action_id),
                policy_references=actions_repo.policy_references(session, plan.action_id),
                authorization_policy_version=plan.authorization_policy_version,
                decided_by=record.decided_by,
                decision_reason=record.decision_reason,
                facts=ApprovalFactsView(
                    order_status=facts.order.status,
                    delivered_at=facts.order.delivered_at,
                    shipping_amount=facts.order.shipping_amount,
                    shipping_refunded_amount=facts.order.shipping_refunded_amount,
                    payment_amount=facts.payment.amount,
                    payment_amount_refunded=facts.payment.amount_refunded,
                    payment_status=facts.payment.status,
                    lines=tuple(
                        ApprovalLineView(
                            order_item_id=line.order_item_id,
                            product_id=line.product_id,
                            quantity_purchased=line.quantity,
                            refunded_quantity=line.refunded_quantity,
                            refunded_amount=line.refunded_amount,
                            paid_total=line.paid_total,
                            requested_quantity=(
                                requested[line.order_item_id].quantity
                                if line.order_item_id in requested
                                else None
                            ),
                            authorized_amount=(
                                requested[line.order_item_id].amount
                                if line.order_item_id in requested
                                else None
                            ),
                        )
                        for line in facts.order.lines
                    ),
                ),
            )

    def approve(
        self, auth: AuthContext, approval_id: str, *, reason: str | None = None
    ) -> ApprovalResult:
        return self.decide(
            auth,
            approval_id,
            ApprovalDecisionRequest(decision=ApprovalDecision.APPROVE, reason=reason),
        )

    def reject(self, auth: AuthContext, approval_id: str, *, reason: str) -> ApprovalResult:
        return self.decide(
            auth,
            approval_id,
            ApprovalDecisionRequest(decision=ApprovalDecision.REJECT, reason=reason),
        )

    def decide(
        self, auth: AuthContext, approval_id: str, request: ApprovalDecisionRequest
    ) -> ApprovalResult:
        supervisor_id = _require_supervisor(auth)
        now = self._clock.now()
        approve = request.decision is ApprovalDecision.APPROVE
        with self._session_factory.begin() as session:
            found = approvals_repo.get_approval(session, approval_id, lock=False)
            if found is None:
                raise ApprovalNotFoundError(approval_id)
            # Lock order: action first, then its approval.
            plan = actions_repo.load_plan(session, found.action_id, lock=True)
            record = approvals_repo.get_approval(session, approval_id, lock=True)
            if plan is None or record is None:  # pragma: no cover - guarded by a foreign key
                raise ApprovalNotFoundError(approval_id)
            if (
                record.status is not ApprovalStatus.PENDING
                or plan.status is not ActionStatus.AWAITING_APPROVAL
            ):
                raise ApprovalConflictError(approval_id)

            target = ActionStatus.AUTHORIZED if approve else ActionStatus.REJECTED
            ensure_action_transition(ActionStatus.AWAITING_APPROVAL, target)
            approval_status = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
            approvals_repo.record_approval_decision(
                session,
                approval_id,
                status=approval_status,
                decided_at=now,
                decided_by=supervisor_id,
                reason=request.reason,
            )
            actions_repo.update_action(session, plan.action_id, {"status": target})
            actor = actor_of(auth)
            append_audit(
                session,
                AuditRecord(
                    occurred_at=now,
                    actor_type=actor[0],
                    actor_id=actor[1],
                    event_type=(
                        AuditEventType.APPROVAL_APPROVED
                        if approve
                        else AuditEventType.APPROVAL_REJECTED
                    ),
                    entity_type=AuditEntityType.APPROVAL,
                    entity_id=approval_id,
                    case_id=plan.case_id,
                    action_id=plan.action_id,
                    details={
                        "approval_status": approval_status.value,
                        "action_status": target.value,
                        "reason_provided": request.reason is not None,
                    },
                ),
            )
            append_outbox(session, status_outbox(target, at=now, plan=plan))
        return ApprovalResult(
            approval_id=approval_id,
            action_id=plan.action_id,
            approval_status=approval_status,
            action_status=target,
            decided_by=supervisor_id,
            decided_at=now,
            execution_permitted=target is ActionStatus.AUTHORIZED,
        )


def _require_supervisor(auth: AuthContext) -> str:
    if auth.role is not Role.SUPERVISOR or auth.supervisor_id is None:
        raise ApprovalForbiddenError("Only supervisors can view or decide approvals.")
    return auth.supervisor_id
