"""Stored actions: fingerprint lookup, atomic insert, decision and lifecycle updates."""

from collections.abc import Iterable, Mapping
from datetime import datetime
from decimal import Decimal

from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from support_ops.db.schema import (
    Action,
    ActionItem,
    ActionPolicyReference,
    ActionTriggeredRule,
    Approval,
    Case,
)
from support_ops.domain.actions import (
    AuthorizedLine,
    CaseActionFacts,
    ExistingActionFacts,
    StoredActionPlan,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    Currency,
    RequestReason,
)

FINGERPRINT_INACTIVE_STATUSES = (ActionStatus.DENIED, ActionStatus.FAILED)
IN_FLIGHT_STATUSES = (ActionStatus.EXECUTING, ActionStatus.UNKNOWN)


def find_active_by_fingerprint(session: Session, fingerprint: str) -> ExistingActionFacts | None:
    row = session.execute(
        select(Action, Approval.approval_id)
        .outerjoin(Approval, Approval.action_id == Action.action_id)
        .where(
            Action.semantic_fingerprint == fingerprint,
            Action.status.not_in(FINGERPRINT_INACTIVE_STATUSES),
        )
        .execution_options(populate_existing=True)
    ).one_or_none()
    if row is None:
        return None
    action: Action = row[0]
    return ExistingActionFacts(
        action_id=action.action_id,
        case_id=action.case_id,
        status=action.status,
        authorization_decision=action.authorization_decision,
        amount=action.amount,
        shipping_amount=action.shipping_amount,
        currency=action.currency,
        approval_id=row[1],
        decided_at=action.decided_at,
        authorization_policy_version=action.authorization_policy_version,
        triggered_rule_ids=triggered_rule_ids(session, action.action_id),
    )


def insert_proposed_action(
    session: Session,
    *,
    action_id: str,
    case_id: str,
    order_id: str,
    action_type: ActionType,
    reason: RequestReason,
    fingerprint: str,
    idempotency_key: str,
    amount: Decimal | None,
    shipping_amount: Decimal | None,
    currency: Currency | None,
) -> bool:
    """Insert a ``proposed`` action; returns False (and inserts nothing) when an active
    action with the same semantic fingerprint already exists. The partial unique index is
    the arbiter, so concurrent equivalent proposals cannot both succeed."""
    statement = (
        pg_insert(Action)
        .values(
            action_id=action_id,
            case_id=case_id,
            order_id=order_id,
            action_type=action_type,
            status=ActionStatus.PROPOSED,
            reason=reason,
            amount=amount,
            shipping_amount=shipping_amount,
            currency=currency,
            idempotency_key=idempotency_key,
            semantic_fingerprint=fingerprint,
        )
        .on_conflict_do_nothing(
            index_elements=[Action.semantic_fingerprint],
            index_where=text("status NOT IN ('denied', 'failed')"),
        )
        .returning(Action.action_id)
    )
    return session.execute(statement).scalar_one_or_none() is not None


def insert_action_children(
    session: Session,
    *,
    action_id: str,
    order_id: str,
    lines: Iterable[AuthorizedLine],
    policy_references: Iterable[str],
    triggered_rule_ids: Iterable[str],
) -> None:
    line_rows = [
        {
            "action_id": action_id,
            "order_id": order_id,
            "order_item_id": line.order_item_id,
            "quantity": line.quantity,
            "amount": line.amount,
        }
        for line in lines
    ]
    if line_rows:
        session.execute(pg_insert(ActionItem), line_rows)
    references = [{"action_id": action_id, "policy_reference": r} for r in policy_references]
    if references:
        session.execute(pg_insert(ActionPolicyReference), references)
    rules = [{"action_id": action_id, "rule_id": rule_id} for rule_id in triggered_rule_ids]
    if rules:
        session.execute(pg_insert(ActionTriggeredRule), rules)


def record_decision(
    session: Session,
    action_id: str,
    *,
    status: ActionStatus,
    decision: AuthorizationDecision,
    decided_at: datetime,
    summary: str,
    policy_version: str,
) -> None:
    update_action(
        session,
        action_id,
        {
            "status": status,
            "authorization_decision": decision,
            "decided_at": decided_at,
            "authorization_reason": summary,
            "authorization_policy_version": policy_version,
        },
    )


def update_action(session: Session, action_id: str, values: Mapping[str, object]) -> None:
    session.execute(update(Action).where(Action.action_id == action_id).values(**values))


def load_plan(session: Session, action_id: str, *, lock: bool) -> StoredActionPlan | None:
    """Load a stored action with its owning customer (via its case). With ``lock``, only
    the action row is locked ``FOR UPDATE``."""
    query = (
        select(Action, Case.customer_id)
        .join(Case, Case.case_id == Action.case_id)
        .where(Action.action_id == action_id)
        .execution_options(populate_existing=True)
    )
    row = session.execute(query.with_for_update(of=Action) if lock else query).one_or_none()
    if row is None:
        return None
    action: Action = row[0]
    items = session.execute(
        select(ActionItem.order_item_id, ActionItem.quantity, ActionItem.amount)
        .where(ActionItem.action_id == action_id)
        .order_by(ActionItem.order_item_id)
    ).all()
    return StoredActionPlan(
        action_id=action.action_id,
        case_id=action.case_id,
        customer_id=row[1],
        order_id=action.order_id,
        action_type=action.action_type,
        reason=action.reason,
        status=action.status,
        authorization_decision=action.authorization_decision,
        authorization_policy_version=action.authorization_policy_version,
        decided_at=action.decided_at,
        lines=tuple(
            AuthorizedLine(order_item_id=i.order_item_id, quantity=i.quantity, amount=i.amount)
            for i in items
        ),
        amount=action.amount,
        shipping_amount=action.shipping_amount,
        currency=action.currency,
        idempotency_key=action.idempotency_key,
        provider_operation=action.provider_operation,
        provider_reference=action.provider_reference,
        provider_diagnostic=action.provider_diagnostic,
        failure_code=action.failure_code,
        reconciliation_attempts=action.reconciliation_attempts,
        execution_started_at=action.execution_started_at,
    )


def other_in_flight(session: Session, *, order_id: str, action_id: str) -> bool:
    found = session.execute(
        select(Action.action_id)
        .where(
            Action.order_id == order_id,
            Action.action_id != action_id,
            Action.status.in_(IN_FLIGHT_STATUSES),
        )
        .limit(1)
    ).scalar_one_or_none()
    return found is not None


def triggered_rule_ids(session: Session, action_id: str) -> tuple[str, ...]:
    return tuple(
        session.execute(
            select(ActionTriggeredRule.rule_id)
            .where(ActionTriggeredRule.action_id == action_id)
            .order_by(ActionTriggeredRule.rule_id)
        ).scalars()
    )


def policy_references(session: Session, action_id: str) -> tuple[str, ...]:
    return tuple(
        session.execute(
            select(ActionPolicyReference.policy_reference)
            .where(ActionPolicyReference.action_id == action_id)
            .order_by(ActionPolicyReference.policy_reference)
        ).scalars()
    )


def list_case_actions(session: Session, case_id: str) -> tuple[CaseActionFacts, ...]:
    rows = session.execute(
        select(
            Action.action_type,
            Action.status,
            Action.authorization_decision,
            Approval.status.label("approval_status"),
            Action.amount,
            Action.shipping_amount,
            Action.currency,
            Action.created_at,
            Action.updated_at,
        )
        .outerjoin(Approval, Approval.action_id == Action.action_id)
        .where(Action.case_id == case_id)
        .order_by(Action.created_at, Action.action_id)
    ).all()
    return tuple(
        CaseActionFacts(
            action_type=row.action_type,
            status=row.status,
            authorization_decision=row.authorization_decision,
            approval_status=row.approval_status,
            amount=row.amount,
            shipping_amount=row.shipping_amount,
            currency=row.currency,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )
        for row in rows
    )
