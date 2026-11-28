"""Builders for audit and outbox records (structured, privacy-safe metadata only)."""

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Final

from support_ops.domain.actions import StoredActionPlan
from support_ops.domain.enums import ActionStatus, AuditActorType, Role
from support_ops.domain.events import (
    AuditEntityType,
    AuditEventType,
    AuditRecord,
    DetailValue,
    OutboxEventType,
    OutboxRecord,
)
from support_ops.domain.models import AuthContext

Actor = tuple[AuditActorType, str | None]
SYSTEM_ACTOR: Final[Actor] = (AuditActorType.SYSTEM, None)

OUTBOX_EVENT_FOR_STATUS: Final[Mapping[ActionStatus, OutboxEventType]] = MappingProxyType(
    {
        ActionStatus.AUTHORIZED: OutboxEventType.ACTION_AUTHORIZED,
        ActionStatus.AWAITING_APPROVAL: OutboxEventType.ACTION_AWAITING_APPROVAL,
        ActionStatus.DENIED: OutboxEventType.ACTION_DENIED,
        ActionStatus.REJECTED: OutboxEventType.ACTION_REJECTED,
        ActionStatus.SUCCEEDED: OutboxEventType.ACTION_SUCCEEDED,
        ActionStatus.FAILED: OutboxEventType.ACTION_FAILED,
        ActionStatus.UNKNOWN: OutboxEventType.ACTION_UNKNOWN,
    }
)


def actor_of(auth: AuthContext) -> Actor:
    if auth.role is Role.SUPERVISOR:
        return (AuditActorType.SUPERVISOR, auth.supervisor_id)
    return (AuditActorType.CUSTOMER, auth.customer_id)


def money(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def action_audit(
    event_type: AuditEventType,
    *,
    at: datetime,
    actor: Actor,
    action_id: str,
    case_id: str,
    details: Mapping[str, DetailValue],
) -> AuditRecord:
    return AuditRecord(
        occurred_at=at,
        actor_type=actor[0],
        actor_id=actor[1],
        event_type=event_type,
        entity_type=AuditEntityType.ACTION,
        entity_id=action_id,
        case_id=case_id,
        action_id=action_id,
        details=dict(details),
    )


def status_outbox(
    status: ActionStatus,
    *,
    at: datetime,
    plan: StoredActionPlan | None = None,
    action_id: str | None = None,
    case_id: str | None = None,
    order_id: str | None = None,
    action_type: str | None = None,
    amount: Decimal | None = None,
    currency: str | None = None,
) -> OutboxRecord:
    """Outbox event announcing an action's new lifecycle status (IDs and amounts only)."""
    if plan is not None:
        action_id, case_id, order_id = plan.action_id, plan.case_id, plan.order_id
        action_type = plan.action_type.value
        amount = plan.amount
        currency = plan.currency.value if plan.currency else None
    if action_id is None:
        raise ValueError("An outbox event needs an action ID.")
    return OutboxRecord(
        created_at=at,
        event_type=OUTBOX_EVENT_FOR_STATUS[status],
        aggregate_id=action_id,
        payload={
            "action_id": action_id,
            "case_id": case_id,
            "order_id": order_id,
            "action_type": action_type,
            "status": status.value,
            "amount": money(amount),
            "currency": currency,
        },
    )
