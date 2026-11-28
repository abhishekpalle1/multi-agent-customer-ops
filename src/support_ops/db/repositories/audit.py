"""Append-only audit log and transactional outbox writes (same transaction as the change)."""

from sqlalchemy import insert
from sqlalchemy.orm import Session

from support_ops.db.schema import AuditLogEntry, OutboxEvent
from support_ops.domain.events import OUTBOX_AGGREGATE_TYPE, AuditRecord, OutboxRecord


def append_audit(session: Session, record: AuditRecord) -> None:
    session.execute(
        insert(AuditLogEntry).values(
            occurred_at=record.occurred_at,
            actor_type=record.actor_type,
            actor_id=record.actor_id,
            event_type=record.event_type.value,
            entity_type=record.entity_type.value,
            entity_id=record.entity_id,
            case_id=record.case_id,
            action_id=record.action_id,
            details=record.model_dump(mode="json")["details"],
        )
    )


def append_outbox(session: Session, record: OutboxRecord) -> None:
    session.execute(
        insert(OutboxEvent).values(
            event_type=record.event_type.value,
            aggregate_type=OUTBOX_AGGREGATE_TYPE,
            aggregate_id=record.aggregate_id,
            payload=record.model_dump(mode="json")["payload"],
            created_at=record.created_at,
        )
    )
