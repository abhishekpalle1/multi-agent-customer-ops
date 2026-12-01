"""Audit/outbox records carry structured metadata only."""

import pytest
from action_factories import AT, CUSTOMER, SUPERVISOR
from pydantic import ValidationError

from support_ops.domain.enums import ActionStatus, AuditActorType
from support_ops.domain.events import (
    AuditEntityType,
    AuditEventType,
    AuditRecord,
    OutboxEventType,
)
from support_ops.services.events import (
    OUTBOX_EVENT_FOR_STATUS,
    SYSTEM_ACTOR,
    action_audit,
    actor_of,
    status_outbox,
)


def _audit(**details: object) -> AuditRecord:
    return action_audit(
        AuditEventType.EXECUTION_STARTED,
        at=AT,
        actor=actor_of(CUSTOMER),
        action_id="ACT-1",
        case_id="CASE-1",
        details=details,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "key", ["customer_request", "email", "full_name", "database_url", "decision_reason", "token"]
)
def test_sensitive_detail_keys_are_rejected(key: str) -> None:
    with pytest.raises(ValidationError, match="not allowed"):
        _audit(**{key: "value"})


def test_free_text_sized_values_and_nested_payloads_are_rejected() -> None:
    with pytest.raises(ValidationError, match="too long"):
        _audit(note_code="x" * 200)
    with pytest.raises(ValidationError):
        _audit(provider={"raw": "payload"})
    with pytest.raises(ValidationError):
        _audit(**{"Bad-Key": "x"})


def test_actors_come_only_from_the_auth_context() -> None:
    assert actor_of(CUSTOMER) == (AuditActorType.CUSTOMER, "CUST-10")
    assert actor_of(SUPERVISOR) == (AuditActorType.SUPERVISOR, "SUP-1")
    assert SYSTEM_ACTOR == (AuditActorType.SYSTEM, None)
    record = _audit(status="executing", amount="10.00", rule_ids=("DMG-4.2",))
    assert record.entity_type is AuditEntityType.ACTION
    assert record.model_dump(mode="json")["details"]["rule_ids"] == ["DMG-4.2"]


def test_every_externally_visible_status_has_one_outbox_event() -> None:
    assert set(OUTBOX_EVENT_FOR_STATUS) == set(ActionStatus) - {
        ActionStatus.PROPOSED,
        ActionStatus.EXECUTING,
    }
    assert len(set(OUTBOX_EVENT_FOR_STATUS.values())) == len(OutboxEventType)


def test_outbox_payload_holds_identifiers_and_amounts_only() -> None:
    event = status_outbox(
        ActionStatus.SUCCEEDED,
        at=AT,
        action_id="ACT-1",
        case_id="CASE-1",
        order_id="ORD-1",
        action_type="refund",
        amount=None,
        currency=None,
    )
    assert event.event_type is OutboxEventType.ACTION_SUCCEEDED
    assert set(event.payload) == {
        "action_id", "case_id", "order_id", "action_type", "status", "amount", "currency",
    }  # fmt: skip
