"""Audit-log and outbox event contracts (Phase 3).

Event types are stable machine-readable strings. Details/payloads hold identifiers, codes,
amounts (as strings), versions, and flags only: never customer free text, supervisor
reason text, names, contact data, secrets, database URLs, or raw provider payloads. The
validator below enforces that shape so a careless caller cannot widen it.
"""

from enum import StrEnum
from typing import Annotated, Final, Self

from pydantic import model_validator
from pydantic.types import StringConstraints

from support_ops.domain.enums import AuditActorType
from support_ops.domain.models import ActionId, CaseId, DomainModel, EntityId, UtcDatetime


class AuditEventType(StrEnum):
    AUTHORIZATION_DECIDED = "authorization.decided"
    AUTHORIZATION_REFUSED = "authorization.refused"
    AUTHORIZATION_DUPLICATE_RETURNED = "authorization.duplicate_returned"
    CASE_OPENED = "case.opened"
    CASE_ESCALATED = "case.escalated"
    APPROVAL_REQUESTED = "approval.requested"
    APPROVAL_APPROVED = "approval.approved"
    APPROVAL_REJECTED = "approval.rejected"
    EXECUTION_STARTED = "execution.started"
    EXECUTION_SUCCEEDED = "execution.succeeded"
    EXECUTION_FAILED = "execution.failed"
    EXECUTION_UNKNOWN = "execution.unknown"
    EXECUTION_MARKED_STALE_UNKNOWN = "execution.marked_stale_unknown"
    RECONCILIATION_SUCCEEDED = "reconciliation.succeeded"
    RECONCILIATION_FAILED = "reconciliation.failed"
    RECONCILIATION_STILL_UNKNOWN = "reconciliation.still_unknown"


class OutboxEventType(StrEnum):
    ACTION_AUTHORIZED = "action.authorized"
    ACTION_AWAITING_APPROVAL = "action.awaiting_approval"
    ACTION_DENIED = "action.denied"
    ACTION_REJECTED = "action.rejected"
    ACTION_SUCCEEDED = "action.succeeded"
    ACTION_FAILED = "action.failed"
    ACTION_UNKNOWN = "action.unknown"


class AuditEntityType(StrEnum):
    ACTION = "action"
    APPROVAL = "approval"
    CASE = "case"
    AUTHORIZATION_REQUEST = "authorization_request"


OUTBOX_AGGREGATE_TYPE: Final = "action"

FORBIDDEN_DETAIL_KEYS: Final = frozenset(
    {
        "customer_request",
        "message",
        "notes",
        "email",
        "full_name",
        "name",
        "prompt",
        "llm_response",
        "password",
        "secret",
        "token",
        "api_key",
        "database_url",
        "url",
        "dsn",
        "host",
        "provider_payload",
        "raw",
        "decision_reason",
        "reason_text",
    }
)
MAX_DETAIL_STRING: Final = 128

DetailKey = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
DetailValue = str | int | bool | None | tuple[str, ...]
SafeDetails = dict[DetailKey, DetailValue]


def _check_details(details: SafeDetails) -> None:
    for key, value in details.items():
        if key in FORBIDDEN_DETAIL_KEYS:
            raise ValueError(f"Detail key {key!r} is not allowed in audit/outbox records.")
        strings = value if isinstance(value, tuple) else (value,)
        for item in strings:
            if isinstance(item, str) and len(item) > MAX_DETAIL_STRING:
                raise ValueError(f"Detail {key!r} is too long to be structured metadata.")


class AuditRecord(DomainModel):
    occurred_at: UtcDatetime
    actor_type: AuditActorType
    actor_id: Annotated[str, StringConstraints(min_length=1, max_length=64)] | None
    event_type: AuditEventType
    entity_type: AuditEntityType
    entity_id: EntityId
    case_id: CaseId | None = None
    action_id: ActionId | None = None
    details: SafeDetails

    @model_validator(mode="after")
    def _safe(self) -> Self:
        _check_details(self.details)
        return self


class OutboxRecord(DomainModel):
    created_at: UtcDatetime
    event_type: OutboxEventType
    aggregate_id: ActionId
    payload: SafeDetails

    @model_validator(mode="after")
    def _safe(self) -> Self:
        _check_details(self.payload)
        return self
