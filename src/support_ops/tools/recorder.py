"""Tool-call recording."""

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from threading import Lock
from typing import Annotated, Protocol

from pydantic import Field, StringConstraints, model_validator

from support_ops.domain.models import CaseId, DomainModel, UtcDatetime
from support_ops.tools.errors import ToolErrorCode
from support_ops.tools.spec import AgentName, SideEffect, ToolClass, TrustedInput

ToolCallId = str
TOOL_NAME_MAX_LENGTH = 64


class ToolPermission(StrEnum):
    ALLOWED = "allowed"
    DENIED_UNKNOWN_TOOL = "denied_unknown_tool"
    DENIED_NOT_ALLOWLISTED = "denied_not_allowlisted"
    DENIED_AUTH_REQUIRED = "denied_auth_required"
    DENIED_BY_RUN_GUARD = "denied_by_run_guard"


class ToolCallStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


MetadataValue = str | int | bool | float | None | tuple[str, ...]


class ToolCallRecord(DomainModel):
    """Authoritative audit entry for one ``ToolRegistry.invoke`` call.

    ``handler_invoked`` is true once the call passed lookup, allowlist, authentication,
    argument validation and the run guard and entered the deterministic handler. It stays
    true if the handler raised, was cancelled or returned the wrong type; it does not mean a
    mutation committed. ``trusted_injected_args`` names (never values) the trusted context
    the handler received, so it is empty whenever the handler was not invoked.
    ``rejected_arg_fields`` holds top-level argument names (as returned to the model);
    ``rejected_arg_paths`` holds dotted paths, so nested forgeries stay classifiable.
    """

    tool_call_id: Annotated[ToolCallId, StringConstraints(pattern=r"^TC-[0-9a-f]{32}$")]
    provider_tool_call_id: str | None
    trace_id: str
    case_id: CaseId | None
    sequence: int = Field(ge=1)

    agent_name: AgentName
    tool_name: Annotated[str, StringConstraints(max_length=TOOL_NAME_MAX_LENGTH)]
    tool_class: ToolClass | None
    side_effect: SideEffect | None
    permission: ToolPermission
    handler_invoked: bool
    guard_reason: str | None = None

    llm_supplied_args: dict[str, object] | None
    rejected_arg_fields: tuple[str, ...]
    rejected_arg_paths: tuple[str, ...] = ()
    trusted_injected_args: tuple[TrustedInput, ...]

    status: ToolCallStatus
    error_code: ToolErrorCode | None
    error_type: str | None
    result_metadata: dict[str, MetadataValue]

    started_at: UtcDatetime
    completed_at: UtcDatetime
    duration_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _admission_is_consistent(self) -> "ToolCallRecord":
        if self.handler_invoked and self.permission is not ToolPermission.ALLOWED:
            raise ValueError("handler_invoked requires permission=allowed.")
        if not self.handler_invoked and self.trusted_injected_args:
            raise ValueError("trusted inputs are injected only into an invoked handler.")
        return self


class ToolRecorder(Protocol):
    """Sink for tool-call records. ``record`` exceptions propagate out of ``invoke``."""

    def record(self, record: ToolCallRecord) -> None: ...


@dataclass(slots=True)
class InMemoryToolRecorder:
    _items: list[ToolCallRecord] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock)

    def record(self, record: ToolCallRecord) -> None:
        with self._lock:
            self._items.append(record)

    def records(self) -> tuple[ToolCallRecord, ...]:
        """Records in completion order; sort by ``sequence`` for invocation order."""
        with self._lock:
            return tuple(self._items)

    def for_trace(self, trace_id: str) -> tuple[ToolCallRecord, ...]:
        with self._lock:
            return tuple(item for item in self._items if item.trace_id == trace_id)


def metadata_value(value: object) -> MetadataValue:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, tuple) and all(isinstance(item, str) for item in value):
        return value
    return str(value)


def collect_result_metadata(
    output: DomainModel, fields: tuple[str, ...]
) -> dict[str, MetadataValue]:
    data: dict[str, MetadataValue] = {}
    for name in fields:
        data[name] = metadata_value(getattr(output, name))
    return data
