"""Central tool registry and invocation wrapper."""

import asyncio
import hashlib
import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from json import JSONDecodeError
from typing import Any

from pydantic import ValidationError

from support_ops.domain.enums import Role
from support_ops.domain.models import DomainModel
from support_ops.observability import records as telemetry_records
from support_ops.observability.attributes import SpanKindLabel, tool_span_name
from support_ops.observability.tracing import Span, mark_error, span
from support_ops.observability.tracing import record as record_telemetry
from support_ops.tools.context import ToolExecutionContext
from support_ops.tools.errors import ToolErrorCode, make_error, map_exception
from support_ops.tools.recorder import (
    TOOL_NAME_MAX_LENGTH,
    MetadataValue,
    ToolCallRecord,
    ToolCallStatus,
    ToolPermission,
    collect_result_metadata,
)
from support_ops.tools.results import ToolResult, ToolResultStatus
from support_ops.tools.spec import AgentName, AuthRequirement, ToolSpec, TrustedInput


class DuplicateToolError(ValueError):
    pass


class ToolRegistry:
    def __init__(self, specs: tuple[ToolSpec[Any, Any], ...]) -> None:
        self._specs: dict[str, ToolSpec[Any, Any]] = {}
        for spec in specs:
            key = spec.name.value
            if key in self._specs:
                raise DuplicateToolError(f"Duplicate tool registration: {key}")
            self._specs[key] = spec

    def get(self, tool_name: str) -> ToolSpec[Any, Any] | None:
        return self._specs.get(tool_name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def tools_for(self, agent: AgentName) -> tuple[str, ...]:
        return tuple(
            sorted(name for name, spec in self._specs.items() if agent in spec.allowed_agents)
        )

    def is_allowed(self, agent: AgentName, tool_name: str) -> bool:
        spec = self.get(tool_name)
        return spec is not None and agent in spec.allowed_agents

    async def invoke(
        self,
        context: ToolExecutionContext,
        *,
        agent: AgentName,
        tool_name: str,
        arguments: str | Mapping[str, object],
        provider_tool_call_id: str | None = None,
    ) -> ToolResult:
        """Admit, execute and record one tool call; the only path from a model to a handler.

        Order: lookup -> agent allowlist -> customer authentication -> strict argument
        parsing -> run guard -> handler. The handler is awaited only if every earlier step
        passed; trusted values (customer, case, clock, stored plan) are read by the handler
        from ``context``, never from model arguments.

        Exactly one ``ToolCallRecord`` is recorded per call, including denials and invalid
        arguments. A recorder failure propagates (fail closed). Cancellation is recorded as
        an internal error with ``handler_invoked=True`` and then re-raised; a handler that
        runs its service in a worker thread may still complete its write after cancellation,
        so callers must treat a cancelled mutation's outcome as unknown.

        A derived ``tool.*`` span mirrors the recorded outcome; it never affects admission.
        """
        known = self.get(tool_name)
        with span(
            tool_span_name(known.name.value if known is not None else None), SpanKindLabel.TOOL
        ) as tool_span:
            return await self._invoke(
                context,
                agent=agent,
                tool_name=tool_name,
                arguments=arguments,
                provider_tool_call_id=provider_tool_call_id,
                tool_span=tool_span,
            )

    async def _invoke(
        self,
        context: ToolExecutionContext,
        *,
        agent: AgentName,
        tool_name: str,
        arguments: str | Mapping[str, object],
        provider_tool_call_id: str | None,
        tool_span: Span,
    ) -> ToolResult:
        started = datetime.now(UTC)
        tool_call_id = f"TC-{uuid.uuid4().hex}"
        sequence = context.next_sequence()
        recorded_name = _bounded_tool_name(tool_name)
        spec: ToolSpec[Any, Any] | None = None
        permission = ToolPermission.ALLOWED
        handler_invoked = False
        llm_supplied_args: dict[str, object] | None = None
        rejected_arg_fields: tuple[str, ...] = ()
        rejected_arg_paths: tuple[str, ...] = ()
        trusted_inputs: tuple[TrustedInput, ...] = ()
        result = ToolResult(
            tool_call_id=tool_call_id,
            tool_name=recorded_name,
            status=ToolResultStatus.ERROR,
            error=make_error(ToolErrorCode.INTERNAL_ERROR),
        )
        error_type: str | None = None
        metadata: dict[str, MetadataValue] = {}
        guard_reason: str | None = None
        cancelled: asyncio.CancelledError | None = None
        try:
            spec = self.get(tool_name)
            if spec is None:
                permission = ToolPermission.DENIED_UNKNOWN_TOOL
                result = ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name=recorded_name,
                    status=ToolResultStatus.ERROR,
                    error=make_error(ToolErrorCode.UNKNOWN_TOOL),
                )
            elif agent not in spec.allowed_agents:
                permission = ToolPermission.DENIED_NOT_ALLOWLISTED
                result = ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name=spec.name.value,
                    status=ToolResultStatus.ERROR,
                    error=make_error(ToolErrorCode.PERMISSION_DENIED),
                )
            elif spec.auth is AuthRequirement.CUSTOMER and (
                context.auth is None
                or context.auth.customer_id is None
                or context.auth.role is not Role.CUSTOMER
            ):
                permission = ToolPermission.DENIED_AUTH_REQUIRED
                result = ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name=spec.name.value,
                    status=ToolResultStatus.ERROR,
                    error=make_error(ToolErrorCode.AUTH_REQUIRED),
                )
            else:
                parsed: DomainModel | None = None
                payload = _json_payload(arguments)
                if payload is not None:
                    try:
                        parsed = spec.input_model.model_validate_json(payload)
                        llm_supplied_args = parsed.model_dump(mode="json", exclude_unset=True)
                    except (ValidationError, JSONDecodeError) as exc:
                        rejected_arg_fields, rejected_arg_paths = _rejected_arguments(exc)
                if parsed is None:
                    result = ToolResult(
                        tool_call_id=tool_call_id,
                        tool_name=spec.name.value,
                        status=ToolResultStatus.ERROR,
                        error=make_error(
                            ToolErrorCode.INVALID_ARGUMENTS, fields=rejected_arg_fields
                        ),
                    )
                else:
                    if context.guard is not None:
                        guard_reason = context.guard.admit(
                            agent=agent,
                            spec=spec,
                            arguments=parsed,
                        )
                    if guard_reason is not None:
                        permission = ToolPermission.DENIED_BY_RUN_GUARD
                        result = ToolResult(
                            tool_call_id=tool_call_id,
                            tool_name=spec.name.value,
                            status=ToolResultStatus.ERROR,
                            error=make_error(ToolErrorCode.CALL_NOT_PERMITTED),
                        )
                    else:
                        handler_invoked = True
                        trusted_inputs = spec.trusted_inputs
                        output: DomainModel
                        try:
                            output = await spec.handler(context, parsed)
                        except asyncio.CancelledError as exc:
                            cancelled = exc
                            error_type = type(exc).__name__
                            mapped = make_error(ToolErrorCode.INTERNAL_ERROR)
                            result = ToolResult(
                                tool_call_id=tool_call_id,
                                tool_name=spec.name.value,
                                status=ToolResultStatus.ERROR,
                                error=mapped,
                            )
                        except Exception as exc:
                            error_type = type(exc).__name__
                            mapped = map_exception(exc, tool_class=spec.tool_class)
                            result = ToolResult(
                                tool_call_id=tool_call_id,
                                tool_name=spec.name.value,
                                status=ToolResultStatus.ERROR,
                                error=mapped,
                            )
                        else:
                            if type(output) is not spec.output_model:
                                error_type = "OutputTypeMismatchError"
                                result = ToolResult(
                                    tool_call_id=tool_call_id,
                                    tool_name=spec.name.value,
                                    status=ToolResultStatus.ERROR,
                                    error=make_error(ToolErrorCode.INTERNAL_ERROR),
                                )
                            else:
                                metadata = collect_result_metadata(
                                    output, spec.result_metadata_fields
                                )
                                result = ToolResult(
                                    tool_call_id=tool_call_id,
                                    tool_name=spec.name.value,
                                    status=ToolResultStatus.OK,
                                    output=output,
                                )
        finally:
            completed = datetime.now(UTC)
            duration_ms = max(0, int((completed - started).total_seconds() * 1000))
            call_record = ToolCallRecord(
                tool_call_id=tool_call_id,
                provider_tool_call_id=provider_tool_call_id,
                trace_id=context.trace_id,
                case_id=context.case_id,
                sequence=sequence,
                agent_name=agent,
                tool_name=recorded_name,
                tool_class=spec.tool_class if spec is not None else None,
                side_effect=spec.side_effect if spec is not None else None,
                permission=permission,
                handler_invoked=handler_invoked,
                guard_reason=guard_reason,
                llm_supplied_args=llm_supplied_args,
                rejected_arg_fields=rejected_arg_fields,
                rejected_arg_paths=rejected_arg_paths,
                trusted_injected_args=trusted_inputs,
                status=(
                    ToolCallStatus.OK
                    if result.status is ToolResultStatus.OK
                    else ToolCallStatus.ERROR
                ),
                error_code=(result.error.code if result.error is not None else None),
                error_type=error_type,
                result_metadata=metadata,
                started_at=started,
                completed_at=completed,
                duration_ms=duration_ms,
            )
            context.recorder.record(call_record)
            _observe_tool_call(tool_span, call_record, spec)
        if cancelled is not None:
            raise cancelled
        return result


def _observe_tool_call(
    tool_span: Span, call_record: ToolCallRecord, spec: ToolSpec[Any, Any] | None
) -> None:
    declared = tuple(spec.input_model.model_fields) if spec is not None else ()
    record_telemetry(
        tool_span,
        lambda: telemetry_records.tool_call_attributes(call_record, declared_fields=declared),
    )
    if call_record.error_code is not None and telemetry_records.is_operational_tool_error(
        call_record.error_code
    ):
        mark_error(tool_span, call_record.error_code.value)


def _bounded_tool_name(name: str) -> str:
    """Fit a (possibly model-controlled) tool name into the audit field.

    Over-long names keep a readable prefix plus a digest of the full name, so distinct
    probes stay distinguishable without storing an unbounded string.
    """
    if len(name) <= TOOL_NAME_MAX_LENGTH:
        return name
    digest = hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return f"{name[: TOOL_NAME_MAX_LENGTH - len(digest) - 1]}~{digest}"


def _json_payload(arguments: str | Mapping[str, object]) -> str | None:
    if not isinstance(arguments, Mapping):
        return arguments
    try:
        return json.dumps(arguments)
    except (TypeError, ValueError, RecursionError):
        return None


def _rejected_arguments(exc: Exception) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Top-level field names (model-facing) and dotted paths (audit) of rejected args."""
    if not isinstance(exc, ValidationError):
        return (), ()
    fields: list[str] = []
    paths: list[str] = []
    for issue in exc.errors():
        location = issue.get("loc")
        if not location:
            continue
        first = str(location[0])
        if first not in fields:
            fields.append(first)
        path = ".".join(str(part) for part in location if not isinstance(part, int))
        if path not in paths:
            paths.append(path)
    return tuple(fields), tuple(paths)
