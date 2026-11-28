"""Central tool registry and invocation wrapper."""

import asyncio
import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from json import JSONDecodeError
from typing import Any

from pydantic import ValidationError

from support_ops.domain.models import DomainModel
from support_ops.tools.context import ToolExecutionContext
from support_ops.tools.errors import ToolErrorCode, make_error, map_exception
from support_ops.tools.recorder import (
    MetadataValue,
    ToolCallRecord,
    ToolCallStatus,
    ToolPermission,
    collect_result_metadata,
)
from support_ops.tools.results import ToolResult, ToolResultStatus
from support_ops.tools.spec import AgentName, AuthRequirement, ToolSpec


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
        started = datetime.now(UTC)
        tool_call_id = f"TC-{uuid.uuid4().hex}"
        sequence = context.next_sequence()
        spec: ToolSpec[Any, Any] | None = None
        permission = ToolPermission.ALLOWED
        llm_supplied_args: dict[str, object] | None = None
        rejected_arg_fields: tuple[str, ...] = ()
        trusted_inputs: tuple[Any, ...] = ()
        result = ToolResult(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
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
                    tool_name=tool_name,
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
                or context.auth.role.value != AuthRequirement.CUSTOMER.value
            ):
                permission = ToolPermission.DENIED_AUTH_REQUIRED
                result = ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name=spec.name.value,
                    status=ToolResultStatus.ERROR,
                    error=make_error(ToolErrorCode.AUTH_REQUIRED),
                )
            else:
                payload = json.dumps(arguments) if isinstance(arguments, Mapping) else arguments
                try:
                    parsed = spec.input_model.model_validate_json(payload)
                    llm_supplied_args = parsed.model_dump(mode="json", exclude_unset=True)
                except (ValidationError, JSONDecodeError) as exc:
                    rejected_arg_fields = _rejected_fields(exc)
                    result = ToolResult(
                        tool_call_id=tool_call_id,
                        tool_name=spec.name.value,
                        status=ToolResultStatus.ERROR,
                        error=make_error(
                            ToolErrorCode.INVALID_ARGUMENTS, fields=rejected_arg_fields
                        ),
                    )
                else:
                    trusted_inputs = spec.trusted_inputs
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
            context.recorder.record(
                ToolCallRecord(
                    tool_call_id=tool_call_id,
                    provider_tool_call_id=provider_tool_call_id,
                    trace_id=context.trace_id,
                    case_id=context.case_id,
                    sequence=sequence,
                    agent_name=agent,
                    tool_name=tool_name,
                    tool_class=spec.tool_class if spec is not None else None,
                    side_effect=spec.side_effect if spec is not None else None,
                    permission=permission,
                    guard_reason=guard_reason,
                    llm_supplied_args=llm_supplied_args,
                    rejected_arg_fields=rejected_arg_fields,
                    trusted_injected_args=tuple(trusted_inputs),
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
            )
        if cancelled is not None:
            raise cancelled
        return result


def _rejected_fields(exc: Exception) -> tuple[str, ...]:
    if not isinstance(exc, ValidationError):
        return ()
    fields: list[str] = []
    for issue in exc.errors():
        location = issue.get("loc")
        if not location:
            continue
        first = str(location[0])
        if first not in fields:
            fields.append(first)
    return tuple(fields)
