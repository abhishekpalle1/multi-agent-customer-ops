"""Pure mappers from authoritative application records to telemetry attributes.

Records stay authoritative; these functions only derive a privacy-restricted, closed
attribute view of them. No identifiers, amounts, arguments, results or text are mapped.
"""

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Final

from support_ops.observability.attributes import Attr
from support_ops.observability.redaction import safe_trace_id
from support_ops.observability.tracing import Attributes
from support_ops.tools.errors import ToolErrorCode
from support_ops.tools.recorder import ToolCallRecord, ToolCallStatus, ToolPermission
from support_ops.tools.spec import AgentName, ToolName, TrustedInput

if TYPE_CHECKING:
    from support_ops.agents.contracts import CustomerOperationResult, StageRecord

# --- status classification --------------------------------------------------------------
# Operational (infrastructure/runtime) failures mark ERROR; expected business, validation,
# permission and guard refusals stay UNSET. Every enum member is in exactly one set.
# Run codes and stage names are matched by their StrEnum values: importing
# ``agents.contracts`` here would create an import cycle through ``support_ops.tools``.
# A unit test asserts these sets exactly partition ``RunErrorCode``.

RUN_OPERATIONAL_ERRORS: Final = frozenset(
    {
        "model_unavailable",
        "model_timeout",
        "invalid_agent_output",
        "turn_limit_exceeded",
        "dependency_unavailable",
        "internal",
    }
)
RUN_EXPECTED_ERRORS: Final = frozenset(
    {
        "tool_budget_exhausted",
        "unverified_agent_output",
        "agent_contract_violation",
        "action_not_executed",
    }
)
TOOL_OPERATIONAL_ERRORS: Final = frozenset(
    {ToolErrorCode.UNAVAILABLE, ToolErrorCode.INTERNAL_ERROR}
)
TOOL_EXPECTED_ERRORS: Final = frozenset(
    {
        ToolErrorCode.UNKNOWN_TOOL,
        ToolErrorCode.PERMISSION_DENIED,
        ToolErrorCode.AUTH_REQUIRED,
        ToolErrorCode.INVALID_ARGUMENTS,
        ToolErrorCode.NOT_FOUND,
        ToolErrorCode.BUSINESS_RULE_VIOLATION,
        ToolErrorCode.CALL_NOT_PERMITTED,
    }
)

# Mirrors the RunToolGuard reason constants in agents/run_scope.py (asserted by a test).
KNOWN_GUARD_REASONS: Final = frozenset(
    {"route_forbids_propose", "write_limit_reached", "action_not_bound", "execute_limit_reached"}
)
OTHER_GUARD_REASON: Final = "other"

# ``StageName`` values per agent (asserted against ``StageName`` by a unit test).
AGENT_STAGES: Final[dict[AgentName, str]] = {
    AgentName.TRIAGE_AGENT: "triage",
    AgentName.ORDER_AGENT: "order",
    AgentName.POLICY_AGENT: "policy",
    AgentName.RESOLUTION_AGENT: "resolution",
    AgentName.ACTION_AGENT: "action",
}

_TOOL_NAMES: Final = frozenset(name.value for name in ToolName)
_TRUSTED_INPUT_NAMES: Final = frozenset(item.value for item in TrustedInput)
_PERMISSION_DENIALS: Final = frozenset(
    {
        ToolPermission.DENIED_UNKNOWN_TOOL,
        ToolPermission.DENIED_NOT_ALLOWLISTED,
        ToolPermission.DENIED_AUTH_REQUIRED,
    }
)
_EXCEPTION_NAME_RE: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,79}$")
_CANCELLED_ERROR_NAME: Final = "CancelledError"


class ToolDisposition:
    PERMISSION_DENIED: Final = "permission_denied"
    GUARD_DENIED: Final = "guard_denied"
    INVALID_ARGUMENTS: Final = "invalid_arguments"
    CANCELLED: Final = "cancelled"
    HANDLER_SUCCEEDED: Final = "handler_succeeded"
    HANDLER_FAILED: Final = "handler_failed"


def is_operational_run_error(code: str | None) -> bool:
    return code in RUN_OPERATIONAL_ERRORS


def is_operational_tool_error(code: ToolErrorCode | None) -> bool:
    return code in TOOL_OPERATIONAL_ERRORS


def safe_tool_name(name: str | None) -> str | None:
    """A registered tool name, or ``None`` for a model-invented (unknown) name."""
    return name if name in _TOOL_NAMES else None


def safe_exception_name(name: str | None) -> str | None:
    if name is None:
        return None
    return name if _EXCEPTION_NAME_RE.fullmatch(name) else "exception"


def guard_reason_code(reason: str | None) -> str | None:
    if reason is None:
        return None
    return reason if reason in KNOWN_GUARD_REASONS else OTHER_GUARD_REASON


def tool_disposition(record: ToolCallRecord) -> str:
    if record.permission in _PERMISSION_DENIALS:
        return ToolDisposition.PERMISSION_DENIED
    if record.permission is ToolPermission.DENIED_BY_RUN_GUARD:
        return ToolDisposition.GUARD_DENIED
    if not record.handler_invoked:
        return ToolDisposition.INVALID_ARGUMENTS
    if record.error_type == _CANCELLED_ERROR_NAME:
        return ToolDisposition.CANCELLED
    if record.status is ToolCallStatus.OK:
        return ToolDisposition.HANDLER_SUCCEEDED
    return ToolDisposition.HANDLER_FAILED


def tool_call_attributes(record: ToolCallRecord, *, declared_fields: Iterable[str]) -> Attributes:
    """Closed attribute view of one ``ToolCallRecord``.

    ``tool_call_id``, ``provider_tool_call_id``, ``trace_id``, ``case_id``, argument values,
    ``rejected_arg_paths`` and ``result_metadata`` are never mapped. Rejected argument names
    are kept only when declared by the tool or a trusted-input name; others are counted.
    """
    allowed = frozenset(declared_fields) | _TRUSTED_INPUT_NAMES
    known_rejected = tuple(name for name in record.rejected_arg_fields if name in allowed)
    stage = AGENT_STAGES.get(record.agent_name)
    return {
        Attr.TOOL_NAME: safe_tool_name(record.tool_name),
        Attr.TOOL_SEQUENCE: record.sequence,
        Attr.AGENT: record.agent_name.value,
        Attr.STAGE: stage,
        Attr.TOOL_CLASS: record.tool_class.value if record.tool_class is not None else None,
        Attr.TOOL_SIDE_EFFECT: (
            record.side_effect.value if record.side_effect is not None else None
        ),
        Attr.TOOL_PERMISSION: record.permission.value,
        Attr.TOOL_HANDLER_INVOKED: record.handler_invoked,
        Attr.TOOL_STATUS: record.status.value,
        Attr.TOOL_ERROR_CODE: record.error_code.value if record.error_code is not None else None,
        Attr.TOOL_GUARD_REASON: guard_reason_code(record.guard_reason),
        Attr.TOOL_EXCEPTION_TYPE: safe_exception_name(record.error_type),
        Attr.TOOL_DISPOSITION: tool_disposition(record),
        Attr.TOOL_REJECTED_ARG_FIELDS: known_rejected or None,
        Attr.TOOL_REJECTED_ARG_UNKNOWN_COUNT: (
            len(record.rejected_arg_fields) - len(known_rejected)
            if record.rejected_arg_fields
            else None
        ),
        Attr.TOOL_REJECTED_ARG_PATH_COUNT: len(record.rejected_arg_paths) or None,
        Attr.TOOL_TRUSTED_INJECTED_ARGS: (
            tuple(item.value for item in record.trusted_injected_args) or None
        ),
    }


def stage_attributes(record: "StageRecord") -> Attributes:
    """Closed attribute view of one ``StageRecord`` (agent or deterministic stage)."""
    return {
        Attr.STAGE: record.stage.value,
        Attr.AGENT: record.agent.value if record.agent is not None else None,
        Attr.STAGE_STATUS: record.status.value,
        Attr.STAGE_ERROR_CODE: (record.error_code.value if record.error_code is not None else None),
        Attr.STAGE_MODEL_CALLS: record.model_calls,
        Attr.STAGE_TOOL_CALLS: record.tool_calls,
        Attr.STAGE_BUDGET_REFUSALS: record.budget_refusals,
    }


def operation_attributes(result: "CustomerOperationResult") -> Attributes:
    """Closed attribute view of one ``CustomerOperationResult``.

    Only enums, counts and presence flags; never run/case/action/approval IDs, amounts,
    agent outputs or the customer-facing message. ``support.trace_id`` is exported only
    for repository-generated or synthetic evaluation forms.
    """
    action = result.action
    escalation = result.escalation
    return {
        Attr.TRACE_ID: safe_trace_id(result.trace_id),
        Attr.ROUTE: result.route.value,
        Attr.OUTCOME: result.outcome.value,
        Attr.ERROR_CODE: result.error_code.value if result.error_code is not None else None,
        Attr.AGENT_MODEL: result.agent_model,
        Attr.EXECUTION_ADMITTED: any(
            record.tool_name == ToolName.EXECUTE_ACTION.value and record.handler_invoked
            for record in result.tool_calls
        ),
        Attr.STAGE_COUNT: len(result.stages),
        Attr.TOOL_CALL_COUNT: len(result.tool_calls),
        Attr.MODEL_CALL_COUNT: sum(stage.model_calls for stage in result.stages),
        Attr.CITATION_COUNT: len(result.policy_citations),
        Attr.ORDER_PRESENT: result.agent_outputs.order is not None,
        Attr.ACTION_PRESENT: action is not None,
        Attr.APPROVAL_PRESENT: action is not None and action.approval_id is not None,
        Attr.ESCALATION_PRESENT: escalation is not None,
        Attr.ACTION_TYPE: (
            action.action_type.value if action is not None and action.action_type else None
        ),
        Attr.ACTION_STATUS: (
            action.action_status.value if action is not None and action.action_status else None
        ),
        Attr.ESCALATION_REASON: escalation.reason_code.value if escalation is not None else None,
    }
