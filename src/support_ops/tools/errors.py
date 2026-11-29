"""Tool-surface safe errors and exception mapping."""

from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy.exc import OperationalError

from support_ops.domain.errors import (
    PolicyEvaluationError,
    RefundCalculationError,
)
from support_ops.rag.embeddings import EmbeddingRateLimitedError, EmbeddingUnavailableError
from support_ops.rag.errors import PolicySectionNotFoundError
from support_ops.services.errors import (
    ActionNotFoundError,
    CaseNotFoundError,
    EscalationRejectedError,
    OrderNotFoundError,
)
from support_ops.tools.spec import ToolClass


class ToolErrorCode(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    PERMISSION_DENIED = "permission_denied"
    AUTH_REQUIRED = "auth_required"
    INVALID_ARGUMENTS = "invalid_arguments"
    NOT_FOUND = "not_found"
    BUSINESS_RULE_VIOLATION = "business_rule_violation"
    UNAVAILABLE = "unavailable"
    CALL_NOT_PERMITTED = "call_not_permitted"
    INTERNAL_ERROR = "internal_error"


_ERROR_MESSAGES = {
    ToolErrorCode.UNKNOWN_TOOL: "Tool is not available.",
    ToolErrorCode.PERMISSION_DENIED: "This agent is not allowed to call that tool.",
    ToolErrorCode.AUTH_REQUIRED: "Customer authentication is required for this tool.",
    ToolErrorCode.INVALID_ARGUMENTS: "Tool arguments are invalid.",
    ToolErrorCode.NOT_FOUND: "Requested resource was not found.",
    ToolErrorCode.BUSINESS_RULE_VIOLATION: "The request violates business rules.",
    ToolErrorCode.UNAVAILABLE: "A required backend dependency is temporarily unavailable.",
    ToolErrorCode.CALL_NOT_PERMITTED: (
        "This tool call is not permitted at this point of the operation."
    ),
    ToolErrorCode.INTERNAL_ERROR: "An internal tool error occurred.",
}


@dataclass(frozen=True, slots=True)
class ToolError:
    code: ToolErrorCode
    message: str
    retryable: bool
    fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.message) > 200:
            raise ValueError("ToolError.message must be at most 200 characters.")


def make_error(
    code: ToolErrorCode, *, retryable: bool = False, fields: tuple[str, ...] = ()
) -> ToolError:
    return ToolError(code=code, message=_ERROR_MESSAGES[code], retryable=retryable, fields=fields)


def map_exception(exc: Exception, *, tool_class: ToolClass) -> ToolError:
    """Classify a handler exception for the model.

    Only deterministic refusals become ``business_rule_violation``. An internal invariant
    breach (``DomainInvariantError``) or any unclassified error is ``internal_error``, so an
    infrastructure or data fault is never presented as a business decision.
    """
    if isinstance(
        exc,
        (
            ActionNotFoundError,
            OrderNotFoundError,
            CaseNotFoundError,
            PolicySectionNotFoundError,
        ),
    ):
        return make_error(ToolErrorCode.NOT_FOUND)
    if isinstance(
        exc,
        (
            RefundCalculationError,
            PolicyEvaluationError,
            EscalationRejectedError,
        ),
    ):
        return make_error(ToolErrorCode.BUSINESS_RULE_VIOLATION)
    if isinstance(exc, (EmbeddingRateLimitedError, EmbeddingUnavailableError, OperationalError)):
        retryable = tool_class is not ToolClass.MUTATE
        return make_error(ToolErrorCode.UNAVAILABLE, retryable=retryable)
    return make_error(ToolErrorCode.INTERNAL_ERROR)
