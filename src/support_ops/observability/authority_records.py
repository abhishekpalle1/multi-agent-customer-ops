"""Pure mappers from authoritative authorization/execution/provider results to telemetry.

Kept apart from ``records`` so the services can import it without reaching
``support_ops.tools`` (which imports the services). Only closed enum values and booleans
are mapped: never action/case/approval IDs, amounts, provider references or idempotency
keys. ``ProviderDiagnostic`` is a closed repository-owned StrEnum, so it is exported.
"""

from typing import TYPE_CHECKING, Final

from support_ops.domain.actions import AuthorizationOutcome, ExecutionOutcome
from support_ops.domain.enums import ActionStatus
from support_ops.domain.execution import ProviderOutcome
from support_ops.observability.attributes import Attr
from support_ops.observability.tracing import Attributes

if TYPE_CHECKING:
    from support_ops.domain.actions import AuthorizationResult, ExecutionResult, ProposedAction
    from support_ops.providers.contracts import ProviderResult


# --- deterministic authority -------------------------------------------------------------
# DENY / REQUIRES_APPROVAL, failed and not-executable executions, and provider rejections
# are business outcomes (UNSET). Only an indeterminate provider outcome is operational.

# Statuses that show a previous execute already started this action.
EXECUTION_ALREADY_STARTED: Final = frozenset(
    {ActionStatus.EXECUTING, ActionStatus.SUCCEEDED, ActionStatus.FAILED, ActionStatus.UNKNOWN}
)


def authorization_attributes(
    proposal: "ProposedAction", result: "AuthorizationResult"
) -> Attributes:
    """Closed view of one authorization: decision and primary reason code, no IDs/amounts."""
    return {
        Attr.ACTION_TYPE: proposal.action_type.value,
        Attr.AUTHORIZATION_DECISION: result.decision.value,
        Attr.AUTHORIZATION_REASON: result.reason_codes[0].value,
        Attr.AUTHORIZATION_REPLAYED: result.outcome is AuthorizationOutcome.DUPLICATE_EXISTING,
    }


def execution_attributes(result: "ExecutionResult") -> Attributes:
    """Closed view of one execution; never the provider reference, refund or action ID."""
    return {
        Attr.EXECUTION_STATUS: result.outcome.value,
        Attr.ACTION_STATUS: result.action_status.value,
        Attr.EXECUTION_REPLAYED: (
            result.outcome is ExecutionOutcome.NOT_EXECUTABLE
            and result.action_status in EXECUTION_ALREADY_STARTED
        ),
        Attr.PROVIDER_OPERATION: (
            result.provider_operation.value if result.provider_operation is not None else None
        ),
    }


def provider_attributes(result: "ProviderResult") -> Attributes:
    """Closed view of one provider result. ``ProviderDiagnostic`` is a closed repository
    StrEnum; provider references, idempotency keys and amounts are never mapped."""
    return {
        Attr.PROVIDER_OPERATION: result.operation.value,
        Attr.PROVIDER_OUTCOME: result.outcome.value,
        Attr.PROVIDER_DIAGNOSTIC: (
            result.diagnostic.value if result.diagnostic is not None else None
        ),
    }


def is_operational_provider_outcome(result: "ProviderResult") -> bool:
    return result.outcome is ProviderOutcome.INDETERMINATE
