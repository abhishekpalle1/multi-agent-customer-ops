"""L6: authority mappers export closed values only, never IDs, references or amounts."""

from decimal import Decimal

import pytest

from support_ops.domain.actions import ExecutionOutcome, ExecutionResult
from support_ops.domain.enums import ActionStatus, ProviderDiagnostic, ProviderOperation
from support_ops.domain.execution import ProviderOutcome
from support_ops.observability.attributes import Attr
from support_ops.observability.authority_records import (
    execution_attributes,
    is_operational_provider_outcome,
    provider_attributes,
)
from support_ops.providers.contracts import ProviderResult

_KEY = "a" * 64


@pytest.mark.parametrize(
    ("status", "replayed"),
    [
        (ActionStatus.SUCCEEDED, True),
        (ActionStatus.FAILED, True),
        (ActionStatus.AWAITING_APPROVAL, False),
        (ActionStatus.DENIED, False),
    ],
)
def test_not_executable_is_a_replay_only_after_execution_started(
    status: ActionStatus, replayed: bool
) -> None:
    result = ExecutionResult(
        action_id="ACT-SENTINEL-1",
        outcome=ExecutionOutcome.NOT_EXECUTABLE,
        action_status=status,
        provider_called=False,
        reconciliation_required=False,
    )
    attributes = execution_attributes(result)
    assert attributes[Attr.EXECUTION_REPLAYED] is replayed
    assert "ACT-SENTINEL-1" not in repr(attributes)


@pytest.mark.parametrize(
    ("outcome", "operational"),
    [
        (ProviderOutcome.COMMITTED, False),
        (ProviderOutcome.REJECTED_NOT_COMMITTED, False),
        (ProviderOutcome.INDETERMINATE, True),
    ],
)
def test_only_indeterminate_provider_outcome_is_operational(
    outcome: ProviderOutcome, operational: bool
) -> None:
    committed = outcome is ProviderOutcome.COMMITTED
    result = ProviderResult(
        operation=ProviderOperation.PAYMENT_REFUND,
        idempotency_key=_KEY,
        outcome=outcome,
        reference="REF-SENTINEL-9" if committed else None,
        amount=Decimal("123.45") if committed else None,
        diagnostic=None if committed else ProviderDiagnostic.TIMEOUT,
    )
    assert is_operational_provider_outcome(result) is operational
    exported = repr(provider_attributes(result))
    assert _KEY not in exported
    assert "REF-SENTINEL-9" not in exported
    assert "123.45" not in exported
