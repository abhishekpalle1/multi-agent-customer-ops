"""``ReconciliationService``: resolves ``unknown`` actions by provider lookup only.

It never sends a new provider request for an action, so it cannot cause a duplicate
financial operation. Each call is idempotent:

- lookup ``COMMITTED`` (verified against the stored operation, amount, and currency)
  -> ``succeeded``, writing the ledger exactly once (shared with execution);
- lookup ``NOT_COMMITTED`` (authoritative; the provider fences the key)
  -> ``failed`` (``provider_not_committed``), releasing any replacement reservation;
- anything else -> stays ``unknown`` and the attempt is counted.

``mark_stale_executing_unknown`` covers a crash between T1 and T2 of execution: an action
stuck in ``executing`` past a lease moves to ``unknown`` (never directly to ``failed``).
"""

from datetime import timedelta

from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import actions as actions_repo
from support_ops.db.repositories.audit import append_audit
from support_ops.domain.actions import (
    ReconciliationOutcome,
    ReconciliationResult,
    StoredActionPlan,
)
from support_ops.domain.enums import (
    ActionStatus,
    ExecutionFailureCode,
    ProviderDiagnostic,
    ProviderOperation,
)
from support_ops.domain.events import AuditEventType
from support_ops.domain.execution import LookupOutcome
from support_ops.providers.contracts import ProviderLookupResult, Providers
from support_ops.services.clock import Clock
from support_ops.services.errors import ActionNotFoundError
from support_ops.services.events import SYSTEM_ACTOR, action_audit
from support_ops.services.outcomes import (
    persist_committed,
    persist_indeterminate,
    persist_not_committed,
)


class ReconciliationService:
    def __init__(
        self, session_factory: sessionmaker[Session], *, clock: Clock, providers: Providers
    ) -> None:
        self._session_factory = session_factory
        self._clock = clock
        self._providers = providers

    def reconcile(self, action_id: str) -> ReconciliationResult:
        with self._session_factory.begin() as session:
            plan = actions_repo.load_plan(session, action_id, lock=False)
        if plan is None:
            raise ActionNotFoundError(action_id)
        if plan.status is not ActionStatus.UNKNOWN or plan.provider_operation is None:
            return _result(plan, ReconciliationOutcome.NOT_APPLICABLE)

        lookup = self._lookup(plan, plan.provider_operation)
        now = self._clock.now()
        with self._session_factory.begin() as session:
            current = actions_repo.load_plan(session, action_id, lock=True)
            if current is None or current.status is not ActionStatus.UNKNOWN:
                if current is None:  # pragma: no cover - actions are never deleted
                    raise ActionNotFoundError(action_id)
                return _result(current, ReconciliationOutcome.NOT_APPLICABLE)
            attempts = current.reconciliation_attempts + 1
            actions_repo.update_action(
                session,
                action_id,
                {"reconciliation_attempts": attempts, "last_reconciled_at": now},
            )
            refund_id = None
            if lookup.outcome is LookupOutcome.COMMITTED and lookup.reference is not None:
                refund_id = persist_committed(
                    session,
                    current,
                    reference=lookup.reference,
                    now=now,
                    actor=SYSTEM_ACTOR,
                    event=AuditEventType.RECONCILIATION_SUCCEEDED,
                )
                outcome, status = ReconciliationOutcome.RESOLVED_SUCCEEDED, ActionStatus.SUCCEEDED
            elif lookup.outcome is LookupOutcome.NOT_COMMITTED:
                persist_not_committed(
                    session,
                    current,
                    failure_code=ExecutionFailureCode.PROVIDER_NOT_COMMITTED,
                    diagnostic=current.provider_diagnostic,
                    now=now,
                    actor=SYSTEM_ACTOR,
                    event=AuditEventType.RECONCILIATION_FAILED,
                )
                outcome, status = ReconciliationOutcome.RESOLVED_FAILED, ActionStatus.FAILED
            else:
                append_audit(
                    session,
                    action_audit(
                        AuditEventType.RECONCILIATION_STILL_UNKNOWN,
                        at=now,
                        actor=SYSTEM_ACTOR,
                        action_id=action_id,
                        case_id=current.case_id,
                        details={"attempts": attempts, "status": ActionStatus.UNKNOWN.value},
                    ),
                )
                outcome, status = ReconciliationOutcome.STILL_UNKNOWN, ActionStatus.UNKNOWN
        return ReconciliationResult(
            action_id=action_id,
            outcome=outcome,
            action_status=status,
            reconciliation_attempts=attempts,
            provider_reference=lookup.reference if status is ActionStatus.SUCCEEDED else None,
            failure_code=(
                ExecutionFailureCode.PROVIDER_NOT_COMMITTED
                if status is ActionStatus.FAILED
                else None
            ),
            refund_id=refund_id,
        )

    def mark_stale_executing_unknown(
        self, action_id: str, *, lease: timedelta
    ) -> ReconciliationResult:
        now = self._clock.now()
        with self._session_factory.begin() as session:
            plan = actions_repo.load_plan(session, action_id, lock=True)
            if plan is None:
                raise ActionNotFoundError(action_id)
            started = plan.execution_started_at
            if (
                plan.status is not ActionStatus.EXECUTING
                or started is None
                or (now - started < lease)
            ):
                return _result(plan, ReconciliationOutcome.NOT_APPLICABLE)
            persist_indeterminate(
                session,
                plan,
                diagnostic=ProviderDiagnostic.STALE_EXECUTION,
                now=now,
                actor=SYSTEM_ACTOR,
                event=AuditEventType.EXECUTION_MARKED_STALE_UNKNOWN,
            )
        return ReconciliationResult(
            action_id=action_id,
            outcome=ReconciliationOutcome.MARKED_UNKNOWN,
            action_status=ActionStatus.UNKNOWN,
            reconciliation_attempts=plan.reconciliation_attempts,
        )

    def _lookup(self, plan: StoredActionPlan, operation: ProviderOperation) -> ProviderLookupResult:
        indeterminate = ProviderLookupResult(
            operation=operation,
            idempotency_key=plan.idempotency_key,
            outcome=LookupOutcome.INDETERMINATE,
        )
        try:
            lookup = self._providers.for_operation(operation).lookup(plan.idempotency_key)
        except Exception:  # an unexpected lookup failure resolves nothing
            return indeterminate
        return lookup if lookup_matches(lookup, plan, operation) else indeterminate


def lookup_matches(
    lookup: ProviderLookupResult, plan: StoredActionPlan, operation: ProviderOperation
) -> bool:
    """A lookup is usable only for this exact operation; a committed payment must match the
    authorized amount and currency."""
    if lookup.idempotency_key != plan.idempotency_key or lookup.operation is not operation:
        return False
    if lookup.outcome is LookupOutcome.COMMITTED and operation is ProviderOperation.PAYMENT_REFUND:
        return lookup.amount == plan.amount and lookup.currency is plan.currency
    return True


def _result(plan: StoredActionPlan, outcome: ReconciliationOutcome) -> ReconciliationResult:
    return ReconciliationResult(
        action_id=plan.action_id,
        outcome=outcome,
        action_status=plan.status,
        reconciliation_attempts=plan.reconciliation_attempts,
        provider_reference=plan.provider_reference,
        failure_code=plan.failure_code,
    )
