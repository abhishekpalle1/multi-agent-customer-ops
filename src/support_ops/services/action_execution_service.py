"""``ActionExecutionService``: the only component that executes actions.

Transaction design (no database transaction is held open across a provider call):

- **T1**: lock the action (must be ``authorized``) and its order; refuse if another action
  on the order is ``executing``/``unknown``; revalidate current trusted facts against the
  exact stored calculation (any difference fails closed with ``PRECONDITION_FAILED`` and
  zero provider calls); reserve replacement inventory; ``authorized -> executing`` with the
  provider operation recorded; commit. A database failure here rolls everything back,
  including the reservation, before any provider call.
- **Provider call** with the action's stable idempotency key. Certainty is explicit:
  any exception or contradictory result is treated as ``INDETERMINATE``.
- **T2**: lock the action again; if still ``executing``, persist the outcome (ledger and
  balances / return / replacement -> ``succeeded``; confirmed non-commit -> ``failed``;
  indeterminate -> ``unknown``); commit.
- **T3** (only if T2 fails): best effort ``executing -> unknown`` so reconciliation can
  resolve it. If even T3 fails, the action stays ``executing`` until
  ``ReconciliationService.mark_stale_executing_unknown`` moves it to ``unknown``.
"""

from datetime import datetime

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import actions as actions_repo
from support_ops.db.repositories import facts as facts_repo
from support_ops.db.repositories import fulfillment as fulfillment_repo
from support_ops.db.repositories.audit import append_audit, append_outbox
from support_ops.domain.actions import (
    ExecutionOutcome,
    ExecutionResult,
    StoredActionPlan,
    TrustedActionFacts,
)
from support_ops.domain.authorization import AUTHORIZATION_POLICY, AuthorizationPolicy
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    ExecutionFailureCode,
    ProviderDiagnostic,
    ProviderOperation,
    Role,
)
from support_ops.domain.errors import DomainError
from support_ops.domain.events import AuditEventType
from support_ops.domain.execution import (
    PROVIDER_OPERATION_FOR,
    ProviderOutcome,
    Revalidation,
    revalidate_for_execution,
)
from support_ops.domain.models import AuthContext
from support_ops.domain.state_machine import ensure_action_transition
from support_ops.observability import authority_records as authority_telemetry
from support_ops.observability.attributes import SpanKindLabel, SpanName
from support_ops.observability.tracing import SpanKind, mark_error, record, span
from support_ops.providers.contracts import (
    PaymentRefundRequest,
    ProviderItem,
    ProviderRequest,
    ProviderResult,
    Providers,
    ReplacementShipmentRequest,
    ReturnLabelRequest,
    operation_of,
)
from support_ops.services.clock import Clock
from support_ops.services.errors import ActionNotFoundError
from support_ops.services.events import Actor, action_audit, actor_of, status_outbox
from support_ops.services.ids import ActionIds
from support_ops.services.outcomes import (
    persist_committed,
    persist_indeterminate,
    persist_not_committed,
    reserved_quantities,
)

IN_FLIGHT_INDEX = "uq_actions_order_id_in_flight"


class _BlockedInFlightError(Exception):
    pass


class ActionExecutionService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        clock: Clock,
        providers: Providers,
        policy: AuthorizationPolicy = AUTHORIZATION_POLICY,
    ) -> None:
        self._session_factory = session_factory
        self._clock = clock
        self._providers = providers
        self._policy = policy

    def execute(self, auth: AuthContext, action_id: str) -> ExecutionResult:
        """Execute a stored, authorized action. Accepts only the ``action_id``: amount,
        customer, order, and items are always loaded from the stored action."""
        with span(SpanName.EXECUTE, SpanKindLabel.CHAIN) as execute_span:
            result = self._execute(auth, action_id)
            record(execute_span, lambda: authority_telemetry.execution_attributes(result))
        return result

    def _execute(self, auth: AuthContext, action_id: str) -> ExecutionResult:
        actor = actor_of(auth)
        try:
            started = self._start(auth, action_id, actor)
        except _BlockedInFlightError:
            return self._current(action_id, ExecutionOutcome.BLOCKED_IN_FLIGHT)
        if isinstance(started, ExecutionResult):
            return started
        plan, request = started
        result = self._call_provider(request)
        return self._finish(plan, result, actor)

    # --- T1 ---------------------------------------------------------------------------

    def _start(
        self, auth: AuthContext, action_id: str, actor: Actor
    ) -> ExecutionResult | tuple[StoredActionPlan, ProviderRequest]:
        now = self._clock.now()
        try:
            with self._session_factory.begin() as session:
                plan = actions_repo.load_plan(session, action_id, lock=True)
                if plan is None or not _visible(auth, plan):
                    raise ActionNotFoundError(action_id)
                if plan.status is not ActionStatus.AUTHORIZED:
                    return _result(plan, ExecutionOutcome.NOT_EXECUTABLE, provider_called=False)
                facts_repo.lock_order(session, plan.order_id)
                if actions_repo.other_in_flight(
                    session, order_id=plan.order_id, action_id=plan.action_id
                ):
                    raise _BlockedInFlightError

                facts: TrustedActionFacts | None
                try:
                    facts = facts_repo.load_trusted_facts(
                        session,
                        actor_customer_id=plan.customer_id,
                        order_id=plan.order_id,
                        lock=True,
                    )
                except (DomainError, ValidationError):
                    facts, check = None, Revalidation(False, "trusted_facts_inconsistent")
                else:
                    check = revalidate_for_execution(plan, facts, policy=self._policy)
                if facts is None or not check.ok:
                    return self._fail_precondition(session, plan, check, now, actor)

                operation = PROVIDER_OPERATION_FOR[plan.action_type]
                request = _provider_request(plan, facts, operation)
                if plan.action_type is ActionType.REPLACEMENT:
                    fulfillment_repo.reserve_inventory(session, reserved_quantities(plan, facts))
                ensure_action_transition(ActionStatus.AUTHORIZED, ActionStatus.EXECUTING)
                actions_repo.update_action(
                    session,
                    plan.action_id,
                    {
                        "status": ActionStatus.EXECUTING,
                        "execution_started_at": now,
                        "provider_operation": operation,
                    },
                )
                append_audit(
                    session,
                    action_audit(
                        AuditEventType.EXECUTION_STARTED,
                        at=now,
                        actor=actor,
                        action_id=plan.action_id,
                        case_id=plan.case_id,
                        details={
                            "provider_operation": operation.value,
                            "idempotency_key": plan.idempotency_key,
                        },
                    ),
                )
                executing = plan.model_copy(
                    update={
                        "status": ActionStatus.EXECUTING,
                        "provider_operation": operation,
                        "execution_started_at": now,
                    }
                )
                return executing, request
        except IntegrityError as exc:
            if _violates(exc, IN_FLIGHT_INDEX):
                raise _BlockedInFlightError from None
            raise

    def _fail_precondition(
        self,
        session: Session,
        plan: StoredActionPlan,
        check: Revalidation,
        now: datetime,
        actor: Actor,
    ) -> ExecutionResult:
        ensure_action_transition(ActionStatus.AUTHORIZED, ActionStatus.EXECUTING)
        ensure_action_transition(ActionStatus.EXECUTING, ActionStatus.FAILED)
        actions_repo.update_action(
            session,
            plan.action_id,
            {
                "status": ActionStatus.FAILED,
                "execution_started_at": now,
                "completed_at": now,
                "failure_code": ExecutionFailureCode.PRECONDITION_FAILED,
            },
        )
        append_audit(
            session,
            action_audit(
                AuditEventType.EXECUTION_FAILED,
                at=now,
                actor=actor,
                action_id=plan.action_id,
                case_id=plan.case_id,
                details={
                    "status": ActionStatus.FAILED.value,
                    "failure_code": ExecutionFailureCode.PRECONDITION_FAILED.value,
                    "precondition": check.detail,
                    "provider_called": False,
                },
            ),
        )
        append_outbox(session, status_outbox(ActionStatus.FAILED, at=now, plan=plan))
        return ExecutionResult(
            action_id=plan.action_id,
            outcome=ExecutionOutcome.FAILED,
            action_status=ActionStatus.FAILED,
            provider_called=False,
            failure_code=ExecutionFailureCode.PRECONDITION_FAILED,
            reconciliation_required=False,
        )

    # --- Provider ---------------------------------------------------------------------

    def _call_provider(self, request: ProviderRequest) -> ProviderResult:
        with span(SpanName.PROVIDER_CALL, SpanKindLabel.CHAIN, otel_kind=SpanKind.CLIENT) as call:
            result = self._verified_provider_result(request)
            record(call, lambda: authority_telemetry.provider_attributes(result))
            if authority_telemetry.is_operational_provider_outcome(result):
                mark_error(call, result.outcome.value)
        return result

    def _verified_provider_result(self, request: ProviderRequest) -> ProviderResult:
        try:
            result = self._providers.execute(request)
        except Exception:  # any unexpected failure is uncertain, never a confirmed failure
            return _indeterminate(request, ProviderDiagnostic.INDETERMINATE_ERROR)
        return verify_provider_result(result, request)

    # --- T2 / T3 ----------------------------------------------------------------------

    def _finish(
        self, plan: StoredActionPlan, result: ProviderResult, actor: Actor
    ) -> ExecutionResult:
        now = self._clock.now()
        try:
            with self._session_factory.begin() as session:
                current = actions_repo.load_plan(session, plan.action_id, lock=True)
                if current is None:  # pragma: no cover - actions are never deleted
                    raise ActionNotFoundError(plan.action_id)
                if current.status is not ActionStatus.EXECUTING:
                    return _result(current, _outcome_of(current.status), provider_called=True)
                refund_id = None
                if result.outcome is ProviderOutcome.COMMITTED and result.reference is not None:
                    refund_id = persist_committed(
                        session,
                        current,
                        reference=result.reference,
                        now=now,
                        actor=actor,
                        event=AuditEventType.EXECUTION_SUCCEEDED,
                    )
                    status = ActionStatus.SUCCEEDED
                elif result.outcome is ProviderOutcome.REJECTED_NOT_COMMITTED:
                    persist_not_committed(
                        session,
                        current,
                        failure_code=ExecutionFailureCode.PROVIDER_REJECTED,
                        diagnostic=result.diagnostic,
                        now=now,
                        actor=actor,
                        event=AuditEventType.EXECUTION_FAILED,
                    )
                    status = ActionStatus.FAILED
                else:
                    persist_indeterminate(
                        session,
                        current,
                        diagnostic=result.diagnostic or ProviderDiagnostic.INDETERMINATE_ERROR,
                        now=now,
                        actor=actor,
                        event=AuditEventType.EXECUTION_UNKNOWN,
                    )
                    status = ActionStatus.UNKNOWN
        except (SQLAlchemyError, DomainError, ValidationError):
            return self._mark_unknown_after_failure(plan, actor)
        return ExecutionResult(
            action_id=plan.action_id,
            outcome=_outcome_of(status),
            action_status=status,
            provider_called=True,
            provider_operation=plan.provider_operation,
            provider_reference=result.reference if status is ActionStatus.SUCCEEDED else None,
            provider_diagnostic=result.diagnostic,
            failure_code=(
                ExecutionFailureCode.PROVIDER_REJECTED if status is ActionStatus.FAILED else None
            ),
            refund_id=refund_id,
            reconciliation_required=status is ActionStatus.UNKNOWN,
        )

    def _mark_unknown_after_failure(self, plan: StoredActionPlan, actor: Actor) -> ExecutionResult:
        now = self._clock.now()
        try:
            with self._session_factory.begin() as session:
                current = actions_repo.load_plan(session, plan.action_id, lock=True)
                if current is not None and current.status is ActionStatus.EXECUTING:
                    persist_indeterminate(
                        session,
                        current,
                        diagnostic=ProviderDiagnostic.PERSISTENCE_FAILED,
                        now=now,
                        actor=actor,
                        event=AuditEventType.EXECUTION_UNKNOWN,
                    )
        except SQLAlchemyError:
            pass  # stays `executing`; stale-execution recovery moves it to `unknown`
        return self._current(plan.action_id, ExecutionOutcome.UNKNOWN, provider_called=True)

    def _current(
        self, action_id: str, outcome: ExecutionOutcome, *, provider_called: bool = False
    ) -> ExecutionResult:
        with self._session_factory.begin() as session:
            plan = actions_repo.load_plan(session, action_id, lock=False)
        if plan is None:  # pragma: no cover - actions are never deleted
            raise ActionNotFoundError(action_id)
        return _result(plan, outcome, provider_called=provider_called)


def verify_provider_result(result: ProviderResult, request: ProviderRequest) -> ProviderResult:
    """Accept a result only if it is about this exact operation; a committed payment must
    match the authorized amount and currency. Anything else is indeterminate."""
    if result.idempotency_key != request.idempotency_key or result.operation is not operation_of(
        request
    ):
        return _indeterminate(request, ProviderDiagnostic.RESULT_MISMATCH)
    if (
        result.outcome is ProviderOutcome.COMMITTED
        and isinstance(request, PaymentRefundRequest)
        and (result.amount != request.amount or result.currency is not request.currency)
    ):
        return _indeterminate(request, ProviderDiagnostic.RESULT_MISMATCH)
    return result


def _indeterminate(request: ProviderRequest, diagnostic: ProviderDiagnostic) -> ProviderResult:
    return ProviderResult(
        operation=operation_of(request),
        idempotency_key=request.idempotency_key,
        outcome=ProviderOutcome.INDETERMINATE,
        diagnostic=diagnostic,
    )


def _provider_request(
    plan: StoredActionPlan, facts: TrustedActionFacts, operation: ProviderOperation
) -> ProviderRequest:
    ids = ActionIds.for_action(plan.action_id)
    items = tuple(
        ProviderItem(order_item_id=line.order_item_id, quantity=line.quantity)
        for line in plan.lines
    )
    if operation is ProviderOperation.PAYMENT_REFUND:
        if plan.amount is None or plan.currency is None:
            raise DomainError("A money-moving action has no authorized amount.")
        return PaymentRefundRequest(
            idempotency_key=plan.idempotency_key,
            payment_id=facts.payment.payment_id,
            order_id=plan.order_id,
            amount=plan.amount,
            currency=plan.currency,
        )
    if operation is ProviderOperation.RETURN_LABEL:
        return ReturnLabelRequest(
            idempotency_key=plan.idempotency_key,
            return_id=ids.return_id,
            order_id=plan.order_id,
            items=items,
        )
    return ReplacementShipmentRequest(
        idempotency_key=plan.idempotency_key,
        replacement_id=ids.replacement_id,
        order_id=plan.order_id,
        items=items,
    )


def _visible(auth: AuthContext, plan: StoredActionPlan) -> bool:
    if auth.role is Role.SUPERVISOR:
        return True
    return auth.customer_id is not None and auth.customer_id == plan.customer_id


def _violates(exc: IntegrityError, constraint: str) -> bool:
    diag = getattr(exc.orig, "diag", None)
    return getattr(diag, "constraint_name", None) == constraint


def _outcome_of(status: ActionStatus) -> ExecutionOutcome:
    return {
        ActionStatus.SUCCEEDED: ExecutionOutcome.SUCCEEDED,
        ActionStatus.FAILED: ExecutionOutcome.FAILED,
        ActionStatus.UNKNOWN: ExecutionOutcome.UNKNOWN,
    }.get(status, ExecutionOutcome.NOT_EXECUTABLE)


def _result(
    plan: StoredActionPlan, outcome: ExecutionOutcome, *, provider_called: bool
) -> ExecutionResult:
    return ExecutionResult(
        action_id=plan.action_id,
        outcome=outcome,
        action_status=plan.status,
        provider_called=provider_called,
        provider_operation=plan.provider_operation,
        provider_reference=plan.provider_reference,
        provider_diagnostic=plan.provider_diagnostic,
        failure_code=plan.failure_code,
        reconciliation_required=plan.status is ActionStatus.UNKNOWN,
    )
