"""Outcome persistence shared by execution and reconciliation.

Called inside a transaction with the action row already locked. These functions are the
only code that writes refund ledger rows, maintained balances, return/replacement rows, or
replacement reservation releases, so execution and reconciliation cannot diverge:

- committed: ledger + balances (refund/cancellation), return row with label, or replacement
  row (its inventory reservation is consumed), then ``succeeded``;
- confirmed not committed: replacement reservation released, then ``failed``;
- indeterminate: nothing but ``unknown`` (a replacement reservation stays held).
"""

from collections import Counter
from datetime import datetime

from sqlalchemy.orm import Session

from support_ops.db.repositories import actions as actions_repo
from support_ops.db.repositories import facts as facts_repo
from support_ops.db.repositories import fulfillment as fulfillment_repo
from support_ops.db.repositories import ledger as ledger_repo
from support_ops.db.repositories.audit import append_audit, append_outbox
from support_ops.domain.actions import StoredActionPlan, TrustedActionFacts
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    ExecutionFailureCode,
    OrderStatus,
    ProviderDiagnostic,
)
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.events import AuditEventType
from support_ops.domain.execution import MONEY_MOVING_ACTIONS, apply_refund
from support_ops.domain.money import ZERO
from support_ops.domain.state_machine import ensure_action_transition
from support_ops.services.events import Actor, action_audit, money, status_outbox
from support_ops.services.ids import ActionIds


def reserved_quantities(plan: StoredActionPlan, facts: TrustedActionFacts) -> dict[str, int]:
    """Inventory units a replacement reserves, keyed by product ID."""
    counts: Counter[str] = Counter()
    for line in plan.lines:
        order_line = facts.order.line(line.order_item_id)
        if order_line is None:
            raise DomainInvariantError("A replacement line is not part of its order.")
        counts[order_line.product_id] += line.quantity
    return dict(counts)


def persist_committed(
    session: Session,
    plan: StoredActionPlan,
    *,
    reference: str,
    now: datetime,
    actor: Actor,
    event: AuditEventType,
) -> str | None:
    """Record a verified committed provider operation exactly once. Returns the refund ID
    for money-moving actions. ``refunds.action_id`` is UNIQUE, so a second ledger row for
    the same action is impossible even if this were reached twice."""
    ensure_action_transition(plan.status, ActionStatus.SUCCEEDED)
    facts_repo.lock_order(session, plan.order_id)
    facts = facts_repo.load_trusted_facts(
        session, actor_customer_id=plan.customer_id, order_id=plan.order_id, lock=True
    )
    ids = ActionIds.for_action(plan.action_id)
    refund_id = None
    if plan.action_type in MONEY_MOVING_ACTIONS:
        if plan.amount is None or plan.currency is None:
            raise DomainInvariantError("A money-moving action has no authorized amount.")
        shipping = plan.shipping_amount or ZERO
        lines_total = sum((line.amount or ZERO for line in plan.lines), start=ZERO)
        if lines_total + shipping != plan.amount:
            raise DomainInvariantError("Stored line amounts do not add up to the action amount.")
        applied = apply_refund(facts.order, facts.payment, plan.lines, shipping)
        refund_id = ids.refund_id
        ledger_repo.insert_refund(
            session,
            refund_id=refund_id,
            order_id=plan.order_id,
            payment_id=facts.payment.payment_id,
            action_id=plan.action_id,
            amount=plan.amount,
            shipping_amount=shipping,
            refunded_at=now,
            lines=plan.lines,
        )
        ledger_repo.write_balances(
            session, applied, changed_items={line.order_item_id for line in plan.lines}
        )
        if plan.action_type is ActionType.CANCELLATION:
            ledger_repo.set_order_status(session, plan.order_id, OrderStatus.CANCELLED)
    elif plan.action_type is ActionType.RETURN:
        fulfillment_repo.insert_return(
            session,
            return_id=ids.return_id,
            order_id=plan.order_id,
            case_id=plan.case_id,
            action_id=plan.action_id,
            reason=plan.reason,
            label_code=reference,
            label_created_at=now,
            lines=plan.lines,
        )
    else:
        fulfillment_repo.insert_replacement(
            session,
            replacement_id=ids.replacement_id,
            order_id=plan.order_id,
            action_id=plan.action_id,
            lines=plan.lines,
        )

    actions_repo.update_action(
        session,
        plan.action_id,
        {
            "status": ActionStatus.SUCCEEDED,
            "completed_at": now,
            "provider_reference": reference,
        },
    )
    append_audit(
        session,
        action_audit(
            event,
            at=now,
            actor=actor,
            action_id=plan.action_id,
            case_id=plan.case_id,
            details={
                "status": ActionStatus.SUCCEEDED.value,
                "provider_operation": plan.provider_operation.value
                if plan.provider_operation
                else None,
                "provider_reference": reference,
                "refund_id": refund_id,
                "amount": money(plan.amount),
            },
        ),
    )
    append_outbox(session, status_outbox(ActionStatus.SUCCEEDED, at=now, plan=plan))
    return refund_id


def persist_not_committed(
    session: Session,
    plan: StoredActionPlan,
    *,
    failure_code: ExecutionFailureCode,
    diagnostic: ProviderDiagnostic | None,
    now: datetime,
    actor: Actor,
    event: AuditEventType,
) -> None:
    """Record a confirmed non-commit. A replacement's reservation (taken when execution
    started) is released in the same transaction."""
    ensure_action_transition(plan.status, ActionStatus.FAILED)
    if plan.action_type is ActionType.REPLACEMENT:
        facts_repo.lock_order(session, plan.order_id)
        facts = facts_repo.load_trusted_facts(
            session, actor_customer_id=plan.customer_id, order_id=plan.order_id, lock=True
        )
        fulfillment_repo.release_inventory(session, reserved_quantities(plan, facts))
    actions_repo.update_action(
        session,
        plan.action_id,
        {
            "status": ActionStatus.FAILED,
            "completed_at": now,
            "failure_code": failure_code,
            "provider_diagnostic": diagnostic,
        },
    )
    append_audit(
        session,
        action_audit(
            event,
            at=now,
            actor=actor,
            action_id=plan.action_id,
            case_id=plan.case_id,
            details={
                "status": ActionStatus.FAILED.value,
                "failure_code": failure_code.value,
                "provider_diagnostic": diagnostic.value if diagnostic else None,
                "provider_called": True,
            },
        ),
    )
    append_outbox(session, status_outbox(ActionStatus.FAILED, at=now, plan=plan))


def persist_indeterminate(
    session: Session,
    plan: StoredActionPlan,
    *,
    diagnostic: ProviderDiagnostic,
    now: datetime,
    actor: Actor,
    event: AuditEventType,
) -> None:
    """``executing -> unknown``. No ledger row and no blind retry; any replacement
    reservation stays held until reconciliation resolves the operation."""
    ensure_action_transition(plan.status, ActionStatus.UNKNOWN)
    actions_repo.update_action(
        session,
        plan.action_id,
        {"status": ActionStatus.UNKNOWN, "provider_diagnostic": diagnostic},
    )
    append_audit(
        session,
        action_audit(
            event,
            at=now,
            actor=actor,
            action_id=plan.action_id,
            case_id=plan.case_id,
            details={
                "status": ActionStatus.UNKNOWN.value,
                "provider_diagnostic": diagnostic.value,
                "provider_operation": plan.provider_operation.value
                if plan.provider_operation
                else None,
                "reconciliation_required": True,
            },
        ),
    )
    append_outbox(session, status_outbox(ActionStatus.UNKNOWN, at=now, plan=plan))
