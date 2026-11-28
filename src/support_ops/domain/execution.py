"""Pure execution rules: provider-certainty mapping, exact revalidation, balance updates.

Provider certainty is explicit. A provider result is ``COMMITTED``, ``REJECTED_NOT_COMMITTED``
(the provider guarantees nothing was committed), or ``INDETERMINATE``. Nothing here infers
certainty from exception types or transport errors: anything that is not an explicit,
verified ``COMMITTED`` or ``REJECTED_NOT_COMMITTED`` result becomes ``unknown`` and must be
reconciled, never retried blindly.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from support_ops.domain.actions import (
    AuthorizedLine,
    PaymentFacts,
    ProposedAction,
    ProposedItem,
    StoredActionPlan,
    TrustedActionFacts,
    payment_status_for,
)
from support_ops.domain.authorization import (
    AUTHORIZATION_POLICY,
    AuthorizationPolicy,
    evaluate_authorization,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    ProviderOperation,
)
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.models import OrderFacts, OrderLineFacts
from support_ops.domain.money import ZERO


class ProviderOutcome(StrEnum):
    COMMITTED = "committed"
    REJECTED_NOT_COMMITTED = "rejected_not_committed"
    INDETERMINATE = "indeterminate"


class LookupOutcome(StrEnum):
    COMMITTED = "committed"
    NOT_COMMITTED = "not_committed"
    """Authoritative: the provider has no committed operation for the key and has fenced
    the key so a late request with it can never commit."""
    INDETERMINATE = "indeterminate"


STATUS_AFTER_PROVIDER: Final[Mapping[ProviderOutcome, ActionStatus]] = MappingProxyType(
    {
        ProviderOutcome.COMMITTED: ActionStatus.SUCCEEDED,
        ProviderOutcome.REJECTED_NOT_COMMITTED: ActionStatus.FAILED,
        ProviderOutcome.INDETERMINATE: ActionStatus.UNKNOWN,
    }
)

STATUS_AFTER_LOOKUP: Final[Mapping[LookupOutcome, ActionStatus]] = MappingProxyType(
    {
        LookupOutcome.COMMITTED: ActionStatus.SUCCEEDED,
        LookupOutcome.NOT_COMMITTED: ActionStatus.FAILED,
        LookupOutcome.INDETERMINATE: ActionStatus.UNKNOWN,
    }
)

PROVIDER_OPERATION_FOR: Final[Mapping[ActionType, ProviderOperation]] = MappingProxyType(
    {
        ActionType.REFUND: ProviderOperation.PAYMENT_REFUND,
        ActionType.CANCELLATION: ProviderOperation.PAYMENT_REFUND,
        ActionType.RETURN: ProviderOperation.RETURN_LABEL,
        ActionType.REPLACEMENT: ProviderOperation.REPLACEMENT_SHIPMENT,
    }
)

MONEY_MOVING_ACTIONS: Final = frozenset({ActionType.REFUND, ActionType.CANCELLATION})


def proposal_from_plan(plan: StoredActionPlan) -> ProposedAction:
    """Rebuild the canonical proposal of a stored action (no evidence fields)."""
    items = (
        ()
        if plan.action_type is ActionType.CANCELLATION
        else tuple(
            ProposedItem(order_item_id=line.order_item_id, quantity=line.quantity)
            for line in plan.lines
        )
    )
    return ProposedAction(
        action_type=plan.action_type, order_id=plan.order_id, reason=plan.reason, items=items
    )


@dataclass(frozen=True, slots=True)
class Revalidation:
    ok: bool
    detail: str


def revalidate_for_execution(
    plan: StoredActionPlan,
    facts: TrustedActionFacts,
    *,
    policy: AuthorizationPolicy = AUTHORIZATION_POLICY,
) -> Revalidation:
    """Re-run the authorization pipeline on current facts at the original decision instant
    and require the *exact* stored calculation. Any difference fails closed."""
    if plan.decided_at is None or plan.status is not ActionStatus.AUTHORIZED:
        return Revalidation(False, "action_not_authorized")
    if facts.order.order_id != plan.order_id:
        return Revalidation(False, "order_mismatch")
    evaluation = evaluate_authorization(
        proposal_from_plan(plan), facts, evaluated_at=plan.decided_at, policy=policy
    )
    if evaluation.decision is AuthorizationDecision.DENY:
        return Revalidation(False, evaluation.reason_codes[0].value)
    if _line_key(evaluation.lines) != _line_key(plan.lines):
        return Revalidation(False, "line_calculation_changed")
    if (evaluation.amount, evaluation.shipping_amount, evaluation.currency) != (
        plan.amount,
        plan.shipping_amount,
        plan.currency,
    ):
        return Revalidation(False, "amount_changed")
    return Revalidation(True, "ok")


def _line_key(lines: tuple[AuthorizedLine, ...]) -> list[tuple[str, int, Decimal | None]]:
    return sorted((line.order_item_id, line.quantity, line.amount) for line in lines)


@dataclass(frozen=True, slots=True)
class AppliedRefund:
    order: OrderFacts
    payment: PaymentFacts


def apply_refund(
    order: OrderFacts,
    payment: PaymentFacts,
    lines: tuple[AuthorizedLine, ...],
    shipping_amount: Decimal,
) -> AppliedRefund:
    """New maintained balances after one verified refund. Re-validates every Phase 1
    invariant, so an over-refund raises ``DomainInvariantError`` instead of being stored."""
    by_item = {line.order_item_id: line for line in lines}
    if len(by_item) != len(lines) or any(line.amount is None for line in lines):
        raise DomainInvariantError("A refund needs one amount per selected line.")
    unknown = set(by_item) - {line.order_item_id for line in order.lines}
    if unknown:
        raise DomainInvariantError("A refund names an item outside the order.")
    total = sum((line.amount or ZERO for line in lines), start=ZERO) + shipping_amount
    if total <= ZERO:
        raise DomainInvariantError("A refund must be positive.")

    new_lines = tuple(
        OrderLineFacts.model_validate(
            {
                **current.model_dump(),
                "refunded_quantity": current.refunded_quantity
                + by_item[current.order_item_id].quantity,
                "refunded_amount": current.refunded_amount
                + (by_item[current.order_item_id].amount or ZERO),
            }
        )
        if current.order_item_id in by_item
        else current
        for current in order.lines
    )
    new_order = OrderFacts.model_validate(
        {
            **order.model_dump(),
            "lines": new_lines,
            "shipping_refunded_amount": order.shipping_refunded_amount + shipping_amount,
        }
    )
    refunded = payment.amount_refunded + total
    if refunded > payment.amount:
        raise DomainInvariantError("A refund would exceed the captured payment.")
    new_payment = PaymentFacts.model_validate(
        {
            **payment.model_dump(),
            "amount_refunded": refunded,
            "status": payment_status_for(payment.amount, refunded),
        }
    )
    return AppliedRefund(order=new_order, payment=new_payment)
