"""Deterministic Phase 3 authorization policy (pure functions; no I/O, no LLM).

Versioned executable configuration, not environment variables:

- ``AUTHORIZATION_POLICY_VERSION = "p3-auth-2026.11"``.
- Refunds whose authoritative total (items plus refundable shipping) is **at most
  $150.00** are allowed automatically; refunds **above $150.00** require supervisor
  approval (rule ``AUTH-1.1``). Exactly $150.00 is allowed.
- The limit applies to refunds only. A cancellation reversal of a ``placed`` order is
  mandated by CAN-5.1 and returns/replacements move no money.

The pipeline is split in two because ownership must be established against PostgreSQL
before any order fact is read:

1. ``evaluate_scope``: actor role, order ownership, item membership, purchased quantity.
2. ``evaluate_authorization`` (after duplicate detection in the service): trusted-fact
   policy, remaining quantity, amount, payment balance, proposed-amount evidence, threshold.

Every DENY is final. Only ``AMOUNT_EXCEEDS_AUTOMATIC_LIMIT`` is approvable.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Final

from support_ops.domain.actions import (
    AuthorizationEvaluation,
    AuthorizedLine,
    ProposedAction,
    TrustedActionFacts,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    AuthorizationReasonCode,
    PolicyDecision,
    Role,
)
from support_ops.domain.errors import (
    DomainInvariantError,
    PolicyEvaluationError,
    RefundCalculationError,
)
from support_ops.domain.models import (
    AuthContext,
    PolicyRequest,
    RefundCalculationInput,
    RefundSelection,
)
from support_ops.domain.money import ZERO
from support_ops.domain.policy_engine import evaluate_policy
from support_ops.domain.refund_calculator import calculate_refund

AUTHORIZATION_POLICY_VERSION: Final = "p3-auth-2026.11"
AUTOMATIC_REFUND_LIMIT: Final = Decimal("150.00")
APPROVAL_RULE_ID: Final = "AUTH-1.1"
APPROVAL_RULE_TITLE: Final = "Refunds above the automatic limit require supervisor approval"

_C = AuthorizationReasonCode
_S = ActionStatus


@dataclass(frozen=True, slots=True)
class AuthorizationPolicy:
    version: str
    automatic_refund_limit: Decimal
    approval_rule_id: str


AUTHORIZATION_POLICY: Final = AuthorizationPolicy(
    version=AUTHORIZATION_POLICY_VERSION,
    automatic_refund_limit=AUTOMATIC_REFUND_LIMIT,
    approval_rule_id=APPROVAL_RULE_ID,
)

UNPERSISTED_REFUSALS: Final = frozenset(
    {
        _C.ACTOR_NOT_PERMITTED,
        _C.ORDER_NOT_FOUND_OR_NOT_OWNED,
        _C.CASE_NOT_FOUND_OR_NOT_OWNED,
        _C.ITEM_NOT_IN_ORDER,
    }
)
"""Scope/security refusals: recorded in the audit log only, never as an action, and never
disclosing protected order facts."""

APPROVABLE_REASONS: Final = frozenset({_C.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT})

ACTIVE_FINGERPRINT_STATUSES: Final = frozenset(set(ActionStatus) - {_S.DENIED, _S.FAILED})
"""Statuses covered by the partial unique fingerprint index. A ``denied`` or ``failed``
equivalent never blocks a fresh, fully re-authorized attempt."""

DECISION_TARGET_STATUS: Final[Mapping[AuthorizationDecision, ActionStatus]] = MappingProxyType(
    {
        AuthorizationDecision.ALLOW: _S.AUTHORIZED,
        AuthorizationDecision.DENY: _S.DENIED,
        AuthorizationDecision.REQUIRES_APPROVAL: _S.AWAITING_APPROVAL,
    }
)

DUPLICATE_REASON_BY_STATUS: Final[Mapping[ActionStatus, AuthorizationReasonCode]] = (
    MappingProxyType(
        {
            _S.AWAITING_APPROVAL: _C.DUPLICATE_PENDING_APPROVAL,
            _S.AUTHORIZED: _C.DUPLICATE_AUTHORIZED,
            _S.EXECUTING: _C.DUPLICATE_IN_PROGRESS,
            _S.UNKNOWN: _C.DUPLICATE_OUTCOME_UNKNOWN,
            _S.SUCCEEDED: _C.DUPLICATE_ALREADY_SUCCEEDED,
            _S.REJECTED: _C.DUPLICATE_PREVIOUSLY_REJECTED,
        }
    )
)
"""How an equivalent stored action is reported. ``proposed`` is decided in place instead."""

REASON_SUMMARIES: Final[Mapping[AuthorizationReasonCode, str]] = MappingProxyType(
    {
        _C.ACTOR_NOT_PERMITTED: "Only an authenticated customer can request this action.",
        _C.ORDER_NOT_FOUND_OR_NOT_OWNED: "No matching order was found for this customer.",
        _C.CASE_NOT_FOUND_OR_NOT_OWNED: "The support case is not available for this request.",
        _C.ITEM_NOT_IN_ORDER: "One or more requested items are not part of this order.",
        _C.QUANTITY_EXCEEDS_PURCHASED: "A requested quantity exceeds the quantity purchased.",
        _C.TRUSTED_FACTS_INCONSISTENT: (
            "The order records could not be verified; the request needs human review."
        ),
        _C.POLICY_INELIGIBLE: "The request is not eligible under the applicable policy.",
        _C.QUANTITY_EXCEEDS_REMAINING: (
            "A requested quantity exceeds the units that remain refundable."
        ),
        _C.RETURN_QUANTITY_EXCEEDS_AVAILABLE: (
            "A requested quantity exceeds the units that can still be returned."
        ),
        _C.REPLACEMENT_QUANTITY_EXCEEDS_AVAILABLE: (
            "A requested quantity exceeds the units that can still be replaced."
        ),
        _C.REFUND_AMOUNT_ZERO: "Nothing remains to be refunded for the selected items.",
        _C.PROPOSED_AMOUNT_MISMATCH: "The proposed amount does not match the calculated amount.",
        _C.WITHIN_AUTOMATIC_LIMIT: ("Refund satisfies policy and automatic authorization limits."),
        _C.NO_MONETARY_LIMIT_APPLIES: (
            "Request satisfies policy; no monetary approval limit applies."
        ),
        _C.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT: (
            "Refund exceeds the automatic limit and is pending supervisor approval."
        ),
        _C.DUPLICATE_PENDING_APPROVAL: "An equivalent request is already awaiting approval.",
        _C.DUPLICATE_AUTHORIZED: "An equivalent request is already authorized.",
        _C.DUPLICATE_IN_PROGRESS: "An equivalent request is already being executed.",
        _C.DUPLICATE_OUTCOME_UNKNOWN: (
            "An equivalent request is awaiting provider reconciliation; it was not repeated."
        ),
        _C.DUPLICATE_ALREADY_SUCCEEDED: "An equivalent request has already been completed.",
        _C.DUPLICATE_PREVIOUSLY_REJECTED: (
            "An equivalent request was previously rejected by a supervisor."
        ),
    }
)

if set(REASON_SUMMARIES) != set(AuthorizationReasonCode):  # pragma: no cover
    raise RuntimeError("Every AuthorizationReasonCode needs a summary.")


def summary_for(code: AuthorizationReasonCode) -> str:
    return REASON_SUMMARIES[code]


def evaluate_scope(
    auth: AuthContext,
    proposal: ProposedAction,
    *,
    order_owner_customer_id: str | None,
    purchased_quantities: Mapping[str, int],
) -> AuthorizationReasonCode | None:
    """Steps 1-6 that need only scope facts. ``order_owner_customer_id`` is None when no
    order was found in the caller's scope; ``purchased_quantities`` maps the order's item
    IDs to purchased units. Returns the refusal code, or None when the scope is valid."""
    if auth.role is not Role.CUSTOMER or auth.customer_id is None:
        return _C.ACTOR_NOT_PERMITTED
    if order_owner_customer_id is None or order_owner_customer_id != auth.customer_id:
        return _C.ORDER_NOT_FOUND_OR_NOT_OWNED
    if any(item_id not in purchased_quantities for item_id, _ in proposal.item_pairs()):
        return _C.ITEM_NOT_IN_ORDER
    if any(qty > purchased_quantities[item_id] for item_id, qty in proposal.item_pairs()):
        return _C.QUANTITY_EXCEEDS_PURCHASED
    return None


def persisted_denial(
    proposal: ProposedAction,
    code: AuthorizationReasonCode,
    *,
    policy: AuthorizationPolicy = AUTHORIZATION_POLICY,
) -> AuthorizationEvaluation:
    """A stored denial decided without policy or amount facts (purchased-quantity scope
    failure, or trusted facts that could not be loaded consistently)."""
    return _deny(
        code,
        policy,
        lines=tuple(AuthorizedLine(order_item_id=i, quantity=q) for i, q in proposal.item_pairs()),
    )


def evaluate_authorization(
    proposal: ProposedAction,
    facts: TrustedActionFacts,
    *,
    evaluated_at: datetime,
    policy: AuthorizationPolicy = AUTHORIZATION_POLICY,
) -> AuthorizationEvaluation:
    """Steps 8-14 over trusted facts. The caller must have passed ``evaluate_scope``."""
    order = facts.order
    requested = proposal.item_pairs()
    for item_id, quantity in requested:
        line = order.line(item_id)
        if line is None or quantity > line.quantity:
            raise DomainInvariantError("evaluate_scope must pass before evaluate_authorization.")

    in_stock: frozenset[str] | None = None
    if proposal.action_type is ActionType.REPLACEMENT:
        in_stock = frozenset(
            item_id
            for item_id, quantity in requested
            if facts.available_quantity(_product(facts, item_id)) >= quantity
        )
    try:
        verdict = evaluate_policy(
            PolicyRequest(
                action_type=proposal.action_type,
                reason=proposal.reason,
                item_ids=tuple(item_id for item_id, _ in requested),
                evaluated_at=evaluated_at,
                order=order,
                in_stock_item_ids=in_stock,
            )
        )
    except PolicyEvaluationError:
        return _deny(_C.TRUSTED_FACTS_INCONSISTENT, policy)

    requested_lines = tuple(AuthorizedLine(order_item_id=i, quantity=q) for i, q in requested)
    policy_facts = {
        "policy_reason_codes": verdict.reason_codes,
        "triggered_rule_ids": verdict.triggered_rule_ids,
        "ruleset_version": verdict.ruleset_version,
    }
    if verdict.decision is PolicyDecision.INELIGIBLE:
        return _deny(_C.POLICY_INELIGIBLE, policy, lines=requested_lines, **policy_facts)

    remaining = _remaining_quantity_violation(proposal, facts)
    if remaining is not None:
        return _deny(remaining, policy, lines=requested_lines, **policy_facts)

    if proposal.action_type in (ActionType.RETURN, ActionType.REPLACEMENT):
        return _decide(
            AuthorizationDecision.ALLOW,
            _C.NO_MONETARY_LIMIT_APPLIES,
            policy,
            lines=requested_lines,
            **policy_facts,
        )

    if proposal.action_type is ActionType.REFUND:
        selections = requested
        include_shipping = verdict.shipping_refundable
    else:
        # CAN-5.1: cancelling a placed order reverses the entire captured payment.
        selections = tuple(
            (line.order_item_id, line.remaining_quantity)
            for line in order.lines
            if line.remaining_quantity > 0
        )
        include_shipping = True
    if not selections:
        return _deny(_C.REFUND_AMOUNT_ZERO, policy, **policy_facts)
    try:
        calculation = calculate_refund(
            RefundCalculationInput(
                order=order,
                selections=tuple(
                    RefundSelection(order_item_id=i, quantity=q) for i, q in selections
                ),
                include_shipping=include_shipping,
            )
        )
    except (RefundCalculationError, DomainInvariantError):
        return _deny(_C.TRUSTED_FACTS_INCONSISTENT, policy, **policy_facts)

    total = calculation.total_refund_amount
    lines = tuple(
        AuthorizedLine(
            order_item_id=b.order_item_id, quantity=b.quantity_selected, amount=b.refund_amount
        )
        for b in calculation.lines
    )
    if total == ZERO:
        return _deny(_C.REFUND_AMOUNT_ZERO, policy, lines=requested_lines, **policy_facts)
    payment = facts.payment
    if payment.currency is not calculation.currency or total > payment.remaining_amount:
        return _deny(_C.TRUSTED_FACTS_INCONSISTENT, policy, **policy_facts)
    if proposal.action_type is ActionType.CANCELLATION and total != payment.remaining_amount:
        return _deny(_C.TRUSTED_FACTS_INCONSISTENT, policy, **policy_facts)

    money = {
        "lines": lines,
        "amount": total,
        "shipping_amount": calculation.shipping_refund_amount,
        "currency": calculation.currency,
    }
    if proposal.proposed_amount is not None and proposal.proposed_amount != total:
        return _deny(_C.PROPOSED_AMOUNT_MISMATCH, policy, **money, **policy_facts)

    if proposal.action_type is ActionType.CANCELLATION:
        return _decide(
            AuthorizationDecision.ALLOW,
            _C.NO_MONETARY_LIMIT_APPLIES,
            policy,
            **money,
            **policy_facts,
        )
    if total > policy.automatic_refund_limit:
        return _decide(
            AuthorizationDecision.REQUIRES_APPROVAL,
            _C.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT,
            policy,
            **money,
            policy_reason_codes=verdict.reason_codes,
            triggered_rule_ids=(*verdict.triggered_rule_ids, policy.approval_rule_id),
            ruleset_version=verdict.ruleset_version,
        )
    return _decide(
        AuthorizationDecision.ALLOW, _C.WITHIN_AUTOMATIC_LIMIT, policy, **money, **policy_facts
    )


def _product(facts: TrustedActionFacts, order_item_id: str) -> str:
    line = facts.order.line(order_item_id)
    if line is None:  # pragma: no cover - guarded by the caller
        raise DomainInvariantError(f"Item {order_item_id} is not part of the order.")
    return line.product_id


def _remaining_quantity_violation(
    proposal: ProposedAction, facts: TrustedActionFacts
) -> AuthorizationReasonCode | None:
    for item_id, quantity in proposal.item_pairs():
        line = facts.order.line(item_id)
        if line is None:  # pragma: no cover - guarded by the caller
            raise DomainInvariantError(f"Item {item_id} is not part of the order.")
        fulfilled = facts.fulfillment(item_id)
        unrefunded = line.quantity - line.refunded_quantity
        if proposal.action_type is ActionType.REFUND and quantity > line.remaining_quantity:
            return _C.QUANTITY_EXCEEDS_REMAINING
        if (
            proposal.action_type is ActionType.RETURN
            and quantity > unrefunded - fulfilled.returned_quantity
        ):
            return _C.RETURN_QUANTITY_EXCEEDS_AVAILABLE
        if (
            proposal.action_type is ActionType.REPLACEMENT
            and quantity > unrefunded - fulfilled.replaced_quantity
        ):
            return _C.REPLACEMENT_QUANTITY_EXCEEDS_AVAILABLE
    return None


def _deny(
    code: AuthorizationReasonCode,
    policy: AuthorizationPolicy,
    **fields: object,
) -> AuthorizationEvaluation:
    return _decide(AuthorizationDecision.DENY, code, policy, **fields)


def _decide(
    decision: AuthorizationDecision,
    code: AuthorizationReasonCode,
    policy: AuthorizationPolicy,
    **fields: object,
) -> AuthorizationEvaluation:
    return AuthorizationEvaluation.model_validate(
        {
            "decision": decision,
            "reason_codes": (code,),
            "authorization_policy_version": policy.version,
            **fields,
        }
    )
