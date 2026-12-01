"""Phase 3 action contracts: untrusted proposals, trusted facts, and service results.

These are application contracts, not ORM rows. ``ProposedAction`` is *untrusted*: it names
the operation an upstream component wants, and nothing in it establishes identity,
ownership, money, policy, inventory, payment state, or authorization. Everything
authoritative is in ``TrustedActionFacts`` (loaded from PostgreSQL only) or is computed by
deterministic code from those facts.

All models are frozen, strict, and reject unknown fields; money is ``Decimal`` exact to the
cent; timestamps are timezone-aware UTC.
"""

from collections.abc import Iterable
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Final, Self

from pydantic import Field, model_validator
from pydantic.types import StringConstraints

from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    ApprovalStatus,
    AuthorizationDecision,
    AuthorizationReasonCode,
    CaseStatus,
    Currency,
    ExecutionFailureCode,
    OrderStatus,
    PaymentStatus,
    PolicyReasonCode,
    ProviderDiagnostic,
    ProviderOperation,
    RequestReason,
)
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.models import (
    ActionId,
    ApprovalId,
    CaseId,
    CustomerId,
    DomainModel,
    EntityId,
    OrderFacts,
    OrderId,
    OrderItemId,
    PolicyRuleId,
    ProductId,
    SupervisorId,
    UtcDatetime,
)
from support_ops.domain.money import ZERO, Money

MAX_PROPOSED_ITEMS: Final = 50
MAX_POLICY_REFERENCES: Final = 20
MAX_ITEM_QUANTITY: Final = 10_000
MAX_SUMMARY_LENGTH: Final = 300
MAX_DECISION_REASON_LENGTH: Final = 500

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
ProviderReference = Annotated[
    str, StringConstraints(max_length=64, pattern=r"^[A-Z0-9]+(?:[._-][A-Z0-9]+)*$")
]
"""Structured provider transaction reference (never free text or a raw provider payload)."""
DecisionReason = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_DECISION_REASON_LENGTH),
]
VersionLabel = Annotated[str, StringConstraints(min_length=1, max_length=64)]

_MONEY_MOVING: Final = frozenset({ActionType.REFUND, ActionType.CANCELLATION})


def _require_unique(values: Iterable[object], what: str) -> None:
    seen: set[object] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate {what}: {value}.")
        seen.add(value)


def _amount_and_currency(amount: Decimal | None, currency: Currency | None) -> None:
    if (amount is None) != (currency is None):
        raise ValueError("amount and currency must be set together.")


def payment_status_for(amount: Decimal, amount_refunded: Decimal) -> PaymentStatus:
    """The only payment status consistent with a refunded balance."""
    if amount_refunded == ZERO:
        return PaymentStatus.CAPTURED
    if amount_refunded == amount:
        return PaymentStatus.REFUNDED
    return PaymentStatus.PARTIALLY_REFUNDED


# --- Untrusted proposal -----------------------------------------------------------------


class ProposedItem(DomainModel):
    order_item_id: OrderItemId
    quantity: Annotated[int, Field(ge=1, le=MAX_ITEM_QUANTITY)]


class ProposedAction(DomainModel):
    """Untrusted request for one operation, e.g. from a later Resolution Agent.

    ``proposed_amount`` and ``policy_references`` are evidence only: the authoritative amount
    comes from the refund calculator and the policy outcome from the policy engine. Shipping
    refundability is a policy outcome and therefore not a proposal field.
    """

    action_type: ActionType
    order_id: OrderId
    reason: RequestReason
    items: Annotated[tuple[ProposedItem, ...], Field(max_length=MAX_PROPOSED_ITEMS)] = ()
    proposed_amount: Money | None = None
    policy_references: Annotated[
        tuple[PolicyRuleId, ...], Field(max_length=MAX_POLICY_REFERENCES)
    ] = ()

    @model_validator(mode="after")
    def _shape_matches_action(self) -> Self:
        _require_unique((item.order_item_id for item in self.items), "proposed item ID")
        _require_unique(self.policy_references, "policy reference")
        if self.action_type is ActionType.CANCELLATION:
            if self.items:
                raise ValueError("Cancellation is order-level and must not name items.")
        elif not self.items:
            raise ValueError(f"A {self.action_type.value} proposal must name at least one item.")
        if self.proposed_amount is not None and self.action_type not in _MONEY_MOVING:
            raise ValueError("Only refund and cancellation proposals may carry an amount.")
        return self

    def item_pairs(self) -> tuple[tuple[str, int], ...]:
        return tuple((item.order_item_id, item.quantity) for item in self.items)


# --- Trusted facts ----------------------------------------------------------------------


class PaymentFacts(DomainModel):
    """The order's single captured payment and its maintained refunded balance."""

    payment_id: EntityId
    order_id: OrderId
    currency: Currency
    amount: Money
    amount_refunded: Money
    status: PaymentStatus

    @property
    def remaining_amount(self) -> Decimal:
        return self.amount - self.amount_refunded

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.amount_refunded > self.amount:
            raise DomainInvariantError(f"Payment {self.payment_id} refunded more than captured.")
        if self.status is not payment_status_for(self.amount, self.amount_refunded):
            raise DomainInvariantError(
                f"Payment {self.payment_id} status contradicts its refunded balance."
            )
        return self


class LineFulfillmentFacts(DomainModel):
    """Units of one line already covered by returns or replacements."""

    order_item_id: OrderItemId
    returned_quantity: Annotated[int, Field(ge=0)]
    replaced_quantity: Annotated[int, Field(ge=0)]


class InventoryFacts(DomainModel):
    product_id: ProductId
    available_quantity: Annotated[int, Field(ge=0)]


class CaseFacts(DomainModel):
    case_id: CaseId
    customer_id: CustomerId
    order_id: OrderId | None
    status: CaseStatus


class CaseActionFacts(DomainModel):
    """Read-only lifecycle view of one action on a case (no IDs, keys or provider data)."""

    action_type: ActionType
    status: ActionStatus
    authorization_decision: AuthorizationDecision | None
    approval_status: ApprovalStatus | None
    amount: Decimal | None
    shipping_amount: Decimal | None
    currency: Currency | None
    created_at: UtcDatetime
    updated_at: UtcDatetime


class TrustedActionFacts(DomainModel):
    """Snapshot assembled solely from PostgreSQL (or, for offline expectations, from the
    synthetic dataset) after the order was found in the authenticated customer's scope."""

    actor_customer_id: CustomerId
    order: OrderFacts
    payment: PaymentFacts
    line_fulfillment: tuple[LineFulfillmentFacts, ...] = ()
    inventory: tuple[InventoryFacts, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.order.customer_id != self.actor_customer_id:
            raise DomainInvariantError("Trusted facts belong to a different customer.")
        if self.payment.order_id != self.order.order_id:
            raise DomainInvariantError("Payment facts belong to a different order.")
        if self.payment.currency is not self.order.currency:
            raise DomainInvariantError("Payment currency differs from the order currency.")
        _require_unique((f.order_item_id for f in self.line_fulfillment), "fulfillment line")
        _require_unique((i.product_id for i in self.inventory), "inventory product")
        line_ids = {line.order_item_id for line in self.order.lines}
        if any(f.order_item_id not in line_ids for f in self.line_fulfillment):
            raise DomainInvariantError("Fulfillment facts name an item outside the order.")
        return self

    def fulfillment(self, order_item_id: str) -> LineFulfillmentFacts:
        found = next((f for f in self.line_fulfillment if f.order_item_id == order_item_id), None)
        return found or LineFulfillmentFacts(
            order_item_id=order_item_id, returned_quantity=0, replaced_quantity=0
        )

    def available_quantity(self, product_id: str) -> int:
        found = next((i for i in self.inventory if i.product_id == product_id), None)
        return found.available_quantity if found is not None else 0


class ExistingActionFacts(DomainModel):
    """A stored action whose semantic fingerprint matches a new proposal."""

    action_id: ActionId
    case_id: CaseId
    status: ActionStatus
    authorization_decision: AuthorizationDecision | None
    amount: Money | None
    shipping_amount: Money | None
    currency: Currency | None
    approval_id: ApprovalId | None
    decided_at: UtcDatetime | None
    authorization_policy_version: VersionLabel | None
    triggered_rule_ids: tuple[PolicyRuleId, ...]


# --- Authorization ----------------------------------------------------------------------


class AuthorizedLine(DomainModel):
    """One line of a decided action: selected quantity and, for money-moving actions, the
    authoritative calculated amount for exactly those units."""

    order_item_id: OrderItemId
    quantity: Annotated[int, Field(ge=1, le=MAX_ITEM_QUANTITY)]
    amount: Money | None = None


class AuthorizationEvaluation(DomainModel):
    """Output of the pure authorization pipeline (no identifiers are minted here)."""

    decision: AuthorizationDecision
    reason_codes: Annotated[tuple[AuthorizationReasonCode, ...], Field(min_length=1)]
    policy_reason_codes: tuple[PolicyReasonCode, ...] = ()
    triggered_rule_ids: tuple[PolicyRuleId, ...] = ()
    lines: tuple[AuthorizedLine, ...] = ()
    amount: Money | None = None
    shipping_amount: Money | None = None
    currency: Currency | None = None
    ruleset_version: VersionLabel | None = None
    authorization_policy_version: VersionLabel

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _require_unique(self.reason_codes, "reason code")
        _require_unique(self.triggered_rule_ids, "rule ID")
        _require_unique((line.order_item_id for line in self.lines), "authorized line")
        _amount_and_currency(self.amount, self.currency)
        if self.shipping_amount is not None and (
            self.amount is None or self.shipping_amount > self.amount
        ):
            raise ValueError("shipping_amount must be part of a set amount.")
        if self.amount is not None:
            line_total = sum((line.amount or ZERO for line in self.lines), start=ZERO)
            if line_total + (self.shipping_amount or ZERO) != self.amount:
                raise ValueError("Line amounts plus shipping must equal the amount.")
        if self.decision is not AuthorizationDecision.DENY and self.amount == ZERO:
            raise ValueError("A non-denied money-moving decision needs a positive amount.")
        return self

    @property
    def approval_required(self) -> bool:
        return self.decision is AuthorizationDecision.REQUIRES_APPROVAL


class AuthorizationOutcome(StrEnum):
    CREATED = "created"
    """A new action was stored with this decision."""
    DUPLICATE_EXISTING = "duplicate_existing"
    """An equivalent action exists; it was returned and nothing new was stored."""
    REFUSED_UNPERSISTED = "refused_unpersisted"
    """Scope/security refusal: audit only, no action, no protected order facts."""


class AuthorizationResult(DomainModel):
    outcome: AuthorizationOutcome
    decision: AuthorizationDecision
    reason_codes: Annotated[tuple[AuthorizationReasonCode, ...], Field(min_length=1)]
    summary: Annotated[str, StringConstraints(min_length=1, max_length=MAX_SUMMARY_LENGTH)]
    policy_reason_codes: tuple[PolicyReasonCode, ...] = ()
    triggered_rule_ids: tuple[PolicyRuleId, ...] = ()
    action_id: ActionId | None = None
    action_status: ActionStatus | None = None
    case_id: CaseId | None = None
    approval_id: ApprovalId | None = None
    amount: Money | None = None
    shipping_amount: Money | None = None
    currency: Currency | None = None
    approval_required: bool
    execution_permitted: bool
    duplicate_of_existing: bool
    reconciliation_required: bool
    authorization_policy_version: VersionLabel
    ruleset_version: VersionLabel | None = None
    decided_at: UtcDatetime | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _amount_and_currency(self.amount, self.currency)
        if self.outcome is AuthorizationOutcome.REFUSED_UNPERSISTED:
            disclosed = (
                self.action_id,
                self.action_status,
                self.case_id,
                self.approval_id,
                self.amount,
                self.shipping_amount,
                self.decided_at,
            )
            if self.decision is not AuthorizationDecision.DENY or any(
                value is not None for value in disclosed
            ):
                raise ValueError("An unpersisted refusal is a bare DENY.")
            if self.policy_reason_codes or self.triggered_rule_ids:
                raise ValueError("An unpersisted refusal must not disclose policy facts.")
        elif self.action_id is None or self.action_status is None or self.case_id is None:
            raise ValueError("A stored decision must identify its action, status, and case.")
        if self.execution_permitted != (self.action_status is ActionStatus.AUTHORIZED):
            raise ValueError("Execution is permitted only for an authorized action.")
        if self.duplicate_of_existing != (self.outcome is AuthorizationOutcome.DUPLICATE_EXISTING):
            raise ValueError("duplicate_of_existing must match the outcome.")
        if self.approval_required != (self.decision is AuthorizationDecision.REQUIRES_APPROVAL):
            raise ValueError("approval_required must match the decision.")
        if self.reconciliation_required != (self.action_status is ActionStatus.UNKNOWN):
            raise ValueError("reconciliation_required must match an unknown status.")
        return self


# --- Approval ---------------------------------------------------------------------------


class ApprovalDecision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"


class ApprovalDecisionRequest(DomainModel):
    decision: ApprovalDecision
    reason: DecisionReason | None = None

    @model_validator(mode="after")
    def _rejection_has_reason(self) -> Self:
        if self.decision is ApprovalDecision.REJECT and self.reason is None:
            raise ValueError("A rejection requires a reason.")
        return self


class ApprovalResult(DomainModel):
    approval_id: ApprovalId
    action_id: ActionId
    approval_status: ApprovalStatus
    action_status: ActionStatus
    decided_by: SupervisorId
    decided_at: UtcDatetime
    execution_permitted: bool


class ApprovalSummary(DomainModel):
    approval_id: ApprovalId
    action_id: ActionId
    approval_status: ApprovalStatus
    action_status: ActionStatus
    action_type: ActionType
    reason: RequestReason
    order_id: OrderId
    amount: Money | None
    currency: Currency | None
    requested_at: UtcDatetime
    decided_at: UtcDatetime | None


class ApprovalLineView(DomainModel):
    order_item_id: OrderItemId
    product_id: ProductId
    quantity_purchased: Annotated[int, Field(ge=1)]
    refunded_quantity: Annotated[int, Field(ge=0)]
    refunded_amount: Money
    paid_total: Money
    requested_quantity: Annotated[int, Field(ge=1)] | None
    authorized_amount: Money | None


class ApprovalFactsView(DomainModel):
    """Live authoritative facts for the supervisor; no customer name or contact data."""

    order_status: OrderStatus
    delivered_at: UtcDatetime | None
    shipping_amount: Money
    shipping_refunded_amount: Money
    payment_amount: Money
    payment_amount_refunded: Money
    payment_status: PaymentStatus
    lines: tuple[ApprovalLineView, ...]


class ApprovalDetail(DomainModel):
    approval: ApprovalSummary
    shipping_amount: Money | None
    triggered_rule_ids: tuple[PolicyRuleId, ...]
    policy_references: tuple[PolicyRuleId, ...]
    authorization_policy_version: VersionLabel | None
    decided_by: SupervisorId | None
    decision_reason: str | None
    facts: ApprovalFactsView


# --- Execution and reconciliation -------------------------------------------------------


class StoredActionPlan(DomainModel):
    """A stored action as loaded for execution or reconciliation."""

    action_id: ActionId
    case_id: CaseId
    customer_id: CustomerId
    order_id: OrderId
    action_type: ActionType
    reason: RequestReason
    status: ActionStatus
    authorization_decision: AuthorizationDecision | None
    authorization_policy_version: VersionLabel | None
    decided_at: UtcDatetime | None
    lines: tuple[AuthorizedLine, ...]
    amount: Money | None
    shipping_amount: Money | None
    currency: Currency | None
    idempotency_key: Sha256Hex
    provider_operation: ProviderOperation | None
    provider_reference: ProviderReference | None
    provider_diagnostic: ProviderDiagnostic | None
    failure_code: ExecutionFailureCode | None
    reconciliation_attempts: Annotated[int, Field(ge=0)]
    execution_started_at: UtcDatetime | None

    @property
    def suffix(self) -> str:
        return self.action_id.removeprefix("ACT-")


class ExecutionOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"
    NOT_EXECUTABLE = "not_executable"
    """The action is not ``authorized``; nothing was done and the provider was not called."""
    BLOCKED_IN_FLIGHT = "blocked_in_flight"
    """Another action on the same order is executing or unknown; the action stays
    ``authorized`` and the provider was not called."""


class ExecutionResult(DomainModel):
    action_id: ActionId
    outcome: ExecutionOutcome
    action_status: ActionStatus
    provider_called: bool
    provider_operation: ProviderOperation | None = None
    provider_reference: ProviderReference | None = None
    provider_diagnostic: ProviderDiagnostic | None = None
    failure_code: ExecutionFailureCode | None = None
    refund_id: EntityId | None = None
    reconciliation_required: bool

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.reconciliation_required != (self.action_status is ActionStatus.UNKNOWN):
            raise ValueError("reconciliation_required must match an unknown status.")
        return self


class ReconciliationOutcome(StrEnum):
    RESOLVED_SUCCEEDED = "resolved_succeeded"
    RESOLVED_FAILED = "resolved_failed"
    STILL_UNKNOWN = "still_unknown"
    MARKED_UNKNOWN = "marked_unknown"
    """A stale ``executing`` action was moved to ``unknown`` for reconciliation."""
    NOT_APPLICABLE = "not_applicable"


class ReconciliationResult(DomainModel):
    action_id: ActionId
    outcome: ReconciliationOutcome
    action_status: ActionStatus
    reconciliation_attempts: Annotated[int, Field(ge=0)]
    provider_reference: ProviderReference | None = None
    failure_code: ExecutionFailureCode | None = None
    refund_id: EntityId | None = None
