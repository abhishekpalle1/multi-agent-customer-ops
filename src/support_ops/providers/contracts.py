"""Provider protocols and structured request/result contracts.

Every operation takes a stable idempotency key (unique per stored action). Results carry an
**explicit certainty** (``COMMITTED``, ``REJECTED_NOT_COMMITTED``, ``INDETERMINATE``) and a
structured reference; never free text or a raw provider payload. A provider adapter must
only report ``REJECTED_NOT_COMMITTED`` when it is certain nothing was committed; anything
ambiguous is ``INDETERMINATE``.

Lookup contract (used by reconciliation): ``NOT_COMMITTED`` is authoritative *and fences
the key*, so a delayed request carrying that key can never commit afterwards.
"""

from dataclasses import dataclass
from typing import Annotated, Protocol, Self

from pydantic import Field, model_validator

from support_ops.domain.actions import ProviderReference, Sha256Hex
from support_ops.domain.enums import Currency, ProviderDiagnostic, ProviderOperation
from support_ops.domain.execution import LookupOutcome, ProviderOutcome
from support_ops.domain.models import DomainModel, EntityId, OrderId, OrderItemId
from support_ops.domain.money import Money


class ProviderItem(DomainModel):
    order_item_id: OrderItemId
    quantity: Annotated[int, Field(ge=1)]


class PaymentRefundRequest(DomainModel):
    idempotency_key: Sha256Hex
    payment_id: EntityId
    order_id: OrderId
    amount: Money
    currency: Currency


class ReturnLabelRequest(DomainModel):
    idempotency_key: Sha256Hex
    return_id: EntityId
    order_id: OrderId
    items: Annotated[tuple[ProviderItem, ...], Field(min_length=1)]


class ReplacementShipmentRequest(DomainModel):
    idempotency_key: Sha256Hex
    replacement_id: EntityId
    order_id: OrderId
    items: Annotated[tuple[ProviderItem, ...], Field(min_length=1)]


ProviderRequest = PaymentRefundRequest | ReturnLabelRequest | ReplacementShipmentRequest


class ProviderResult(DomainModel):
    operation: ProviderOperation
    idempotency_key: Sha256Hex
    outcome: ProviderOutcome
    reference: ProviderReference | None = None
    amount: Money | None = None
    currency: Currency | None = None
    diagnostic: ProviderDiagnostic | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.outcome is ProviderOutcome.COMMITTED:
            if self.reference is None:
                raise ValueError("A committed result needs a provider reference.")
        elif self.reference is not None or self.diagnostic is None:
            raise ValueError("An uncommitted or uncertain result needs a diagnostic only.")
        return self


class ProviderLookupResult(DomainModel):
    operation: ProviderOperation
    idempotency_key: Sha256Hex
    outcome: LookupOutcome
    reference: ProviderReference | None = None
    amount: Money | None = None
    currency: Currency | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.outcome is LookupOutcome.COMMITTED) != (self.reference is not None):
            raise ValueError("Only a committed lookup carries a provider reference.")
        return self


class LookupCapable(Protocol):
    def lookup(self, idempotency_key: str) -> ProviderLookupResult: ...


class PaymentProvider(LookupCapable, Protocol):
    def refund(self, request: PaymentRefundRequest) -> ProviderResult: ...


class ReturnLabelProvider(LookupCapable, Protocol):
    def create_label(self, request: ReturnLabelRequest) -> ProviderResult: ...


class ReplacementProvider(LookupCapable, Protocol):
    def create_shipment(self, request: ReplacementShipmentRequest) -> ProviderResult: ...


@dataclass(frozen=True, slots=True)
class Providers:
    payment: PaymentProvider
    return_label: ReturnLabelProvider
    replacement: ReplacementProvider

    def for_operation(self, operation: ProviderOperation) -> LookupCapable:
        if operation is ProviderOperation.PAYMENT_REFUND:
            return self.payment
        if operation is ProviderOperation.RETURN_LABEL:
            return self.return_label
        return self.replacement

    def execute(self, request: ProviderRequest) -> ProviderResult:
        if isinstance(request, PaymentRefundRequest):
            return self.payment.refund(request)
        if isinstance(request, ReturnLabelRequest):
            return self.return_label.create_label(request)
        return self.replacement.create_shipment(request)


def operation_of(request: ProviderRequest) -> ProviderOperation:
    if isinstance(request, PaymentRefundRequest):
        return ProviderOperation.PAYMENT_REFUND
    if isinstance(request, ReturnLabelRequest):
        return ProviderOperation.RETURN_LABEL
    return ProviderOperation.REPLACEMENT_SHIPMENT
