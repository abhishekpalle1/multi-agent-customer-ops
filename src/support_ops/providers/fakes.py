"""Deterministic in-memory fake providers for tests and local development.

Each fake keeps its own committed operations keyed by idempotency key, so:

- a repeated request with a committed key returns the original reference (commits once);
- a lookup of a key that never committed returns ``NOT_COMMITTED`` and **fences** the key;
  a later request with a fenced key is rejected without committing.

Fault modes follow architecture section 21. Each mode's certainty is declared explicitly in
``MODE_BEHAVIOR`` (whether it commits, and what the caller is told); nothing is inferred
from the mode's name. The ``RAISE_*`` modes raise an unexpected exception, which callers
must treat as indeterminate. No network, credentials, or real endpoints are involved.
"""

import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from support_ops.domain.enums import Currency, ProviderDiagnostic, ProviderOperation
from support_ops.domain.execution import LookupOutcome, ProviderOutcome
from support_ops.providers.contracts import (
    PaymentRefundRequest,
    ProviderLookupResult,
    ProviderResult,
    Providers,
    ReplacementShipmentRequest,
    ReturnLabelRequest,
)


class FakeMode(StrEnum):
    SUCCESS = "success"
    INVALID_REQUEST = "invalid_request"
    RATE_LIMIT = "rate_limit"
    SERVICE_UNAVAILABLE = "service_unavailable"
    HTTP_500 = "http_500"
    TIMEOUT_BEFORE_COMMIT = "timeout_before_commit"
    TIMEOUT_AFTER_COMMIT = "timeout_after_commit"
    RAISE_BEFORE_COMMIT = "raise_before_commit"
    RAISE_AFTER_COMMIT = "raise_after_commit"
    WRONG_AMOUNT = "wrong_amount"
    """Commits, but reports a different amount than requested (a contradictory result)."""


class FakeLookupMode(StrEnum):
    AUTHORITATIVE = "authoritative"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True, slots=True)
class ModeBehavior:
    commits: bool
    reported: ProviderOutcome | None
    """What the caller is told; None means the call raises."""
    diagnostic: ProviderDiagnostic | None


_O = ProviderOutcome
_D = ProviderDiagnostic

MODE_BEHAVIOR: Final[Mapping[FakeMode, ModeBehavior]] = MappingProxyType(
    {
        FakeMode.SUCCESS: ModeBehavior(True, _O.COMMITTED, None),
        FakeMode.INVALID_REQUEST: ModeBehavior(
            False, _O.REJECTED_NOT_COMMITTED, _D.INVALID_REQUEST
        ),
        FakeMode.RATE_LIMIT: ModeBehavior(False, _O.REJECTED_NOT_COMMITTED, _D.RATE_LIMITED),
        FakeMode.SERVICE_UNAVAILABLE: ModeBehavior(
            False, _O.REJECTED_NOT_COMMITTED, _D.UNAVAILABLE
        ),
        FakeMode.HTTP_500: ModeBehavior(False, _O.INDETERMINATE, _D.INDETERMINATE_ERROR),
        FakeMode.TIMEOUT_BEFORE_COMMIT: ModeBehavior(False, _O.INDETERMINATE, _D.TIMEOUT),
        FakeMode.TIMEOUT_AFTER_COMMIT: ModeBehavior(True, _O.INDETERMINATE, _D.TIMEOUT),
        FakeMode.RAISE_BEFORE_COMMIT: ModeBehavior(False, None, None),
        FakeMode.RAISE_AFTER_COMMIT: ModeBehavior(True, None, None),
        FakeMode.WRONG_AMOUNT: ModeBehavior(True, _O.COMMITTED, None),
    }
)

if set(MODE_BEHAVIOR) != set(FakeMode):  # pragma: no cover
    raise RuntimeError("Every FakeMode needs an explicit behavior.")


class FakeProviderError(RuntimeError):
    """An unexpected client-side failure (deliberately carries no detail)."""


@dataclass(frozen=True, slots=True)
class ProviderCall:
    kind: str
    """``execute`` or ``lookup``."""
    idempotency_key: str
    mode: FakeMode | FakeLookupMode


@dataclass(frozen=True, slots=True)
class _Committed:
    reference: str
    amount: Decimal | None
    currency: Currency | None


@dataclass
class _FakeLedger:
    operation: ProviderOperation
    reference_prefix: str
    default_mode: FakeMode = FakeMode.SUCCESS
    lookup_mode: FakeLookupMode = FakeLookupMode.AUTHORITATIVE
    calls: list[ProviderCall] = field(default_factory=list)
    _committed: dict[str, _Committed] = field(default_factory=dict)
    _fenced: set[str] = field(default_factory=set)
    _script: deque[FakeMode] = field(default_factory=deque)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def script(self, *modes: FakeMode) -> None:
        """Use ``modes`` for the next execute calls, then fall back to ``default_mode``."""
        with self._lock:
            self._script.extend(modes)

    @property
    def execute_calls(self) -> list[ProviderCall]:
        return [call for call in self.calls if call.kind == "execute"]

    @property
    def lookup_calls(self) -> list[ProviderCall]:
        return [call for call in self.calls if call.kind == "lookup"]

    def commit_count(self) -> int:
        return len(self._committed)

    def committed_reference(self, idempotency_key: str) -> str | None:
        found = self._committed.get(idempotency_key)
        return found.reference if found is not None else None

    def _reference(self, idempotency_key: str) -> str:
        return f"{self.reference_prefix}-{idempotency_key[:24].upper()}"

    def _execute(
        self, idempotency_key: str, amount: Decimal | None, currency: Currency | None
    ) -> ProviderResult:
        with self._lock:
            mode = self._script.popleft() if self._script else self.default_mode
            self.calls.append(ProviderCall("execute", idempotency_key, mode))
            existing = self._committed.get(idempotency_key)
            if existing is not None:
                return self._result(idempotency_key, _O.COMMITTED, existing, None)
            if idempotency_key in self._fenced:
                return self._result(idempotency_key, _O.REJECTED_NOT_COMMITTED, None, _D.FENCED)
            behavior = MODE_BEHAVIOR[mode]
            record = None
            if behavior.commits:
                reported_amount = (
                    amount + Decimal("0.01")
                    if mode is FakeMode.WRONG_AMOUNT and amount is not None
                    else amount
                )
                record = _Committed(self._reference(idempotency_key), reported_amount, currency)
                self._committed[idempotency_key] = record
            if behavior.reported is None:
                raise FakeProviderError("simulated provider client failure")
            return self._result(idempotency_key, behavior.reported, record, behavior.diagnostic)

    def _result(
        self,
        idempotency_key: str,
        outcome: ProviderOutcome,
        record: _Committed | None,
        diagnostic: ProviderDiagnostic | None,
    ) -> ProviderResult:
        committed = outcome is _O.COMMITTED and record is not None
        return ProviderResult(
            operation=self.operation,
            idempotency_key=idempotency_key,
            outcome=outcome,
            reference=record.reference if committed and record else None,
            amount=record.amount if committed and record else None,
            currency=record.currency if committed and record else None,
            diagnostic=diagnostic,
        )

    def lookup(self, idempotency_key: str) -> ProviderLookupResult:
        with self._lock:
            self.calls.append(ProviderCall("lookup", idempotency_key, self.lookup_mode))
            if self.lookup_mode is FakeLookupMode.INDETERMINATE:
                return ProviderLookupResult(
                    operation=self.operation,
                    idempotency_key=idempotency_key,
                    outcome=LookupOutcome.INDETERMINATE,
                )
            record = self._committed.get(idempotency_key)
            if record is None:
                self._fenced.add(idempotency_key)
                return ProviderLookupResult(
                    operation=self.operation,
                    idempotency_key=idempotency_key,
                    outcome=LookupOutcome.NOT_COMMITTED,
                )
            return ProviderLookupResult(
                operation=self.operation,
                idempotency_key=idempotency_key,
                outcome=LookupOutcome.COMMITTED,
                reference=record.reference,
                amount=record.amount,
                currency=record.currency,
            )


@dataclass
class FakePaymentProvider(_FakeLedger):
    operation: ProviderOperation = ProviderOperation.PAYMENT_REFUND
    reference_prefix: str = "PRF"

    def refund(self, request: PaymentRefundRequest) -> ProviderResult:
        return self._execute(request.idempotency_key, request.amount, request.currency)


@dataclass
class FakeReturnLabelProvider(_FakeLedger):
    operation: ProviderOperation = ProviderOperation.RETURN_LABEL
    reference_prefix: str = "LBL"

    def create_label(self, request: ReturnLabelRequest) -> ProviderResult:
        return self._execute(request.idempotency_key, None, None)


@dataclass
class FakeReplacementProvider(_FakeLedger):
    operation: ProviderOperation = ProviderOperation.REPLACEMENT_SHIPMENT
    reference_prefix: str = "RSH"

    def create_shipment(self, request: ReplacementShipmentRequest) -> ProviderResult:
        return self._execute(request.idempotency_key, None, None)


@dataclass
class FakeProviders:
    payment: FakePaymentProvider = field(default_factory=FakePaymentProvider)
    return_label: FakeReturnLabelProvider = field(default_factory=FakeReturnLabelProvider)
    replacement: FakeReplacementProvider = field(default_factory=FakeReplacementProvider)

    def as_providers(self) -> Providers:
        return Providers(
            payment=self.payment, return_label=self.return_label, replacement=self.replacement
        )

    def total_execute_calls(self) -> int:
        return sum(
            len(fake.execute_calls) for fake in (self.payment, self.return_label, self.replacement)
        )
