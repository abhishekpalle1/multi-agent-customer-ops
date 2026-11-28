"""Deterministic fake providers: explicit certainty, idempotency, and key fencing."""

from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from support_ops.domain.enums import Currency, ProviderDiagnostic, ProviderOperation
from support_ops.domain.execution import LookupOutcome, ProviderOutcome
from support_ops.providers.contracts import PaymentRefundRequest, Providers
from support_ops.providers.fakes import (
    MODE_BEHAVIOR,
    FakeLookupMode,
    FakeMode,
    FakePaymentProvider,
    FakeProviderError,
    FakeProviders,
)

KEY = "c" * 64


def _refund(key: str = KEY, amount: str = "10.00") -> PaymentRefundRequest:
    return PaymentRefundRequest(
        idempotency_key=key,
        payment_id="PAY-1",
        order_id="ORD-1",
        amount=Decimal(amount),
        currency=Currency.USD,
    )


@pytest.mark.parametrize(
    ("mode", "commits", "reported"),
    [
        (FakeMode.SUCCESS, True, ProviderOutcome.COMMITTED),
        (FakeMode.INVALID_REQUEST, False, ProviderOutcome.REJECTED_NOT_COMMITTED),
        (FakeMode.RATE_LIMIT, False, ProviderOutcome.REJECTED_NOT_COMMITTED),
        (FakeMode.SERVICE_UNAVAILABLE, False, ProviderOutcome.REJECTED_NOT_COMMITTED),
        (FakeMode.HTTP_500, False, ProviderOutcome.INDETERMINATE),
        (FakeMode.TIMEOUT_BEFORE_COMMIT, False, ProviderOutcome.INDETERMINATE),
        (FakeMode.TIMEOUT_AFTER_COMMIT, True, ProviderOutcome.INDETERMINATE),
        (FakeMode.RAISE_BEFORE_COMMIT, False, None),
        (FakeMode.RAISE_AFTER_COMMIT, True, None),
        (FakeMode.WRONG_AMOUNT, True, ProviderOutcome.COMMITTED),
    ],
)
def test_every_mode_declares_its_certainty(
    mode: FakeMode, commits: bool, reported: ProviderOutcome | None
) -> None:
    assert (MODE_BEHAVIOR[mode].commits, MODE_BEHAVIOR[mode].reported) == (commits, reported)
    provider = FakePaymentProvider(default_mode=mode)
    if reported is None:
        with pytest.raises(FakeProviderError):
            provider.refund(_refund())
    else:
        assert provider.refund(_refund()).outcome is reported
    assert provider.commit_count() == int(commits)
    lookup = provider.lookup(KEY)
    assert lookup.outcome is (LookupOutcome.COMMITTED if commits else LookupOutcome.NOT_COMMITTED)


def test_a_repeated_request_returns_the_original_commit() -> None:
    provider = FakePaymentProvider()
    first = provider.refund(_refund())
    provider.script(FakeMode.INVALID_REQUEST)
    second = provider.refund(_refund())

    assert first.reference == second.reference
    assert second.outcome is ProviderOutcome.COMMITTED
    assert provider.commit_count() == 1
    assert len(provider.execute_calls) == 2


def test_lookup_of_an_uncommitted_key_fences_it() -> None:
    provider = FakePaymentProvider(default_mode=FakeMode.TIMEOUT_BEFORE_COMMIT)
    assert provider.refund(_refund()).outcome is ProviderOutcome.INDETERMINATE
    assert provider.lookup(KEY).outcome is LookupOutcome.NOT_COMMITTED

    provider.default_mode = FakeMode.SUCCESS
    late = provider.refund(_refund())
    assert late.outcome is ProviderOutcome.REJECTED_NOT_COMMITTED
    assert late.diagnostic is ProviderDiagnostic.FENCED
    assert provider.commit_count() == 0


def test_timeout_after_commit_is_discovered_by_lookup() -> None:
    provider = FakePaymentProvider(default_mode=FakeMode.TIMEOUT_AFTER_COMMIT)
    assert provider.refund(_refund()).outcome is ProviderOutcome.INDETERMINATE

    found = provider.lookup(KEY)
    assert found.outcome is LookupOutcome.COMMITTED
    assert found.reference == provider.committed_reference(KEY)
    assert found.amount == Decimal("10.00")


def test_indeterminate_lookup_resolves_nothing() -> None:
    provider = FakePaymentProvider(lookup_mode=FakeLookupMode.INDETERMINATE)
    assert provider.lookup(KEY).outcome is LookupOutcome.INDETERMINATE
    provider.lookup_mode = FakeLookupMode.AUTHORITATIVE
    assert provider.refund(_refund()).outcome is ProviderOutcome.COMMITTED


def test_fake_set_routes_each_operation_to_its_provider() -> None:
    fakes = FakeProviders()
    providers: Providers = fakes.as_providers()

    assert providers.for_operation(ProviderOperation.PAYMENT_REFUND) is fakes.payment
    assert providers.for_operation(ProviderOperation.RETURN_LABEL) is fakes.return_label
    assert providers.for_operation(ProviderOperation.REPLACEMENT_SHIPMENT) is fakes.replacement
    providers.execute(_refund())
    assert fakes.total_execute_calls() == 1


operations = st.lists(
    st.one_of(st.sampled_from(list(FakeMode)), st.just("lookup")), min_size=1, max_size=12
)


@settings(max_examples=300, deadline=None)
@given(operations)
def test_any_call_sequence_commits_at_most_once_with_one_reference(
    sequence: list[FakeMode | str],
) -> None:
    provider = FakePaymentProvider()
    references: set[str] = set()
    fenced_before_commit = False
    for step in sequence:
        if step == "lookup":
            lookup = provider.lookup(KEY)
            if lookup.outcome is LookupOutcome.NOT_COMMITTED:
                fenced_before_commit = True
            if lookup.reference:
                references.add(lookup.reference)
            continue
        provider.script(FakeMode(step))
        try:
            result = provider.refund(_refund())
        except FakeProviderError:
            continue
        if result.reference:
            references.add(result.reference)

    assert provider.commit_count() <= 1
    assert len(references) <= 1
    if fenced_before_commit:
        assert provider.commit_count() == 0
