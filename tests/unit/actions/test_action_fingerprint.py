"""Deterministic semantic fingerprints and provider idempotency keys."""

import random
import re
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from support_ops.domain.enums import ActionType, RequestReason
from support_ops.domain.fingerprint import action_fingerprint, provider_idempotency_key

SHA256 = re.compile(r"^[0-9a-f]{64}$")

item_ids = st.from_regex(r"ITEM-[A-Z0-9]{1,6}", fullmatch=True)
items = st.dictionaries(item_ids, st.integers(1, 50), min_size=1, max_size=6).map(
    lambda mapping: list(mapping.items())
)
intents = st.fixed_dictionaries(
    {
        "customer_id": st.sampled_from(["CUST-10", "CUST-20"]),
        "order_id": st.sampled_from(["ORD-1", "ORD-2"]),
        "action_type": st.sampled_from(list(ActionType)),
        "reason": st.sampled_from(list(RequestReason)),
        "items": items,
    }
)


def _canonical(intent: dict[str, Any]) -> tuple[object, ...]:
    return (
        intent["customer_id"],
        intent["order_id"],
        intent["action_type"],
        intent["reason"],
        tuple(sorted(intent["items"])),
    )


def test_known_vector_is_stable_across_processes_and_releases() -> None:
    # A changed value would silently stop deduplicating actions created before a deploy.
    assert (
        action_fingerprint(
            customer_id="CUST-10",
            order_id="ORD-DUPLICATE-001",
            action_type=ActionType.REFUND,
            reason=RequestReason.DAMAGED_ITEM,
            items=[("ITEM-DUPLICATE-001-1", 1)],
        )
        == "d0e1035e25cfabcae658f2fc19b5669ba545d6548110b73eadba7bb43a85d119"
    )


@settings(max_examples=200, deadline=None)
@given(intents, st.randoms(use_true_random=False))
def test_item_order_never_changes_the_fingerprint(
    intent: dict[str, Any], rnd: random.Random
) -> None:
    shuffled = list(intent["items"])
    rnd.shuffle(shuffled)
    fingerprint = action_fingerprint(**intent)

    assert SHA256.fullmatch(fingerprint)
    assert action_fingerprint(**{**intent, "items": shuffled}) == fingerprint


@settings(max_examples=300, deadline=None)
@given(intents, intents)
def test_fingerprints_are_equal_exactly_for_equal_business_intent(
    first: dict[str, Any], second: dict[str, Any]
) -> None:
    same_intent = _canonical(first) == _canonical(second)

    assert (action_fingerprint(**first) == action_fingerprint(**second)) == same_intent


@pytest.mark.parametrize(
    "change",
    [
        {"customer_id": "CUST-20"},
        {"order_id": "ORD-2"},
        {"action_type": ActionType.RETURN},
        {"reason": RequestReason.CHANGE_OF_MIND},
        {"items": [("ITEM-1", 2)]},
        {"items": [("ITEM-2", 1)]},
        {"items": [("ITEM-1", 1), ("ITEM-2", 1)]},
    ],
)
def test_each_business_field_participates(change: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "customer_id": "CUST-10",
        "order_id": "ORD-1",
        "action_type": ActionType.REFUND,
        "reason": RequestReason.DAMAGED_ITEM,
        "items": [("ITEM-1", 1)],
    }
    assert action_fingerprint(**base) != action_fingerprint(**{**base, **change})


def test_duplicate_items_are_rejected() -> None:
    with pytest.raises(ValueError, match="same item twice"):
        action_fingerprint(
            customer_id="CUST-10",
            order_id="ORD-1",
            action_type=ActionType.REFUND,
            reason=RequestReason.DAMAGED_ITEM,
            items=[("ITEM-1", 1), ("ITEM-1", 2)],
        )


def test_provider_keys_are_unique_per_action_and_stable() -> None:
    first = provider_idempotency_key("ACT-1")
    assert SHA256.fullmatch(first)
    assert provider_idempotency_key("ACT-1") == first
    assert provider_idempotency_key("ACT-2") != first
