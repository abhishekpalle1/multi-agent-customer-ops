"""Deterministic action fingerprints and provider idempotency keys.

Both are SHA-256 digests of canonical JSON (sorted keys, no whitespace, ASCII only), so the
same inputs give the same key in every process. Python's ``hash()`` is never used: it is
salted per process. Inputs are canonical business identifiers only, never free text.

- The **semantic fingerprint** identifies one business intent: who (the authenticated
  customer), what (action type and reason), and which order/items/quantities. It excludes
  the case (a duplicate request opened in a second case is still a duplicate) and the
  amount (derived deterministically from trusted facts). The partial unique index on
  ``actions.semantic_fingerprint`` is the final concurrency guard.
- The **provider idempotency key** is unique per stored action, so a retry after a
  confirmed failure (a new action) never reuses an earlier provider operation.
"""

import hashlib
import json
from collections.abc import Iterable
from typing import Final

from support_ops.domain.enums import ActionType, RequestReason

FINGERPRINT_KIND: Final = "support-ops/action-fingerprint"
FINGERPRINT_VERSION: Final = 1
PROVIDER_KEY_KIND: Final = "support-ops/provider-idempotency"
PROVIDER_KEY_VERSION: Final = 1


def canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def action_fingerprint(
    *,
    customer_id: str,
    order_id: str,
    action_type: ActionType,
    reason: RequestReason,
    items: Iterable[tuple[str, int]],
) -> str:
    """Semantic fingerprint; item order never matters, duplicate item IDs are rejected."""
    selected = sorted(items)
    item_ids = [item_id for item_id, _ in selected]
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("A fingerprint cannot contain the same item twice.")
    return sha256_hex(
        canonical_json(
            {
                "kind": FINGERPRINT_KIND,
                "v": FINGERPRINT_VERSION,
                "customer_id": customer_id,
                "order_id": order_id,
                "action_type": action_type.value,
                "reason": reason.value,
                "items": [[item_id, quantity] for item_id, quantity in selected],
            }
        )
    )


def provider_idempotency_key(action_id: str) -> str:
    return sha256_hex(
        canonical_json(
            {"kind": PROVIDER_KEY_KIND, "v": PROVIDER_KEY_VERSION, "action_id": action_id}
        )
    )
