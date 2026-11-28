"""Phase 3 schema: constraints and partial unique indexes enforced by PostgreSQL itself."""

from typing import Any

import pytest
from phase3_world import scalar
from sqlalchemy import Connection, insert, text, update
from sqlalchemy.exc import IntegrityError

from support_ops.db.schema import Action, Case
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    CaseStatus,
    Currency,
    ProviderOperation,
    RequestReason,
)
from support_ops.domain.fingerprint import provider_idempotency_key

CHECK, UNIQUE = "23514", "23505"
FINGERPRINT = "f" * 64


@pytest.fixture
def case(db: Connection) -> Connection:
    db.execute(
        insert(Case).values(
            case_id="CASE-SCHEMA", customer_id="CUST-10", order_id="ORD-DAMAGED-008",
            status=CaseStatus.OPEN,
        )
    )  # fmt: skip
    return db


def _action(action_id: str, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "action_id": action_id,
        "case_id": "CASE-SCHEMA",
        "order_id": "ORD-DAMAGED-008",
        "action_type": ActionType.REFUND,
        "status": ActionStatus.AUTHORIZED,
        "reason": RequestReason.DAMAGED_ITEM,
        "amount": "104.18",
        "currency": Currency.USD,
        "idempotency_key": provider_idempotency_key(action_id),
        "semantic_fingerprint": FINGERPRINT,
        "authorization_decision": AuthorizationDecision.ALLOW,
        "decided_at": text("now()"),
        "authorization_policy_version": "p3-auth-2026.11",
    }
    values.update(overrides)
    return values


def _violation(connection: Connection, values: dict[str, Any]) -> tuple[str | None, str | None]:
    with pytest.raises(IntegrityError) as caught, connection.begin_nested():
        connection.execute(insert(Action).values(**values))
    orig = caught.value.orig
    return getattr(orig, "sqlstate", None), getattr(
        getattr(orig, "diag", None), "constraint_name", None
    )


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"semantic_fingerprint": "NOT-A-HASH"}, "ck_actions_semantic_fingerprint_format"),
        ({"currency": None}, "ck_actions_currency_matches_amount"),
        ({"shipping_amount": "200.00"}, "ck_actions_shipping_amount_within_amount"),
        ({"authorization_policy_version": None}, "ck_actions_policy_version_matches_decision"),
        ({"status": ActionStatus.FAILED, "execution_started_at": text("now()"),
          "completed_at": text("now()")}, "ck_actions_failure_code_matches_status"),
        ({"status": ActionStatus.UNKNOWN, "execution_started_at": text("now()"),
          "provider_operation": ProviderOperation.PAYMENT_REFUND},
         "ck_actions_unknown_requires_provider_diagnostic"),
        ({"status": ActionStatus.EXECUTING, "execution_started_at": text("now()")},
         "ck_actions_provider_operation_matches_status"),
        ({"status": ActionStatus.SUCCEEDED, "execution_started_at": text("now()"),
          "completed_at": text("now()"), "provider_operation": ProviderOperation.PAYMENT_REFUND},
         "ck_actions_provider_reference_matches_status"),
        ({"reconciliation_attempts": 1}, "ck_actions_last_reconciled_at_matches_attempts"),
        ({"amount": None, "currency": None}, "ck_actions_refund_requires_positive_amount"),
    ],
)  # fmt: skip
def test_invalid_action_states_are_rejected(
    case: Connection, overrides: dict[str, Any], constraint: str
) -> None:
    assert _violation(case, _action("ACT-SCHEMA-1", **overrides)) == (CHECK, constraint)


def test_proposed_and_denied_refunds_may_have_no_amount(case: Connection) -> None:
    case.execute(
        insert(Action).values(
            **_action(
                "ACT-SCHEMA-1",
                status=ActionStatus.PROPOSED,
                amount=None,
                currency=None,
                authorization_decision=None,
                decided_at=None,
                authorization_policy_version=None,
            )
        )
    )
    case.execute(
        update(Action)
        .where(Action.action_id == "ACT-SCHEMA-1")
        .values(
            status=ActionStatus.DENIED,
            authorization_decision=AuthorizationDecision.DENY,
            decided_at=text("now()"),
            authorization_policy_version="p3-auth-2026.11",
        )
    )
    assert scalar(case, "SELECT status FROM actions WHERE action_id = 'ACT-SCHEMA-1'") == "denied"


def test_only_one_active_action_per_semantic_fingerprint(case: Connection) -> None:
    case.execute(insert(Action).values(**_action("ACT-SCHEMA-1")))

    assert _violation(case, _action("ACT-SCHEMA-2")) == (
        UNIQUE,
        "uq_actions_semantic_fingerprint_active",
    )
    case.execute(
        insert(Action).values(
            **_action(
                "ACT-SCHEMA-3",
                status=ActionStatus.DENIED,
                authorization_decision=AuthorizationDecision.DENY,
            )
        )
    )


def test_only_one_in_flight_action_per_order(case: Connection) -> None:
    executing = {
        "status": ActionStatus.EXECUTING,
        "execution_started_at": text("now()"),
        "provider_operation": ProviderOperation.PAYMENT_REFUND,
    }
    case.execute(insert(Action).values(**_action("ACT-SCHEMA-1", **executing)))

    assert _violation(
        case, _action("ACT-SCHEMA-2", semantic_fingerprint="e" * 64, **executing)
    ) == (UNIQUE, "uq_actions_order_id_in_flight")


def test_partial_index_predicates_are_as_designed(db: Connection) -> None:
    definitions = dict(
        db.execute(
            text(
                "SELECT indexname, indexdef FROM pg_indexes WHERE indexname IN "
                "('uq_actions_semantic_fingerprint_active', 'uq_actions_order_id_in_flight')"
            )
        ).all()
    )
    fingerprint = definitions["uq_actions_semantic_fingerprint_active"]
    in_flight = definitions["uq_actions_order_id_in_flight"]

    assert "UNIQUE" in fingerprint
    assert "'denied'" in fingerprint
    assert "'failed'" in fingerprint
    assert "UNIQUE" in in_flight
    assert "'executing'" in in_flight
    assert "'unknown'" in in_flight


def test_audit_log_rejects_updates_and_deletes(db: Connection) -> None:
    db.execute(
        text(
            "INSERT INTO audit_log (actor_type, event_type, entity_type, entity_id) "
            "VALUES ('system', 'test.event', 'case', 'CASE-X')"
        )
    )
    for statement in ("UPDATE audit_log SET event_type = 'changed'", "DELETE FROM audit_log"):
        with pytest.raises(IntegrityError) as caught, db.begin_nested():
            db.execute(text(statement))
        assert getattr(caught.value.orig, "sqlstate", None) == "23000"
