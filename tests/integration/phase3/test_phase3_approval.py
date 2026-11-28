"""ApprovalService and the approval API against PostgreSQL."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from phase3_world import CUSTOMER, SUPERVISOR, Phase3Services, count, golden_proposal, money, row
from sqlalchemy import Connection
from sqlalchemy.orm import Session, sessionmaker

from support_ops.api.auth import get_auth_context
from support_ops.api.dependencies import get_approval_service
from support_ops.api.main import create_app
from support_ops.domain.actions import AuthorizationResult
from support_ops.domain.enums import ActionStatus, ApprovalStatus, AuthorizationReasonCode
from support_ops.domain.models import AuthContext
from support_ops.services.approval_service import ApprovalService
from support_ops.services.errors import (
    ApprovalConflictError,
    ApprovalForbiddenError,
    ApprovalNotFoundError,
)
from support_ops.synthetic.dataset import PreparedDataset


@pytest.fixture
def pending(services: Phase3Services, prepared: PreparedDataset) -> AuthorizationResult:
    result = services.authorization.authorize(
        CUSTOMER, golden_proposal(prepared, "amount-boundary-799")
    )
    assert result.approval_id is not None
    return result


def test_requires_approval_persists_an_awaiting_action_and_one_pending_approval(
    pending: AuthorizationResult, db: Connection, services: Phase3Services
) -> None:
    assert pending.reason_codes == (AuthorizationReasonCode.AMOUNT_EXCEEDS_AUTOMATIC_LIMIT,)
    assert pending.action_status is ActionStatus.AWAITING_APPROVAL
    assert pending.amount == money("799.00")
    assert "AUTH-1.1" in pending.triggered_rule_ids
    approval = row(db, "SELECT * FROM approvals WHERE approval_id = :a", a=pending.approval_id)
    assert (approval.action_id, approval.status, approval.decided_by) == (
        pending.action_id,
        "pending",
        None,
    )
    assert count(db, "audit_log", event_type="approval.requested") == 1
    assert count(db, "outbox", event_type="action.awaiting_approval") == 1
    assert services.fakes.total_execute_calls() == 0


def test_approval_authorizes_the_same_stored_action(
    pending: AuthorizationResult, db: Connection, services: Phase3Services
) -> None:
    result = services.approvals.approve(
        SUPERVISOR, str(pending.approval_id), reason="Photos confirm the damage."
    )

    assert (result.action_id, result.action_status) == (pending.action_id, ActionStatus.AUTHORIZED)
    assert result.execution_permitted
    approval = row(db, "SELECT * FROM approvals WHERE approval_id = :a", a=pending.approval_id)
    assert (approval.status, approval.decided_by, approval.decision_reason) == (
        "approved",
        "SUP-1",
        "Photos confirm the damage.",
    )
    assert approval.decided_at == services.clock.now()
    action = row(db, "SELECT status, amount FROM actions WHERE action_id = :a",
                 a=pending.action_id)  # fmt: skip
    assert (action.status, action.amount) == ("authorized", money("799.00"))
    audit = row(db, "SELECT actor_type, actor_id, details FROM audit_log "
                "WHERE event_type = 'approval.approved'")  # fmt: skip
    assert (audit.actor_type, audit.actor_id) == ("supervisor", "SUP-1")
    assert "Photos" not in str(audit.details)
    assert services.fakes.total_execute_calls() == 0

    executed = services.execution.execute(CUSTOMER, str(pending.action_id))
    assert executed.action_status is ActionStatus.SUCCEEDED
    refund = row(db, "SELECT amount, action_id FROM refunds WHERE action_id = :a",
                 a=pending.action_id)  # fmt: skip
    assert refund.amount == money("799.00")


def test_rejection_stops_the_action_with_no_side_effect(
    pending: AuthorizationResult, db: Connection, services: Phase3Services
) -> None:
    result = services.approvals.reject(SUPERVISOR, str(pending.approval_id), reason="Not damaged.")

    assert result.action_status is ActionStatus.REJECTED
    assert not result.execution_permitted
    executed = services.execution.execute(CUSTOMER, str(pending.action_id))
    assert executed.outcome.value == "not_executable"
    assert executed.action_status is ActionStatus.REJECTED
    assert services.fakes.total_execute_calls() == 0
    assert count(db, "refunds", action_id=pending.action_id) == 0


def test_repeated_or_conflicting_decisions_are_rejected(
    pending: AuthorizationResult, services: Phase3Services
) -> None:
    services.approvals.approve(SUPERVISOR, str(pending.approval_id))

    with pytest.raises(ApprovalConflictError):
        services.approvals.approve(SUPERVISOR, str(pending.approval_id))
    with pytest.raises(ApprovalConflictError):
        services.approvals.reject(SUPERVISOR, str(pending.approval_id), reason="Changed my mind.")


def test_only_supervisors_can_view_or_decide(
    pending: AuthorizationResult, services: Phase3Services
) -> None:
    with pytest.raises(ApprovalForbiddenError):
        services.approvals.approve(CUSTOMER, str(pending.approval_id))
    with pytest.raises(ApprovalForbiddenError):
        services.approvals.list_approvals(CUSTOMER)
    with pytest.raises(ApprovalNotFoundError):
        services.approvals.approve(SUPERVISOR, "APR-DOES-NOT-EXIST")


def test_detail_shows_proposal_authoritative_facts_amount_and_rules(
    pending: AuthorizationResult, services: Phase3Services
) -> None:
    listed = services.approvals.list_approvals(SUPERVISOR)
    detail = services.approvals.get_approval(SUPERVISOR, str(pending.approval_id))

    assert [a.approval_id for a in listed] == [pending.approval_id]
    assert detail.approval.amount == money("799.00")
    assert detail.triggered_rule_ids == ("AUTH-1.1", "DMG-4.1", "DMG-4.2", "RFD-2.2")
    assert detail.facts.payment_amount == money("799.00")
    assert detail.facts.payment_amount_refunded == money("0.00")
    (line,) = detail.facts.lines
    assert (line.requested_quantity, line.authorized_amount) == (1, money("799.00"))
    serialized = detail.model_dump_json()
    assert "Riley" not in serialized
    assert "@" not in serialized


# --- HTTP API ---------------------------------------------------------------------------


@pytest.fixture
def api(
    session_factory: sessionmaker[Session], services: Phase3Services
) -> Iterator[tuple[TestClient, dict[str, AuthContext]]]:
    app = create_app()
    identity: dict[str, AuthContext] = {"auth": SUPERVISOR}
    app.dependency_overrides[get_approval_service] = lambda: ApprovalService(
        session_factory, clock=services.clock
    )
    app.dependency_overrides[get_auth_context] = lambda: identity["auth"]
    with TestClient(app) as client:
        yield client, identity


def test_api_approve_then_execute_the_same_stored_action(
    api: tuple[TestClient, dict[str, AuthContext]],
    pending: AuthorizationResult,
    services: Phase3Services,
    db: Connection,
) -> None:
    client, _ = api
    listed = client.get("/approvals", params={"status": "pending"}).json()["approvals"]
    assert [a["approval_id"] for a in listed] == [pending.approval_id]
    detail = client.get(f"/approvals/{pending.approval_id}").json()
    assert detail["approval"]["amount"] == "799.00"

    approved = client.post(f"/approvals/{pending.approval_id}/approve", json={})
    assert approved.status_code == 200
    assert approved.json()["action_id"] == pending.action_id
    assert services.fakes.total_execute_calls() == 0

    executed = services.execution.execute(CUSTOMER, str(pending.action_id))
    assert executed.action_status is ActionStatus.SUCCEEDED
    assert (
        services.fakes.payment.execute_calls[0].idempotency_key
        == row(
            db, "SELECT idempotency_key FROM actions WHERE action_id = :a", a=pending.action_id
        ).idempotency_key
    )
    assert client.post(f"/approvals/{pending.approval_id}/approve", json={}).status_code == 409


def test_api_reject_has_no_side_effect_and_customers_cannot_call(
    api: tuple[TestClient, dict[str, AuthContext]],
    pending: AuthorizationResult,
    services: Phase3Services,
    db: Connection,
) -> None:
    client, identity = api
    identity["auth"] = CUSTOMER
    assert client.post(f"/approvals/{pending.approval_id}/approve", json={}).status_code == 403
    assert row(db, "SELECT status FROM approvals").status == ApprovalStatus.PENDING.value

    identity["auth"] = SUPERVISOR
    rejected = client.post(f"/approvals/{pending.approval_id}/reject", json={"reason": "No."})
    assert rejected.status_code == 200
    assert rejected.json()["action_status"] == "rejected"
    assert services.fakes.total_execute_calls() == 0
    assert count(db, "refunds", action_id=pending.action_id) == 0
