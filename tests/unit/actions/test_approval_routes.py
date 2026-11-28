"""Approval API: fail-closed authentication, supervisor-only access, and error mapping.

The service is replaced by a stub; the PostgreSQL behavior is covered by integration tests.
"""

import pytest
from action_factories import AT, CUSTOMER, SUPERVISOR, d
from fastapi.testclient import TestClient

from support_ops.api.auth import get_auth_context
from support_ops.api.dependencies import get_approval_service
from support_ops.api.main import create_app
from support_ops.domain.actions import ApprovalResult, ApprovalSummary
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    ApprovalStatus,
    Currency,
    RequestReason,
)
from support_ops.domain.models import AuthContext
from support_ops.services.errors import ApprovalConflictError, ApprovalNotFoundError

APPROVAL = "APR-T1"


class _StubService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def list_approvals(
        self, auth: AuthContext, *, status: ApprovalStatus, limit: int
    ) -> tuple[ApprovalSummary, ...]:
        self.calls.append(("list", (status, limit)))
        return (
            ApprovalSummary(
                approval_id=APPROVAL,
                action_id="ACT-T1",
                approval_status=ApprovalStatus.PENDING,
                action_status=ActionStatus.AWAITING_APPROVAL,
                action_type=ActionType.REFUND,
                reason=RequestReason.DAMAGED_ITEM,
                order_id="ORD-1",
                amount=d("799.00"),
                currency=Currency.USD,
                requested_at=AT,
                decided_at=None,
            ),
        )

    def get_approval(self, auth: AuthContext, approval_id: str) -> object:
        raise ApprovalNotFoundError(approval_id)

    def approve(self, auth: AuthContext, approval_id: str, *, reason: str | None) -> ApprovalResult:
        self.calls.append(("approve", reason))
        return ApprovalResult(
            approval_id=approval_id,
            action_id="ACT-T1",
            approval_status=ApprovalStatus.APPROVED,
            action_status=ActionStatus.AUTHORIZED,
            decided_by="SUP-1",
            decided_at=AT,
            execution_permitted=True,
        )

    def reject(self, auth: AuthContext, approval_id: str, *, reason: str) -> ApprovalResult:
        raise ApprovalConflictError(approval_id)


@pytest.fixture
def stub() -> _StubService:
    return _StubService()


def _client(stub: _StubService, auth: AuthContext | None) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_approval_service] = lambda: stub
    if auth is not None:
        app.dependency_overrides[get_auth_context] = lambda: auth
    return TestClient(app)


@pytest.fixture
def supervisor_client(stub: _StubService) -> TestClient:
    return _client(stub, SUPERVISOR)


ENDPOINTS = [
    ("get", "/approvals", None),
    ("get", f"/approvals/{APPROVAL}", None),
    ("post", f"/approvals/{APPROVAL}/approve", {}),
    ("post", f"/approvals/{APPROVAL}/reject", {"reason": "Not justified."}),
]


@pytest.mark.parametrize(("method", "path", "body"), ENDPOINTS)
def test_without_authentication_every_endpoint_fails_closed(
    stub: _StubService, method: str, path: str, body: object
) -> None:
    response = getattr(_client(stub, None), method)(path, **({"json": body} if body else {}))

    assert response.status_code == 401
    assert stub.calls == []


@pytest.mark.parametrize(("method", "path", "body"), ENDPOINTS)
def test_customers_cannot_call_approval_endpoints(
    stub: _StubService, method: str, path: str, body: object
) -> None:
    response = getattr(_client(stub, CUSTOMER), method)(path, **({"json": body} if body else {}))

    assert response.status_code == 403
    assert stub.calls == []


def test_supervisor_lists_pending_approvals(
    supervisor_client: TestClient, stub: _StubService
) -> None:
    response = supervisor_client.get("/approvals", params={"status": "pending", "limit": 10})

    assert response.status_code == 200
    body = response.json()["approvals"]
    assert body[0]["approval_id"] == APPROVAL
    assert body[0]["amount"] == "799.00"
    assert stub.calls == [("list", (ApprovalStatus.PENDING, 10))]


def test_service_errors_map_to_http_status(supervisor_client: TestClient) -> None:
    assert supervisor_client.get(f"/approvals/{APPROVAL}").status_code == 404
    rejected = supervisor_client.post(f"/approvals/{APPROVAL}/reject", json={"reason": "No."})
    assert rejected.status_code == 409
    assert "ACT-" not in rejected.text


def test_approve_accepts_an_optional_reason(
    supervisor_client: TestClient, stub: _StubService
) -> None:
    assert supervisor_client.post(f"/approvals/{APPROVAL}/approve").status_code == 200
    assert (
        supervisor_client.post(
            f"/approvals/{APPROVAL}/approve", json={"reason": "Verified photos."}
        ).json()["action_status"]
        == "authorized"
    )
    assert stub.calls == [("approve", None), ("approve", "Verified photos.")]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (f"/approvals/{APPROVAL}/reject", {}),
        (f"/approvals/{APPROVAL}/reject", {"reason": "   "}),
        (f"/approvals/{APPROVAL}/approve", {"customer_id": "CUST-10"}),
        (f"/approvals/{APPROVAL}/approve", {"amount": "1.00"}),
        ("/approvals/not-an-id/approve", {}),
    ],
)
def test_invalid_requests_are_rejected_before_the_service(
    supervisor_client: TestClient, stub: _StubService, path: str, body: object
) -> None:
    assert supervisor_client.post(path, json=body).status_code == 422
    assert stub.calls == []


def test_list_limits_are_bounded(supervisor_client: TestClient) -> None:
    assert supervisor_client.get("/approvals", params={"limit": 0}).status_code == 422
    assert supervisor_client.get("/approvals", params={"limit": 201}).status_code == 422
    assert supervisor_client.get("/approvals", params={"status": "bogus"}).status_code == 422
