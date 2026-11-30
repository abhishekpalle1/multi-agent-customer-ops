"""Phase 10 API routes over a fake orchestrator: identity, validation, HTTP semantics, limits.

No network, database, or LLM: the orchestrator and case reader are in-memory fakes.
"""

import json
import logging
import re
from contextlib import nullcontext

import pytest
from api_fixtures import (
    TOKEN_10,
    TOKEN_20,
    FakeCases,
    FakeOperations,
    bearer,
    case_snapshot,
    client_for,
    result,
    results_by_outcome,
    runtime,
)
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from support_ops.agents.contracts import RunErrorCode, RunOutcome
from support_ops.agents.orchestrator import CustomerOperationRequest
from support_ops.api.errors import MAX_REQUEST_BODY_BYTES
from support_ops.api.main import create_app
from support_ops.api.routes import health as health_routes
from support_ops.api.routes.health import readiness_engine
from support_ops.config import DatabaseConfigError
from support_ops.domain.enums import Role

TRACE_RE = re.compile(r"^trace-[0-9a-f]{32}$")
LEAK = 'connection to server at "secret-host.example.test" failed: password=hunter2'


def _echo(outcome: RunOutcome = RunOutcome.COMPLETED) -> FakeOperations:
    by_outcome = results_by_outcome()

    def respond(request: CustomerOperationRequest):
        return by_outcome[outcome].model_copy(update={"trace_id": request.trace_id})

    return FakeOperations(respond)


# --- identity -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer"},
        {"Authorization": f"Basic {TOKEN_10}"},
        {"Authorization": "Bearer not-a-configured-token-000000000000"},
        {"X-Customer-Id": "CUST-10"},
    ],
)
def test_chat_without_valid_identity_fails_closed(headers: dict[str, str]) -> None:
    operations = _echo()
    with client_for(runtime(operations)) as client:
        response = client.post("/chat", json={"message": "Where is my order?"}, headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {
        "error": {"code": "unauthenticated", "message": "Authentication required."}
    }
    assert operations.requests == []


def test_demo_auth_disabled_means_every_token_is_refused() -> None:
    operations = _echo()
    with client_for(runtime(operations, tokens=None)) as client:
        response = client.post("/chat", json={"message": "hi"}, headers=bearer())

    assert response.status_code == 401
    assert operations.requests == []


def test_identity_comes_only_from_the_token() -> None:
    operations = _echo()
    with client_for(runtime(operations)) as client:
        first = client.post("/chat", json={"message": "  Where is it?  "}, headers=bearer())
        second = client.post("/chat", json={"message": "Where is it?"}, headers=bearer(TOKEN_20))

    assert first.status_code == second.status_code == 200
    seen = [(r.auth.role, r.auth.customer_id, r.message) for r in operations.requests]
    assert seen == [
        (Role.CUSTOMER, "CUST-10", "Where is it?"),
        (Role.CUSTOMER, "CUST-20", "Where is it?"),
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"message": "Refund me", "customer_id": "CUST-20"},
        {"message": "Refund me", "trace_id": "trace-attacker"},
        {"message": "Refund me", "amount": "999.00"},
        {"message": "Refund me", "role": "supervisor", "supervisor_id": "SUP-1"},
        {"message": "Refund me", "action_id": "ACT-1", "idempotency_key": "k"},
    ],
)
def test_client_authored_authority_fields_are_rejected(body: dict[str, str]) -> None:
    operations = _echo()
    with client_for(runtime(operations)) as client:
        response = client.post("/chat", json=body, headers=bearer())

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert "CUST-20" not in response.text
    assert "999.00" not in response.text
    assert operations.requests == []


def test_authentication_is_checked_before_body_validation() -> None:
    with client_for(runtime(_echo())) as client:
        response = client.post("/chat", json={"customer_id": "CUST-20"})

    assert response.status_code == 401


@pytest.mark.parametrize(
    "body",
    [{}, {"message": ""}, {"message": "   "}, {"message": "x" * 2001}, {"message": ["a"]}],
)
def test_invalid_messages_return_a_closed_422_without_echo(body: object) -> None:
    with client_for(runtime(_echo())) as client:
        response = client.post("/chat", json=body, headers=bearer())

    assert response.status_code == 422
    assert response.json() == {
        "error": {"code": "invalid_request", "message": "The request was invalid."}
    }


def test_non_json_body_is_invalid() -> None:
    with client_for(runtime(_echo())) as client:
        response = client.post(
            "/chat",
            content=b"<script>alert(1)</script>",
            headers={**bearer(), "Content-Type": "application/json"},
        )

    assert response.status_code == 422
    assert "script" not in response.text


# --- outcomes and HTTP semantics ----------------------------------------------------


@pytest.mark.parametrize("outcome", sorted(set(RunOutcome) - {RunOutcome.INTERNAL_ERROR}))
def test_business_outcomes_are_200_with_explicit_outcome(outcome: RunOutcome) -> None:
    with client_for(runtime(_echo(outcome))) as client:
        response = client.post("/chat", json={"message": "help"}, headers=bearer())

    body = response.json()
    assert response.status_code == 200
    assert body["outcome"] == outcome.value
    assert TRACE_RE.fullmatch(body["trace_id"])
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("code", "status", "api_code"),
    [
        (RunErrorCode.MODEL_UNAVAILABLE, 503, "model_unavailable"),
        (RunErrorCode.MODEL_TIMEOUT, 504, "model_timeout"),
        (RunErrorCode.DEPENDENCY_UNAVAILABLE, 503, "dependency_unavailable"),
        (RunErrorCode.INVALID_AGENT_OUTPUT, 502, "agent_failure"),
        (RunErrorCode.INTERNAL, 500, "internal_error"),
    ],
)
def test_contained_failures_return_safe_projection_with_5xx(
    code: RunErrorCode, status: int, api_code: str
) -> None:
    operations = FakeOperations(
        lambda request: result(
            RunOutcome.INTERNAL_ERROR,
            error_code=code,
            message="Sorry, something went wrong while processing your request.",
            trace_id=request.trace_id or "trace-x",
        )
    )
    with client_for(runtime(operations)) as client:
        response = client.post("/chat", json={"message": "help"}, headers=bearer())

    body = response.json()
    assert response.status_code == status
    assert body["outcome"] == "internal_error"
    assert body["error_code"] == api_code
    assert body["trace_id"] == operations.requests[0].trace_id
    assert "sentinel" not in response.text.lower()


def test_unconfigured_runtime_returns_503_service_unavailable() -> None:
    with client_for(runtime(None)) as client:
        response = client.post("/chat", json={"message": "hi"}, headers=bearer())

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


def test_app_without_runtime_factory_fails_closed() -> None:
    with TestClient(create_app()) as client:
        chat = client.post("/chat", json={"message": "hi"}, headers=bearer())
        case = client.get("/cases/CASE-T1", headers=bearer())

    assert chat.status_code == 401
    assert case.status_code == 401


def test_unexpected_exception_is_a_closed_500_without_detail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def explode(_request: CustomerOperationRequest):
        raise RuntimeError(LEAK)

    with caplog.at_level(logging.DEBUG), client_for(runtime(FakeOperations(explode))) as client:
        response = client.post("/chat", json={"message": "hi"}, headers=bearer())

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret-host" not in response.text
    assert "hunter2" not in caplog.text
    assert "secret-host" not in caplog.text
    assert "RuntimeError" in caplog.text


# --- limits ---------------------------------------------------------------------------


def test_busy_gate_rejects_immediately_with_retry_after() -> None:
    operations = _echo()
    api_runtime = runtime(operations, limit=1)
    with client_for(api_runtime) as client, api_runtime.gate.slot():
        response = client.post("/chat", json={"message": "hi"}, headers=bearer())

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "server_busy"
    assert response.headers["retry-after"] == "5"
    assert operations.requests == []
    assert api_runtime.gate.active == 0


def test_operation_deadline_returns_504_with_correlation_and_releases_gate() -> None:
    operations = _echo()
    operations.delay = 1.0
    api_runtime = runtime(operations, timeout=0.05)
    with client_for(api_runtime) as client:
        response = client.post("/chat", json={"message": "hi"}, headers=bearer())

    body = response.json()
    assert response.status_code == 504
    assert body["error"]["code"] == "operation_timeout"
    assert "check your case status" in body["error"]["message"]
    assert body["trace_id"] == operations.requests[0].trace_id
    assert api_runtime.gate.active == 0


def test_oversized_bodies_are_rejected_before_parsing() -> None:
    operations = _echo()
    payload = json.dumps({"message": "x" * (MAX_REQUEST_BODY_BYTES + 1)})
    with client_for(runtime(operations)) as client:
        response = client.post(
            "/chat",
            content=payload,
            headers={**bearer(), "Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert operations.requests == []


def test_streamed_bodies_without_content_length_are_limited() -> None:
    operations = _echo()
    chunk = b"x" * 4096

    def chunks():
        yield b'{"message": "'
        for _ in range(8):
            yield chunk
        yield b'"}'

    with client_for(runtime(operations)) as client:
        response = client.post(
            "/chat", content=chunks(), headers={**bearer(), "Content-Type": "application/json"}
        )

    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert operations.requests == []


def test_security_headers_on_api_responses() -> None:
    with client_for(runtime(_echo())) as client:
        response = client.post("/chat", json={"message": "hi"}, headers=bearer())

    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-frame-options"] == "DENY"
    assert "access-control-allow-origin" not in response.headers


def test_cors_preflight_is_not_granted() -> None:
    with client_for(runtime(_echo())) as client:
        response = client.options(
            "/chat",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert "access-control-allow-origin" not in response.headers


# --- cases ----------------------------------------------------------------------------


def _cases() -> FakeCases:
    return FakeCases(snapshots={("CUST-10", "CASE-T1"): case_snapshot("CASE-T1")})


def test_customer_reads_own_case() -> None:
    with client_for(runtime(_echo(), _cases())) as client:
        response = client.get("/cases/CASE-T1", headers=bearer())

    body = response.json()
    assert response.status_code == 200
    assert body["case_id"] == "CASE-T1"
    assert body["actions"][0]["status"] == "unknown"
    assert body["actions"][0]["reconciliation_required"] is True
    assert body["actions"][0]["amount"] == "49.99"
    assert "action_id" not in body["actions"][0]


def test_other_customers_case_is_indistinguishable_from_missing() -> None:
    with client_for(runtime(_echo(), _cases())) as client:
        foreign = client.get("/cases/CASE-T1", headers=bearer(TOKEN_20))
        missing = client.get("/cases/CASE-NOPE", headers=bearer())

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json()
    assert foreign.json()["error"]["code"] == "case_not_found"


@pytest.mark.parametrize("case_id", ["case-t1", "ORD-1", "CASE-", "CASE-T1%20OR%201=1"])
def test_malformed_case_ids_are_invalid(case_id: str) -> None:
    with client_for(runtime(_echo(), _cases())) as client:
        response = client.get(f"/cases/{case_id}", headers=bearer())

    assert response.status_code == 422


def test_case_lookup_requires_identity() -> None:
    with client_for(runtime(_echo(), _cases())) as client:
        response = client.get("/cases/CASE-T1")

    assert response.status_code == 401


def test_case_database_failure_is_sanitized(caplog: pytest.LogCaptureFixture) -> None:
    cases = FakeCases(error=OperationalError("SELECT", {}, Exception(LEAK)))
    with caplog.at_level(logging.DEBUG), client_for(runtime(_echo(), cases)) as client:
        response = client.get("/cases/CASE-T1", headers=bearer())

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "dependency_unavailable"
    assert "secret-host" not in response.text
    assert "secret-host" not in caplog.text


# --- approvals stay closed to demo identities --------------------------------------


def test_demo_customer_tokens_cannot_reach_supervisor_endpoints() -> None:
    with client_for(runtime(_echo())) as client:
        anonymous = client.get("/approvals")
        customer = client.get("/approvals", headers=bearer())

    assert anonymous.status_code == 401
    assert customer.status_code == 403
    assert customer.json()["error"]["code"] == "forbidden"


def test_unknown_routes_use_the_closed_envelope() -> None:
    with client_for(runtime(_echo())) as client:
        response = client.get("/nope")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


# --- health ---------------------------------------------------------------------------


class _Engine:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def connect(self):
        if self.fail:
            raise OperationalError("SELECT 1", {}, Exception(LEAK))
        return _Connection()


class _Connection:
    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, statement: object):
        value = "0.8.0" if "pg_extension" in str(statement) else 1
        return type("R", (), {"scalar_one_or_none": lambda _self: value})()


def _health_client(api_runtime, engine: _Engine | None) -> TestClient:
    app = create_app(runtime_factory=lambda: nullcontext(api_runtime))
    app.dependency_overrides[readiness_engine] = lambda: engine
    return TestClient(app)


def test_liveness_needs_no_dependencies() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/health/live").json() == {"status": "ok"}


def test_readiness_requires_database_and_composed_runtime() -> None:
    with _health_client(runtime(_echo(), _cases()), _Engine()) as client:
        ready = client.get("/health/ready")
    with _health_client(runtime(None), _Engine()) as client:
        not_composed = client.get("/health/ready")
    with _health_client(runtime(_echo(), _cases()), _Engine(fail=True)) as client:
        no_database = client.get("/health/ready")

    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ready",
        "checks": {"database": "ok", "pgvector": "ok", "operations": "ok"},
    }
    assert not_composed.status_code == 503
    assert not_composed.json()["checks"]["operations"] == "unavailable"
    assert no_database.status_code == 503
    assert "secret-host" not in no_database.text


def test_readiness_without_database_configuration_is_503_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unconfigured() -> None:
        raise DatabaseConfigError("DATABASE_URL is not set.")

    monkeypatch.setattr(health_routes, "get_engine", unconfigured)
    with TestClient(create_app(runtime_factory=lambda: nullcontext(runtime(None)))) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"database": "error", "pgvector": "unknown", "operations": "unavailable"},
    }
