"""Builders for Phase 10 API unit tests (no network, database, or LLM)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal

from fastapi import FastAPI
from fastapi.testclient import TestClient

from support_ops.agents.contracts import (
    ActionRef,
    AgentOutputs,
    CustomerOperationResult,
    EscalationRef,
    PolicyAgentResult,
    PolicyCitation,
    PolicyEvidenceStatus,
    RouteKind,
    RunErrorCode,
    RunOutcome,
)
from support_ops.agents.orchestrator import CustomerOperationRequest
from support_ops.api.composition import ApiRuntime, OperationGate
from support_ops.api.demo_auth import DemoTokenAuthenticator
from support_ops.api.main import create_app
from support_ops.domain.actions import CaseActionFacts
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    CaseStatus,
    Currency,
    EscalationOutcome,
    EscalationReasonCode,
)
from support_ops.domain.models import AuthContext
from support_ops.services.case_query_service import CaseSnapshot
from support_ops.services.errors import CaseNotFoundError
from support_ops.tools.spec import AgentName

AT = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
TOKEN_10 = "demo-token-for-customer-ten-000000000001"
TOKEN_20 = "demo-token-for-customer-twenty-000000002"
TOKENS = f"CUST-10:{TOKEN_10},CUST-20:{TOKEN_20}"

SENTINELS = (
    "sentinel-model-name",
    "SENTINEL_REASON",
    "APR-SENTINEL1",
    "sentinel_authorization_outcome",
    "sentinel_policy_key",
    "sentinel-ruleset",
    "SENTINEL AGENT EVIDENCE",
    "SENTINEL AGENT ANSWER",
)


def bearer(token: str = TOKEN_10) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def action_ref(status: ActionStatus, decision: AuthorizationDecision, **extra: object) -> ActionRef:
    values: dict[str, object] = {
        "action_id": "ACT-T1",
        "case_id": "CASE-T1",
        "action_type": ActionType.REFUND,
        "decision": decision,
        "authorization_outcome": "sentinel_authorization_outcome",
        "action_status": status,
        "amount": Decimal("49.99"),
        "shipping_amount": Decimal("0.00"),
        "currency": Currency.USD,
        "reason_codes": ("SENTINEL_REASON",),
        "triggered_rule_ids": ("RFD-9.9",),
    }
    values.update(extra)
    return ActionRef(**values)


def result(
    outcome: RunOutcome,
    *,
    error_code: RunErrorCode | None = None,
    action: ActionRef | None = None,
    escalation: EscalationRef | None = None,
    route: RouteKind = RouteKind.ACTION_REQUEST,
    message: str = "Deterministic customer message.",
    trace_id: str = "trace-" + "a" * 32,
    case_id: str | None = None,
) -> CustomerOperationResult:
    return CustomerOperationResult(
        run_id="RUN-0123abcd",
        trace_id=trace_id,
        agent_model="sentinel-model-name",
        outcome=outcome,
        error_code=error_code,
        route=route,
        case_id=case_id,
        action=action,
        escalation=escalation,
        policy_citations=(
            PolicyCitation(
                section_id="DMG-4.2",
                citation="Damaged items, section 4.2",
                policy_key="sentinel_policy_key",
                policy_version="3",
                ruleset_version="sentinel-ruleset",
            ),
        ),
        agent_outputs=AgentOutputs(
            policy=PolicyAgentResult(
                status=PolicyEvidenceStatus.SUFFICIENT,
                section_ids=("DMG-4.2",),
                evidence_summary="SENTINEL AGENT EVIDENCE",
                customer_answer="SENTINEL AGENT ANSWER",
            )
        ),
        stages=(),
        tool_calls=(),
        customer_message=message,
        started_at=AT,
        completed_at=AT,
    )


def escalation_ref() -> EscalationRef:
    return EscalationRef(
        case_id="CASE-T1",
        reason_code=EscalationReasonCode.CUSTOMER_REQUESTED_HUMAN,
        outcome=EscalationOutcome.ESCALATED,
        source=AgentName.RESOLUTION_AGENT,
    )


def results_by_outcome() -> dict[RunOutcome, CustomerOperationResult]:
    return {
        RunOutcome.COMPLETED: result(
            RunOutcome.COMPLETED,
            action=action_ref(ActionStatus.SUCCEEDED, AuthorizationDecision.ALLOW),
            case_id="CASE-T1",
        ),
        RunOutcome.NEEDS_CLARIFICATION: result(
            RunOutcome.NEEDS_CLARIFICATION, route=RouteKind.CLARIFICATION
        ),
        RunOutcome.ESCALATED: result(
            RunOutcome.ESCALATED,
            escalation=escalation_ref(),
            route=RouteKind.DIRECT_ESCALATION,
            case_id="CASE-T1",
        ),
        RunOutcome.DENIED: result(
            RunOutcome.DENIED,
            action=action_ref(ActionStatus.DENIED, AuthorizationDecision.DENY),
        ),
        RunOutcome.REQUIRES_APPROVAL: result(
            RunOutcome.REQUIRES_APPROVAL,
            action=action_ref(
                ActionStatus.AWAITING_APPROVAL,
                AuthorizationDecision.REQUIRES_APPROVAL,
                approval_id="APR-SENTINEL1",
            ),
            case_id="CASE-T1",
        ),
        RunOutcome.EXECUTION_FAILED: result(
            RunOutcome.EXECUTION_FAILED,
            action=action_ref(ActionStatus.FAILED, AuthorizationDecision.ALLOW),
        ),
        RunOutcome.RECONCILIATION_REQUIRED: result(
            RunOutcome.RECONCILIATION_REQUIRED,
            action=action_ref(
                ActionStatus.UNKNOWN, AuthorizationDecision.ALLOW, reconciliation_required=True
            ),
        ),
    }


@dataclass
class FakeOperations:
    """Stands in for ``CustomerOperationOrchestrator``; records the trusted requests."""

    respond: Callable[[CustomerOperationRequest], CustomerOperationResult]
    delay: float = 0.0
    requests: list[CustomerOperationRequest] = field(default_factory=list)

    async def run(self, request: CustomerOperationRequest) -> CustomerOperationResult:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.respond(request)


@dataclass
class FakeCases:
    snapshots: dict[tuple[str, str], CaseSnapshot] = field(default_factory=dict)
    error: Exception | None = None

    def get_case(self, auth: AuthContext, case_id: str) -> CaseSnapshot:
        if self.error is not None:
            raise self.error
        found = self.snapshots.get((auth.customer_id or "", case_id))
        if found is None:
            raise CaseNotFoundError(case_id)
        return found


def case_snapshot(case_id: str = "CASE-T1") -> CaseSnapshot:
    return CaseSnapshot(
        case_id=case_id,
        status=CaseStatus.OPEN,
        order_id="ORD-DAMAGED-008",
        actions=(
            CaseActionFacts(
                action_type=ActionType.REFUND,
                status=ActionStatus.UNKNOWN,
                authorization_decision=AuthorizationDecision.ALLOW,
                approval_status=None,
                amount=Decimal("49.99"),
                shipping_amount=Decimal("0.00"),
                currency=Currency.USD,
                created_at=AT,
                updated_at=AT,
            ),
        ),
    )


def runtime(
    operations: FakeOperations | None = None,
    cases: FakeCases | None = None,
    *,
    tokens: str | None = TOKENS,
    limit: int = 4,
    timeout: float = 30.0,
) -> ApiRuntime:
    return ApiRuntime(
        authenticator=DemoTokenAuthenticator.parse(tokens) if tokens else None,
        operations=operations,
        cases=cases,
        gate=OperationGate(limit),
        operation_timeout_seconds=timeout,
    )


def app_for(api_runtime: ApiRuntime) -> FastAPI:
    return create_app(runtime_factory=lambda: nullcontext(api_runtime))


@contextmanager
def client_for(api_runtime: ApiRuntime) -> Iterator[TestClient]:
    """Entered client, so the lifespan installs ``api_runtime``."""
    with TestClient(app_for(api_runtime), raise_server_exceptions=False) as client:
        yield client
