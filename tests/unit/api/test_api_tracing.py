"""API ↔ trace correlation: the orchestrator's ``customer_operation`` span stays the root.

The API adds no HTTP span and exports nothing itself; the response ``trace_id`` equals the
root span's ``support.trace_id`` so a caller can find the trace. Customer text, tokens,
headers and customer IDs never reach telemetry.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import pytest
from api_fixtures import TOKEN_10, TOKENS, bearer
from fastapi.testclient import TestClient

from scripted_agent_runtime import Output, ScriptedAgentRuntime
from span_capture import attrs, exported_text, finished
from support_ops.agents.contracts import CustomerIntent, RoutingDecision
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator
from support_ops.api import composition
from support_ops.api.composition import ApiRuntime, OperationGate, production_runtime
from support_ops.api.demo_auth import DemoTokenAuthenticator
from support_ops.api.main import create_app
from support_ops.config import Settings
from support_ops.domain.enums import CaseStatus, EscalationOutcome, EscalationReasonCode
from support_ops.observability.attributes import Attr, SpanName
from support_ops.observability.tracing import capture_spans, tracing_active
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolServices
from support_ops.tools.spec import AgentName

MESSAGE = "SENTINEL-CUSTOMER-TEXT please get me a human"


@dataclass(frozen=True)
class _Escalated:
    case_id: str
    case_status: CaseStatus
    outcome: EscalationOutcome
    reason_code: EscalationReasonCode


class _CaseEscalation:
    def escalate(self, *_args: object, **kwargs: Any) -> _Escalated:
        return _Escalated(
            "CASE-T1", CaseStatus.ESCALATED, EscalationOutcome.ESCALATED, kwargs["reason_code"]
        )


def _orchestrator() -> CustomerOperationOrchestrator:
    dummy: Any = object()
    runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.HUMAN_ESCALATION,
                        needs_order=False,
                        needs_policy=False,
                        needs_resolution=False,
                        direct_escalation=True,
                    )
                )
            ]
        }
    )
    services = ToolServices(
        order_reads=dummy,
        refund_preview=dummy,
        authorization=dummy,
        execution=dummy,
        action_status=dummy,
        case_escalation=_CaseEscalation(),  # type: ignore[arg-type]
        policy_retrieval=dummy,
    )
    return CustomerOperationOrchestrator(
        runtime=runtime,
        registry=build_tool_registry(),
        services=services,
        clock=FixedClock(SCENARIO_ANCHOR),
        limits=OrchestrationLimits(),
        agent_model="scripted",
    )


def test_api_run_keeps_customer_operation_as_the_correlated_root_span() -> None:
    api_runtime = ApiRuntime(
        authenticator=DemoTokenAuthenticator.parse(TOKENS),
        operations=_orchestrator(),
        cases=None,
        gate=OperationGate(2),
    )
    app = create_app(runtime_factory=lambda: nullcontext(api_runtime))
    with capture_spans() as exporter, TestClient(app) as client:
        response = client.post("/chat", json={"message": MESSAGE}, headers=bearer())

    body = response.json()
    spans = finished(exporter)
    roots = [span for span in spans if span.parent is None]
    assert response.status_code == 200
    assert body["outcome"] == "escalated"
    assert [root.name for root in roots] == [SpanName.CUSTOMER_OPERATION.value]
    assert attrs(roots[0])[Attr.TRACE_ID.value] == body["trace_id"]
    assert not [span.name for span in spans if "http" in span.name or "chat" in span.name]
    text = exported_text(spans)
    for secret in ("SENTINEL-CUSTOMER-TEXT", TOKEN_10, "Bearer", "CUST-10", "CASE-T1"):
        assert secret not in text


def test_production_runtime_owns_the_tracing_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, tracing_enabled=True, tracing_exporter="console")  # type: ignore[call-arg]
    monkeypatch.setattr(composition, "get_settings", lambda: settings)
    monkeypatch.setattr(
        composition,
        "build_production_runtime",
        lambda _settings: ApiRuntime(authenticator=None, operations=None, cases=None),
    )

    assert not tracing_active()
    with production_runtime():
        assert tracing_active()
    assert not tracing_active()


def test_production_runtime_with_tracing_disabled_stays_no_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(composition, "get_settings", lambda: Settings(_env_file=None))  # type: ignore[call-arg]
    monkeypatch.setattr(
        composition,
        "build_production_runtime",
        lambda _settings: ApiRuntime(authenticator=None, operations=None, cases=None),
    )

    with production_runtime() as runtime:
        assert not tracing_active()
        assert runtime.ready is False
