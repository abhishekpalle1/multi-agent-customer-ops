"""L6 privacy gate: no sentinel from a full DB-backed run reaches exported telemetry.

Covers the customer message, customer-facing response, policy/query text, business IDs,
amounts, provider references, idempotency keys, tool-call IDs, DB URL, API key, OTLP
header value and an exception message. Prompt/instruction and model-output sentinels are
covered through the real Agents SDK runner in ``tests/unit/agents/test_model_hooks.py``.
"""

from __future__ import annotations

import json
import logging

import pytest
from phase3_world import CUSTOMER, golden_proposal

from scripted_agent_runtime import Hook, Output, ScriptedAgentRuntime, ToolCall
from span_capture import exported_text, finished, is_error, one
from support_ops.agents.contracts import (
    ActionAgentKind,
    ActionAgentResult,
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionAgentResult,
    ResolutionKind,
    RoutingDecision,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator, CustomerOperationRequest
from support_ops.config import Settings
from support_ops.observability.tracing import capture_spans
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.tools.spec import AgentName

MESSAGE_SENTINEL = "MSG-SENTINEL-5be1"
QUERY_SENTINEL = "QRY-SENTINEL-77c4"
TOOL_CALL_SENTINEL = "PTC-SENTINEL-0d9e"
EXCEPTION_SENTINEL = "EXC-SENTINEL-a3f0"
DB_URL_SENTINEL = "DBURL-SENTINEL-61b2"
API_KEY_SENTINEL = "APIKEY-SENTINEL-c8d7"
HEADER_SENTINEL = "HDR-SENTINEL-2e5f"


def _runtime(proposal, query: str) -> ScriptedAgentRuntime:
    return ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.REFUND,
                        needs_order=True,
                        needs_policy=True,
                        needs_resolution=True,
                        direct_escalation=False,
                        request_reason=proposal.reason,
                    )
                )
            ],
            AgentName.ORDER_AGENT: [
                ToolCall(
                    "get_order",
                    json.dumps({"order_id": proposal.order_id}),
                    f"{TOOL_CALL_SENTINEL}-order",
                ),
                Output(
                    OrderAgentResult(
                        status=OrderLookupStatus.RESOLVED,
                        order_id=proposal.order_id,
                        item_ids=tuple(item.order_item_id for item in proposal.items),
                        facts_summary="Order verified.",
                    )
                ),
            ],
            AgentName.POLICY_AGENT: [
                ToolCall(
                    "search_policy", json.dumps({"query": query}), f"{TOOL_CALL_SENTINEL}-policy"
                ),
                Output(
                    PolicyAgentResult(
                        status=PolicyEvidenceStatus.SUFFICIENT,
                        section_ids=("DMG-4.2",),
                        evidence_summary="Policy evidence found.",
                    )
                ),
            ],
            AgentName.RESOLUTION_AGENT: [
                ToolCall(
                    "propose_action", proposal.model_dump_json(), f"{TOOL_CALL_SENTINEL}-propose"
                ),
                Output(ResolutionAgentResult(kind=ResolutionKind.PROPOSED, rationale="Proposed.")),
            ],
            AgentName.ACTION_AGENT: [
                Hook(
                    callback=lambda request: request.context.invoke_tool(
                        "execute_action",
                        json.dumps({"action_id": request.context.scope.bound_action_id}),
                        provider_tool_call_id=f"{TOOL_CALL_SENTINEL}-exec",
                    )
                ),
                Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Executed.")),
            ],
        }
    )


async def _run(proposal, query, registry, tool_services, clock, settings):
    orchestrator = CustomerOperationOrchestrator(
        runtime=_runtime(proposal, query),
        registry=registry,
        services=tool_services,
        clock=clock,
        limits=OrchestrationLimits(),
        agent_model="gemini-test",
    )
    with capture_spans(settings) as exporter:
        result = await orchestrator.run(
            CustomerOperationRequest(
                auth=CUSTOMER, message=f"Refund my damaged order. {MESSAGE_SENTINEL}"
            )
        )
    return result, finished(exporter), exporter


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"postgresql://user:{DB_URL_SENTINEL}@db.invalid/app",
        test_database_url=f"postgresql://user:{DB_URL_SENTINEL}@db.invalid/test",
        gemini_api_key=API_KEY_SENTINEL,
        otel_exporter_otlp_headers=f"authorization=Bearer {HEADER_SENTINEL}",
    )


def _business_sentinels(result, fakes) -> set[str]:
    values: set[str] = {result.run_id, CUSTOMER.customer_id or ""}
    if result.case_id:
        values.add(result.case_id)
    action = result.action
    if action is not None:
        values.update(v for v in (action.action_id, action.approval_id, action.case_id) if v)
        values.update(str(v) for v in (action.amount, action.shipping_amount) if v is not None)
    if result.customer_message:
        values.add(result.customer_message)
    for record in result.tool_calls:
        values.add(record.tool_call_id)
    for call in fakes.payment.execute_calls:
        values.add(call.idempotency_key)
        reference = fakes.payment.committed_reference(call.idempotency_key)
        if reference:
            values.add(reference)
    return {value for value in values if value}


@pytest.mark.asyncio
async def test_committed_run_exports_no_sentinel(
    registry,
    tool_services,
    clock: FixedClock,
    prepared: PreparedDataset,
    fakes,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    caplog.set_level(logging.DEBUG, logger="support_ops")
    result, spans, _ = await _run(
        proposal, f"DMG-4.2 {QUERY_SENTINEL}", registry, tool_services, clock, _settings()
    )

    assert fakes.payment.execute_calls
    assert result.action is not None
    assert result.action.amount is not None
    sentinels = {
        MESSAGE_SENTINEL,
        QUERY_SENTINEL,
        TOOL_CALL_SENTINEL,
        DB_URL_SENTINEL,
        API_KEY_SENTINEL,
        HEADER_SENTINEL,
        proposal.order_id,
        *(item.order_item_id for item in proposal.items),
        *_business_sentinels(result, fakes),
    }
    captured = capsys.readouterr()
    surfaces = "\n".join((exported_text(spans), caplog.text, captured.out, captured.err))
    leaked = sorted(s for s in sentinels if s in surfaces)
    assert not leaked


@pytest.mark.asyncio
async def test_provider_exception_message_never_exported(
    registry,
    tool_services,
    clock: FixedClock,
    prepared: PreparedDataset,
    fakes,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _raise(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(EXCEPTION_SENTINEL)

    monkeypatch.setattr(fakes.payment, "refund", _raise)
    caplog.set_level(logging.DEBUG, logger="support_ops")
    proposal = golden_proposal(prepared, "amount-boundary-049")
    _result, spans, exporter = await _run(
        proposal, "DMG-4.2", registry, tool_services, clock, _settings()
    )

    provider = one(exporter, "provider.call")
    assert is_error(provider)
    assert provider.status.description is None
    assert dict(provider.attributes or {})["error.type"] == "indeterminate"
    surfaces = exported_text(spans) + caplog.text
    assert EXCEPTION_SENTINEL not in surfaces
    assert "RuntimeError" not in exported_text(spans)
