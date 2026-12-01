"""Concurrent customer operations through one shared API runtime stay isolated.

One orchestrator (as in production) serves simultaneous requests from two customers whose
tool calls interleave. Each run must have its own trace/run ID, tool context, recorder,
sequence counter and identity; nothing leaks between them.
"""

import asyncio
import dataclasses
from collections import defaultdict
from typing import Any

import httpx
import pytest
from api_fixtures import TOKEN_20, TOKENS, bearer

from scripted_agent_runtime import Output, ScriptedAgentRuntime, Sleep, ToolCall
from support_ops.agents.contracts import (
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    RoutingDecision,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator
from support_ops.api.composition import ApiRuntime, OperationGate
from support_ops.api.demo_auth import DemoTokenAuthenticator
from support_ops.api.main import create_app
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolExecutionContext, ToolServices
from support_ops.tools.contracts import CustomerOrderList
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName


@dataclasses.dataclass
class _Observed:
    calls: list[tuple[str | None, str]] = dataclasses.field(default_factory=list)
    recorders: dict[str, set[int]] = dataclasses.field(default_factory=lambda: defaultdict(set))
    contexts: dict[str, Any] = dataclasses.field(default_factory=dict)


def _registry(observed: _Observed) -> ToolRegistry:
    async def list_orders(context: ToolExecutionContext, _args: Any) -> CustomerOrderList:
        customer = context.auth.customer_id if context.auth else None
        observed.calls.append((customer, context.trace_id))
        observed.recorders[context.trace_id].add(id(context.recorder))
        observed.contexts[context.trace_id] = context.recorder
        await asyncio.sleep(0.02)
        return CustomerOrderList(orders=(), returned_count=0, truncated=False)

    base = build_tool_registry()
    specs = []
    for name in base.names():
        spec = base.get(name)
        assert spec is not None
        if name == "list_customer_orders":
            spec = dataclasses.replace(spec, handler=list_orders)
        specs.append(spec)
    return ToolRegistry(tuple(specs))


def _runtime(observed: _Observed, *, limit: int = 4) -> ApiRuntime:
    agent_runtime = ScriptedAgentRuntime(
        {
            AgentName.TRIAGE_AGENT: [
                Output(
                    RoutingDecision(
                        intent=CustomerIntent.ORDER_STATUS,
                        needs_order=True,
                        needs_policy=False,
                        needs_resolution=False,
                        direct_escalation=False,
                    )
                )
            ],
            AgentName.ORDER_AGENT: [
                ToolCall("list_customer_orders", "{}", "call-1"),
                Sleep(0.05),
                ToolCall("list_customer_orders", "{}", "call-2"),
                Output(
                    OrderAgentResult(
                        status=OrderLookupStatus.NEEDS_CLARIFICATION,
                        clarification_question="Which order do you mean?",
                    )
                ),
            ],
        }
    )
    dummy: Any = object()
    services = ToolServices(
        order_reads=dummy,
        refund_preview=dummy,
        authorization=dummy,
        execution=dummy,
        action_status=dummy,
        case_escalation=dummy,
        policy_retrieval=dummy,
    )
    orchestrator = CustomerOperationOrchestrator(
        runtime=agent_runtime,
        registry=_registry(observed),
        services=services,
        clock=FixedClock(SCENARIO_ANCHOR),
        limits=OrchestrationLimits(),
        agent_model="scripted",
    )
    return ApiRuntime(
        authenticator=DemoTokenAuthenticator.parse(TOKENS),
        operations=orchestrator,
        cases=None,
        gate=OperationGate(limit),
    )


def _client(api_runtime: ApiRuntime) -> httpx.AsyncClient:
    app = create_app()
    app.state.api_runtime = api_runtime
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api")


@pytest.mark.asyncio
async def test_simultaneous_operations_are_isolated() -> None:
    observed = _Observed()
    api_runtime = _runtime(observed)
    async with _client(api_runtime) as client:
        first, second = await asyncio.gather(
            client.post("/chat", json={"message": "Where are my orders?"}, headers=bearer()),
            client.post(
                "/chat", json={"message": "Where are my orders?"}, headers=bearer(TOKEN_20)
            ),
        )

    bodies = [first.json(), second.json()]
    traces = [body["trace_id"] for body in bodies]
    assert first.status_code == second.status_code == 200
    assert len(set(traces)) == 2
    assert len({body["run_id"] for body in bodies}) == 2

    # The two runs really interleaved: their tool calls are not grouped by run.
    order = [trace for _, trace in observed.calls]
    assert order != sorted(order, key=traces.index)

    by_trace: dict[str, set[str | None]] = defaultdict(set)
    for customer, trace in observed.calls:
        by_trace[trace].add(customer)
    assert by_trace[traces[0]] == {"CUST-10"}
    assert by_trace[traces[1]] == {"CUST-20"}

    # One recorder per run, never shared, with its own sequence counter starting at 1.
    assert all(len(ids) == 1 for ids in observed.recorders.values())
    assert observed.recorders[traces[0]] != observed.recorders[traces[1]]
    for trace in traces:
        records = observed.contexts[trace].records()
        assert {record.trace_id for record in records} == {trace}
        assert sorted(record.sequence for record in records) == [1, 2]
    assert api_runtime.gate.active == 0


@pytest.mark.asyncio
async def test_gate_rejects_a_concurrent_request_beyond_the_limit() -> None:
    api_runtime = _runtime(_Observed(), limit=1)
    async with _client(api_runtime) as client:
        first, second = await asyncio.gather(
            client.post("/chat", json={"message": "Where are my orders?"}, headers=bearer()),
            client.post(
                "/chat", json={"message": "Where are my orders?"}, headers=bearer(TOKEN_20)
            ),
        )

    statuses = sorted([first.status_code, second.status_code])
    assert statuses == [200, 503]
    busy = first if first.status_code == 503 else second
    assert busy.json()["error"]["code"] == "server_busy"
    assert api_runtime.gate.active == 0
