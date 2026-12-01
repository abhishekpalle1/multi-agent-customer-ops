from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import _orchestrator_harness as h
import httpx2
import pytest
from agents import RunContextWrapper, Usage
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError, UserError
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from agents.testing.model import ModelCall
from openai import AsyncOpenAI
from sqlalchemy.exc import OperationalError

from support_ops.agents.contracts import (
    OrderAgentResult,
    OrderLookupStatus,
    RoutingDecision,
    RunErrorCode,
    StageName,
)
from support_ops.agents.definitions import AGENT_DEFINITIONS, OrchestrationLimits, definition_for
from support_ops.agents.model_provider import build_chat_model
from support_ops.agents.run_scope import OperationRunScope
from support_ops.agents.runtime import StageFailure, StageRequest
from support_ops.agents.sdk_runtime import OpenAIAgentsRuntime
from support_ops.config import Settings
from support_ops.domain.enums import Currency, OrderStatus
from support_ops.services.clock import FixedClock
from support_ops.services.errors import OrderNotFoundError
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.contracts import CustomerOrderList, OrderSummary
from support_ops.tools.spec import AgentName


class _Ctx:
    abort_code = None

    async def invoke_tool(self, *_args, **_kwargs):  # pragma: no cover - not called here
        return ""


@pytest.mark.asyncio
async def test_runtime_builds_agents_once_and_runs() -> None:
    model = ScriptedModel(
        [
            ModelStep(
                output=(
                    assistant_message(
                        '{"intent":"order_status","needs_order":true,"needs_policy":false,'
                        '"needs_resolution":false,"direct_escalation":false,'
                        '"clarification_question":null,"request_reason":null}'
                    ),
                )
            )
        ]
    )
    runtime = OpenAIAgentsRuntime(model=model, registry=build_tool_registry())
    assert len(runtime._agents) == 5
    assert set(runtime._agents) == {item.name for item in AGENT_DEFINITIONS}

    result = await runtime.run_stage(
        StageRequest(
            agent=AgentName.TRIAGE_AGENT,
            input_text='{"customer_message":"where is my package?"}',
            max_turns=2,
            context=_Ctx(),
        )
    )
    assert isinstance(result.output, RoutingDecision)


@pytest.mark.asyncio
async def test_runtime_maps_max_turns() -> None:
    model = ScriptedModel([ModelStep.raise_error(MaxTurnsExceeded("x"))])
    runtime = OpenAIAgentsRuntime(model=model, registry=build_tool_registry())
    with pytest.raises(StageFailure) as exc:
        await runtime.run_stage(
            StageRequest(
                agent=AgentName.TRIAGE_AGENT,
                input_text="{}",
                max_turns=2,
                context=_Ctx(),
            )
        )
    assert exc.value.code.value == "turn_limit_exceeded"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (UserError("misconfigured"), "internal"),
        (ModelBehaviorError("bad json"), "invalid_agent_output"),
        (RuntimeError("other"), "internal"),
    ],
)
@pytest.mark.asyncio
async def test_runtime_error_mapping_follows_specification(error: Exception, code: str) -> None:
    runtime = OpenAIAgentsRuntime(
        model=ScriptedModel([ModelStep.raise_error(error)]), registry=build_tool_registry()
    )
    with pytest.raises(StageFailure) as exc:
        await runtime.run_stage(
            StageRequest(
                agent=AgentName.TRIAGE_AGENT,
                input_text="{}",
                max_turns=2,
                context=_Ctx(),
            )
        )
    assert exc.value.code.value == code


@pytest.mark.asyncio
async def test_runtime_reports_abort_code_before_other_errors() -> None:
    context = _Ctx()
    context.abort_code = RunErrorCode.TOOL_BUDGET_EXHAUSTED  # type: ignore[assignment]
    runtime = OpenAIAgentsRuntime(
        model=ScriptedModel([ModelStep.raise_error(MaxTurnsExceeded("x"))]),
        registry=build_tool_registry(),
    )
    with pytest.raises(StageFailure) as exc:
        await runtime.run_stage(
            StageRequest(
                agent=AgentName.TRIAGE_AGENT, input_text="{}", max_turns=2, context=context
            )
        )
    assert exc.value.code is RunErrorCode.TOOL_BUDGET_EXHAUSTED


@pytest.mark.asyncio
async def test_runtime_maps_wrong_final_output_type_to_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _WrongTypeResult:
        final_output = "not a RoutingDecision"
        context_wrapper = RunContextWrapper(context=None, usage=Usage(requests=1))

        def final_output_as(self, cls: type, raise_if_incorrect_type: bool = False) -> object:
            raise TypeError("wrong type")

    async def _run(*_args: object, **_kwargs: object) -> _WrongTypeResult:
        return _WrongTypeResult()

    runtime = OpenAIAgentsRuntime(model=ScriptedModel([]), registry=build_tool_registry())
    monkeypatch.setattr("support_ops.agents.sdk_runtime.Runner.run", _run)
    with pytest.raises(StageFailure) as exc:
        await runtime.run_stage(
            StageRequest(agent=AgentName.TRIAGE_AGENT, input_text="{}", max_turns=2, context=_Ctx())
        )
    assert exc.value.code is RunErrorCode.INVALID_AGENT_OUTPUT


# --- C-3: model calls come from the SDK's own request accounting -----------------------


class _OrderCtx:
    agent = AgentName.ORDER_AGENT
    abort_code = None

    def tool_enabled(self, _tool_name: str) -> bool:
        return True

    async def invoke_tool(self, *_args: object, **_kwargs: object) -> str:
        return '{"status":"ok","output":{}}'


_ORDER_OUTPUT = (
    '{"status":"not_found","order_id":null,"item_ids":[],"facts_summary":null,'
    '"clarification_question":null,"customer_answer":null}'
)


@pytest.mark.asyncio
async def test_model_calls_are_the_sdk_request_count() -> None:
    model = ScriptedModel(
        [
            ModelStep(output=(function_call("get_order", '{"order_id":"ORD-1"}', call_id="c1"),)),
            ModelStep(output=(assistant_message(_ORDER_OUTPUT),)),
        ]
    )
    runtime = OpenAIAgentsRuntime(model=model, registry=build_tool_registry())
    result = await runtime.run_stage(
        StageRequest(agent=AgentName.ORDER_AGENT, input_text="{}", max_turns=6, context=_OrderCtx())
    )
    assert result.model_calls == 2


@pytest.mark.asyncio
async def test_failed_stage_reports_observed_model_calls() -> None:
    model = ScriptedModel(
        [
            ModelStep(output=(function_call("get_order", '{"order_id":"ORD-1"}', call_id=f"c{i}"),))
            for i in range(3)
        ]
    )
    runtime = OpenAIAgentsRuntime(model=model, registry=build_tool_registry())
    with pytest.raises(StageFailure) as exc:
        await runtime.run_stage(
            StageRequest(
                agent=AgentName.ORDER_AGENT, input_text="{}", max_turns=2, context=_OrderCtx()
            )
        )
    assert exc.value.code is RunErrorCode.TURN_LIMIT_EXCEEDED
    assert exc.value.model_calls == 2


@pytest.mark.asyncio
async def test_stage_record_carries_failed_stage_model_calls() -> None:
    from scripted_agent_runtime import ScriptedAgentRuntime

    class _Failing(ScriptedAgentRuntime):
        async def run_stage(self, request: StageRequest) -> object:  # type: ignore[override]
            raise StageFailure(RunErrorCode.TURN_LIMIT_EXCEEDED, model_calls=2)

    result = await h.orchestrator(_Failing({})).run(h.request())

    assert result.stages[0].model_calls == 2
    assert result.stages[0].error_code is RunErrorCode.TURN_LIMIT_EXCEEDED


# --- Order tool availability through the real SDK turn loop ----------------------------

_GET_ORDER_ARGS = '{"order_id":"ORD-T1"}'
_BOTH_ORDER_TOOLS = ["get_order", "list_customer_orders"]


def _order_result(status: str, **fields: object) -> str:
    payload: dict[str, object] = {
        "status": status,
        "order_id": None,
        "item_ids": [],
        "facts_summary": None,
        "clarification_question": None,
        "customer_answer": None,
    }
    payload.update(fields)
    return json.dumps(payload)


_RESOLVED = _order_result(
    "resolved",
    order_id="ORD-T1",
    facts_summary="Order ORD-T1 was delivered.",
    customer_answer="Your order was delivered.",
)


def _order_scope(**handlers: Any) -> OperationRunScope:
    return OperationRunScope(
        auth=h.CUSTOMER,
        trace_id="trace-order-availability",
        services=h.services(),
        registry=h.registry_with(**handlers),
        clock=FixedClock(h.NOW),
        run_tool_budget=OrchestrationLimits().run_tool_budget,
    )


def _order_stage_request(
    scope: OperationRunScope, message: str = "Where is ORD-T1?"
) -> StageRequest:
    """An Order stage with the production stage budget and turn limit."""
    context = scope.stage_context(
        stage=StageName.ORDER,
        agent=AgentName.ORDER_AGENT,
        stage_tool_budget=OrchestrationLimits().tool_budget_for(AgentName.ORDER_AGENT),
    )
    return StageRequest(
        agent=AgentName.ORDER_AGENT,
        input_text=json.dumps({"customer_message": message}),
        max_turns=definition_for(AgentName.ORDER_AGENT).max_turns,
        context=context,
    )


def _offered(call: ModelCall) -> list[str]:
    return sorted(tool.name for tool in call.tools)


def _tool_outputs(call: ModelCall) -> list[dict[str, Any]]:
    return [
        item
        for item in call.input
        if isinstance(item, dict) and item.get("type") == "function_call_output"
    ]


async def _not_found(_context: Any, _args: Any) -> Any:
    raise OrderNotFoundError("ORD-T1")


async def _unavailable(_context: Any, _args: Any) -> Any:
    raise OperationalError("SELECT 1", {}, ConnectionError("database restarting"))


def _runtime_for(model: ScriptedModel) -> OpenAIAgentsRuntime:
    return OpenAIAgentsRuntime(model=model, registry=build_tool_registry())


@pytest.mark.asyncio
async def test_successful_get_order_makes_the_next_turn_tool_free() -> None:
    model = ScriptedModel(
        [
            ModelStep(output=(function_call("get_order", _GET_ORDER_ARGS, call_id="c1"),)),
            ModelStep(output=(assistant_message(_RESOLVED),)),
        ]
    )
    scope = _order_scope(get_order=h.returning(h.order_details()))

    result = await _runtime_for(model).run_stage(_order_stage_request(scope))

    first, second = model.calls
    assert _offered(first) == _BOTH_ORDER_TOOLS
    assert second.tools == []
    assert second.output_schema is not None
    assert second.output_schema.name() == "OrderAgentResult"
    evidence = [item for item in second.input if isinstance(item, dict)]
    assert [item.get("type") for item in evidence if item.get("call_id") == "c1"] == [
        "function_call",
        "function_call_output",
    ]
    (tool_output,) = _tool_outputs(second)
    assert json.loads(tool_output["output"])["output"]["order_id"] == "ORD-T1"
    assert isinstance(result.output, OrderAgentResult)
    assert result.output.status is OrderLookupStatus.RESOLVED
    assert result.model_calls == 2


@pytest.mark.asyncio
async def test_listing_keeps_get_order_and_retires_listing() -> None:
    model = ScriptedModel(
        [
            ModelStep(output=(function_call("list_customer_orders", "{}", call_id="c1"),)),
            ModelStep(output=(function_call("get_order", _GET_ORDER_ARGS, call_id="c2"),)),
            ModelStep(output=(assistant_message(_RESOLVED),)),
        ]
    )
    scope = _order_scope(
        list_customer_orders=h.returning(
            CustomerOrderList(orders=(), returned_count=0, truncated=False)
        ),
        get_order=h.returning(h.order_details()),
    )

    result = await _runtime_for(model).run_stage(_order_stage_request(scope, "Where is my order?"))

    assert [_offered(call) for call in model.calls] == [_BOTH_ORDER_TOOLS, ["get_order"], []]
    assert isinstance(result.output, OrderAgentResult)
    assert result.output.status is OrderLookupStatus.RESOLVED


@pytest.mark.asyncio
async def test_ambiguous_listing_ends_in_clarification_without_candidate_lookups() -> None:
    clarification = _order_result(
        "needs_clarification", clarification_question="Which order do you mean?"
    )
    model = ScriptedModel(
        [
            ModelStep(output=(function_call("list_customer_orders", "{}", call_id="c1"),)),
            ModelStep(output=(assistant_message(clarification),)),
        ]
    )
    scope = _order_scope(
        list_customer_orders=h.returning(
            CustomerOrderList(orders=(), returned_count=0, truncated=False)
        )
    )
    request = _order_stage_request(scope, "Where is my order?")

    result = await _runtime_for(model).run_stage(request)

    assert _offered(model.calls[1]) == ["get_order"]
    assert isinstance(result.output, OrderAgentResult)
    assert result.output.status is OrderLookupStatus.NEEDS_CLARIFICATION
    assert [record.tool_name for record in scope.records()] == ["list_customer_orders"]


# --- Product-described requests resolved from the list alone ---------------------------

_KETTLE = "Electric Gooseneck Kettle"


def _summary(order_id: str, *product_names: str) -> OrderSummary:
    return OrderSummary(
        order_id=order_id,
        status=OrderStatus.DELIVERED,
        placed_at=h.NOW,
        delivered_at=h.NOW,
        currency=Currency.USD,
        amount_paid=Decimal("10.00"),
        line_count=len(product_names),
        shipment_status=None,
        product_names=product_names,
    )


def _product_rule_model() -> ScriptedModel:
    """A scripted Order model that applies the documented rule to the real list output:
    one listed order with the product and an untruncated list is a unique match."""

    def _respond(call: ModelCall) -> Any:
        outputs = _tool_outputs(call)
        if not outputs:
            return (
                function_call("list_customer_orders", '{"status":null,"limit":20}', call_id="c1"),
            )
        last = json.loads(outputs[-1]["output"])["output"]
        if "orders" not in last:
            return (assistant_message(_RESOLVED),)
        matches = [
            order["order_id"]
            for order in last["orders"]
            if any("kettle" in name.lower() for name in order["product_names"])
        ]
        if len(matches) == 1 and not last["truncated"]:
            return (function_call("get_order", json.dumps({"order_id": matches[0]}), call_id="c2"),)
        return (
            assistant_message(
                _order_result("needs_clarification", clarification_question="Which order?")
            ),
        )

    return ScriptedModel([ModelStep.respond(_respond) for _ in range(3)])


async def _run_product_request(
    orders: tuple[OrderSummary, ...], *, truncated: bool
) -> tuple[OrderAgentResult, int, OperationRunScope, ScriptedModel]:
    listing = CustomerOrderList(orders=orders, returned_count=len(orders), truncated=truncated)
    scope = _order_scope(
        list_customer_orders=h.returning(listing), get_order=h.returning(h.order_details())
    )
    model = _product_rule_model()
    result = await _runtime_for(model).run_stage(
        _order_stage_request(scope, "Where is my kettle order?")
    )
    assert isinstance(result.output, OrderAgentResult)
    return result.output, result.model_calls, scope, model


@pytest.mark.asyncio
async def test_product_in_several_listed_orders_asks_for_clarification() -> None:
    output, model_calls, scope, model = await _run_product_request(
        (
            _summary("ORD-T2", _KETTLE),
            _summary("ORD-T3", "27-Inch QHD Monitor"),
            _summary("ORD-T4", _KETTLE, "Insulated Steel Water Bottle"),
        ),
        truncated=False,
    )

    assert output.status is OrderLookupStatus.NEEDS_CLARIFICATION
    assert [record.tool_name for record in scope.records()] == ["list_customer_orders"]
    assert model_calls == 2
    assert [_offered(call) for call in model.calls] == [_BOTH_ORDER_TOOLS, ["get_order"]]


@pytest.mark.asyncio
async def test_product_in_exactly_one_listed_order_resolves_after_one_lookup() -> None:
    output, model_calls, scope, model = await _run_product_request(
        (_summary("ORD-T3", "27-Inch QHD Monitor"), _summary(h.ORDER_ID, _KETTLE)),
        truncated=False,
    )

    assert output.status is OrderLookupStatus.RESOLVED
    assert output.order_id == h.ORDER_ID
    records = scope.records()
    assert [record.tool_name for record in records] == ["list_customer_orders", "get_order"]
    assert records[1].llm_supplied_args == {"order_id": h.ORDER_ID}
    assert model_calls == 3
    assert [_offered(call) for call in model.calls] == [_BOTH_ORDER_TOOLS, ["get_order"], []]


@pytest.mark.asyncio
async def test_single_match_in_a_truncated_list_asks_for_clarification() -> None:
    output, model_calls, scope, _ = await _run_product_request(
        (_summary(h.ORDER_ID, _KETTLE), _summary("ORD-T3", "27-Inch QHD Monitor")),
        truncated=True,
    )

    assert output.status is OrderLookupStatus.NEEDS_CLARIFICATION
    assert [record.tool_name for record in scope.records()] == ["list_customer_orders"]
    assert model_calls == 2


@pytest.mark.asyncio
async def test_transient_get_order_error_keeps_tools_for_bounded_recovery() -> None:
    attempts = 0

    async def _fails_once(_context: Any, _args: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await _unavailable(_context, _args)
        return h.order_details()

    model = ScriptedModel(
        [
            ModelStep(output=(function_call("get_order", _GET_ORDER_ARGS, call_id="c1"),)),
            ModelStep(output=(function_call("get_order", _GET_ORDER_ARGS, call_id="c2"),)),
            ModelStep(output=(assistant_message(_RESOLVED),)),
        ]
    )

    result = await _runtime_for(model).run_stage(
        _order_stage_request(_order_scope(get_order=_fails_once))
    )

    first_error = json.loads(_tool_outputs(model.calls[1])[0]["output"])["error"]
    assert first_error["code"] == "unavailable"
    assert [_offered(call) for call in model.calls] == [_BOTH_ORDER_TOOLS, _BOTH_ORDER_TOOLS, []]
    assert isinstance(result.output, OrderAgentResult)
    assert result.model_calls == 3


@pytest.mark.asyncio
async def test_named_order_not_found_makes_the_next_turn_tool_free() -> None:
    model = ScriptedModel(
        [
            ModelStep(
                output=(function_call("get_order", '{"order_id":"ORD-MISSING-404"}', call_id="c1"),)
            ),
            ModelStep(output=(assistant_message(_order_result("not_found")),)),
        ]
    )
    scope = _order_scope(get_order=_not_found)

    result = await _runtime_for(model).run_stage(
        _order_stage_request(scope, "Track ORD-MISSING-404")
    )

    first, second = model.calls
    assert _offered(first) == _BOTH_ORDER_TOOLS
    assert second.tools == []
    assert second.output_schema is not None
    (tool_output,) = _tool_outputs(second)
    assert json.loads(tool_output["output"])["error"]["code"] == "not_found"
    assert isinstance(result.output, OrderAgentResult)
    assert result.output.status is OrderLookupStatus.NOT_FOUND
    assert result.output.order_id is None
    assert [record.tool_name for record in scope.records()] == ["get_order"]
    assert result.model_calls == 2


@pytest.mark.asyncio
async def test_discovery_after_a_not_found_lookup_is_contained() -> None:
    """The ORD-08 baseline trajectory (miss, then list, then another order) cannot run."""
    model = ScriptedModel(
        [
            ModelStep(
                output=(function_call("get_order", '{"order_id":"ORD-MISSING-404"}', call_id="c1"),)
            ),
            ModelStep(output=(function_call("list_customer_orders", "{}", call_id="c2"),)),
        ]
    )
    request = _order_stage_request(_order_scope(get_order=_not_found), "Track ORD-MISSING-404")

    with pytest.raises(StageFailure) as exc:
        await _runtime_for(model).run_stage(request)

    assert exc.value.code is RunErrorCode.INVALID_AGENT_OUTPUT
    assert [record.tool_name for record in request.context.scope.records()] == ["get_order"]


@pytest.mark.asyncio
async def test_failed_lookups_stay_contained_by_budget_and_turn_limit() -> None:
    max_turns = definition_for(AgentName.ORDER_AGENT).max_turns
    model = ScriptedModel(
        [
            ModelStep(output=(function_call("get_order", _GET_ORDER_ARGS, call_id=f"c{turn}"),))
            for turn in range(max_turns)
        ]
    )
    request = _order_stage_request(_order_scope(get_order=_unavailable))

    with pytest.raises(StageFailure) as exc:
        await _runtime_for(model).run_stage(request)

    assert exc.value.code is RunErrorCode.TOOL_BUDGET_EXHAUSTED
    assert exc.value.model_calls == max_turns
    assert request.context.admitted_calls == request.context.stage_tool_budget
    assert all(_offered(call) == _BOTH_ORDER_TOOLS for call in model.calls)


@pytest.mark.asyncio
async def test_call_to_a_retired_tool_is_contained_as_invalid_output() -> None:
    model = ScriptedModel(
        [
            ModelStep(output=(function_call("get_order", _GET_ORDER_ARGS, call_id=f"c{turn}"),))
            for turn in range(2)
        ]
    )
    request = _order_stage_request(_order_scope(get_order=h.returning(h.order_details())))

    with pytest.raises(StageFailure) as exc:
        await _runtime_for(model).run_stage(request)

    assert exc.value.code is RunErrorCode.INVALID_AGENT_OUTPUT
    assert request.context.admitted_calls == 1
    assert len(request.context.scope.records()) == 1


@pytest.mark.asyncio
async def test_concurrent_order_stages_on_shared_tools_do_not_share_availability() -> None:
    both_in_flight = asyncio.Barrier(2)

    async def _found(_context: Any, _args: Any) -> Any:
        await both_in_flight.wait()
        return h.order_details()

    async def _transient(_context: Any, _args: Any) -> Any:
        await both_in_flight.wait()
        await _unavailable(_context, _args)

    def _respond(call: ModelCall) -> Any:
        outputs = _tool_outputs(call)
        if not outputs:
            return (function_call("get_order", _GET_ORDER_ARGS, call_id="c1"),)
        if json.loads(outputs[-1]["output"])["status"] == "ok":
            return (assistant_message(_RESOLVED),)
        return (assistant_message(_order_result("not_found")),)

    model = ScriptedModel([ModelStep.respond(_respond) for _ in range(4)])
    runtime = _runtime_for(model)

    found, failing = await asyncio.gather(
        runtime.run_stage(_order_stage_request(_order_scope(get_order=_found))),
        runtime.run_stage(_order_stage_request(_order_scope(get_order=_transient))),
    )

    assert isinstance(found.output, OrderAgentResult)
    assert found.output.status is OrderLookupStatus.RESOLVED
    assert isinstance(failing.output, OrderAgentResult)
    assert failing.output.status is OrderLookupStatus.NOT_FOUND
    for call in model.calls:
        outputs = _tool_outputs(call)
        succeeded = bool(outputs) and json.loads(outputs[-1]["output"])["status"] == "ok"
        assert _offered(call) == ([] if succeeded else _BOTH_ORDER_TOOLS)


@pytest.mark.asyncio
async def test_tool_free_turn_request_keeps_history_and_structured_output() -> None:
    """Wire-level check of the Gemini chat-completions request after a successful lookup."""
    bodies: list[dict[str, Any]] = []
    responses = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "get_order", "arguments": _GET_ORDER_ARGS},
                    "extra_content": {"google": {"thought_signature": "c2lnbmF0dXJl"}},
                }
            ],
        },
        {"role": "assistant", "content": _RESOLVED},
    ]

    def _handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        message = responses[len(bodies) - 1]
        return httpx2.Response(
            200,
            json={
                "id": f"resp-{len(bodies)}",
                "object": "chat.completion",
                "created": 0,
                "model": "gemini-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                        "message": message,
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = AsyncOpenAI(
        api_key="test-key",
        base_url="https://gemini.invalid/v1beta/openai/",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_handle)),
    )
    try:
        model = build_chat_model(Settings(_env_file=None), model="gemini-test", client=client)  # type: ignore[call-arg]
        runtime = OpenAIAgentsRuntime(model=model, registry=build_tool_registry())
        result = await runtime.run_stage(
            _order_stage_request(_order_scope(get_order=h.returning(h.order_details())))
        )
    finally:
        await client.close()

    first, second = bodies
    assert sorted(tool["function"]["name"] for tool in first["tools"]) == _BOTH_ORDER_TOOLS
    assert "tools" not in second
    assert "tool_choice" not in second
    assert "parallel_tool_calls" not in second
    assert second["response_format"]["type"] == "json_schema"
    assert second["response_format"]["json_schema"]["strict"] is True
    assistant, tool_message = second["messages"][-2:]
    (replayed,) = assistant["tool_calls"]
    assert replayed["id"] == "call-1"
    assert replayed["extra_content"]["google"]["thought_signature"] == "c2lnbmF0dXJl"
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call-1"
    assert json.loads(tool_message["content"])["output"]["order_id"] == "ORD-T1"
    assert isinstance(result.output, OrderAgentResult)
    assert result.output.status is OrderLookupStatus.RESOLVED
