"""L5: manual model-call spans through the real Agents SDK RunHooks contract (offline)."""

from __future__ import annotations

import asyncio

import pytest
from agents import Usage
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call

from span_capture import attrs, exported_text, finished, is_error, is_unset, named, parent_of
from support_ops.agents.runtime import StageFailure, StageRequest
from support_ops.agents.sdk_runtime import OpenAIAgentsRuntime
from support_ops.observability.attributes import SpanKindLabel
from support_ops.observability.model_hooks import ModelTelemetry
from support_ops.observability.tracing import capture_spans, span
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.spec import AgentName

_PROMPT_SENTINEL = "PROMPT-SENTINEL-4471"
_OUTPUT_SENTINEL = "OUTPUT-SENTINEL-9902"
_ORDER_OUTPUT = (
    '{"status":"not_found","order_id":null,"item_ids":[],"facts_summary":"'
    + _OUTPUT_SENTINEL
    + '","clarification_question":null,"customer_answer":null}'
)


class _OrderCtx:
    agent = AgentName.ORDER_AGENT
    abort_code = None

    def tool_enabled(self, _tool_name: str) -> bool:
        return True

    async def invoke_tool(self, *_args: object, **_kwargs: object) -> str:
        return '{"status":"ok","output":{}}'


def _runtime(model: ScriptedModel, *, telemetry: bool = True) -> OpenAIAgentsRuntime:
    return OpenAIAgentsRuntime(
        model=model,
        registry=build_tool_registry(),
        model_telemetry=ModelTelemetry(model_name="gemini-test") if telemetry else None,
    )


def _request(max_turns: int = 6) -> StageRequest:
    return StageRequest(
        agent=AgentName.ORDER_AGENT,
        input_text='{"customer_message":"' + _PROMPT_SENTINEL + '"}',
        max_turns=max_turns,
        context=_OrderCtx(),  # type: ignore[arg-type]
    )


def _two_step_model() -> ScriptedModel:
    return ScriptedModel(
        [
            ModelStep(
                output=(function_call("get_order", '{"order_id":"ORD-1"}', call_id="c1"),),
                usage=Usage(requests=1, input_tokens=11, output_tokens=3, total_tokens=14),
            ),
            ModelStep(output=(assistant_message(_ORDER_OUTPUT),)),
        ]
    )


@pytest.mark.asyncio
async def test_each_model_request_is_one_llm_span_under_the_agent_span() -> None:
    with capture_spans() as exporter, span("agent.order", SpanKindLabel.AGENT):
        result = await _runtime(_two_step_model()).run_stage(_request())

    agent_span = named(exporter, "agent.order")[0]
    llm_spans = sorted(named(exporter, "llm.order"), key=lambda s: s.start_time or 0)
    assert result.model_calls == 2
    assert len(llm_spans) == 2
    assert all(parent_of(exporter, s) is agent_span for s in llm_spans)
    assert all(is_unset(s) for s in llm_spans)
    first, second = (attrs(s) for s in llm_spans)
    assert first == {
        "openinference.span.kind": "LLM",
        "support.stage": "order",
        "support.agent": "order_agent",
        "llm.provider": "google",
        "llm.model_name": "gemini-test",
        "support.llm.request_index": 1,
        "llm.token_count.prompt": 11,
        "llm.token_count.completion": 3,
        "llm.token_count.total": 14,
        "support.llm.sdk_requests": 1,
    }
    assert second["support.llm.request_index"] == 2
    assert "llm.token_count.total" not in second
    text = exported_text(finished(exporter))
    assert _PROMPT_SENTINEL not in text
    assert _OUTPUT_SENTINEL not in text
    assert "ORD-1" not in text


@pytest.mark.asyncio
async def test_failed_model_request_closes_span_as_error_with_class_only() -> None:
    model = ScriptedModel([ModelStep.raise_error(RuntimeError("SECRET-PROVIDER-TEXT"))])
    with capture_spans() as exporter, pytest.raises(StageFailure):
        await _runtime(model).run_stage(_request())

    (llm,) = named(exporter, "llm.order")
    assert is_error(llm)
    assert llm.status.description is None
    assert attrs(llm)["error.type"] == "RuntimeError"
    assert llm.end_time is not None
    assert "SECRET-PROVIDER-TEXT" not in exported_text(finished(exporter))


@pytest.mark.asyncio
async def test_turn_limit_leaves_no_open_model_span() -> None:
    model = ScriptedModel(
        [
            ModelStep(output=(function_call("get_order", '{"order_id":"ORD-1"}', call_id=f"c{i}"),))
            for i in range(3)
        ]
    )
    with capture_spans() as exporter, pytest.raises(StageFailure) as failure:
        await _runtime(model).run_stage(_request(max_turns=2))

    llm_spans = named(exporter, "llm.order")
    assert failure.value.model_calls == len(llm_spans) == 2
    assert all(is_unset(s) and s.end_time is not None for s in llm_spans)


@pytest.mark.asyncio
async def test_cancellation_closes_open_model_span_as_cancelled() -> None:
    async def _hang(*_args: object, **_kwargs: object) -> None:
        await asyncio.sleep(10)

    model = ScriptedModel([ModelStep(responder=_hang)])  # type: ignore[arg-type]
    with capture_spans() as exporter:
        task = asyncio.create_task(_runtime(model).run_stage(_request()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    (llm,) = named(exporter, "llm.order")
    assert is_error(llm)
    assert attrs(llm)["error.type"] == "cancelled"


@pytest.mark.asyncio
async def test_hook_failures_never_affect_the_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("telemetry failure")

    monkeypatch.setattr("support_ops.observability.model_hooks.start_detached_span", _boom)
    with capture_spans() as exporter:
        result = await _runtime(_two_step_model()).run_stage(_request())

    assert result.model_calls == 2
    assert named(exporter, "llm.order") == []


@pytest.mark.asyncio
async def test_model_telemetry_is_inert_without_tracing_and_results_match() -> None:
    plain = await _runtime(_two_step_model(), telemetry=False).run_stage(_request())
    inert = await _runtime(_two_step_model()).run_stage(_request())
    with capture_spans():
        traced = await _runtime(_two_step_model()).run_stage(_request())

    assert ModelTelemetry(model_name="m").observe(AgentName.ORDER_AGENT).__enter__() is None
    assert (plain.output, plain.model_calls) == (inert.output, inert.model_calls)
    assert (plain.output, plain.model_calls) == (traced.output, traced.model_calls)
