from __future__ import annotations

import pytest
from agents import RunContextWrapper, Usage
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError, UserError
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call

from support_ops.agents.contracts import RoutingDecision, RunErrorCode
from support_ops.agents.definitions import AGENT_DEFINITIONS
from support_ops.agents.runtime import StageFailure, StageRequest
from support_ops.agents.sdk_runtime import OpenAIAgentsRuntime
from support_ops.tools.catalog import build_tool_registry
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
                        '{"intent":"tracking","needs_order":true,"needs_policy":false,'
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
    import _orchestrator_harness as h

    from scripted_agent_runtime import ScriptedAgentRuntime

    class _Failing(ScriptedAgentRuntime):
        async def run_stage(self, request: StageRequest) -> object:  # type: ignore[override]
            raise StageFailure(RunErrorCode.TURN_LIMIT_EXCEEDED, model_calls=2)

    result = await h.orchestrator(_Failing({})).run(h.request())

    assert result.stages[0].model_calls == 2
    assert result.stages[0].error_code is RunErrorCode.TURN_LIMIT_EXCEEDED
