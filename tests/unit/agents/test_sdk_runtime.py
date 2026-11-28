from __future__ import annotations

import pytest
from agents.exceptions import MaxTurnsExceeded
from agents.testing import ModelStep, ScriptedModel, assistant_message

from support_ops.agents.contracts import RoutingDecision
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
