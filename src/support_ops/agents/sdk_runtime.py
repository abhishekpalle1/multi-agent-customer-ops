"""OpenAI Agents SDK runtime implementation."""

import asyncio
from dataclasses import dataclass
from typing import Any

import openai
from agents import Agent, RunConfig, Runner
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError, ModelTimeoutError, UserError
from pydantic import ValidationError

from support_ops.agents.contracts import RunErrorCode
from support_ops.agents.definitions import AGENT_DEFINITIONS, AgentDefinition
from support_ops.agents.openai_sdk_runtime import configure_agents_sdk
from support_ops.agents.runtime import AgentRuntime, StageFailure, StageRequest, StageRunResult
from support_ops.agents.tool_adapter import build_agent_tools
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName


@dataclass(slots=True)
class OpenAIAgentsRuntime(AgentRuntime):
    model: Any
    registry: ToolRegistry
    definitions: tuple[AgentDefinition, ...] = AGENT_DEFINITIONS

    def __post_init__(self) -> None:
        configure_agents_sdk()
        self._definitions = {definition.name: definition for definition in self.definitions}
        self._agents: dict[AgentName, Agent[Any]] = {}
        for definition in self.definitions:
            self._agents[definition.name] = Agent(
                name=definition.name.value,
                instructions=definition.instructions,
                model=self.model,
                tools=list(build_agent_tools(self.registry, definition.name)),
                handoffs=[],
                output_type=definition.output_type,
            )

    async def run_stage(self, request: StageRequest) -> StageRunResult[object]:
        definition = self._definitions[request.agent]
        agent = self._agents[request.agent]
        try:
            result = await Runner.run(
                agent,
                input=request.input_text,
                context=request.context,
                max_turns=request.max_turns,
                run_config=RunConfig(
                    tracing_disabled=True,
                    workflow_name="customer_operation",
                ),
            )
            if request.context.abort_code is not None:
                raise StageFailure(request.context.abort_code)
            try:
                output: object = result.final_output_as(
                    definition.output_type, raise_if_incorrect_type=True
                )
            except (ValidationError, ModelBehaviorError, UserError) as exc:
                raise StageFailure(RunErrorCode.INVALID_AGENT_OUTPUT) from exc
            return StageRunResult(output=output, model_calls=1)
        except asyncio.CancelledError:
            raise
        except StageFailure:
            raise
        except Exception as exc:
            if request.context.abort_code is not None:
                raise StageFailure(request.context.abort_code) from exc
            if isinstance(exc, MaxTurnsExceeded):
                raise StageFailure(RunErrorCode.TURN_LIMIT_EXCEEDED) from exc
            if isinstance(exc, (ModelBehaviorError, ValidationError, UserError)):
                raise StageFailure(RunErrorCode.INVALID_AGENT_OUTPUT) from exc
            if isinstance(exc, (openai.APIError, ModelTimeoutError)):
                raise StageFailure(RunErrorCode.MODEL_UNAVAILABLE) from exc
            raise StageFailure(RunErrorCode.INTERNAL) from exc
