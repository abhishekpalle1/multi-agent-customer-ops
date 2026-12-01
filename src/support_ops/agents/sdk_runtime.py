"""SDK runtime: how the OpenAI Agents SDK implements ``AgentRuntime``.

Builds the five SDK agents once and reuses them (per-run state travels only in the
``StageToolContext``), invokes the SDK runner, and maps SDK and model failures to stable
``RunErrorCode`` values. It does not construct providers or models; those come from
``model_provider``.
"""

import asyncio
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import openai
from agents import Agent, RunConfig, Runner
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError, ModelTimeoutError
from pydantic import ValidationError

from support_ops.agents.contracts import RunErrorCode
from support_ops.agents.definitions import AGENT_DEFINITIONS, AgentDefinition
from support_ops.agents.model_provider import configure_agents_sdk
from support_ops.agents.runtime import AgentRuntime, StageFailure, StageRequest, StageRunResult
from support_ops.agents.tool_adapter import build_agent_tools
from support_ops.observability.model_hooks import ModelCallHooks, ModelTelemetry
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName

_RUN_CONFIG = RunConfig(tracing_disabled=True, workflow_name="customer_operation")


@dataclass(slots=True)
class OpenAIAgentsRuntime(AgentRuntime):
    model: Any
    registry: ToolRegistry
    definitions: tuple[AgentDefinition, ...] = AGENT_DEFINITIONS
    model_telemetry: ModelTelemetry | None = None

    def __post_init__(self) -> None:
        configure_agents_sdk()
        self._definitions = {definition.name: definition for definition in self.definitions}
        self._agents: dict[AgentName, Agent[Any]] = {
            definition.name: Agent(
                name=definition.name.value,
                instructions=definition.instructions,
                model=self.model,
                tools=list(build_agent_tools(self.registry, definition.name)),
                handoffs=[],
                output_type=definition.output_type,
            )
            for definition in self.definitions
        }

    async def run_stage(self, request: StageRequest) -> StageRunResult[object]:
        definition = self._definitions[request.agent]
        try:
            with self._observe_model_calls(request.agent) as hooks:
                result = await Runner.run(
                    self._agents[request.agent],
                    input=request.input_text,
                    context=request.context,
                    max_turns=request.max_turns,
                    hooks=hooks,
                    run_config=_RUN_CONFIG,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise StageFailure(
                _failure_code(request, exc), model_calls=_observed_requests(exc)
            ) from exc
        model_calls = result.context_wrapper.usage.requests
        if request.context.abort_code is not None:
            raise StageFailure(request.context.abort_code, model_calls=model_calls)
        try:
            output: object = result.final_output_as(
                definition.output_type, raise_if_incorrect_type=True
            )
        except (TypeError, ValidationError) as exc:
            raise StageFailure(RunErrorCode.INVALID_AGENT_OUTPUT, model_calls=model_calls) from exc
        return StageRunResult(output=output, model_calls=model_calls)

    def _observe_model_calls(
        self, agent: AgentName
    ) -> AbstractContextManager[ModelCallHooks | None]:
        if self.model_telemetry is None:
            return nullcontext(None)
        return self.model_telemetry.observe(agent)


def _observed_requests(exc: Exception) -> int:
    """Model requests the SDK counted before failing (``RunErrorDetails`` on SDK errors);
    zero when the SDK attached no run data."""
    run_data = getattr(exc, "run_data", None)
    wrapper = getattr(run_data, "context_wrapper", None)
    requests = getattr(getattr(wrapper, "usage", None), "requests", 0)
    return requests if isinstance(requests, int) else 0


def _failure_code(request: StageRequest, exc: Exception) -> RunErrorCode:
    """Approved mapping, first match: a stage abort (e.g. budget exhaustion) explains any
    resulting SDK error, then the SDK's own failure classes."""
    if request.context.abort_code is not None:
        code: RunErrorCode = request.context.abort_code
        return code
    if isinstance(exc, StageFailure):
        return exc.code
    if isinstance(exc, MaxTurnsExceeded):
        return RunErrorCode.TURN_LIMIT_EXCEEDED
    if isinstance(exc, (ModelBehaviorError, ValidationError)):
        return RunErrorCode.INVALID_AGENT_OUTPUT
    if isinstance(exc, (openai.APIError, ModelTimeoutError)):
        return RunErrorCode.MODEL_UNAVAILABLE
    return RunErrorCode.INTERNAL
