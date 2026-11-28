"""Scripted AgentRuntime for unit/integration orchestration tests."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from support_ops.agents.runtime import AgentRuntime, StageFailure, StageRequest, StageRunResult
from support_ops.tools.spec import AgentName


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: str
    provider_tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ParallelToolCalls:
    calls: tuple[ToolCall, ...]


@dataclass(frozen=True, slots=True)
class Hook:
    callback: Callable[[StageRequest], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class Output:
    value: object | Callable[[StageRequest], object]


@dataclass(frozen=True, slots=True)
class Fail:
    code: Any


@dataclass(frozen=True, slots=True)
class Sleep:
    seconds: float


class ScriptedAgentRuntime(AgentRuntime):
    def __init__(self, scripts: dict[AgentName, list[object]]) -> None:
        self._scripts = {name: list(steps) for name, steps in scripts.items()}
        self.stage_inputs: list[tuple[AgentName, str]] = []
        self.stage_order: list[AgentName] = []

    async def run_stage(self, request: StageRequest) -> StageRunResult[object]:
        self.stage_inputs.append((request.agent, request.input_text))
        self.stage_order.append(request.agent)
        steps = self._scripts.get(request.agent, [])
        output: object | None = None
        for step in steps:
            if isinstance(step, ToolCall):
                await request.context.invoke_tool(
                    step.name,
                    step.arguments,
                    provider_tool_call_id=step.provider_tool_call_id,
                )
            elif isinstance(step, ParallelToolCalls):
                await asyncio.gather(
                    *(
                        request.context.invoke_tool(
                            call.name,
                            call.arguments,
                            provider_tool_call_id=call.provider_tool_call_id,
                        )
                        for call in step.calls
                    )
                )
            elif isinstance(step, Hook):
                await step.callback(request)
            elif isinstance(step, Output):
                output = step.value(request) if callable(step.value) else step.value
            elif isinstance(step, Fail):
                raise StageFailure(step.code)
            elif isinstance(step, Sleep):
                await asyncio.sleep(step.seconds)
            else:
                raise ValueError(f"Unknown scripted step: {type(step).__name__}")
        if output is None:
            raise RuntimeError(f"No Output step for {request.agent.value}.")
        return StageRunResult(output=output, model_calls=1)
