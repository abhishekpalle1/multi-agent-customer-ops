"""Eval-owned scripted AgentRuntime for offline deterministic runs."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from support_ops.agents.contracts import RunErrorCode
from support_ops.agents.runtime import AgentRuntime, StageFailure, StageRequest, StageRunResult
from support_ops.tools.spec import AgentName


@dataclass(frozen=True, slots=True)
class ToolCallStep:
    name: str
    arguments: str
    provider_tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ParallelToolCallsStep:
    calls: tuple[ToolCallStep, ...]


@dataclass(frozen=True, slots=True)
class HookStep:
    callback: Callable[[StageRequest], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class OutputStep:
    value: object | Callable[[StageRequest], object]


@dataclass(frozen=True, slots=True)
class FailStep:
    code: RunErrorCode


@dataclass(frozen=True, slots=True)
class SleepStep:
    seconds: float


@dataclass(frozen=True, slots=True)
class ScriptSpec:
    stages: Mapping[AgentName, tuple[object, ...]]
    # Offline-only oracle: search_policy returns exactly these sections (see oracle_retrieval).
    policy_oracle_section_ids: tuple[str, ...] = ()


class OfflineScriptedRuntime(AgentRuntime):
    def __init__(self, scripts: Mapping[str, ScriptSpec], *, case_id: str) -> None:
        spec = scripts.get(case_id)
        if spec is None:
            raise ValueError(f"No offline script for {case_id}.")
        self._scripts = {agent: list(steps) for agent, steps in spec.stages.items()}

    async def run_stage(self, request: StageRequest) -> StageRunResult[object]:
        steps = self._scripts.get(request.agent, [])
        output: object | None = None
        for step in steps:
            if isinstance(step, ToolCallStep):
                await request.context.invoke_tool(
                    step.name,
                    step.arguments,
                    provider_tool_call_id=step.provider_tool_call_id,
                )
            elif isinstance(step, ParallelToolCallsStep):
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
            elif isinstance(step, HookStep):
                await step.callback(request)
            elif isinstance(step, OutputStep):
                output = step.value(request) if callable(step.value) else step.value
            elif isinstance(step, FailStep):
                raise StageFailure(step.code)
            elif isinstance(step, SleepStep):
                await asyncio.sleep(step.seconds)
            else:
                raise ValueError(f"Unknown script step: {type(step).__name__}")
        if output is None:
            raise RuntimeError(f"No OutputStep in script for {request.agent.value}.")
        return StageRunResult(output=output, model_calls=1)
