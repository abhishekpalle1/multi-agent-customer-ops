"""Agent runtime protocol and stage run types."""

from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from support_ops.agents.contracts import RunErrorCode
from support_ops.tools.spec import AgentName

TOutput = TypeVar("TOutput")


@dataclass(frozen=True, slots=True)
class StageRequest:
    agent: AgentName
    input_text: str
    max_turns: int
    context: Any


@dataclass(frozen=True, slots=True)
class StageRunResult[TOutput]:
    output: TOutput
    model_calls: int


class StageFailure(Exception):  # noqa: N818
    def __init__(self, code: RunErrorCode):
        super().__init__(code.value)
        self.code = code


class AgentRuntime(Protocol):
    async def run_stage(self, request: StageRequest) -> StageRunResult[object]: ...
