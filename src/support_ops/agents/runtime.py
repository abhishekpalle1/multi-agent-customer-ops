"""Runtime: what running an agent means.

Defines the provider- and SDK-independent execution boundary between orchestration and an
agent: ``AgentRuntime``, ``StageRequest``, ``StageRunResult``, and ``StageFailure``.
Deterministic test runtimes and the Agents SDK runtime both implement it; this module must
not depend on SDK details.
"""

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
    """Model requests the runtime observed for this stage (never inferred from turns)."""


class StageFailure(Exception):  # noqa: N818
    def __init__(self, code: RunErrorCode, *, model_calls: int = 0):
        super().__init__(code.value)
        self.code = code
        self.model_calls = model_calls


class AgentRuntime(Protocol):
    async def run_stage(self, request: StageRequest) -> StageRunResult[object]: ...
