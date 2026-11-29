"""Manual model-call spans through the Agents SDK ``RunHooks`` contract.

SDK tracing stays disabled. ``on_llm_start`` opens a detached ``llm.<stage>`` CLIENT span
under the current agent span; ``on_llm_end`` closes it with token counts. The SDK skips
``on_llm_end`` when the model request raises, so ``ModelTelemetry.observe`` closes any span
left open as ERROR with only a sanitized exception class. Prompts, instructions, input
items and model output are never read.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final

from agents import Agent, RunContextWrapper, RunHooks
from agents.items import ModelResponse

from support_ops.observability.attributes import (
    LLM_PROVIDER_NAME,
    Attr,
    SpanKindLabel,
    llm_span_name,
)
from support_ops.observability.records import AGENT_STAGES
from support_ops.observability.redaction import safe_error_type
from support_ops.observability.tracing import (
    Span,
    mark_error,
    set_attributes,
    start_detached_span,
    tracing_active,
)
from support_ops.tools.spec import AgentName

_logger = logging.getLogger(__name__)

# The run finished without the SDK delivering ``on_llm_end`` for an open request.
LLM_CALL_INCOMPLETE: Final = "llm_call_incomplete"


class ModelCallHooks(RunHooks[Any]):
    """Per-stage hooks; one ``Runner.run`` issues model requests sequentially."""

    def __init__(self, *, agent: AgentName, model_name: str) -> None:
        self._agent = agent
        self._model_name = model_name
        self._open: Span | None = None
        self.requests_started = 0

    async def on_llm_start(
        self,
        context: RunContextWrapper[Any],
        agent: Agent[Any],
        system_prompt: str | None,
        input_items: list[Any],
    ) -> None:
        try:
            self.close_open(LLM_CALL_INCOMPLETE)
            self.requests_started += 1
            stage = AGENT_STAGES[self._agent]
            self._open = start_detached_span(
                llm_span_name(stage),
                SpanKindLabel.LLM,
                {
                    Attr.STAGE: stage,
                    Attr.AGENT: self._agent.value,
                    Attr.LLM_PROVIDER: LLM_PROVIDER_NAME,
                    Attr.LLM_MODEL_NAME: self._model_name or None,
                    Attr.LLM_REQUEST_INDEX: self.requests_started,
                },
            )
        except Exception:
            _logger.debug("support_ops telemetry: llm start hook skipped")

    async def on_llm_end(
        self, context: RunContextWrapper[Any], agent: Agent[Any], response: ModelResponse
    ) -> None:
        current, self._open = self._open, None
        if current is None:
            return
        try:
            usage = response.usage
            if usage.total_tokens > 0:
                set_attributes(
                    current,
                    {
                        Attr.LLM_TOKENS_PROMPT: usage.input_tokens,
                        Attr.LLM_TOKENS_COMPLETION: usage.output_tokens,
                        Attr.LLM_TOKENS_TOTAL: usage.total_tokens,
                    },
                )
            if usage.requests > 0:
                set_attributes(current, {Attr.LLM_SDK_REQUESTS: usage.requests})
        except Exception:
            _logger.debug("support_ops telemetry: llm end hook skipped")
        finally:
            current.end()

    def close_open(self, error_type: str) -> None:
        current, self._open = self._open, None
        if current is None:
            return
        try:
            mark_error(current, error_type)
        except Exception:
            _logger.debug("support_ops telemetry: llm status skipped")
        finally:
            current.end()


@dataclass(frozen=True, slots=True)
class ModelTelemetry:
    """Factory for per-stage model-call hooks; inert unless tracing is active."""

    model_name: str

    @contextmanager
    def observe(self, agent: AgentName) -> Iterator[ModelCallHooks | None]:
        if not tracing_active():
            yield None
            return
        hooks = ModelCallHooks(agent=agent, model_name=self.model_name)
        try:
            yield hooks
        except BaseException as exc:
            hooks.close_open(safe_error_type(exc))
            raise
        hooks.close_open(LLM_CALL_INCOMPLETE)
