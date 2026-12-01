"""Tool adapter: how the Agents SDK reaches the ``ToolRegistry``.

Bridges SDK ``FunctionTool`` calls to the Phase 5 ``ToolRegistry`` through the stage's tool
context, binding each tool to its trusted agent identity and reusing the registry's strict
input schemas. Whether a tool is offered on a turn is asked of the stage's tool context.
SDK tools never call deterministic services directly.
"""

import json
from typing import Any

from agents import AgentBase, RunContextWrapper
from agents.strict_schema import ensure_strict_json_schema
from agents.tool import FunctionTool
from agents.tool_context import ToolContext

from support_ops.tools.registry import ToolRegistry
from support_ops.tools.results import ToolResult, ToolResultStatus
from support_ops.tools.spec import AgentName


class AgentBindingError(RuntimeError):
    """Raised when a stage tool context is used by the wrong SDK agent."""


def serialize_tool_result(result: ToolResult) -> str:
    if result.status is ToolResultStatus.OK:
        payload: dict[str, object] = {
            "status": "ok",
            "output": result.output.model_dump(mode="json") if result.output is not None else None,
        }
    else:
        if result.error is None:
            raise ValueError("ToolResult ERROR requires an error payload.")
        payload = {
            "status": "error",
            "error": {
                "code": result.error.code.value,
                "message": result.error.message,
                "retryable": result.error.retryable,
                "fields": list(result.error.fields),
            },
        }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def build_function_tool(registry: ToolRegistry, agent: AgentName, tool_name: str) -> FunctionTool:
    if not registry.is_allowed(agent, tool_name):
        raise ValueError(f"{agent.value} is not allowlisted for {tool_name}.")
    spec = registry.get(tool_name)
    if spec is None:
        raise ValueError(f"Unknown tool: {tool_name}")

    async def _invoke(ctx: ToolContext[Any], raw: str) -> str:
        if ctx.context.agent is not agent:
            raise AgentBindingError("Tool context agent does not match bound agent.")
        return str(
            await ctx.context.invoke_tool(
                tool_name,
                raw,
                provider_tool_call_id=ctx.tool_call_id,
            )
        )

    def _enabled(ctx: RunContextWrapper[Any], _agent: AgentBase[Any]) -> bool:
        # Evaluated by the SDK before every model turn, against the stage's own context.
        return bool(ctx.context.tool_enabled(tool_name))

    return FunctionTool(
        name=tool_name,
        description=spec.description,
        params_json_schema=ensure_strict_json_schema(spec.input_model.model_json_schema()),
        on_invoke_tool=_invoke,
        strict_json_schema=True,
        is_enabled=_enabled,
    )


def build_agent_tools(registry: ToolRegistry, agent: AgentName) -> tuple[FunctionTool, ...]:
    return tuple(build_function_tool(registry, agent, name) for name in registry.tools_for(agent))
