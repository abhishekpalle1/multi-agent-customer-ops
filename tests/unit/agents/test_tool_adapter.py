from __future__ import annotations

import json

import pytest
from agents.tool_context import ToolContext
from pydantic import Field

from support_ops.agents.tool_adapter import (
    AgentBindingError,
    build_function_tool,
    serialize_tool_result,
)
from support_ops.domain.models import DomainModel
from support_ops.tools.context import ToolExecutionContext
from support_ops.tools.errors import ToolError, ToolErrorCode
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.results import ToolResult, ToolResultStatus
from support_ops.tools.spec import (
    AgentName,
    AuthRequirement,
    SideEffect,
    ToolClass,
    ToolName,
    ToolSpec,
    TrustedInput,
)


class Input(DomainModel):
    value: int = Field(ge=0)


class Output(DomainModel):
    ok: bool


def _registry() -> ToolRegistry:
    async def _handler(_: ToolExecutionContext, __: Input) -> Output:
        return Output(ok=True)

    return ToolRegistry(
        (
            ToolSpec(
                name=ToolName.SEARCH_POLICY,
                description="x",
                tool_class=ToolClass.READ,
                side_effect=SideEffect.NONE,
                allowed_agents=(AgentName.ORDER_AGENT,),
                auth=AuthRequirement.NONE,
                requires_authorized_action=False,
                input_model=Input,
                output_model=Output,
                handler=_handler,
                critical_args=("value",),
                trusted_inputs=(TrustedInput.CURRENT_TIME,),
                result_metadata_fields=("ok",),
            ),
        )
    )


def test_serialize_tool_result_shape() -> None:
    ok = serialize_tool_result(
        ToolResult(
            tool_call_id="TC-a",
            tool_name="x",
            status=ToolResultStatus.OK,
            output=Output(ok=True),
        )
    )
    assert json.loads(ok) == {"status": "ok", "output": {"ok": True}}
    err = serialize_tool_result(
        ToolResult(
            tool_call_id="TC-b",
            tool_name="x",
            status=ToolResultStatus.ERROR,
            error=ToolError(
                code=ToolErrorCode.INVALID_ARGUMENTS,
                message="bad",
                retryable=False,
                fields=("value",),
            ),
        )
    )
    assert json.loads(err)["error"]["code"] == "invalid_arguments"


@pytest.mark.asyncio
async def test_binding_mismatch_raises() -> None:
    tool = build_function_tool(_registry(), AgentName.ORDER_AGENT, "search_policy")
    context = type(
        "ctx",
        (),
        {"agent": AgentName.POLICY_AGENT, "invoke_tool": lambda *_args, **_kwargs: None},
    )()
    tc = ToolContext(
        context=context,
        tool_name="search_policy",
        tool_call_id="call-1",
        tool_arguments='{"value":1}',
    )
    with pytest.raises(AgentBindingError):
        await tool.on_invoke_tool(tc, '{"value":1}')
