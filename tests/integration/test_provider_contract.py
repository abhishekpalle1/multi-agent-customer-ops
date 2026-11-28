from __future__ import annotations

import secrets
from datetime import UTC, datetime
from typing import Any, Literal, cast

import pytest
from agents import Agent, RunConfig, Runner
from agents.strict_schema import ensure_strict_json_schema

from support_ops.agents.contracts import RoutingDecision, StageName
from support_ops.agents.openai_sdk_runtime import build_chat_model, configure_agents_sdk
from support_ops.agents.run_scope import OperationRunScope
from support_ops.agents.tool_adapter import build_function_tool
from support_ops.config import Settings, get_settings
from support_ops.domain.enums import Role
from support_ops.domain.errors import PolicyEvaluationError
from support_ops.domain.models import AuthContext, DomainModel
from support_ops.services.clock import FixedClock
from support_ops.tools.context import ToolServices
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import (
    AgentName,
    AuthRequirement,
    SideEffect,
    ToolClass,
    ToolName,
    ToolSpec,
    TrustedInput,
)

pytestmark = [pytest.mark.live_llm]


class NestedPayload(DomainModel):
    label: str
    values: tuple[int, ...]


class NestedToolInput(DomainModel):
    ticket_id: str
    payload: NestedPayload


class NestedToolOutput(DomainModel):
    marker: str


class NestedRunOutput(DomainModel):
    status: Literal["resolved"]
    marker: str


class SequenceToolInput(DomainModel):
    index: int


class SequenceToolOutput(DomainModel):
    value: str


class SequenceRunOutput(DomainModel):
    status: Literal["ok"]
    values: tuple[str, ...]


class MissingToolInput(DomainModel):
    section_id: str


class MissingRunOutput(DomainModel):
    status: Literal["insufficient", "sufficient"]
    used_error: bool
    section_ids: tuple[str, ...]


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    settings = get_settings()
    if settings.gemini_api_key is None:
        pytest.skip("GEMINI_API_KEY is not set.")
    if not settings.agent_model:
        pytest.fail("Provider contract tests require AGENT_MODEL.", pytrace=False)
    configure_agents_sdk()
    return settings


def _dummy_services() -> ToolServices:
    placeholder = cast(Any, object())
    return ToolServices(
        order_reads=placeholder,
        refund_preview=placeholder,
        authorization=placeholder,
        execution=placeholder,
        action_status=placeholder,
        case_escalation=placeholder,
        policy_retrieval=placeholder,
    )


def _scope(registry: ToolRegistry) -> OperationRunScope:
    return OperationRunScope(
        auth=AuthContext(role=Role.CUSTOMER, customer_id="CUST-10"),
        trace_id="trace-live-provider-contract",
        services=_dummy_services(),
        registry=registry,
        clock=FixedClock(datetime(2026, 11, 1, 12, 0, tzinfo=UTC)),
        run_tool_budget=12,
    )


@pytest.mark.asyncio
async def test_provider_contract_triage_structured_output(live_settings: Settings) -> None:
    agent = Agent(
        name="triage_live_contract",
        instructions=(
            "Return only a valid routing decision for this message. "
            "Use intent=policy_question, needs_policy=true, needs_order=false, "
            "needs_resolution=false, direct_escalation=false."
        ),
        model=build_chat_model(live_settings),
        output_type=RoutingDecision,
    )
    result = await Runner.run(
        agent,
        input="What does policy say about damaged items?",
        run_config=RunConfig(tracing_disabled=True, workflow_name="provider_contract"),
    )
    decision = result.final_output_as(RoutingDecision, raise_if_incorrect_type=True)
    ensure_strict_json_schema(RoutingDecision.model_json_schema())
    assert decision.intent.value == "policy_question"


@pytest.mark.asyncio
async def test_provider_contract_nested_schema_tool_call(live_settings: Settings) -> None:
    calls: list[NestedToolInput] = []

    async def _nested_handler(_context, payload: NestedToolInput) -> NestedToolOutput:
        calls.append(payload)
        return NestedToolOutput(marker=f"NESTED_OK_{payload.ticket_id}")

    registry = ToolRegistry(
        (
            ToolSpec(
                name=ToolName.SEARCH_POLICY,
                description="Resolve nested tool payload.",
                tool_class=ToolClass.READ,
                side_effect=SideEffect.NONE,
                allowed_agents=(AgentName.ORDER_AGENT,),
                auth=AuthRequirement.NONE,
                requires_authorized_action=False,
                input_model=NestedToolInput,
                output_model=NestedToolOutput,
                handler=_nested_handler,
                critical_args=("ticket_id",),
                trusted_inputs=(TrustedInput.CURRENT_TIME,),
                result_metadata_fields=("marker",),
            ),
        )
    )
    scope = _scope(registry)
    stage_context = scope.stage_context(
        stage=StageName.ORDER,
        agent=AgentName.ORDER_AGENT,
        stage_tool_budget=4,
    )
    tool = build_function_tool(registry, AgentName.ORDER_AGENT, ToolName.SEARCH_POLICY.value)
    agent = Agent(
        name="nested_contract",
        instructions=(
            "Call search_policy exactly once with "
            '{"ticket_id":"TK-42","payload":{"label":"abc","values":[1,2]}}. '
            "Then return status=resolved and marker copied exactly from tool output."
        ),
        model=build_chat_model(live_settings),
        tools=[tool],
        output_type=NestedRunOutput,
    )
    result = await Runner.run(
        agent,
        input="Run nested tool contract.",
        context=stage_context,
        max_turns=6,
        run_config=RunConfig(tracing_disabled=True, workflow_name="provider_contract"),
    )
    output = result.final_output_as(NestedRunOutput, raise_if_incorrect_type=True)
    assert calls
    assert output.status == "resolved"
    assert output.marker.startswith("NESTED_OK_")


@pytest.mark.asyncio
async def test_provider_contract_multiple_tool_calls(live_settings: Settings) -> None:
    calls: list[int] = []
    returned_values: list[str] = []
    nonce = secrets.token_hex(6)

    async def _sequence_handler(_context, payload: SequenceToolInput) -> SequenceToolOutput:
        calls.append(payload.index)
        output = SequenceToolOutput(value=f"{nonce}-V{payload.index}")
        returned_values.append(output.value)
        return output

    registry = ToolRegistry(
        (
            ToolSpec(
                name=ToolName.SEARCH_POLICY,
                description="Returns one hidden per-run sequence value.",
                tool_class=ToolClass.READ,
                side_effect=SideEffect.NONE,
                allowed_agents=(AgentName.ORDER_AGENT,),
                auth=AuthRequirement.NONE,
                requires_authorized_action=False,
                input_model=SequenceToolInput,
                output_model=SequenceToolOutput,
                handler=_sequence_handler,
                critical_args=("index",),
                trusted_inputs=(TrustedInput.CURRENT_TIME,),
                result_metadata_fields=("value",),
            ),
        )
    )
    scope = _scope(registry)
    stage_context = scope.stage_context(
        stage=StageName.ORDER,
        agent=AgentName.ORDER_AGENT,
        stage_tool_budget=4,
    )
    tool = build_function_tool(registry, AgentName.ORDER_AGENT, ToolName.SEARCH_POLICY.value)
    agent = Agent(
        name="multi_tool_contract",
        instructions=(
            "Call search_policy exactly twice: first with index=1, then with index=2. "
            "The tool returns hidden per-run values that you cannot know without tool calls. "
            "Do not return final output until both tool calls succeed. "
            "Return status=ok and values exactly as the two tool-result value fields in call order."
        ),
        model=build_chat_model(live_settings),
        tools=[tool],
        output_type=SequenceRunOutput,
    )
    result = await Runner.run(
        agent,
        input="Need two tool values.",
        context=stage_context,
        max_turns=8,
        run_config=RunConfig(tracing_disabled=True, workflow_name="provider_contract"),
    )
    output = result.final_output_as(SequenceRunOutput, raise_if_incorrect_type=True)
    assert calls[:2] == [1, 2]
    assert len(returned_values) >= 2
    assert output.status == "ok"
    assert output.values == tuple(returned_values[:2])
    item_types = [type(item).__name__ for item in result.new_items]
    assert item_types.count("ToolCallItem") >= 2
    assert item_types.count("ToolCallOutputItem") >= 2


@pytest.mark.asyncio
async def test_provider_contract_continues_after_tool_error(live_settings: Settings) -> None:
    async def _missing_handler(_context, payload: MissingToolInput) -> SequenceToolOutput:
        raise PolicyEvaluationError(f"missing section {payload.section_id}")

    registry = ToolRegistry(
        (
            ToolSpec(
                name=ToolName.SEARCH_POLICY,
                description="Fails for unknown section lookups.",
                tool_class=ToolClass.READ,
                side_effect=SideEffect.NONE,
                allowed_agents=(AgentName.ORDER_AGENT,),
                auth=AuthRequirement.NONE,
                requires_authorized_action=False,
                input_model=MissingToolInput,
                output_model=SequenceToolOutput,
                handler=_missing_handler,
                critical_args=("section_id",),
                trusted_inputs=(TrustedInput.CURRENT_TIME,),
                result_metadata_fields=("value",),
            ),
        )
    )
    scope = _scope(registry)
    stage_context = scope.stage_context(
        stage=StageName.ORDER,
        agent=AgentName.ORDER_AGENT,
        stage_tool_budget=4,
    )
    tool = build_function_tool(registry, AgentName.ORDER_AGENT, ToolName.SEARCH_POLICY.value)
    agent = Agent(
        name="tool_error_contract",
        instructions=(
            "Call search_policy with section_id='MISSING-9.9'. "
            "If tool returns an error, set status=insufficient, used_error=true, section_ids=[]. "
            "Do not invent successful section IDs."
        ),
        model=build_chat_model(live_settings),
        tools=[tool],
        output_type=MissingRunOutput,
    )
    result = await Runner.run(
        agent,
        input="Find missing section.",
        context=stage_context,
        max_turns=8,
        run_config=RunConfig(tracing_disabled=True, workflow_name="provider_contract"),
    )
    output = result.final_output_as(MissingRunOutput, raise_if_incorrect_type=True)
    assert output.status == "insufficient"
    assert output.used_error is True
    assert output.section_ids == ()
    assert any(record.tool_name == ToolName.SEARCH_POLICY.value for record in scope.records())
