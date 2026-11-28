"""Agent definitions and orchestration limits."""

from dataclasses import dataclass

from agents.strict_schema import ensure_strict_json_schema

from support_ops.agents.contracts import (
    ActionAgentResult,
    OrderAgentResult,
    PolicyAgentResult,
    ResolutionAgentResult,
    RoutingDecision,
)
from support_ops.agents.instructions import (
    ACTION_INSTRUCTIONS,
    ORDER_INSTRUCTIONS,
    POLICY_INSTRUCTIONS,
    RESOLUTION_INSTRUCTIONS,
    TRIAGE_INSTRUCTIONS,
)
from support_ops.domain.models import DomainModel
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    name: AgentName
    instructions: str
    output_type: type[DomainModel]
    tool_names: tuple[str, ...]
    max_turns: int


AGENT_DEFINITIONS: tuple[AgentDefinition, ...] = (
    AgentDefinition(
        name=AgentName.TRIAGE_AGENT,
        instructions=TRIAGE_INSTRUCTIONS,
        output_type=RoutingDecision,
        tool_names=(),
        max_turns=2,
    ),
    AgentDefinition(
        name=AgentName.ORDER_AGENT,
        instructions=ORDER_INSTRUCTIONS,
        output_type=OrderAgentResult,
        tool_names=("get_order", "list_customer_orders"),
        max_turns=6,
    ),
    AgentDefinition(
        name=AgentName.POLICY_AGENT,
        instructions=POLICY_INSTRUCTIONS,
        output_type=PolicyAgentResult,
        tool_names=("retrieve_policy_section", "search_policy"),
        max_turns=6,
    ),
    AgentDefinition(
        name=AgentName.RESOLUTION_AGENT,
        instructions=RESOLUTION_INSTRUCTIONS,
        output_type=ResolutionAgentResult,
        tool_names=("calculate_refund_amount", "escalate_to_human", "propose_action"),
        max_turns=8,
    ),
    AgentDefinition(
        name=AgentName.ACTION_AGENT,
        instructions=ACTION_INSTRUCTIONS,
        output_type=ActionAgentResult,
        tool_names=("escalate_to_human", "execute_action", "get_action_status"),
        max_turns=5,
    ),
)


@dataclass(frozen=True, slots=True)
class OrchestrationLimits:
    triage_tool_budget: int = 0
    order_tool_budget: int = 4
    policy_tool_budget: int = 4
    resolution_tool_budget: int = 4
    action_tool_budget: int = 3
    run_tool_budget: int = 12
    stage_timeout_seconds: float = 60.0

    def tool_budget_for(self, agent: AgentName) -> int:
        return {
            AgentName.TRIAGE_AGENT: self.triage_tool_budget,
            AgentName.ORDER_AGENT: self.order_tool_budget,
            AgentName.POLICY_AGENT: self.policy_tool_budget,
            AgentName.RESOLUTION_AGENT: self.resolution_tool_budget,
            AgentName.ACTION_AGENT: self.action_tool_budget,
        }[agent]


def validate_definitions(registry: ToolRegistry) -> None:
    expected_names = {
        AgentName.TRIAGE_AGENT,
        AgentName.ORDER_AGENT,
        AgentName.POLICY_AGENT,
        AgentName.RESOLUTION_AGENT,
        AgentName.ACTION_AGENT,
    }
    names = {definition.name for definition in AGENT_DEFINITIONS}
    if names != expected_names:
        raise ValueError("AGENT_DEFINITIONS must contain exactly five agents.")
    for definition in AGENT_DEFINITIONS:
        if len(definition.instructions) > 2500:
            raise ValueError(f"{definition.name.value} instructions exceed 2500 chars.")
        ensure_strict_json_schema(definition.output_type.model_json_schema())
        if tuple(sorted(definition.tool_names)) != registry.tools_for(definition.name):
            raise ValueError(f"Tool list drift for {definition.name.value}.")
