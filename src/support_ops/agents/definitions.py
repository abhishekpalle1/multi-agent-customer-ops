"""Definitions: what agents, tools, and limits exist.

The declarative topology of the five-agent system: each agent's identity, instructions,
output contract, permitted tools, turn limit, and stage, plus the orchestration limits.
``validate_definitions`` fails fast if this drifts from the ``ToolRegistry`` allowlist or the
prompt rules.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from agents.strict_schema import ensure_strict_json_schema

from support_ops.agents.contracts import (
    ActionAgentResult,
    OrderAgentResult,
    PolicyAgentResult,
    ResolutionAgentResult,
    RoutingDecision,
    StageName,
)
from support_ops.agents.instructions import (
    ACTION_INSTRUCTIONS,
    ORDER_INSTRUCTIONS,
    POLICY_INSTRUCTIONS,
    REQUIRED_BOUNDARY_PHRASES,
    RESOLUTION_INSTRUCTIONS,
    TRIAGE_INSTRUCTIONS,
)
from support_ops.domain.models import DomainModel
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName

MAX_INSTRUCTION_CHARS: Final = 2500
RULE_ID_PATTERN: Final = re.compile(r"\b[A-Z]{2,5}-\d+(?:\.\d+)?\b")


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

AGENT_STAGES: Mapping[AgentName, StageName] = MappingProxyType(
    {
        AgentName.TRIAGE_AGENT: StageName.TRIAGE,
        AgentName.ORDER_AGENT: StageName.ORDER,
        AgentName.POLICY_AGENT: StageName.POLICY,
        AgentName.RESOLUTION_AGENT: StageName.RESOLUTION,
        AgentName.ACTION_AGENT: StageName.ACTION,
    }
)

_DEFINITIONS_BY_AGENT: Mapping[AgentName, AgentDefinition] = MappingProxyType(
    {definition.name: definition for definition in AGENT_DEFINITIONS}
)


def definition_for(agent: AgentName) -> AgentDefinition:
    return _DEFINITIONS_BY_AGENT[agent]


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
    """Fail fast if the agents drift from the registry allowlist or the prompt rules."""
    if set(_DEFINITIONS_BY_AGENT) != set(AgentName) or len(AGENT_DEFINITIONS) != len(AgentName):
        raise ValueError("AGENT_DEFINITIONS must contain exactly the five agents.")
    all_tools = set(registry.names())
    for definition in AGENT_DEFINITIONS:
        name = definition.name.value
        if tuple(sorted(definition.tool_names)) != registry.tools_for(definition.name):
            raise ValueError(f"Tool list drift for {name}.")
        ensure_strict_json_schema(definition.output_type.model_json_schema())
        text = definition.instructions
        if len(text) > MAX_INSTRUCTION_CHARS:
            raise ValueError(f"{name} instructions exceed {MAX_INSTRUCTION_CHARS} chars.")
        if "$" in text or RULE_ID_PATTERN.search(text) is not None:
            raise ValueError(f"{name} instructions contain amounts or rule IDs.")
        foreign = {tool for tool in all_tools - set(definition.tool_names) if tool in text}
        if foreign:
            raise ValueError(f"{name} instructions name other agents' tools: {sorted(foreign)}.")
        missing = [
            phrase
            for phrase in REQUIRED_BOUNDARY_PHRASES[definition.name]
            if phrase not in text.lower()
        ]
        if missing:
            raise ValueError(f"{name} instructions miss boundary phrases: {missing}.")
