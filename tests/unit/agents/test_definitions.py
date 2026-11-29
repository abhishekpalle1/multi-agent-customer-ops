import re

from support_ops.agents.definitions import AGENT_DEFINITIONS, validate_definitions
from support_ops.agents.instructions import REQUIRED_BOUNDARY_PHRASES
from support_ops.tools.catalog import build_tool_registry


def test_definitions_match_registry_tools_and_count() -> None:
    registry = build_tool_registry()
    assert len(AGENT_DEFINITIONS) == 5
    for definition in AGENT_DEFINITIONS:
        assert tuple(sorted(definition.tool_names)) == registry.tools_for(definition.name)
    validate_definitions(registry)


def test_instruction_boundaries() -> None:
    policy_pattern = re.compile(r"\b[A-Z]{2,5}-\d+(?:\.\d+)?\b")
    registry = build_tool_registry()
    names = {item.name: item for item in AGENT_DEFINITIONS}
    for agent, phrases in REQUIRED_BOUNDARY_PHRASES.items():
        instructions = names[agent].instructions.lower()
        for phrase in phrases:
            assert phrase in instructions
        assert "$" not in names[agent].instructions
        assert policy_pattern.search(names[agent].instructions) is None
        assert len(names[agent].instructions) <= 2500
        foreign = set(registry.names()) - set(names[agent].tool_names)
        assert not any(tool in instructions for tool in foreign), agent
