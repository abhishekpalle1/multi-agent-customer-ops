"""Static architecture rules for the Phase 6 agents package."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "support_ops"
AGENTS = SRC / "agents"

# The clock is an injected protocol, not a service with authority.
_ALWAYS_ALLOWED = frozenset({"support_ops.services.clock"})

# module -> import prefixes it must not use
_FORBIDDEN: dict[str, tuple[str, ...]] = {
    "contracts.py": ("agents", "openai", "support_ops.services", "support_ops.agents.orchestrator"),
    "instructions.py": ("agents", "openai", "support_ops.services", "support_ops.domain"),
    "definitions.py": ("openai", "support_ops.services", "sqlalchemy"),
    "decisions.py": ("agents", "openai", "asyncio", "sqlalchemy", "support_ops.services"),
    "run_scope.py": ("agents", "openai", "support_ops.services"),
    "tool_adapter.py": ("support_ops.services", "support_ops.db", "sqlalchemy"),
    "runtime.py": ("agents", "openai", "support_ops.services"),
    "sdk_runtime.py": ("support_ops.services", "support_ops.db", "sqlalchemy"),
    "rendering.py": ("agents", "openai", "support_ops.services", "sqlalchemy"),
    "stages.py": ("agents", "openai"),
    "assembly.py": ("agents", "openai", "support_ops.services", "sqlalchemy"),
    "orchestrator.py": ("agents", "openai", "sqlalchemy"),
}


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
    return names


def _matches(module: str, prefix: str) -> bool:
    if module in _ALWAYS_ALLOWED:
        return False
    return module == prefix or module.startswith(prefix + ".")


@pytest.mark.parametrize("module", sorted(_FORBIDDEN))
def test_module_dependency_rules(module: str) -> None:
    imported = _imports(AGENTS / module)
    violations = sorted(
        name for name in imported for prefix in _FORBIDDEN[module] if _matches(name, prefix)
    )
    assert violations == []


def test_phase6_never_depends_on_phase7() -> None:
    for path in AGENTS.glob("*.py"):
        assert not any(_matches(name, "support_ops.evals") for name in _imports(path)), path.name


def test_provider_clients_are_constructed_only_in_model_provider() -> None:
    for path in SRC.rglob("*.py"):
        if path.name == "model_provider.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                assert name not in {"AsyncOpenAI", "OpenAIChatCompletionsModel"}, (
                    f"{name} constructed in {path.relative_to(SRC)}:{node.lineno}"
                )


def test_run_scope_state_changes_only_inside_run_scope() -> None:
    """Orchestration code must use the scope's named transitions, never raw writes."""
    for path in AGENTS.glob("*.py"):
        if path.name == "run_scope.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute) and _is_scope(target.value):
                    raise AssertionError(f"{path.name}:{node.lineno} writes scope.{target.attr}")


def _is_scope(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "scope"
    return isinstance(node, ast.Attribute) and node.attr == "scope"
