"""Static rules: telemetry stays a private, leaf, non-authoritative layer."""

import ast
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "support_ops"
OBSERVABILITY = SRC / "observability"

_LEAF_ALLOWED = (
    "opentelemetry",
    "requests",
    "support_ops.config",
    "support_ops.observability.attributes",
    "support_ops.observability.redaction",
)
_LEAF_MODULES = ("__init__.py", "attributes.py", "redaction.py", "tracing.py")
# Pure mappers and SDK hooks may import more, but never authority or persistence layers.
_MAPPER_FORBIDDEN = ("support_ops.services", "support_ops.db", "sqlalchemy", "openai")


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
    return names


def _under(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


@pytest.mark.parametrize("module", _LEAF_MODULES)
def test_core_modules_are_leaves(module: str) -> None:
    for name in _imports(OBSERVABILITY / module):
        if name.split(".")[0] in sys.stdlib_module_names:
            continue
        assert any(_under(name, prefix) for prefix in _LEAF_ALLOWED), (module, name)


@pytest.mark.parametrize("module", ["records.py", "authority_records.py", "model_hooks.py"])
def test_mappers_never_import_authority_or_persistence(module: str) -> None:
    path = OBSERVABILITY / module
    if not path.exists():
        pytest.skip(f"{module} not present yet")
    imported = _imports(path)
    assert not [n for n in imported for p in _MAPPER_FORBIDDEN if _under(n, p)]


def test_global_tracer_provider_is_never_set() -> None:
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            used = (
                (isinstance(node, ast.Attribute) and node.attr == "set_tracer_provider")
                or (isinstance(node, ast.Name) and node.id == "set_tracer_provider")
                or (
                    isinstance(node, ast.ImportFrom)
                    and any(alias.name == "set_tracer_provider" for alias in node.names)
                )
            )
            assert not used, path


def test_opentelemetry_is_only_imported_by_the_observability_package() -> None:
    for path in SRC.rglob("*.py"):
        if OBSERVABILITY in path.parents:
            continue
        assert not any(_under(n, "opentelemetry") for n in _imports(path)), path


def test_agents_sdk_tracing_stays_disabled() -> None:
    source = (SRC / "agents" / "sdk_runtime.py").read_text(encoding="utf-8")
    assert "tracing_disabled=True" in source
