import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _single(pattern: str, text: str) -> str:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    assert len(matches) == 1, f"expected exactly one match for {pattern!r}"
    return str(matches[0])


def test_phoenix_version_is_pinned_once_and_identically_in_both_task_runners() -> None:
    tasks = (ROOT / "tasks.ps1").read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    ps_version = _single(r"^\$PhoenixVersion = '([^']+)'$", tasks)
    make_version = _single(r"^PHOENIX_VERSION := (\S+)$", makefile)

    assert re.fullmatch(r"\d+\.\d+\.\d+", ps_version)
    assert ps_version == make_version
    assert '"arize-phoenix==$PhoenixVersion"' in tasks
    assert '"arize-phoenix==$(PHOENIX_VERSION)"' in makefile


def test_phoenix_is_not_a_project_dependency() -> None:
    for name in ("pyproject.toml", "uv.lock"):
        text = (ROOT / name).read_text(encoding="utf-8").lower()
        assert "arize-phoenix" not in text
        assert 'name = "openinference' not in text
