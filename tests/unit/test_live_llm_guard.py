"""The ``live_llm`` opt-in guard in ``tests/conftest.py`` (no network, DB, or Gemini call).

Each case runs the real conftest in a child pytest over synthetic tests, so nothing here can
reach a model even if the guard were broken.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_SYNTHETIC = """
import pytest

@pytest.mark.live_llm
def test_live():
    pass

def test_ordinary():
    pass
"""


def _run(tmp_path: Path, *, opt_in: str | None, extra_args: tuple[str, ...] = ()) -> dict[str, int]:
    (tmp_path / "conftest.py").write_text(
        (ROOT / "tests" / "conftest.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "test_synthetic.py").write_text(_SYNTHETIC, encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    live_llm: paid\n", "utf-8")
    env = {k: v for k, v in os.environ.items() if k != "RUN_LIVE_LLM"}
    env["GEMINI_API_KEY"] = "dummy-key-not-a-secret"
    if opt_in is not None:
        env["RUN_LIVE_LLM"] = opt_in
    completed = subprocess.run(  # noqa: S603 - fixed interpreter and arguments, synthetic tests
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *extra_args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    summary = completed.stdout.strip().splitlines()[-1]
    return {
        name: int(count)
        for count, name in re.findall(r"(\d+) (passed|skipped|deselected)", summary)
    }


@pytest.mark.parametrize("opt_in", [None, "", "0", "true", "yes", "2"])
def test_live_tests_are_skipped_without_exact_opt_in(tmp_path: Path, opt_in: str | None) -> None:
    # GEMINI_API_KEY is set in every case; it alone never enables live tests.
    assert _run(tmp_path, opt_in=opt_in) == {"passed": 1, "skipped": 1}


def test_opt_in_allows_live_tests(tmp_path: Path) -> None:
    assert _run(tmp_path, opt_in="1") == {"passed": 2}


def test_marker_selection_cannot_bypass_the_guard(tmp_path: Path) -> None:
    assert _run(tmp_path, opt_in=None, extra_args=("-m", "live_llm")) == {
        "skipped": 1,
        "deselected": 1,
    }


def test_opt_in_with_marker_selection_runs_only_live_tests(tmp_path: Path) -> None:
    assert _run(tmp_path, opt_in="1", extra_args=("-m", "live_llm")) == {
        "passed": 1,
        "deselected": 1,
    }
