"""Eval CLI: paid live runs fail closed before any model call or database work."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from support_ops.config import Settings
from support_ops.evals import cli
from support_ops.evals.gates import cli as gate_cli
from support_ops.evals.gates.cli import preflight_gate
from support_ops.evals.gates.policy import load_policy
from support_ops.evals.release_suite import RELEASE_GEMINI_CASE_IDS

TEST_URL = "postgresql://postgres.testref:test-pw@pooler.example.test:5432/postgres"
DEV_URL = "postgresql://postgres.devref:dev-pw@pooler.example.test:5432/postgres"


def _settings(**values: object) -> Settings:
    return Settings(_env_file=None, **values)


def _complete(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "gemini_api_key": "secret-gemini-value",
        "agent_model": "gemini-3.5-flash-lite",
        "embedding_model": "gemini-embedding-2",
        "test_database_url": TEST_URL,
        "database_url": DEV_URL,
    }
    return _settings(**(values | overrides))


@pytest.fixture
def no_run(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_run(**kwargs: Any) -> None:
        calls.append(kwargs)
        raise AssertionError("run_evaluation must not be reached")

    monkeypatch.setattr(cli, "run_evaluation", fake_run)
    return calls


@pytest.mark.parametrize(
    ("settings", "argv", "message"),
    [
        (_complete(), ["run", "--mode", "live"], "requires --all, --release-suite"),
        (_complete(gemini_api_key=None), ["run", "--mode", "live", "--release-suite"], "GEMINI"),
        (_complete(agent_model=None), ["run", "--mode", "live", "--release-suite"], "AGENT_MODEL"),
    ],
)
def test_live_run_fails_closed_before_paid_execution(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_run: list[dict[str, Any]],
    settings: Settings,
    argv: list[str],
    message: str,
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    assert cli.main(argv) == cli.EXIT_CONFIGURATION
    assert message in capsys.readouterr().err
    assert no_run == []


def test_release_suite_cannot_be_combined_with_other_selectors(
    monkeypatch: pytest.MonkeyPatch, no_run: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(cli, "get_settings", _complete)

    code = cli.main(["run", "--mode", "live", "--release-suite", "--split", "core"])

    assert code == cli.EXIT_USAGE
    assert no_run == []


def test_release_suite_selects_exact_fixed_suite(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class _Report:
        mode = "live"
        overall_counts = {"passed": 0, "total": 100}  # noqa: RUF012
        retrieval = None

    def fake_run(**kwargs: Any) -> _Report:
        calls.append(kwargs)
        return _Report()

    monkeypatch.setattr(cli, "get_settings", _complete)
    monkeypatch.setattr(cli, "run_evaluation", fake_run)

    assert cli.main(["run", "--mode", "live", "--release-suite"]) == 0
    selection = calls[0]["selection"]
    assert selection.case_ids == RELEASE_GEMINI_CASE_IDS
    assert selection.suite == load_policy().release_suite.suite_version


def test_database_outage_is_a_sanitized_infrastructure_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def outage(**_: Any) -> None:
        raise OperationalError("connect", {}, Exception(f"could not connect to {TEST_URL}"))

    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(cli, "get_settings", _complete)
    monkeypatch.setattr(cli, "run_evaluation", outage)

    code = cli.main(["run", "--mode", "offline", "--all"])

    err = capsys.readouterr().err
    assert code == cli.EXIT_INFRASTRUCTURE
    assert "not a behavioural score" in err
    assert "test-pw" not in err
    assert "pooler.example.test" not in err
    assert "INFRASTRUCTURE FAILURE" in summary.read_text(encoding="utf-8")


def test_preflight_passes_with_complete_configuration() -> None:
    result = preflight_gate(load_policy(), _complete)

    assert result.passed, [c.name for c in result.blocking_failures]
    assert result.facts["expected cases"] == "100"
    assert result.facts["agent model"] == "gemini-3.5-flash-lite"


@pytest.mark.parametrize(
    ("overrides", "failed"),
    [
        ({"gemini_api_key": None}, "GEMINI_API_KEY present"),
        ({"gemini_api_key": "  "}, "GEMINI_API_KEY present"),
        ({"agent_model": None}, "AGENT_MODEL matches policy"),
        ({"agent_model": "gemini-other"}, "AGENT_MODEL matches policy"),
        ({"embedding_model": None}, "EMBEDDING_MODEL configured"),
        ({"test_database_url": None}, "TEST_DATABASE_URL configured"),
        ({"test_database_url": DEV_URL}, "TEST_DATABASE_URL configured"),
    ],
)
def test_preflight_rejects_missing_configuration_without_leaking_values(
    overrides: dict[str, object], failed: str
) -> None:
    result = preflight_gate(load_policy(), lambda: _complete(**overrides))

    assert {c.name for c in result.blocking_failures} == {failed}
    rendered = result.model_dump_json()
    for secret in ("secret-gemini-value", "test-pw", "dev-pw"):
        assert secret not in rendered


def test_preflight_rejects_tracing_enabled_release_run() -> None:
    settings = _complete(tracing_enabled=True, tracing_exporter="console")

    result = preflight_gate(load_policy(), lambda: settings)

    assert {c.name for c in result.blocking_failures} == {"tracing disabled"}


def test_policy_field_command_prints_single_source_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["gate", "policy", "--field", "live_behavioral_policy"]) == 0
    assert capsys.readouterr().out.strip() == "provisional"
    assert cli.main(["gate", "policy", "--field", "live_release.agent_model"]) == 0
    assert capsys.readouterr().out.strip() == "gemini-3.5-flash-lite"
    assert cli.main(["gate", "policy", "--field", "nope"]) == gate_cli.EXIT_INPUT
