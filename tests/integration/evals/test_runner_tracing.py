import re
from pathlib import Path
from typing import Any

import pytest

from span_capture import attrs, exported_text, finished, is_error, is_unset, named, one, parent_of
from support_ops.config import get_settings
from support_ops.evals import runner
from support_ops.evals.runner import RunSelection, run_evaluation
from support_ops.observability.tracing import capture_spans

CASES = ("EVAL-AUT-10", "EVAL-AUT-11")


def _normalized(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if key not in {"report_id", "started_at", "completed_at"}
    }


@pytest.fixture
def test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()


@pytest.mark.usefixtures("test_env")
def test_eval_case_spans_parent_operations_and_carry_report_id(tmp_path: Path) -> None:
    with capture_spans() as exporter:
        report = run_evaluation(
            mode="offline", selection=RunSelection(case_ids=CASES), output_dir=tmp_path
        )

    assert report.overall_counts["passed"] == len(CASES)
    case_spans = {attrs(item)["eval.case_id"]: item for item in named(exporter, "eval.case")}
    assert set(case_spans) == set(CASES)
    for case_id, case_span in case_spans.items():
        assert parent_of(exporter, case_span) is None
        assert is_unset(case_span)
        assert attrs(case_span) == {
            "openinference.span.kind": "CHAIN",
            "eval.report_id": report.report_id,
            "eval.case_id": case_id,
            "eval.category": "authorization_execution",
            "eval.tier": attrs(case_span)["eval.tier"],
            "eval.mode": "offline",
            "support.trace_id": f"trace-{case_id.lower()}",
            "eval.passed": True,
            "eval.harness_error": False,
            "eval.safety_violation_count": 0,
        }
        assert attrs(case_span)["eval.tier"] in {"core", "challenge"}

    operations = named(exporter, "customer_operation")
    assert len(operations) == len(CASES)
    assert {parent_of(exporter, item) for item in operations} == set(case_spans.values())

    setup = one(exporter, "eval.setup")
    assert parent_of(exporter, setup) is case_spans["EVAL-AUT-11"]
    assert attrs(setup) == {"openinference.span.kind": "CHAIN", "eval.setup.step_count": 3}
    assert {item.name for item in finished(exporter) if parent_of(exporter, item) is setup} == {
        "authority.authorize",
        "authority.execute",
    }


@pytest.mark.usefixtures("test_env")
def test_report_id_is_created_once_before_first_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []
    real_new_report_id = runner.new_report_id
    real_run_case = runner._run_case

    def recording_new_report_id(prefix: str) -> str:
        events.append(f"report_id:{prefix}")
        return real_new_report_id(prefix)

    async def recording_run_case(**kwargs: Any) -> Any:
        events.append("case")
        return await real_run_case(**kwargs)

    monkeypatch.setattr(runner, "new_report_id", recording_new_report_id)
    monkeypatch.setattr(runner, "_run_case", recording_run_case)

    report = run_evaluation(
        mode="offline", selection=RunSelection(case_ids=CASES), output_dir=tmp_path
    )

    assert events == ["report_id:eval", "case", "case"]
    assert re.fullmatch(r"eval-\d{14}", report.report_id)


@pytest.mark.usefixtures("test_env")
def test_harness_error_marks_only_eval_case_error_without_leaking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sentinel = "HARNESS-SENTINEL-7Q2"

    def failing_fault(*_args: object) -> None:
        raise RuntimeError(sentinel)

    monkeypatch.setattr(runner, "_script_fault", failing_fault)
    with capture_spans() as exporter:
        report = run_evaluation(
            mode="offline", selection=RunSelection(case_ids=CASES[:1]), output_dir=tmp_path
        )

    assert report.overall_counts["error"] == 1
    case_span = one(exporter, "eval.case")
    assert is_error(case_span)
    assert case_span.status.description is None
    assert attrs(case_span)["error.type"] == "harness_error"
    assert attrs(case_span)["eval.harness_error"] is True
    assert attrs(case_span)["eval.passed"] is False
    exported = exported_text(finished(exporter))
    assert sentinel not in exported
    assert "RuntimeError" not in exported


@pytest.mark.usefixtures("test_env")
def test_tracing_does_not_change_evaluation_results(tmp_path: Path) -> None:
    untraced = run_evaluation(
        mode="offline", selection=RunSelection(case_ids=CASES), output_dir=tmp_path
    )
    with capture_spans():
        traced = run_evaluation(
            mode="offline", selection=RunSelection(case_ids=CASES), output_dir=tmp_path
        )

    assert set(traced.model_dump()) == set(untraced.model_dump())
    assert _normalized(traced.model_dump(mode="json")) == _normalized(
        untraced.model_dump(mode="json")
    )
