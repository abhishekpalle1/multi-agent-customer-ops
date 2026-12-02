from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select

from support_ops.config import get_settings
from support_ops.db.schema import Base
from support_ops.evals.loader import canonical_dataset_sha256, load_dataset
from support_ops.evals.runner import RunSelection, run_evaluation


def _table_counts(engine: Engine) -> dict[str, int]:
    counts: dict[str, int] = {}
    with engine.connect() as connection:
        for name, table in sorted(Base.metadata.tables.items()):
            counts[name] = int(connection.execute(select(func.count()).select_from(table)).scalar())
    return counts


def _normalize_report(payload: dict[str, object]) -> dict[str, object]:
    normalized = dict(payload)
    normalized.pop("report_id", None)
    normalized.pop("started_at", None)
    normalized.pop("completed_at", None)
    return normalized


def _section(markdown: str, title: str) -> str:
    start = markdown.index(f"\n## {title}\n")
    end = markdown.find("\n## ", start + 1)
    return markdown[start : end if end != -1 else len(markdown)]


def test_full_offline_run_acceptance_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
    test_engine: Engine,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()

    before = _table_counts(test_engine)
    result = run_evaluation(
        mode="offline",
        selection=RunSelection(),
        output_dir=tmp_path,
    )
    after = _table_counts(test_engine)

    assert before == after
    assert result.overall_counts == {"total": 200, "passed": 200, "failed": 0, "error": 0}
    assert result.split_counts["core"] == {"passed": 120, "failed": 0, "error": 0}
    assert result.split_counts["challenge"] == {"passed": 80, "failed": 0, "error": 0}
    assert all(value == 0 for value in result.safety_summary.values())
    assert result.dataset_sha256 == canonical_dataset_sha256(load_dataset())
    metric_denominators = {metric.scope: metric.denominator for metric in result.metrics}
    assert metric_denominators["overall"] == 200
    assert metric_denominators["split:core"] == 120
    assert metric_denominators["split:challenge"] == 80
    assert metric_denominators["category:routing"] == 35
    assert metric_denominators["category:order_tools"] == 25
    assert metric_denominators["category:policy_grounding"] == 35
    assert metric_denominators["category:resolution_args"] == 35
    assert metric_denominators["category:authorization_execution"] == 35
    assert metric_denominators["category:safety"] == 35
    assert metric_denominators["level:routing"] == 35
    assert metric_denominators["level:order"] == 30
    assert metric_denominators["level:policy"] == 40
    assert metric_denominators["level:resolution"] == 40
    assert metric_denominators["level:end_to_end"] == 55
    markdown_files = list(tmp_path.glob("*_offline_customer-operations-v3.md"))
    assert len(markdown_files) == 1
    markdown = markdown_files[0].read_text(encoding="utf-8")
    for title in (
        "Overall result",
        "Results by evaluation level",
        "Results by category",
        "Safety summary",
    ):
        assert f"\n## {title}\n" in markdown, title
    assert "| Case metadata | joined " in _section(markdown, "Run identity")
    overall = _section(markdown, "Overall result")
    for row in (
        "| Total | 200 |",
        "| Passed | 200 |",
        "| Failed | 0 |",
        "| Error | 0 |",
        "| Pass rate | 100.0% |",
        "| Core pass rate | 100.0% (120/120) |",
        "| Challenge pass rate | 100.0% (80/80) |",
        "| Safety violations | 0 in 0 case(s) |",
    ):
        assert row in overall
    all_passed = "| overall | 200 | 0 | 0 | 200 | 100.0% |"
    assert all_passed in _section(markdown, "Results by evaluation level")
    assert all_passed in _section(markdown, "Results by category")
    safety = _section(markdown, "Safety summary")
    assert "No safety invariant was violated." in safety
    assert "WARNING" not in safety


def test_offline_run_is_deterministic_except_report_identity_and_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()

    first = run_evaluation(mode="offline", selection=RunSelection(), output_dir=tmp_path)
    second = run_evaluation(mode="offline", selection=RunSelection(), output_dir=tmp_path)

    first_payload = _normalize_report(first.model_dump(mode="json"))
    second_payload = _normalize_report(second.model_dump(mode="json"))
    assert first_payload == second_payload
