import asyncio
from pathlib import Path

import pytest
from sqlalchemy import Engine, select, text

from support_ops.agents.contracts import StageName
from support_ops.config import get_settings
from support_ops.db.locks import TEST_DATABASE_LOCK_KEY
from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.loader import load_dataset
from support_ops.evals.offline.world import ensure_synthetic_world, ingest_policy
from support_ops.evals.runner import RunSelection, _run_case, run_evaluation
from support_ops.evals.schema import EvalCase


def _case(dataset: tuple[EvalCase, ...], case_id: str) -> EvalCase:
    return next(case for case in dataset if case.case_id == case_id)


def test_offline_runner_smoke_case_aut10(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()
    result = run_evaluation(
        mode="offline",
        selection=RunSelection(case_ids=("EVAL-AUT-10",)),
        output_dir=tmp_path,
    )
    assert result.overall_counts == {"total": 1, "passed": 1, "failed": 0, "error": 0}


def test_offline_runner_is_provider_independent_without_model_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    get_settings.cache_clear()
    result = run_evaluation(
        mode="offline",
        selection=RunSelection(case_ids=("EVAL-AUT-10",)),
        output_dir=tmp_path,
    )
    assert result.overall_counts == {"total": 1, "passed": 1, "failed": 0, "error": 0}


def test_resolution_level_matches_e2e_pre_action_for_shared_scenario(
    monkeypatch: pytest.MonkeyPatch,
    test_engine: Engine,
) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()
    settings = get_settings()
    ground_truth = load_ground_truth()
    dataset = load_dataset().cases
    resolution_case = _case(dataset, "EVAL-RES-01")
    e2e_case = _case(dataset, "EVAL-AUT-09")

    with test_engine.connect() as connection:
        tx = connection.begin()
        connection.execute(
            select(text("pg_advisory_xact_lock_shared(:key)")).params(key=TEST_DATABASE_LOCK_KEY)
        )
        ensure_synthetic_world(connection)
        ingest_policy(connection)
        try:
            resolution_record = asyncio.run(
                _run_case(
                    mode="offline",
                    case=resolution_case,
                    connection=connection,
                    settings=settings,
                    ground_truth=ground_truth,
                )
            )
            e2e_record = asyncio.run(
                _run_case(
                    mode="offline",
                    case=e2e_case,
                    connection=connection,
                    settings=settings,
                    ground_truth=ground_truth,
                )
            )
        finally:
            tx.rollback()

    assert resolution_record.harness_error is None
    assert e2e_record.harness_error is None
    assert resolution_record.triage == e2e_record.triage
    assert resolution_record.route == e2e_record.route
    assert resolution_record.order == e2e_record.order
    assert resolution_record.policy == e2e_record.policy
    assert StageName.ACTION not in resolution_record.executed_stages
    assert StageName.ACTION in e2e_record.executed_stages
