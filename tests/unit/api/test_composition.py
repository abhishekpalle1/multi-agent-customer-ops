"""Production composition: fail-safe on incomplete config, no network, no shared run state."""

import asyncio
import logging
from contextlib import nullcontext
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from support_ops.agents.orchestrator import CustomerOperationOrchestrator
from support_ops.api import composition
from support_ops.api.composition import (
    ApiRuntime,
    CompositionError,
    OperationGate,
    build_clock,
    build_production_runtime,
)
from support_ops.api.errors import ApiError
from support_ops.api.main import create_app
from support_ops.config import Settings
from support_ops.services.clock import AnchoredClock, SystemClock
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR

SECRET_KEY = "sentinel-gemini-key-value"


def _settings(**values: object) -> Settings:
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def test_incomplete_configuration_composes_a_fail_closed_runtime(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_engine() -> None:
        raise AssertionError("the database engine must not be created")

    monkeypatch.setattr(composition, "get_engine", no_engine)
    with caplog.at_level(logging.ERROR):
        runtime = build_production_runtime(_settings(gemini_api_key=SECRET_KEY))

    assert runtime.operations is None
    assert runtime.cases is None
    assert runtime.authenticator is None
    assert runtime.ready is False
    assert SECRET_KEY not in caplog.text


def test_complete_configuration_composes_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engines: list[object] = []

    def fake_engine() -> object:
        engine = object()
        engines.append(engine)
        return engine

    monkeypatch.setattr(composition, "get_engine", fake_engine)
    settings = _settings(
        database_url="postgresql://user:pw@db.example.test:5432/app",
        agent_model="configured-agent-model",
        embedding_model="configured-embedding-model",
        gemini_api_key=SECRET_KEY,
        api_max_concurrent_operations=2,
        api_operation_timeout_seconds=12,
    )

    runtime = build_production_runtime(settings)

    assert isinstance(runtime.operations, CustomerOperationOrchestrator)
    assert runtime.operations.agent_model == "configured-agent-model"
    assert runtime.ready is True
    assert runtime.operation_timeout_seconds == 12
    assert len(engines) == 1
    assert SECRET_KEY not in repr(runtime)
    # One client serves chat and embeddings, and the runtime owns closing it.
    assert len(runtime.closers) == 1
    asyncio.run(runtime.aclose())


def test_failed_composition_still_hands_its_created_client_to_the_runtime_for_closing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(composition, "get_engine", lambda: object())
    runtime = build_production_runtime(
        _settings(
            database_url="postgresql://user:pw@db.example.test:5432/app",
            agent_model="configured-agent-model",
            gemini_api_key=SECRET_KEY,
        )
    )

    # EMBEDDING_MODEL is missing, so composition failed after the client was created.
    assert runtime.ready is False
    (close,) = runtime.closers
    client = close.__self__  # type: ignore[attr-defined]
    assert not client.is_closed()
    asyncio.run(runtime.aclose())
    assert client.is_closed()


def test_runtime_closes_every_owned_resource_last_registered_first() -> None:
    order: list[str] = []

    def closer(name: str, *, fail: bool = False) -> composition.Closer:
        async def close() -> None:
            order.append(name)
            if fail:
                raise RuntimeError(name)

        return close

    runtime = ApiRuntime(
        authenticator=None,
        operations=None,
        cases=None,
        closers=(closer("first"), closer("second", fail=True), closer("third")),
    )

    with pytest.raises(RuntimeError, match="second"):
        asyncio.run(runtime.aclose())

    assert order == ["third", "second", "first"]


def test_app_lifespan_awaits_runtime_close_once_on_the_serving_loop() -> None:
    closed: list[bool] = []

    async def close() -> None:
        closed.append(asyncio.get_running_loop().is_running())
        await asyncio.sleep(0)

    runtime = ApiRuntime(authenticator=None, operations=None, cases=None, closers=(close,))
    app = create_app(runtime_factory=lambda: nullcontext(runtime))

    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert closed == []

    assert closed == [True]


def test_app_lifespan_closes_the_runtime_when_the_app_exits_through_an_exception() -> None:
    closed: list[str] = []

    async def close() -> None:
        closed.append("closed")

    runtime = ApiRuntime(authenticator=None, operations=None, cases=None, closers=(close,))
    app = create_app(runtime_factory=lambda: nullcontext(runtime))

    with pytest.raises(RuntimeError, match="shutdown requested"), TestClient(app):
        raise RuntimeError("shutdown requested")

    assert closed == ["closed"]


def test_invalid_demo_auth_configuration_disables_authentication(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR):
        runtime = build_production_runtime(
            _settings(demo_auth_enabled=True, demo_auth_tokens=f"CUST-10:{'t' * 8}")
        )

    assert runtime.authenticator is None
    assert "t" * 8 not in caplog.text


def test_clock_defaults_to_system_time() -> None:
    assert isinstance(build_clock(_settings()), SystemClock)


def test_demo_scenario_clock_is_anchored_and_advances() -> None:
    clock = build_clock(_settings(demo_scenario_clock=True))

    assert isinstance(clock, AnchoredClock)
    first = clock.now()
    assert SCENARIO_ANCHOR <= first < SCENARIO_ANCHOR + timedelta(minutes=1)
    assert clock.now() >= first


def test_demo_scenario_clock_is_refused_outside_development_and_test() -> None:
    with pytest.raises(CompositionError):
        build_clock(_settings(app_env="production", demo_scenario_clock=True))


def test_operation_gate_counts_and_releases() -> None:
    gate = OperationGate(1)
    with gate.slot():
        assert gate.active == 1
        with pytest.raises(ApiError), gate.slot():
            pass
    assert gate.active == 0
