"""Async provider-client ownership: created, closed (awaited), exactly once, on its own loop.

Fakes stand in for the Gemini client, so nothing here touches the network. The defect these
guard against: an unclosed ``AsyncOpenAI`` left to its finalizer, which schedules ``aclose()``
on whichever loop is running at garbage-collection time, after the client's own loop closed.
"""

import ast
import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai import AsyncOpenAI

from support_ops.agents import model_provider
from support_ops.agents.model_provider import ProviderConfigError, open_chat_model
from support_ops.agents.orchestrator import (
    CustomerOperationOrchestrator,
    open_customer_operation_orchestrator,
)
from support_ops.config import Settings
from support_ops.rag import cli
from support_ops.rag.errors import PolicyRetrievalError
from support_ops.services.clock import FixedClock
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolServices

SRC = Path(__file__).resolve().parents[3] / "src" / "support_ops"


class FakeClient:
    """Records how it was closed; mirrors ``AsyncOpenAI.close`` being a coroutine."""

    base_url = "https://fake.invalid/v1/"

    def __init__(self) -> None:
        self.close_calls = 0
        self.finished = False
        self.loop: asyncio.AbstractEventLoop | None = None
        self.loop_running_at_close = False

    async def close(self) -> None:
        self.close_calls += 1
        self.loop = asyncio.get_running_loop()
        self.loop_running_at_close = self.loop.is_running()
        await asyncio.sleep(0)
        self.finished = True


def _settings(**values: object) -> Settings:
    base: dict[str, object] = {
        "gemini_api_key": "test-key",
        "agent_model": "fake-agent-model",
        "gemini_openai_base_url": "https://fake.invalid/v1/",
    }
    return Settings(_env_file=None, **{**base, **values})  # type: ignore[arg-type]


def _install(
    monkeypatch: pytest.MonkeyPatch, factory: Callable[[], FakeClient] = FakeClient
) -> list[FakeClient]:
    """Every client the provider module builds is a fresh fake, returned in creation order."""
    created: list[FakeClient] = []

    def build(_settings: Settings) -> AsyncOpenAI:
        client = factory()
        created.append(client)
        return cast(AsyncOpenAI, client)

    monkeypatch.setattr(model_provider, "build_gemini_client", build)
    return created


def _open_orchestrator() -> Any:
    return open_customer_operation_orchestrator(
        _settings(),
        build_tool_registry(),
        cast(ToolServices, SimpleNamespace()),
        clock=FixedClock(datetime(2026, 11, 1, tzinfo=UTC)),
    )


@pytest.mark.asyncio
async def test_owned_client_is_closed_and_awaited_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)

    async with open_chat_model(_settings()) as model:
        assert model.model == "fake-agent-model"
        assert created[0].close_calls == 0

    assert len(created) == 1
    assert created[0].close_calls == 1
    assert created[0].finished is True


@pytest.mark.asyncio
async def test_owned_client_is_closed_after_an_unexpected_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)

    with pytest.raises(RuntimeError, match="boom"):
        async with open_chat_model(_settings()):
            raise RuntimeError("boom")

    assert created[0].close_calls == 1
    assert created[0].finished is True


@pytest.mark.asyncio
async def test_owned_client_is_closed_when_the_chat_model_cannot_be_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)

    with pytest.raises(ProviderConfigError, match="AGENT_MODEL"):
        async with open_chat_model(_settings(agent_model=None)):
            raise AssertionError("the scope must not be entered")

    assert created[0].close_calls == 1


@pytest.mark.asyncio
async def test_owned_client_is_closed_after_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    entered = asyncio.Event()

    async def body() -> None:
        async with open_chat_model(_settings()):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(body())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert created[0].close_calls == 1
    assert created[0].finished is True


@pytest.mark.asyncio
async def test_owned_client_is_closed_after_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    created = _install(monkeypatch)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01), open_chat_model(_settings()):
            await asyncio.Event().wait()

    assert created[0].close_calls == 1
    assert created[0].finished is True


@pytest.mark.asyncio
async def test_an_injected_client_stays_owned_by_its_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    injected = FakeClient()

    async with open_chat_model(_settings(), client=cast(AsyncOpenAI, injected)) as model:
        assert model._client is injected

    assert created == []
    assert injected.close_calls == 0
    await injected.close()
    assert injected.close_calls == 1


@pytest.mark.asyncio
async def test_a_real_async_client_is_closed_by_its_owner() -> None:
    async with open_chat_model(_settings()) as model:
        client = model._client
        assert not client.is_closed()

    assert client.is_closed()


@pytest.mark.asyncio
async def test_orchestrator_scope_owns_and_closes_its_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)

    async with _open_orchestrator() as orchestrator:
        assert isinstance(orchestrator, CustomerOperationOrchestrator)
        assert orchestrator.agent_model == "fake-agent-model"
        assert created[0].close_calls == 0

    assert len(created) == 1
    assert created[0].close_calls == 1
    assert created[0].finished is True


def test_sequential_cases_each_close_their_own_client_before_their_loop_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shape of the live harness: one ``asyncio.run`` per case, one client per case."""
    created = _install(monkeypatch)
    unhandled: list[dict[str, Any]] = []

    async def case() -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
        async with _open_orchestrator():
            assert created[-1].close_calls == 0
        # Closed inside the case coroutine, with no cleanup task left for the loop to drop.
        assert created[-1].close_calls == 1
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return loop

    loops = [asyncio.run(case()) for _ in range(3)]

    assert len(created) == 3
    assert len({id(client) for client in created}) == 3
    for client, loop in zip(created, loops, strict=True):
        assert client.close_calls == 1
        assert client.finished is True
        assert client.loop_running_at_close is True
        assert client.loop is loop
        assert loop.is_closed()
    assert unhandled == []


def test_unowned_provider_builders_are_not_called_from_production_paths() -> None:
    """Only the owners of a client lifecycle may build one: the provider module and the API
    composition (closed by the app lifespan). The one-shot policy CLI goes through the
    provider module's scopes."""
    allowed = {
        Path("agents/model_provider.py"),
        Path("api/composition.py"),
    }
    guarded = {"build_gemini_client", "build_chat_model", "build_policy_embedding_provider"}
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        relative = path.relative_to(SRC)
        if relative in allowed:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name in guarded:
                    offenders.append(f"{relative.as_posix()}:{node.lineno}")
    assert offenders == []


class FakeEmbeddingClient(FakeClient):
    """Adds the slice of ``AsyncOpenAI.embeddings`` that ``create_embeddings`` calls."""

    def __init__(self) -> None:
        super().__init__()
        self.embeddings = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs: Any) -> Any:
        assert self.close_calls == 0
        count = len(kwargs["input"])
        # Out of order on purpose: results must be returned in input order.
        data = [SimpleNamespace(index=i, embedding=[float(i)]) for i in reversed(range(count))]
        return SimpleNamespace(data=data)


def _embedding_settings() -> Settings:
    return _settings(embedding_model="fake-embedding-model")


@pytest.mark.asyncio
async def test_open_gemini_client_closes_once_after_success_failure_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)

    async with model_provider.open_gemini_client(_settings()) as client:
        assert client is created[0]
        assert created[0].close_calls == 0
    with pytest.raises(RuntimeError, match="boom"):
        async with model_provider.open_gemini_client(_settings()):
            raise RuntimeError("boom")
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01), model_provider.open_gemini_client(_settings()):
            await asyncio.Event().wait()

    assert len(created) == 3
    assert [client.close_calls for client in created] == [1, 1, 1]
    assert all(client.finished for client in created)


@pytest.mark.asyncio
async def test_open_gemini_client_without_a_key_raises_before_the_scope() -> None:
    with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY"):
        async with model_provider.open_gemini_client(_settings(gemini_api_key=None)):
            raise AssertionError("the scope must not be entered")


@pytest.mark.asyncio
async def test_policy_embedding_providers_share_one_client_closed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)

    async with model_provider.open_policy_embedding_providers(
        _embedding_settings(), dimensions=[256, 768]
    ) as providers:
        assert [p.dimension for p in providers] == [256, 768]
        assert created[0].close_calls == 0

    assert len(created) == 1
    assert created[0].close_calls == 1
    assert created[0].finished is True


@pytest.mark.asyncio
async def test_policy_embedding_providers_without_a_model_create_no_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)

    with pytest.raises(ProviderConfigError, match="EMBEDDING_MODEL"):
        async with model_provider.open_policy_embedding_providers(
            _settings(embedding_model=None), dimensions=[768]
        ):
            raise AssertionError("the scope must not be entered")

    assert created == []


@pytest.mark.asyncio
async def test_create_embeddings_closes_the_client_it_owns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch, FakeEmbeddingClient)

    vectors = await model_provider.create_embeddings(_embedding_settings(), ["a", "b", "c"])

    assert vectors == [[0.0], [1.0], [2.0]]
    assert len(created) == 1
    assert created[0].close_calls == 1
    assert created[0].finished is True


@pytest.mark.asyncio
async def test_create_embeddings_leaves_an_injected_client_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    injected = FakeEmbeddingClient()

    vectors = await model_provider.create_embeddings(
        _embedding_settings(), ["a"], client=cast(AsyncOpenAI, injected)
    )

    assert vectors == [[0.0]]
    assert created == []
    assert injected.close_calls == 0


@pytest.mark.asyncio
async def test_cli_fake_provider_creates_no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    created = _install(monkeypatch)

    async with cli.open_provider(cli.EmbeddingChoice.FAKE, None, _settings()) as provider:
        assert provider.dimension > 0

    assert created == []


@pytest.mark.asyncio
async def test_cli_gemini_provider_closes_its_client_after_use_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    settings = _embedding_settings()

    async with cli.open_provider(cli.EmbeddingChoice.GEMINI, 768, settings) as provider:
        assert provider.dimension == 768
        assert created[0].close_calls == 0
    with pytest.raises(RuntimeError, match="boom"):
        async with cli.open_provider(cli.EmbeddingChoice.GEMINI, 768, settings):
            raise RuntimeError("boom")

    assert [client.close_calls for client in created] == [1, 1]


@pytest.mark.asyncio
async def test_cli_gemini_provider_without_a_dimension_creates_no_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    monkeypatch.setattr(cli, "SELECTED_EMBEDDING_DIMENSION", None)

    with pytest.raises(PolicyRetrievalError, match="dimension"):
        async with cli.open_provider(cli.EmbeddingChoice.GEMINI, None, _embedding_settings()):
            raise AssertionError("the scope must not be entered")

    assert created == []


def test_cli_probe_closes_its_client_before_its_loop_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    seen: list[object] = []

    async def fake_probe(client: object, model: str, dimensions: object) -> str:
        seen.append(client)
        assert model == "fake-embedding-model"
        assert created[0].close_calls == 0
        return "report"

    monkeypatch.setattr(cli, "probe_embedding_contract", fake_probe)

    report = asyncio.run(cli._probe_contract(_embedding_settings(), "fake-embedding-model"))

    assert report == "report"
    assert seen == created
    assert created[0].close_calls == 1
    assert created[0].finished is True
    assert created[0].loop_running_at_close is True
    assert created[0].loop is not None
    assert created[0].loop.is_closed()


def test_cli_ingest_closes_its_client_when_ingestion_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    nothing: Any = None

    async def failing_ingest(engine: object, corpus: object, provider: object) -> None:
        assert created[0].close_calls == 0
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "ingest_corpus", failing_ingest)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(
            cli._ingest_corpus(
                nothing, nothing, cli.EmbeddingChoice.GEMINI, 768, _embedding_settings()
            )
        )

    assert len(created) == 1
    assert created[0].close_calls == 1
    assert created[0].finished is True


def test_cli_retrieve_closes_its_client_and_skips_it_for_lexical_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    nothing: Any = None
    providers: list[object] = []

    class FakeService:
        def __init__(self, source: object, *, embedding_provider: object) -> None:
            providers.append(embedding_provider)

        async def retrieve(self, query: object) -> str:
            return "result"

    monkeypatch.setattr(cli, "PolicyRetrievalService", FakeService)
    monkeypatch.setattr(cli, "read_only_snapshot", lambda engine: nothing)
    settings = _embedding_settings()

    owned = asyncio.run(
        cli._retrieve_evidence(nothing, nothing, cli.EmbeddingChoice.GEMINI, 768, settings)
    )
    lexical = asyncio.run(cli._retrieve_evidence(nothing, nothing, None, None, settings))

    assert (owned, lexical) == ("result", "result")
    assert len(created) == 1
    assert created[0].close_calls == 1
    assert providers[1] is None


def test_cli_benchmark_candidates_share_one_client_closed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install(monkeypatch)
    nothing: Any = None
    settings = _embedding_settings()

    async def fake_run(*args: Any) -> str:
        assert created[0].close_calls == 0
        return "report"

    monkeypatch.setattr(cli, "run_benchmark", fake_run)

    report, dimensions = asyncio.run(
        cli._benchmark_report(
            nothing,
            nothing,
            nothing,
            "sha",
            lambda: model_provider.open_policy_embedding_providers(
                settings, dimensions=[256, 512, 768]
            ),
            cli.LIVE_GATE,
        )
    )

    assert report == "report"
    assert dimensions == [256, 512, 768]
    assert len(created) == 1
    assert created[0].close_calls == 1
    assert created[0].finished is True
