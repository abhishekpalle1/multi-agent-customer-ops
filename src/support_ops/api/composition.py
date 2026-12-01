"""Explicit API composition: one shared, stateless runtime per process.

What is shared (built once, immutable or internally synchronized): settings, the SQLAlchemy
engine/session factory, the Gemini-backed orchestrator (SDK agents are reusable; per-run
state lives only in the ``OperationRunScope`` created inside ``orchestrator.run``), the tool
registry and services, policy retrieval, the simulated providers, and the demo
authenticator. What is never shared: ``OperationRunScope``, tool contexts, recorders,
sequence counters, run guards, case/action bindings, and ``AuthContext``; each request gets
its own.

Composition never makes network calls. The one Gemini client it creates is owned by the
returned ``ApiRuntime`` and closed by the app lifespan on shutdown. If configuration is
incomplete (no ``DATABASE_URL``,
``AGENT_MODEL``, ``EMBEDDING_MODEL`` or ``GEMINI_API_KEY``) the API still starts: liveness
stays up, readiness reports ``not_ready``, and operation endpoints return a closed 503.
Migrations and seeding are never run here.
"""

import logging
import threading
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AbstractContextManager, AsyncExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Final, Protocol

from fastapi import Request

from support_ops.agents.contracts import CustomerOperationResult
from support_ops.agents.model_provider import (
    build_chat_model,
    build_gemini_client,
    build_policy_embedding_provider,
)
from support_ops.agents.orchestrator import (
    CustomerOperationRequest,
    build_customer_operation_orchestrator,
)
from support_ops.api.demo_auth import (
    DEMO_AUTH_ENVIRONMENTS,
    DemoAuthConfigError,
    DemoTokenAuthenticator,
)
from support_ops.api.errors import ApiError, ApiErrorCode
from support_ops.config import Settings, get_settings
from support_ops.db.session import create_session_factory, get_engine
from support_ops.domain.models import AuthContext
from support_ops.observability.redaction import safe_error_type
from support_ops.observability.tracing import TracingHandle, configure_tracing, shutdown_tracing
from support_ops.providers.fakes import FakeProviders
from support_ops.rag.config import SELECTED_EMBEDDING_DIMENSION
from support_ops.rag.service import PolicyRetrievalService, read_only_snapshot
from support_ops.services.case_query_service import CaseQueryService, CaseSnapshot
from support_ops.services.clock import AnchoredClock, Clock, SystemClock
from support_ops.services.ids import UuidIdGenerator
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR
from support_ops.tools.catalog import build_tool_registry, build_tool_services

logger = logging.getLogger(__name__)

BUSY_RETRY_AFTER_SECONDS: Final = "5"


class OperationRunner(Protocol):
    async def run(self, request: CustomerOperationRequest) -> CustomerOperationResult: ...


class CaseReader(Protocol):
    def get_case(self, auth: AuthContext, case_id: str) -> CaseSnapshot: ...


class CompositionError(RuntimeError):
    """The customer-operation runtime cannot be composed; messages never echo values."""


class OperationGate:
    """Process-local cap on concurrent customer operations (no queueing).

    A full gate rejects immediately with 503 ``server_busy``; it never waits, so a slow
    model cannot pile up requests. This is the integration point for a future distributed
    rate limiter.
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        self._limit = limit
        self._active = 0
        self._lock = threading.Lock()

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    @contextmanager
    def slot(self) -> Iterator[None]:
        with self._lock:
            if self._active >= self._limit:
                raise ApiError(
                    503,
                    ApiErrorCode.SERVER_BUSY,
                    headers={"Retry-After": BUSY_RETRY_AFTER_SECONDS},
                )
            self._active += 1
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1


Closer = Callable[[], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class ApiRuntime:
    authenticator: DemoTokenAuthenticator | None
    operations: OperationRunner | None
    cases: CaseReader | None
    gate: OperationGate = field(default_factory=lambda: OperationGate(4))
    operation_timeout_seconds: float = 300.0
    # Async resources this runtime owns (e.g. the Gemini client); the app lifespan awaits
    # ``aclose`` once on shutdown, on the loop that used them.
    closers: tuple[Closer, ...] = field(default=(), repr=False)

    @property
    def ready(self) -> bool:
        return self.operations is not None and self.cases is not None

    async def aclose(self) -> None:
        """Close every owned resource, last registered first; all run even if one raises."""
        async with AsyncExitStack() as stack:
            for close in self.closers:
                stack.push_async_callback(close)


RuntimeFactory = Callable[[], AbstractContextManager[ApiRuntime]]

_UNCONFIGURED: Final = ApiRuntime(authenticator=None, operations=None, cases=None)


def runtime_from(request: Request) -> ApiRuntime:
    """The app's runtime, or a fail-closed unconfigured runtime when none was composed."""
    runtime = getattr(request.app.state, "api_runtime", None)
    return runtime if isinstance(runtime, ApiRuntime) else _UNCONFIGURED


@contextmanager
def production_runtime() -> Iterator[ApiRuntime]:
    """Lifespan factory for ``support_ops.api.main:app``: optional tracing + composition."""
    settings = get_settings()
    handle = _start_tracing(settings)
    try:
        yield build_production_runtime(settings)
    finally:
        shutdown_tracing(handle)


def build_production_runtime(settings: Settings) -> ApiRuntime:
    authenticator = _authenticator(settings)
    closers: list[Closer] = []
    try:
        operations, cases = _compose(settings, closers)
    except Exception as exc:
        logger.error("Customer-operation runtime unavailable: %s", safe_error_type(exc))
        operations, cases = None, None
    # Registered even when composition failed part-way, so nothing created is left to the
    # garbage collector.
    return ApiRuntime(
        authenticator=authenticator,
        operations=operations,
        cases=cases,
        gate=OperationGate(settings.api_max_concurrent_operations),
        operation_timeout_seconds=settings.api_operation_timeout_seconds,
        closers=tuple(closers),
    )


def build_clock(settings: Settings) -> Clock:
    if not settings.demo_scenario_clock:
        return SystemClock()
    if settings.app_env not in DEMO_AUTH_ENVIRONMENTS:
        raise CompositionError(
            "DEMO_SCENARIO_CLOCK is allowed only when APP_ENV is development or test."
        )
    return AnchoredClock(SCENARIO_ANCHOR)


def _authenticator(settings: Settings) -> DemoTokenAuthenticator | None:
    try:
        return DemoTokenAuthenticator.from_settings(settings)
    except DemoAuthConfigError as exc:
        # The message is a fixed configuration hint and never contains token values.
        logger.error("Demo authentication disabled: %s", exc)
        return None


def _compose(settings: Settings, closers: list[Closer]) -> tuple[OperationRunner, CaseReader]:
    dimension = SELECTED_EMBEDDING_DIMENSION
    if dimension is None:
        raise CompositionError("No policy embedding dimension is selected.")
    if not settings.agent_model:
        raise CompositionError("AGENT_MODEL is not set.")
    # Validate everything that can fail before the engine is created; nothing connects here.
    clock = build_clock(settings)
    settings.sqlalchemy_database_url()
    # One Gemini client serves chat and embeddings for the process; the app lifespan closes
    # it through ``closers`` on the loop that uses it.
    client = build_gemini_client(settings)
    closers.append(client.close)
    embedding_provider = build_policy_embedding_provider(
        settings, dimension=dimension, client=client
    )
    engine = get_engine()
    session_factory = create_session_factory(engine)
    retrieval = PolicyRetrievalService(
        read_only_snapshot(engine), embedding_provider=embedding_provider, clock=clock
    )
    services = build_tool_services(
        session_factory,
        clock=clock,
        ids=UuidIdGenerator(),
        # The Phase 3 provider simulation stands in for external payment/return/shipping
        # systems; it is shared because an external provider is shared, and it is
        # internally synchronized.
        providers=FakeProviders().as_providers(),
        policy_retrieval=retrieval,
    )
    orchestrator = build_customer_operation_orchestrator(
        settings,
        build_tool_registry(),
        services,
        clock=clock,
        chat_model=build_chat_model(settings, client=client),
    )
    return orchestrator, CaseQueryService(session_factory)


def _start_tracing(settings: Settings) -> TracingHandle | None:
    try:
        return configure_tracing(settings)
    except Exception as exc:
        logger.error("Tracing disabled for the API: %s", safe_error_type(exc))
        return None
