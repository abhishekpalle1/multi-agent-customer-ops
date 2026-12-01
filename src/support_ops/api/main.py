"""FastAPI application factory.

``create_app()`` composes nothing by default: authenticated endpoints fail closed (401) and
operation endpoints return 503 until a runtime factory is supplied. The deployable
``app`` below passes ``production_runtime``, which composes the customer-operation runtime
from configuration (without network calls, migrations, or seeding) and owns the optional
tracing lifecycle. Tests pass their own factory, so they never compose against
``DATABASE_URL`` or Gemini.
"""

from collections.abc import AsyncIterator
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext

from fastapi import FastAPI

from support_ops.api.composition import ApiRuntime, RuntimeFactory, production_runtime
from support_ops.api.errors import (
    RequestBodyLimitMiddleware,
    SafeErrorMiddleware,
    SecurityHeadersMiddleware,
    install_error_handlers,
)
from support_ops.api.routes.approvals import router as approvals_router
from support_ops.api.routes.cases import router as cases_router
from support_ops.api.routes.chat import router as chat_router
from support_ops.api.routes.health import router as health_router
from support_ops.api.routes.ui import router as ui_router
from support_ops.api.routes.ui import static_files
from support_ops.db.session import dispose_engine


def create_app(*, runtime_factory: RuntimeFactory | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        scope: AbstractContextManager[ApiRuntime | None] = (
            runtime_factory() if runtime_factory is not None else nullcontext(None)
        )
        try:
            with scope as runtime:
                app.state.api_runtime = runtime
                try:
                    yield
                finally:
                    # Owned async clients close on the serving loop, before tracing and the
                    # engine shut down.
                    if runtime is not None:
                        await runtime.aclose()
        finally:
            app.state.api_runtime = None
            dispose_engine()

    app = FastAPI(title="Multi-Agent Customer Operations", version="0.1.0", lifespan=lifespan)
    install_error_handlers(app)
    # add_middleware wraps outward: security headers > safe errors > body limit > routes.
    app.add_middleware(RequestBodyLimitMiddleware)
    app.add_middleware(SafeErrorMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    app.include_router(health_router)
    app.include_router(approvals_router)
    app.include_router(chat_router)
    app.include_router(cases_router)
    app.include_router(ui_router)
    app.mount("/static", static_files(), name="static")
    return app


app = create_app(runtime_factory=production_runtime)
