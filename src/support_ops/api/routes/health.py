"""Operational health endpoints.

- ``/health`` (Phase 0, unchanged): app, PostgreSQL connectivity, pgvector availability.
- ``/health/live``: the process is serving requests; no dependency is checked.
- ``/health/ready``: database + pgvector reachable and the customer-operation runtime
  composed from configuration. It never calls Gemini or any paid provider and never
  reports configuration values or driver messages.
"""

import logging
from dataclasses import dataclass
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import BaseModel
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from support_ops.api.composition import runtime_from
from support_ops.config import DatabaseConfigError
from support_ops.db.session import get_engine

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

CheckStatus = Literal["ok", "error", "missing", "unknown"]


class HealthChecks(BaseModel):
    app: CheckStatus
    database: CheckStatus
    pgvector: CheckStatus


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    checks: HealthChecks
    pgvector_version: str | None = None


class LivenessResponse(BaseModel):
    status: Literal["ok"]


class ReadinessChecks(BaseModel):
    database: CheckStatus
    pgvector: CheckStatus
    operations: Literal["ok", "unavailable"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: ReadinessChecks


@dataclass(frozen=True, slots=True)
class _Probe:
    database: CheckStatus
    pgvector: CheckStatus
    pgvector_version: str | None = None


def _probe(engine: Engine) -> _Probe:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            pgvector_version = connection.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        # Driver messages can contain the database host, so only the exception type is logged.
        logger.error("Health check database query failed: %s", type(exc).__name__)
        return _Probe(database="error", pgvector="unknown")
    if pgvector_version is None:
        return _Probe(database="ok", pgvector="missing")
    return _Probe(database="ok", pgvector="ok", pgvector_version=str(pgvector_version))


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
)
def health(response: Response, engine: Annotated[Engine, Depends(get_engine)]) -> HealthResponse:
    probe = _probe(engine)
    healthy = probe.database == "ok" and probe.pgvector == "ok"
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if healthy else "error",
        checks=HealthChecks(app="ok", database=probe.database, pgvector=probe.pgvector),
        pgvector_version=probe.pgvector_version,
    )


@router.get("/health/live", response_model=LivenessResponse)
def live() -> LivenessResponse:
    return LivenessResponse(status="ok")


def readiness_engine() -> Engine | None:
    """The application engine, or ``None`` when ``DATABASE_URL`` is missing/invalid, so
    readiness reports ``not_ready`` instead of failing."""
    try:
        return get_engine()
    except DatabaseConfigError as exc:
        logger.error("Readiness: database not configured (%s)", type(exc).__name__)
        return None


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
def ready(
    request: Request,
    response: Response,
    engine: Annotated[Engine | None, Depends(readiness_engine)],
) -> ReadinessResponse:
    probe = _probe(engine) if engine is not None else _Probe(database="error", pgvector="unknown")
    operations_ok = runtime_from(request).ready
    is_ready = probe.database == "ok" and probe.pgvector == "ok" and operations_ok
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        checks=ReadinessChecks(
            database=probe.database,
            pgvector=probe.pgvector,
            operations="ok" if operations_ok else "unavailable",
        ),
    )
