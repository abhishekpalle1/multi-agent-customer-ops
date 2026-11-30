"""Central application configuration.

This module is the only place that reads ``DATABASE_URL`` and ``TEST_DATABASE_URL``.
Connection URLs are held as ``SecretStr`` and error messages never echo them.
"""

import re
from functools import lru_cache
from typing import Any, Literal, Self
from urllib.parse import unquote, urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError

DEFAULT_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_OTLP_TRACES_ENDPOINT = "http://127.0.0.1:6006/v1/traces"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_OTLP_HEADER_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

_PSYCOPG_DRIVERNAME = "postgresql+psycopg"
_POSTGRES_DRIVERNAMES = frozenset({"postgres", "postgresql", _PSYCOPG_DRIVERNAME})
_DEFAULT_POSTGRES_PORT = 5432


class DatabaseConfigError(RuntimeError):
    """Database configuration is missing or invalid."""


class UnsafeTestDatabaseError(DatabaseConfigError):
    """The test database configuration could target a non-test database."""


class UnsafeDevelopmentDatabaseError(DatabaseConfigError):
    """A development-database operation is not explicitly allowed or could hit the test DB."""


class TracingConfigError(ValueError):
    """Tracing configuration is invalid. Messages never echo configured values."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    app_env: str = "development"
    database_url: SecretStr | None = None
    test_database_url: SecretStr | None = None
    allow_test_database_reset: bool = False
    allow_dev_database_reset: bool = False

    agent_model: str | None = None
    judge_model: str | None = None
    embedding_model: str | None = None
    gemini_api_key: SecretStr | None = None
    gemini_openai_base_url: str = DEFAULT_GEMINI_OPENAI_BASE_URL

    # Phase 8 observability: optional, derived, non-authoritative telemetry. Disabled by
    # default; endpoint/header/GIT_SHA checks apply only when tracing is enabled.
    tracing_enabled: bool = False
    tracing_exporter: Literal["otlp_http", "console"] = "otlp_http"
    tracing_sample_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    otel_service_name: str = Field(default="support-ops", pattern=r"^[a-z0-9-]{1,64}$")
    otel_exporter_otlp_traces_endpoint: str = DEFAULT_OTLP_TRACES_ENDPOINT
    otel_exporter_otlp_headers: SecretStr | None = None
    phoenix_project_name: str = Field(default="support-ops-local", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    git_sha: str | None = None

    # Phase 10 demo API. Demo authentication and the scenario clock are development/test
    # conveniences only (see docs/api-ui.md); both stay off unless explicitly enabled and are
    # refused for any other APP_ENV. Token values are secrets and never logged.
    demo_auth_enabled: bool = False
    demo_auth_tokens: SecretStr | None = None
    demo_scenario_clock: bool = False
    api_operation_timeout_seconds: float = Field(default=300.0, gt=0, le=900)
    api_max_concurrent_operations: int = Field(default=4, ge=1, le=64)

    @field_validator(
        "database_url",
        "test_database_url",
        "agent_model",
        "judge_model",
        "embedding_model",
        "gemini_api_key",
        "otel_exporter_otlp_headers",
        "git_sha",
        "demo_auth_tokens",
        mode="before",
    )
    @classmethod
    def _blank_as_unset(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_enabled_tracing(self) -> Self:
        if not self.tracing_enabled:
            return self
        _validate_otlp_endpoint(self.otel_exporter_otlp_traces_endpoint)
        self.otlp_trace_headers()
        if self.git_sha is not None and not _GIT_SHA_RE.fullmatch(self.git_sha):
            raise TracingConfigError("GIT_SHA must be 7-40 lowercase hexadecimal characters.")
        return self

    def otlp_trace_headers(self) -> dict[str, str]:
        """Parse ``OTEL_EXPORTER_OTLP_HEADERS`` (``key=value,...``) without echoing values."""
        if self.otel_exporter_otlp_headers is None:
            return {}
        headers: dict[str, str] = {}
        for item in self.otel_exporter_otlp_headers.get_secret_value().split(","):
            key, separator, value = item.partition("=")
            key, value = key.strip(), unquote(value.strip())
            if not separator or not _OTLP_HEADER_KEY_RE.fullmatch(key) or not value:
                raise TracingConfigError(
                    "OTEL_EXPORTER_OTLP_HEADERS must be comma-separated key=value pairs."
                )
            headers[key.lower()] = value
        return headers

    def sqlalchemy_database_url(self) -> URL:
        """Return the development/application database URL for SQLAlchemy + psycopg."""
        if self.database_url is None:
            raise DatabaseConfigError("DATABASE_URL is not set.")
        return to_sqlalchemy_url(self.database_url.get_secret_value(), env_var="DATABASE_URL")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def _validate_otlp_endpoint(endpoint: str) -> None:
    try:
        parts = urlsplit(endpoint)
        host = parts.hostname
    except ValueError:
        raise TracingConfigError("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is not a valid URL.") from None
    if parts.scheme not in {"http", "https"} or not host:
        raise TracingConfigError("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT must be an http(s) URL.")
    if parts.username is not None or parts.password is not None:
        raise TracingConfigError("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT must not embed credentials.")
    if parts.scheme == "http" and host.lower() not in _LOOPBACK_HOSTS:
        raise TracingConfigError(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT may use plain http only for a loopback host."
        )


def to_sqlalchemy_url(raw_url: str, *, env_var: str) -> URL:
    """Parse a PostgreSQL URL and select the psycopg 3 driver."""
    try:
        url = make_url(raw_url)
    except (ArgumentError, ValueError):
        raise DatabaseConfigError(f"{env_var} is not a valid PostgreSQL connection URL.") from None
    if url.drivername not in _POSTGRES_DRIVERNAMES:
        raise DatabaseConfigError(f"{env_var} must be a postgresql:// connection URL.")
    return url.set(drivername=_PSYCOPG_DRIVERNAME)


def database_identity(url: URL) -> tuple[str, int, str, str]:
    """Return a normalized identity for the logical database a URL connects to.

    Usernames are ignored except for a pooler tenant suffix (``postgres.<project-ref>``),
    which is how a shared Supabase pooler host distinguishes separate projects. Two URLs
    that differ only in role or password therefore resolve to the same database.
    """
    username = url.username or ""
    tenant = username.split(".", 1)[1].lower() if "." in username else ""
    return (
        (url.host or "localhost").lower(),
        url.port or _DEFAULT_POSTGRES_PORT,
        url.database or username,
        tenant,
    )


def resolve_test_database_url(settings: Settings) -> URL:
    """Return the integration-test database URL; never falls back to ``DATABASE_URL``."""
    if settings.test_database_url is None or not settings.test_database_url.get_secret_value():
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL is not set. Integration tests never fall back to DATABASE_URL."
        )
    test_url = to_sqlalchemy_url(
        settings.test_database_url.get_secret_value(), env_var="TEST_DATABASE_URL"
    )
    if settings.database_url is not None:
        dev_url = to_sqlalchemy_url(
            settings.database_url.get_secret_value(), env_var="DATABASE_URL"
        )
        if database_identity(test_url) == database_identity(dev_url):
            raise UnsafeTestDatabaseError(
                "TEST_DATABASE_URL and DATABASE_URL identify the same logical database; "
                "refusing to use it for tests."
            )
    return test_url


def require_destructive_test_reset(settings: Settings) -> URL:
    """Return the test database URL only if destructive test setup is explicitly allowed."""
    test_url = resolve_test_database_url(settings)
    if settings.app_env != "test":
        raise UnsafeTestDatabaseError("Destructive test-database setup requires APP_ENV=test.")
    if not settings.allow_test_database_reset:
        raise UnsafeTestDatabaseError(
            "Destructive test-database setup requires ALLOW_TEST_DATABASE_RESET=true."
        )
    return test_url


def resolve_development_database_url(settings: Settings) -> URL:
    """Return the development database URL for non-destructive writes such as seeding.

    Requires ``APP_ENV=development`` and refuses when ``TEST_DATABASE_URL`` identifies the
    same logical database, so a development write can never land in the test database.
    """
    if settings.app_env != "development":
        raise UnsafeDevelopmentDatabaseError(
            "Development-database writes require APP_ENV=development."
        )
    dev_url = settings.sqlalchemy_database_url()
    if settings.test_database_url is not None and settings.test_database_url.get_secret_value():
        test_url = to_sqlalchemy_url(
            settings.test_database_url.get_secret_value(), env_var="TEST_DATABASE_URL"
        )
        if database_identity(test_url) == database_identity(dev_url):
            raise UnsafeDevelopmentDatabaseError(
                "DATABASE_URL and TEST_DATABASE_URL identify the same logical database; "
                "refusing to write development data to it."
            )
    return dev_url


def require_destructive_dev_reset(settings: Settings) -> URL:
    """Return the development database URL only if a destructive reset is explicitly allowed."""
    dev_url = resolve_development_database_url(settings)
    if not settings.allow_dev_database_reset:
        raise UnsafeDevelopmentDatabaseError(
            "Destructive development-database reset requires ALLOW_DEV_DATABASE_RESET=true."
        )
    return dev_url
