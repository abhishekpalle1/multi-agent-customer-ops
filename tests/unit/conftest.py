import pytest

CONFIG_ENV_VARS = (
    "APP_ENV",
    "DATABASE_URL",
    "TEST_DATABASE_URL",
    "ALLOW_TEST_DATABASE_RESET",
    "ALLOW_DEV_DATABASE_RESET",
    "AGENT_MODEL",
    "JUDGE_MODEL",
    "EMBEDDING_MODEL",
    "GEMINI_API_KEY",
    "GEMINI_OPENAI_BASE_URL",
    "TRACING_ENABLED",
    "TRACING_EXPORTER",
    "TRACING_SAMPLE_RATIO",
    "OTEL_SERVICE_NAME",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "PHOENIX_PROJECT_NAME",
    "GIT_SHA",
    "DEMO_AUTH_ENABLED",
    "DEMO_AUTH_TOKENS",
    "DEMO_SCENARIO_CLOCK",
    "API_OPERATION_TIMEOUT_SECONDS",
    "API_MAX_CONCURRENT_OPERATIONS",
    # Gate CLIs append to the Actions job summary; tests must never write to CI's real one.
    "GITHUB_STEP_SUMMARY",
)


@pytest.fixture(autouse=True)
def _isolated_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests never see the process environment's (or CI's) configuration values."""
    for name in CONFIG_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
