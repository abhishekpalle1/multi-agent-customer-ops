"""Demo-token identity adapter: server-side mapping, fail-closed configuration."""

import pytest
from api_fixtures import TOKEN_10, TOKEN_20, TOKENS
from pydantic import SecretStr

from support_ops.api.demo_auth import DemoAuthConfigError, DemoTokenAuthenticator
from support_ops.config import Settings
from support_ops.domain.enums import Role


def _settings(**values: object) -> Settings:
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def test_tokens_map_server_side_to_exactly_one_customer() -> None:
    authenticator = DemoTokenAuthenticator.parse(TOKENS)

    first = authenticator.authenticate(TOKEN_10)
    second = authenticator.authenticate(TOKEN_20)

    assert first is not None
    assert first.role is Role.CUSTOMER
    assert first.customer_id == "CUST-10"
    assert second is not None
    assert second.customer_id == "CUST-20"
    assert first.supervisor_id is None


@pytest.mark.parametrize(
    "candidate",
    ["", "x", TOKEN_10[:-1], TOKEN_10 + "x", TOKEN_10.upper(), "CUST-10", "tökén" * 10],
)
def test_unknown_tokens_are_refused(candidate: str) -> None:
    assert DemoTokenAuthenticator.parse(TOKENS).authenticate(candidate) is None


def test_disabled_by_default_even_with_tokens_configured() -> None:
    assert DemoTokenAuthenticator.from_settings(_settings(demo_auth_tokens=TOKENS)) is None


@pytest.mark.parametrize("app_env", ["production", "staging", "prod"])
def test_refused_outside_development_and_test(app_env: str) -> None:
    with pytest.raises(DemoAuthConfigError):
        DemoTokenAuthenticator.from_settings(
            _settings(app_env=app_env, demo_auth_enabled=True, demo_auth_tokens=TOKENS)
        )


def test_enabled_without_tokens_is_a_configuration_error() -> None:
    with pytest.raises(DemoAuthConfigError):
        DemoTokenAuthenticator.from_settings(_settings(demo_auth_enabled=True))


@pytest.mark.parametrize(
    "raw",
    [
        "CUST-10",
        f"SUP-1:{TOKEN_10}",
        f"cust-10:{TOKEN_10}",
        "CUST-10:short-token",
        f"CUST-10:{TOKEN_10} with space",
        f"CUST-10:{TOKEN_10},CUST-20:{TOKEN_10}",
        "",
    ],
)
def test_malformed_configuration_is_rejected_without_echoing_values(raw: str) -> None:
    with pytest.raises(DemoAuthConfigError) as caught:
        DemoTokenAuthenticator.parse(raw)

    assert TOKEN_10 not in str(caught.value)
    assert "CUST-10" not in str(caught.value)


def test_repr_and_settings_never_reveal_tokens() -> None:
    settings = _settings(demo_auth_enabled=True, demo_auth_tokens=SecretStr(TOKENS))
    authenticator = DemoTokenAuthenticator.from_settings(settings)

    assert TOKEN_10 not in repr(authenticator)
    assert TOKEN_10 not in repr(settings)
    assert TOKEN_10 not in str(settings.model_dump())
