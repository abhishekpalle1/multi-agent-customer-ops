"""Development-only demo bearer tokens mapped server-side to synthetic customers.

This is **not production authentication**. It exists so the Phase 10 demo can present an
explicit, server-validated identity without trusting anything the client says about who it
is. Each configured token maps to exactly one synthetic ``CUST-`` identity; possession of
the token is the only credential. There are no supervisor tokens and no client-selectable
roles. Production authentication (OIDC/session management) is future work.

``DEMO_AUTH_TOKENS`` format: ``CUST-10:<token>,CUST-20:<token>`` where each token is 32-128
characters of ``[A-Za-z0-9_-]`` (for example ``secrets.token_urlsafe(32)``). Error messages
never echo tokens or customer IDs.
"""

import hmac
import re
from dataclasses import dataclass, field
from typing import Final

from pydantic import TypeAdapter, ValidationError

from support_ops.config import Settings
from support_ops.domain.enums import Role
from support_ops.domain.models import AuthContext, CustomerId

DEMO_AUTH_ENVIRONMENTS: Final = frozenset({"development", "test"})
_TOKEN_RE: Final = re.compile(r"^[A-Za-z0-9_-]{32,128}$")
_CUSTOMER_ID: Final[TypeAdapter[str]] = TypeAdapter(CustomerId)


class DemoAuthConfigError(ValueError):
    """Demo authentication configuration is invalid; messages never echo values."""


@dataclass(frozen=True, slots=True)
class DemoTokenAuthenticator:
    _entries: tuple[tuple[bytes, str], ...] = field(repr=False)

    def __repr__(self) -> str:
        return f"DemoTokenAuthenticator(principals={len(self._entries)})"

    @classmethod
    def from_settings(cls, settings: Settings) -> "DemoTokenAuthenticator | None":
        """``None`` when disabled: every authenticated endpoint then fails closed (401)."""
        if not settings.demo_auth_enabled:
            return None
        if settings.app_env not in DEMO_AUTH_ENVIRONMENTS:
            raise DemoAuthConfigError(
                "Demo authentication is allowed only when APP_ENV is development or test."
            )
        if settings.demo_auth_tokens is None:
            raise DemoAuthConfigError("DEMO_AUTH_ENABLED requires DEMO_AUTH_TOKENS.")
        return cls.parse(settings.demo_auth_tokens.get_secret_value())

    @classmethod
    def parse(cls, raw: str) -> "DemoTokenAuthenticator":
        entries: list[tuple[bytes, str]] = []
        seen: set[bytes] = set()
        for item in raw.split(","):
            customer_id, separator, token = item.strip().partition(":")
            if not separator or not _TOKEN_RE.fullmatch(token):
                raise DemoAuthConfigError(
                    "DEMO_AUTH_TOKENS must be comma-separated CUST-<id>:<token> pairs with "
                    "32-128 character [A-Za-z0-9_-] tokens."
                )
            try:
                _CUSTOMER_ID.validate_python(customer_id)
            except ValidationError:
                raise DemoAuthConfigError(
                    "DEMO_AUTH_TOKENS contains an invalid customer ID."
                ) from None
            encoded = token.encode("ascii")
            if encoded in seen:
                raise DemoAuthConfigError("DEMO_AUTH_TOKENS contains a duplicate token.")
            seen.add(encoded)
            entries.append((encoded, customer_id))
        return cls(tuple(entries))

    def authenticate(self, token: str) -> AuthContext | None:
        """Constant-time comparison against every configured token."""
        try:
            candidate = token.encode("ascii")
        except UnicodeEncodeError:
            return None
        matched: str | None = None
        for secret, customer_id in self._entries:
            if hmac.compare_digest(candidate, secret) and matched is None:
                matched = customer_id
        if matched is None:
            return None
        return AuthContext(role=Role.CUSTOMER, customer_id=matched)
