"""Request authentication for the API.

``AuthContext`` is built here, server-side, and passed down; request bodies never carry
``customer_id``, roles, or supervisor identity. The only identity source is the
development-only demo bearer-token adapter (``api/demo_auth.py``), which is **not
production authentication**. When it is disabled (the default) every authenticated
endpoint fails closed with 401. No supervisor identity can be obtained this way, so the
Phase 3 approval endpoints stay closed (401 without a token, 403 for customers).
"""

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from support_ops.api.composition import runtime_from
from support_ops.api.errors import ApiError, ApiErrorCode
from support_ops.domain.enums import Role
from support_ops.domain.models import AuthContext

_CHALLENGE = {"WWW-Authenticate": "Bearer"}


def _bearer_token(header: str | None) -> str | None:
    if header is None:
        return None
    scheme, _, token = header.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def get_auth_context(request: Request) -> AuthContext:
    authenticator = runtime_from(request).authenticator
    token = _bearer_token(request.headers.get("authorization"))
    if authenticator is not None and token is not None:
        auth = authenticator.authenticate(token)
        if auth is not None:
            return auth
    raise ApiError(status.HTTP_401_UNAUTHORIZED, ApiErrorCode.UNAUTHENTICATED, headers=_CHALLENGE)


def require_supervisor(auth: Annotated[AuthContext, Depends(get_auth_context)]) -> AuthContext:
    if auth.role is not Role.SUPERVISOR:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Supervisor only.")
    return auth


def require_customer(auth: Annotated[AuthContext, Depends(get_auth_context)]) -> AuthContext:
    if auth.role is not Role.CUSTOMER or auth.customer_id is None:
        raise ApiError(status.HTTP_403_FORBIDDEN, ApiErrorCode.FORBIDDEN)
    return auth
