"""Request authentication for the API.

``AuthContext`` is built here from the authenticated session and passed down; request
bodies never carry ``customer_id`` or supervisor identity. Production authentication is out
of Phase 3 scope, so the default dependency **fails closed** (HTTP 401) for every request.
Tests and a later authentication phase supply identity by overriding ``get_auth_context``.
"""

from typing import Annotated

from fastapi import Depends, HTTPException, status

from support_ops.domain.enums import Role
from support_ops.domain.models import AuthContext


def get_auth_context() -> AuthContext:
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_supervisor(auth: Annotated[AuthContext, Depends(get_auth_context)]) -> AuthContext:
    if auth.role is not Role.SUPERVISOR:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Supervisor only.")
    return auth
