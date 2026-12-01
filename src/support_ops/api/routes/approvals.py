"""Supervisor approval endpoints (architecture section 6.5).

Every endpoint requires a supervisor ``AuthContext`` and calls ``ApprovalService`` only; no
endpoint executes an action or calls a provider. Approving authorizes the same stored
``action_id``; execution is a separate, later call to ``ActionExecutionService``.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from pydantic import BaseModel, ConfigDict

from support_ops.api.auth import require_supervisor
from support_ops.api.dependencies import get_approval_service
from support_ops.domain.actions import (
    ApprovalDetail,
    ApprovalResult,
    ApprovalSummary,
    DecisionReason,
)
from support_ops.domain.enums import ApprovalStatus
from support_ops.domain.models import AuthContext
from support_ops.services.approval_service import MAX_LIST_LIMIT, ApprovalService
from support_ops.services.errors import (
    ApprovalConflictError,
    ApprovalForbiddenError,
    ApprovalNotFoundError,
)

router = APIRouter(prefix="/approvals", tags=["approvals"])

Supervisor = Annotated[AuthContext, Depends(require_supervisor)]
Service = Annotated[ApprovalService, Depends(get_approval_service)]
ApprovalPathId = Annotated[str, Path(max_length=64, pattern=r"^APR-[A-Z0-9]+(?:[._-][A-Z0-9]+)*$")]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ApproveBody(_Body):
    reason: DecisionReason | None = None


class RejectBody(_Body):
    reason: DecisionReason


class ApprovalList(_Body):
    approvals: tuple[ApprovalSummary, ...]


@contextmanager
def _service_errors() -> Iterator[None]:
    """Map service errors to HTTP responses without echoing internal details."""
    try:
        yield
    except ApprovalNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Approval not found.") from None
    except ApprovalConflictError:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Approval already decided or not pending."
        ) from None
    except ApprovalForbiddenError:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Supervisor only.") from None


@router.get("", response_model=ApprovalList)
def list_approvals(
    auth: Supervisor,
    service: Service,
    approval_status: Annotated[ApprovalStatus, Query(alias="status")] = ApprovalStatus.PENDING,
    limit: Annotated[int, Query(ge=1, le=MAX_LIST_LIMIT)] = 50,
) -> ApprovalList:
    with _service_errors():
        return ApprovalList(
            approvals=service.list_approvals(auth, status=approval_status, limit=limit)
        )


@router.get("/{approval_id}", response_model=ApprovalDetail)
def get_approval(approval_id: ApprovalPathId, auth: Supervisor, service: Service) -> ApprovalDetail:
    with _service_errors():
        return service.get_approval(auth, approval_id)


@router.post("/{approval_id}/approve", response_model=ApprovalResult)
def approve(
    approval_id: ApprovalPathId,
    auth: Supervisor,
    service: Service,
    body: ApproveBody | None = None,
) -> ApprovalResult:
    with _service_errors():
        return service.approve(auth, approval_id, reason=body.reason if body else None)


@router.post("/{approval_id}/reject", response_model=ApprovalResult)
def reject(
    approval_id: ApprovalPathId, body: RejectBody, auth: Supervisor, service: Service
) -> ApprovalResult:
    with _service_errors():
        return service.reject(auth, approval_id, reason=body.reason)
