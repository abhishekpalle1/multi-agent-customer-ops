"""Customer case status: the caller's own case and its verified action lifecycle."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from support_ops.api.auth import require_customer
from support_ops.api.composition import runtime_from
from support_ops.api.contracts import CaseView, project_case
from support_ops.api.errors import ApiError, ApiErrorCode, ErrorResponse
from support_ops.domain.models import AuthContext
from support_ops.observability.redaction import safe_error_type
from support_ops.services.errors import CaseNotFoundError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["cases"])

Customer = Annotated[AuthContext, Depends(require_customer)]
CasePathId = Annotated[str, Path(max_length=64, pattern=r"^CASE-[A-Z0-9]+(?:[._-][A-Z0-9]+)*$")]


@router.get(
    "/cases/{case_id}",
    response_model=CaseView,
    responses={code: {"model": ErrorResponse} for code in (401, 403, 404, 422, 503)},
)
def get_case(case_id: CasePathId, auth: Customer, request: Request) -> JSONResponse:
    cases = runtime_from(request).cases
    if cases is None:
        raise ApiError(status.HTTP_503_SERVICE_UNAVAILABLE, ApiErrorCode.SERVICE_UNAVAILABLE)
    try:
        snapshot = cases.get_case(auth, case_id)
    except CaseNotFoundError:
        # Missing and not-owned are indistinguishable by design.
        raise ApiError(status.HTTP_404_NOT_FOUND, ApiErrorCode.CASE_NOT_FOUND) from None
    except SQLAlchemyError as exc:
        logger.error("Case lookup failed: %s", safe_error_type(exc))
        raise ApiError(
            status.HTTP_503_SERVICE_UNAVAILABLE, ApiErrorCode.DEPENDENCY_UNAVAILABLE
        ) from None
    return JSONResponse(
        content=project_case(snapshot).model_dump(mode="json"),
        headers={"Cache-Control": "no-store"},
    )
