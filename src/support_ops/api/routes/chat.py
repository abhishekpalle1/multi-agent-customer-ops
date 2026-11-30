"""Customer operation endpoint: one message in, one verified operation result out.

The route only validates input, injects the server-side identity, applies process limits,
and projects the orchestrator's result. It makes no business decisions: sequencing belongs
to ``CustomerOperationOrchestrator``; authorization, amounts and execution belong to the
deterministic services behind the tool registry.

Cancellation: a client disconnect does not cancel a running operation. The overall
deadline (``API_OPERATION_TIMEOUT_SECONDS``) cancels the orchestration coroutine but cannot
roll back or stop deterministic work already running in a worker thread (for example a
provider call inside ``ActionExecutionService``); such work completes and persists its
SUCCEEDED/FAILED/UNKNOWN state, and the customer checks ``GET /cases/{case_id}``.
"""

import asyncio
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from support_ops.agents.orchestrator import CustomerOperationRequest
from support_ops.api.auth import require_customer
from support_ops.api.composition import runtime_from
from support_ops.api.contracts import ChatRequest, ChatResponse, http_status_for, project_result
from support_ops.api.errors import ApiError, ApiErrorCode, ErrorResponse
from support_ops.domain.models import AuthContext

router = APIRouter(tags=["customer operations"])

Customer = Annotated[AuthContext, Depends(require_customer)]

_ERRORS: dict[int | str, dict[str, object]] = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ChatResponse, "description": "Contained internal failure"},
    502: {"model": ChatResponse, "description": "Contained agent failure"},
    503: {"model": ChatResponse, "description": "Model/dependency unavailable"},
    504: {"model": ChatResponse, "description": "Model timeout"},
}


def new_trace_id() -> str:
    """Server-generated, telemetry-exportable correlation ID (``trace-<32 hex>``)."""
    return f"trace-{uuid.uuid4().hex}"


@router.post("/chat", response_model=ChatResponse, responses=_ERRORS)
async def chat(body: ChatRequest, auth: Customer, request: Request) -> JSONResponse:
    runtime = runtime_from(request)
    operations = runtime.operations
    if operations is None:
        raise ApiError(status.HTTP_503_SERVICE_UNAVAILABLE, ApiErrorCode.SERVICE_UNAVAILABLE)
    trace_id = new_trace_id()
    operation = CustomerOperationRequest(auth=auth, message=body.message, trace_id=trace_id)
    with runtime.gate.slot():
        try:
            async with asyncio.timeout(runtime.operation_timeout_seconds):
                result = await operations.run(operation)
        except TimeoutError:
            raise ApiError(
                status.HTTP_504_GATEWAY_TIMEOUT, ApiErrorCode.OPERATION_TIMEOUT, trace_id=trace_id
            ) from None
    return JSONResponse(
        status_code=http_status_for(result),
        content=project_result(result).model_dump(mode="json"),
        headers={"Cache-Control": "no-store"},
    )
