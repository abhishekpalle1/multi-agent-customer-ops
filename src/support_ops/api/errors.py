"""Closed API error codes, the safe error envelope, and the protective ASGI middleware.

Every error body is ``{"error": {"code": <closed code>, "message": <fixed text>}}``. Messages
come only from ``_MESSAGES``; request input, exception text and stack traces are never
echoed or logged. Only the exception class name is logged for unexpected failures.
"""

import json
import logging
from collections.abc import Mapping
from enum import StrEnum
from typing import Final

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from support_ops.observability.redaction import safe_error_type

logger = logging.getLogger(__name__)

MAX_REQUEST_BODY_BYTES: Final = 16 * 1024


class ApiErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    UNAUTHENTICATED = "unauthenticated"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    CASE_NOT_FOUND = "case_not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"
    CONFLICT = "conflict"
    REQUEST_TOO_LARGE = "request_too_large"
    SERVER_BUSY = "server_busy"
    SERVICE_UNAVAILABLE = "service_unavailable"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    OPERATION_TIMEOUT = "operation_timeout"
    INTERNAL_ERROR = "internal_error"
    HTTP_ERROR = "http_error"


_MESSAGES: Final[Mapping[ApiErrorCode, str]] = {
    ApiErrorCode.INVALID_REQUEST: "The request was invalid.",
    ApiErrorCode.UNAUTHENTICATED: "Authentication required.",
    ApiErrorCode.FORBIDDEN: "You are not allowed to perform this request.",
    ApiErrorCode.NOT_FOUND: "Not found.",
    ApiErrorCode.CASE_NOT_FOUND: "Case not found.",
    ApiErrorCode.METHOD_NOT_ALLOWED: "Method not allowed.",
    ApiErrorCode.CONFLICT: "The request conflicts with the current state.",
    ApiErrorCode.REQUEST_TOO_LARGE: "The request body is too large.",
    ApiErrorCode.SERVER_BUSY: "The service is busy. Please retry shortly.",
    ApiErrorCode.SERVICE_UNAVAILABLE: "The service is not available right now.",
    ApiErrorCode.DEPENDENCY_UNAVAILABLE: "A required service is unavailable. Please retry later.",
    ApiErrorCode.OPERATION_TIMEOUT: (
        "The request did not finish in time. If an action had already started it may still "
        "complete; check your case status before retrying."
    ),
    ApiErrorCode.INTERNAL_ERROR: "Something went wrong. Please try again later.",
    ApiErrorCode.HTTP_ERROR: "The request could not be processed.",
}

_CODES_BY_STATUS: Final[Mapping[int, ApiErrorCode]] = {
    401: ApiErrorCode.UNAUTHENTICATED,
    403: ApiErrorCode.FORBIDDEN,
    404: ApiErrorCode.NOT_FOUND,
    405: ApiErrorCode.METHOD_NOT_ALLOWED,
    409: ApiErrorCode.CONFLICT,
    413: ApiErrorCode.REQUEST_TOO_LARGE,
    422: ApiErrorCode.INVALID_REQUEST,
    503: ApiErrorCode.SERVICE_UNAVAILABLE,
}

_NO_STORE: Final = {"Cache-Control": "no-store"}


class ErrorDetail(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: ApiErrorCode
    message: str


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    error: ErrorDetail
    trace_id: str | None = None


class ApiError(Exception):
    """A closed, safe API failure. Carries no caller-supplied or exception text."""

    def __init__(
        self,
        status_code: int,
        code: ApiErrorCode,
        *,
        headers: Mapping[str, str] | None = None,
        trace_id: str | None = None,
    ) -> None:
        super().__init__(code.value)
        self.status_code = status_code
        self.code = code
        self.headers = dict(headers or {})
        self.trace_id = trace_id


def error_response(
    status_code: int,
    code: ApiErrorCode,
    *,
    headers: Mapping[str, str] | None = None,
    message: str | None = None,
    trace_id: str | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(code=code, message=message or _MESSAGES[code]), trace_id=trace_id
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json", exclude_none=True),
        headers={**_NO_STORE, **(headers or {})},
    )


async def _api_error(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, ApiError):
        return error_response(500, ApiErrorCode.INTERNAL_ERROR)
    return error_response(exc.status_code, exc.code, headers=exc.headers, trace_id=exc.trace_id)


async def _validation_error(_request: Request, _exc: Exception) -> JSONResponse:
    # FastAPI's default body echoes the rejected input; only a closed code is returned.
    return error_response(422, ApiErrorCode.INVALID_REQUEST)


async def _http_error(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, StarletteHTTPException):
        return error_response(500, ApiErrorCode.INTERNAL_ERROR)
    code = _CODES_BY_STATUS.get(exc.status_code, ApiErrorCode.HTTP_ERROR)
    # Route-raised details are fixed strings (e.g. approvals); framework details are not used.
    message = exc.detail if isinstance(exc.detail, str) and exc.status_code < 500 else None
    return error_response(exc.status_code, code, headers=exc.headers, message=message)


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)


def _json_bytes(status_code: int, code: ApiErrorCode) -> tuple[list[tuple[bytes, bytes]], bytes]:
    body = json.dumps({"error": {"code": code.value, "message": _MESSAGES[code]}}).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        (b"cache-control", b"no-store"),
    ]
    return headers, body


async def _send_error(send: Send, status_code: int, code: ApiErrorCode) -> None:
    headers, body = _json_bytes(status_code, code)
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class _BodyTooLargeError(Exception):
    pass


class RequestBodyLimitMiddleware:
    """Reject request bodies above ``max_bytes`` (declared or streamed) with 413."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None:
            try:
                too_large = int(declared) > self.max_bytes
            except ValueError:
                too_large = True
            if too_large:
                await _send_error(send, 413, ApiErrorCode.REQUEST_TOO_LARGE)
                return

        received = 0
        exceeded = False
        started = False
        replaced = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    raise _BodyTooLargeError
            return message

        async def guarded_send(message: Message) -> None:
            # FastAPI turns body-read failures into its own 400; replace that with 413.
            nonlocal started, replaced
            if message["type"] == "http.response.start":
                started = True
                if exceeded:
                    replaced = True
                    await _send_error(send, 413, ApiErrorCode.REQUEST_TOO_LARGE)
                    return
            if replaced:
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _BodyTooLargeError:
            if not started:
                await _send_error(send, 413, ApiErrorCode.REQUEST_TOO_LARGE)


class SafeErrorMiddleware:
    """Last-resort containment: unexpected exceptions become a closed 500 response.

    Logs only the sanitized exception class name and does not re-raise, so neither the
    server log nor the client sees exception messages or stack traces.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            logger.error("Unhandled API error: %s", safe_error_type(exc))
            if not started:
                await _send_error(send, 500, ApiErrorCode.INTERNAL_ERROR)


_SECURITY_HEADERS: Final = (
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
)


class SecurityHeadersMiddleware:
    """Baseline response headers for every HTTP response (UI CSP is set by the UI route)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                existing = {name.lower() for name, _ in message.get("headers", [])}
                extra = [(k, v) for k, v in _SECURITY_HEADERS if k not in existing]
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        await self.app(scope, receive, with_headers)
