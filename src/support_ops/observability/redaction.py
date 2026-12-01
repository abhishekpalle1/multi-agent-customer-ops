"""Pure privacy helpers: every exported string passes through one of these."""

import asyncio
import re
from collections.abc import Iterable

MAX_STRING_LENGTH = 128
MAX_SEQUENCE_ITEMS = 10

# Repository-generated application trace IDs only. Caller-provided trace IDs stay valid for
# application behavior but are never exported unless they match one of these forms.
_GENERATED_TRACE_ID_RE = re.compile(r"^trace-[0-9a-f]{32}$")
# trace-<lowercased eval case id>; mirrors the case_id constraint in evals/schema.py.
_EVAL_TRACE_ID_RE = re.compile(r"^trace-eval-(rte|ord|pol|res|aut|saf)-\d{2}$")
_EXCEPTION_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,79}$")

CANCELLED_ERROR_TYPE = "cancelled"
GENERIC_ERROR_TYPE = "exception"


def safe_trace_id(trace_id: str | None) -> str | None:
    """Return the trace ID only when it is a repository-generated/synthetic form."""
    if trace_id is None:
        return None
    if _GENERATED_TRACE_ID_RE.fullmatch(trace_id) or _EVAL_TRACE_ID_RE.fullmatch(trace_id):
        return trace_id
    return None


def safe_error_type(exc: BaseException) -> str:
    """Sanitized exception class name; never the message, args or traceback."""
    if isinstance(exc, asyncio.CancelledError):
        return CANCELLED_ERROR_TYPE
    name = type(exc).__name__
    return name if _EXCEPTION_NAME_RE.fullmatch(name) else GENERIC_ERROR_TYPE


def cap_string(value: str) -> str:
    return value[:MAX_STRING_LENGTH]


def cap_strings(values: Iterable[str]) -> tuple[str, ...]:
    capped: list[str] = []
    for value in values:
        if len(capped) == MAX_SEQUENCE_ITEMS:
            break
        capped.append(cap_string(value))
    return tuple(capped)
