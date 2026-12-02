"""Deterministic Markdown escaping, truncation and value formatting."""

from __future__ import annotations

import json
import re

ELLIPSIS = "…"

# Deterministic size limits (characters, before escaping).
INDEX_MESSAGE_LIMIT = 100
PASSED_MESSAGE_LIMIT = 80
DETAIL_TEXT_LIMIT = 1000
VALUE_LIMIT = 160
TRAJECTORY_LIMIT = 30
EXAMPLE_CASES_LIMIT = 5

_MARKDOWN_SPECIALS = re.compile(r"([\\`*_\[\]<>|#&~])")
_LEADING_BLOCK_MARKER = re.compile(r"^(\s*)([-+=>]|\d+[.)])")
_WHITESPACE = re.compile(r"\s+")
_ANCHOR_UNSAFE = re.compile(r"[^a-z0-9]+")


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(limit - 1, 0)].rstrip() + ELLIPSIS


def one_line(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def escape(text: str) -> str:
    """Escape Markdown/HTML-significant characters so text renders literally on one line."""
    escaped = _MARKDOWN_SPECIALS.sub(r"\\\1", one_line(text))
    return _LEADING_BLOCK_MARKER.sub(
        lambda match: f"{match.group(1)}\\{match.group(2)}", escaped, count=1
    )


def text_cell(text: str | None, limit: int | None = None) -> str:
    if text is None:
        return "not available"
    flat = one_line(text)
    return escape(truncate(flat, limit) if limit is not None else flat)


def code(value: str, *, table: bool = False) -> str:
    """Inline code span; inside tables `|` must be escaped even within code."""
    body = one_line(value)
    if table:
        body = body.replace("|", "\\|")
    if "`" in body:
        return f"`` {body} ``"
    return f"`{body}`"


_CODE_SPAN = re.compile(r"`([^`]+)`")


def rich_text(text: str, *, table: bool = False) -> str:
    """Escape trusted prose (definitions, templated sentences) but keep its `code` spans."""
    parts: list[str] = []
    position = 0
    for match in _CODE_SPAN.finditer(text):
        parts.append(_escape_fragment(text[position : match.start()]))
        parts.append(code(match.group(1), table=table))
        position = match.end()
    parts.append(_escape_fragment(text[position:]))
    joined = "".join(parts).strip()
    return _LEADING_BLOCK_MARKER.sub(
        lambda match: f"{match.group(1)}\\{match.group(2)}", joined, count=1
    )


def _escape_fragment(text: str) -> str:
    return _MARKDOWN_SPECIALS.sub(r"\\\1", _WHITESPACE.sub(" ", text))


def json_value(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def value_code(value: object, *, table: bool = False, limit: int = VALUE_LIMIT) -> str:
    """Concise, truncated JSON rendering of an expected/actual value."""
    return code(truncate(json_value(value), limit), table=table)


def code_list(values: object, *, table: bool = False, empty: str = "none") -> str:
    items = list(values) if isinstance(values, list | tuple) else [values]
    if not items:
        return empty
    return ", ".join(code(json_value(item), table=table) for item in items)


def anchor(case_id: str) -> str:
    return "case-" + _ANCHOR_UNSAFE.sub("-", case_id.lower()).strip("-")


def case_link(case_id: str) -> str:
    return f"[{escape(case_id)}](#{anchor(case_id)})"


def percent(numerator: int, denominator: int) -> str:
    if denominator <= 0:
        return "n/a"
    return f"{100 * numerator / denominator:.1f}%"
