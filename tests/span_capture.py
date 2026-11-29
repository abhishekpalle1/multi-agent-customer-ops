"""Helpers for asserting on spans captured through ``support_ops.observability.tracing``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode


def finished(exporter: InMemorySpanExporter) -> tuple[ReadableSpan, ...]:
    return tuple(exporter.get_finished_spans())


def named(exporter: InMemorySpanExporter, name: str) -> list[ReadableSpan]:
    return [span for span in finished(exporter) if span.name == name]


def one(exporter: InMemorySpanExporter, name: str) -> ReadableSpan:
    matches = named(exporter, name)
    assert len(matches) == 1, f"expected one {name!r} span, found {len(matches)}"
    return matches[0]


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def is_error(span: ReadableSpan) -> bool:
    return span.status.status_code is StatusCode.ERROR


def is_unset(span: ReadableSpan) -> bool:
    return span.status.status_code is StatusCode.UNSET


def parent_of(exporter: InMemorySpanExporter, span: ReadableSpan) -> ReadableSpan | None:
    if span.parent is None:
        return None
    for candidate in finished(exporter):
        if candidate.context is not None and candidate.context.span_id == span.parent.span_id:
            return candidate
    return None


def attribute_keys(spans: Iterable[ReadableSpan]) -> set[str]:
    keys: set[str] = set()
    for span in spans:
        keys.update((span.attributes or {}).keys())
    return keys


def _render(mapping: Mapping[str, Any] | None) -> list[str]:
    return [f"{key}={value!r}" for key, value in (mapping or {}).items()]


def exported_text(spans: Iterable[ReadableSpan]) -> str:
    """Everything a span exports: names, attributes, events, statuses and resources."""
    parts: list[str] = []
    for span in spans:
        parts.append(span.name)
        parts.extend(_render(span.attributes))
        parts.append(span.status.description or "")
        for event in span.events:
            parts.append(event.name)
            parts.extend(_render(event.attributes))
        parts.extend(_render(span.resource.attributes))
    return "\n".join(parts)
