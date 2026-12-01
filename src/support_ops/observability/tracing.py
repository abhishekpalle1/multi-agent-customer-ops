"""Repository-owned OpenTelemetry lifecycle and span helpers.

Telemetry is derived, optional, non-authoritative, safe to lose and privacy-restricted.
The tracer provider is private to this module: ``trace.set_tracer_provider`` is never
called, so no third-party library (including the Agents SDK) can emit into it.

Every span is created with ``record_exception=False`` and ``set_status_on_exception=False``.
Helpers set ``error.type`` to a sanitized class name only, never a status description,
and re-raise the original exception unchanged. Attribute-building failures are swallowed
so instrumentation can never change business behavior.
"""

import asyncio
import logging
import threading
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata

import requests
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http import Compression
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON, ParentBased, TraceIdRatioBased
from opentelemetry.trace import NoOpTracer, Status, StatusCode, Tracer
from opentelemetry.trace import Span as Span
from opentelemetry.trace import SpanKind as SpanKind

from support_ops.config import Settings
from support_ops.observability.attributes import Attr, EventName, ResourceAttr, SpanKindLabel
from support_ops.observability.redaction import cap_string, cap_strings, safe_error_type

_logger = logging.getLogger(__name__)

_INSTRUMENTATION_NAME = "support_ops"
_ROOT_INDEX_CAPACITY = 1000
_FLUSH_TIMEOUT_MILLIS = 5000
_EXPORT_TIMEOUT_SECONDS = 5

type AttrValue = str | bool | int | float | tuple[str, ...]
type Attributes = Mapping[Attr, AttrValue | None]


class TracingAlreadyConfiguredError(RuntimeError):
    """``configure_tracing`` was called while a tracing handle is active."""


def _span_limits() -> SpanLimits:
    # Every limit is explicit so the SDK never falls back to OTEL_* environment variables.
    return SpanLimits(
        max_attributes=64,
        max_events=16,
        max_links=0,
        max_span_attributes=64,
        max_event_attributes=16,
        max_link_attributes=0,
        max_attribute_length=256,
        max_span_attribute_length=256,
    )


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def build_resource(settings: Settings) -> Resource:
    """Resource built directly (not ``Resource.create``) so no environment is read."""
    attributes: dict[str, str] = {
        ResourceAttr.SERVICE_NAME: settings.otel_service_name,
        ResourceAttr.SERVICE_VERSION: _package_version("support-ops"),
        ResourceAttr.DEPLOYMENT_ENVIRONMENT: cap_string(settings.app_env),
        ResourceAttr.PROJECT_NAME: settings.phoenix_project_name,
        ResourceAttr.OPENAI_AGENTS_VERSION: _package_version("openai-agents"),
    }
    if settings.git_sha is not None:
        attributes[ResourceAttr.GIT_SHA] = settings.git_sha
    return Resource(attributes)


@dataclass(frozen=True, slots=True)
class RootTraceEntry:
    native_trace_id: str
    span_name: str
    support_trace_id: str | None
    eval_case_id: str | None


class RootTraceIndex(SpanProcessor):
    """Bounded in-process index of finished root spans (for local correlation output)."""

    def __init__(self, capacity: int = _ROOT_INDEX_CAPACITY) -> None:
        self._entries: deque[RootTraceEntry] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        if span.parent is not None or span.context is None:
            return
        attributes = span.attributes or {}
        support_trace_id = attributes.get(Attr.TRACE_ID)
        case_id = attributes.get(Attr.EVAL_CASE_ID)
        entry = RootTraceEntry(
            native_trace_id=trace.format_trace_id(span.context.trace_id),
            span_name=span.name,
            support_trace_id=support_trace_id if isinstance(support_trace_id, str) else None,
            eval_case_id=case_id if isinstance(case_id, str) else None,
        )
        with self._lock:
            self._entries.append(entry)

    def entries(self) -> tuple[RootTraceEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class TracingHandle:
    """Owns the private provider. Its repr never includes endpoints or headers."""

    __slots__ = ("_exporter_kind", "_sample_ratio", "provider", "root_index")

    def __init__(
        self,
        *,
        provider: TracerProvider,
        root_index: RootTraceIndex,
        exporter_kind: str,
        sample_ratio: float,
    ) -> None:
        self.provider = provider
        self.root_index = root_index
        self._exporter_kind = exporter_kind
        self._sample_ratio = sample_ratio

    def __repr__(self) -> str:
        return f"TracingHandle(exporter={self._exporter_kind!r}, sample_ratio={self._sample_ratio})"

    def force_flush(self, timeout_millis: int = _FLUSH_TIMEOUT_MILLIS) -> bool:
        return self.provider.force_flush(timeout_millis)


class _TracerSlot:
    def __init__(self) -> None:
        self.tracer: Tracer = NoOpTracer()
        self.handle: TracingHandle | None = None


_slot = _TracerSlot()


def _build_exporter(settings: Settings) -> SpanExporter:
    if settings.tracing_exporter == "console":
        return ConsoleSpanExporter()
    headers = settings.otlp_trace_headers()
    return OTLPSpanExporter(
        endpoint=settings.otel_exporter_otlp_traces_endpoint,
        headers=headers or None,
        timeout=_EXPORT_TIMEOUT_SECONDS,
        compression=Compression.NoCompression,
        session=requests.Session(),
    )


def configure_tracing(settings: Settings) -> TracingHandle | None:
    """Configure the private tracer. Disabled tracing returns ``None`` (no-op tracer)."""
    if _slot.handle is not None:
        raise TracingAlreadyConfiguredError("Tracing is already configured.")
    if not settings.tracing_enabled:
        return None
    provider = TracerProvider(
        sampler=ParentBased(TraceIdRatioBased(settings.tracing_sample_ratio)),
        resource=build_resource(settings),
        shutdown_on_exit=False,
        span_limits=_span_limits(),
    )
    root_index = RootTraceIndex()
    provider.add_span_processor(root_index)
    provider.add_span_processor(
        BatchSpanProcessor(
            _build_exporter(settings),
            max_queue_size=2048,
            schedule_delay_millis=500,
            max_export_batch_size=256,
            export_timeout_millis=5000,
        )
    )
    handle = TracingHandle(
        provider=provider,
        root_index=root_index,
        exporter_kind=settings.tracing_exporter,
        sample_ratio=settings.tracing_sample_ratio,
    )
    _slot.tracer = provider.get_tracer(_INSTRUMENTATION_NAME, _package_version("support-ops"))
    _slot.handle = handle
    return handle


def shutdown_tracing(handle: TracingHandle | None) -> None:
    """Flush and shut down the private provider, then restore the no-op tracer."""
    if handle is None:
        return
    try:
        handle.provider.force_flush(_FLUSH_TIMEOUT_MILLIS)
    finally:
        try:
            handle.provider.shutdown()
        finally:
            if _slot.handle is handle:
                _slot.tracer = NoOpTracer()
                _slot.handle = None


@contextmanager
def tracing_session(settings: Settings) -> Iterator[TracingHandle | None]:
    handle = configure_tracing(settings)
    try:
        yield handle
    finally:
        shutdown_tracing(handle)


@contextmanager
def capture_spans(settings: Settings | None = None) -> Iterator[InMemorySpanExporter]:
    """Test seam: always-on in-memory capture through the private tracer slot."""
    previous_tracer, previous_handle = _slot.tracer, _slot.handle
    exporter = InMemorySpanExporter()
    provider = TracerProvider(
        sampler=ALWAYS_ON,
        resource=build_resource(settings or Settings(_env_file=None)),
        shutdown_on_exit=False,
        span_limits=_span_limits(),
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    _slot.tracer = provider.get_tracer(_INSTRUMENTATION_NAME)
    try:
        yield exporter
    finally:
        provider.shutdown()
        _slot.tracer, _slot.handle = previous_tracer, previous_handle


def tracing_active() -> bool:
    return not isinstance(_slot.tracer, NoOpTracer)


def _clean(attributes: Attributes) -> dict[str, AttrValue]:
    cleaned: dict[str, AttrValue] = {}
    for key, value in attributes.items():
        if not isinstance(key, Attr) or value is None:
            continue
        if isinstance(value, str):
            cleaned[key.value] = cap_string(value)
        elif isinstance(value, tuple):
            cleaned[key.value] = cap_strings(value)
        else:
            cleaned[key.value] = value
    return cleaned


def set_attributes(span: Span, attributes: Attributes) -> None:
    if not span.is_recording():
        return
    try:
        span.set_attributes(_clean(attributes))
    except Exception:
        _logger.debug("support_ops telemetry: attribute export skipped")


def record(span: Span, build: Callable[[], Attributes]) -> None:
    """Build and set attributes lazily; a builder failure never reaches business code."""
    if not span.is_recording():
        return
    try:
        attributes = build()
    except Exception:
        _logger.debug("support_ops telemetry: attribute builder failed")
        return
    set_attributes(span, attributes)


def add_event(span: Span, name: EventName, attributes: Attributes | None = None) -> None:
    if not span.is_recording():
        return
    try:
        span.add_event(name.value, _clean(attributes or {}))
    except Exception:
        _logger.debug("support_ops telemetry: event export skipped")


def mark_error(span: Span, error_type: str) -> None:
    """Operational failure: ERROR status without description, sanitized ``error.type``."""
    if not span.is_recording():
        return
    span.set_status(Status(StatusCode.ERROR))
    set_attributes(span, {Attr.ERROR_TYPE: error_type})


def mark_exception(span: Span, exc: BaseException) -> None:
    mark_error(span, safe_error_type(exc))


def current_span() -> Span:
    return trace.get_current_span()


def start_detached_span(
    name: str,
    kind: SpanKindLabel,
    attributes: Attributes | None = None,
    *,
    otel_kind: SpanKind = SpanKind.CLIENT,
) -> Span:
    """Start a span parented to the current context but never made current."""
    span = _slot.tracer.start_span(
        name,
        kind=otel_kind,
        attributes=_clean({Attr.SPAN_KIND: kind.value, **(attributes or {})}),
        record_exception=False,
        set_status_on_exception=False,
    )
    return span


@contextmanager
def span(
    name: str,
    kind: SpanKindLabel,
    attributes: Attributes | None = None,
    *,
    otel_kind: SpanKind = SpanKind.INTERNAL,
    unset_on: tuple[type[BaseException], ...] = (),
) -> Iterator[Span]:
    """Current span. Exceptions mark ERROR (except ``unset_on``) and propagate unchanged."""
    with _slot.tracer.start_as_current_span(
        name,
        kind=otel_kind,
        attributes=_clean({Attr.SPAN_KIND: kind.value, **(attributes or {})}),
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except BaseException as exc:
            if not isinstance(exc, unset_on):
                mark_exception(current, exc)
            raise


def is_cancellation(exc: BaseException) -> bool:
    return isinstance(exc, asyncio.CancelledError)
