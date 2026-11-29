"""L3: ToolCallRecord -> tool.* span mapping and ToolRegistry tracing."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from span_capture import attrs, exported_text, finished, is_error, is_unset, one
from support_ops.agents import run_scope
from support_ops.agents.contracts import RunErrorCode, StageName
from support_ops.domain.enums import Role
from support_ops.domain.models import AuthContext, DomainModel
from support_ops.observability import records
from support_ops.observability.tracing import capture_spans
from support_ops.rag.embeddings import EmbeddingUnavailableError
from support_ops.services.clock import FixedClock
from support_ops.services.errors import OrderNotFoundError
from support_ops.tools.context import ToolExecutionContext
from support_ops.tools.errors import ToolErrorCode
from support_ops.tools.recorder import InMemoryToolRecorder
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import (
    AgentName,
    AuthRequirement,
    SideEffect,
    ToolClass,
    ToolName,
    ToolSpec,
    TrustedInput,
)

_CUSTOMER = AuthContext(role=Role.CUSTOMER, customer_id="CUST-SENTINEL-77")
_PROVIDER_CALL_ID = "call_PROVIDER_SENTINEL_91"


class _Input(DomainModel):
    value: int


class _Output(DomainModel):
    ok: bool


class _Other(DomainModel):
    ok: bool


async def _ok(_: ToolExecutionContext, __: _Input) -> _Output:
    return _Output(ok=True)


async def _not_found(_: ToolExecutionContext, __: _Input) -> _Output:
    raise OrderNotFoundError("ORD-SENTINEL-55")


async def _unavailable(_: ToolExecutionContext, __: _Input) -> _Output:
    raise EmbeddingUnavailableError("db down SENTINEL-EXC")


async def _mismatch(_: ToolExecutionContext, __: _Input) -> DomainModel:
    return _Other(ok=True)


async def _cancelled(_: ToolExecutionContext, __: _Input) -> _Output:
    raise asyncio.CancelledError()


class _DenyGuard:
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def admit(self, *, agent: AgentName, spec: ToolSpec[Any, Any], arguments: DomainModel) -> str:
        return self.reason


def _spec(name: ToolName, handler: Any = _ok) -> ToolSpec[Any, Any]:
    return ToolSpec(
        name=name,
        description="test",
        tool_class=ToolClass.READ,
        side_effect=SideEffect.NONE,
        allowed_agents=(AgentName.ORDER_AGENT,),
        auth=AuthRequirement.CUSTOMER,
        requires_authorized_action=False,
        input_model=_Input,
        output_model=_Output,
        handler=handler,
        critical_args=("value",),
        trusted_inputs=(TrustedInput.CUSTOMER_ID,),
        result_metadata_fields=("ok",),
    )


_REGISTRY = ToolRegistry(
    (
        _spec(ToolName.SEARCH_POLICY),
        _spec(ToolName.GET_ORDER, _not_found),
        _spec(ToolName.LIST_CUSTOMER_ORDERS, _unavailable),
        _spec(ToolName.GET_ACTION_STATUS, _mismatch),
        _spec(ToolName.RETRIEVE_POLICY_SECTION, _cancelled),
    )
)


def _context(
    auth: AuthContext | None = _CUSTOMER, guard: Any = None
) -> tuple[ToolExecutionContext, InMemoryToolRecorder]:
    recorder = InMemoryToolRecorder()
    context = ToolExecutionContext(
        auth=auth,
        trace_id="trace-caller-SENTINEL",
        case_id=None,
        services=object(),  # type: ignore[arg-type]
        recorder=recorder,
        clock=FixedClock(datetime(2026, 11, 1, 12, 0, tzinfo=UTC)),
        guard=guard,
    )
    return context, recorder


async def _invoke(
    tool_name: str,
    arguments: dict[str, object] | None = None,
    *,
    agent: AgentName = AgentName.ORDER_AGENT,
    auth: AuthContext | None = _CUSTOMER,
    guard: Any = None,
) -> tuple[InMemorySpanExporter, InMemoryToolRecorder]:
    context, recorder = _context(auth, guard)
    with capture_spans() as exporter:
        await _REGISTRY.invoke(
            context,
            agent=agent,
            tool_name=tool_name,
            arguments={"value": 1} if arguments is None else arguments,
            provider_tool_call_id=_PROVIDER_CALL_ID,
        )
    return exporter, recorder


# --- closed classification sets ---------------------------------------------------------


def test_run_error_codes_are_partitioned_exactly_once() -> None:
    operational = records.RUN_OPERATIONAL_ERRORS
    expected = records.RUN_EXPECTED_ERRORS
    assert not operational & expected
    assert operational | expected == {code.value for code in RunErrorCode}


def test_tool_error_codes_are_partitioned_exactly_once() -> None:
    operational = records.TOOL_OPERATIONAL_ERRORS
    expected = records.TOOL_EXPECTED_ERRORS
    assert not operational & expected
    assert operational | expected == set(ToolErrorCode)
    assert operational == {ToolErrorCode.UNAVAILABLE, ToolErrorCode.INTERNAL_ERROR}


def test_guard_reasons_mirror_run_scope_constants() -> None:
    assert {
        run_scope.ROUTE_FORBIDS_PROPOSE,
        run_scope.WRITE_LIMIT_REACHED,
        run_scope.ACTION_NOT_BOUND,
        run_scope.EXECUTE_LIMIT_REACHED,
    } == records.KNOWN_GUARD_REASONS
    assert records.guard_reason_code("free text SENTINEL") == records.OTHER_GUARD_REASON
    assert records.guard_reason_code(None) is None


def test_agent_stage_values_are_stage_names() -> None:
    assert set(records.AGENT_STAGES) == set(AgentName)
    assert {StageName(value) for value in records.AGENT_STAGES.values()} == {
        StageName.TRIAGE,
        StageName.ORDER,
        StageName.POLICY,
        StageName.RESOLUTION,
        StageName.ACTION,
    }


def test_exception_names_are_sanitized() -> None:
    assert records.safe_exception_name("ValueError") == "ValueError"
    assert records.safe_exception_name("bad name: SENTINEL") == "exception"
    assert records.safe_exception_name(None) is None


# --- registry spans ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_succeeded_call_span_mirrors_the_record() -> None:
    exporter, recorder = await _invoke("search_policy")

    (record,) = recorder.records()
    span = one(exporter, "tool.search_policy")
    assert is_unset(span)
    assert attrs(span) == {
        "openinference.span.kind": "TOOL",
        "tool.name": "search_policy",
        "support.tool.sequence": record.sequence,
        "support.agent": "order_agent",
        "support.stage": "order",
        "support.tool.class": "read",
        "support.tool.side_effect": "none",
        "support.tool.permission": "allowed",
        "support.tool.handler_invoked": True,
        "support.tool.status": "ok",
        "support.tool.disposition": "handler_succeeded",
        "support.tool.trusted_injected_args": ("customer_id",),
    }


@pytest.mark.asyncio
async def test_unknown_tool_uses_closed_span_name_and_omits_tool_name() -> None:
    exporter, _ = await _invoke("probe_SENTINEL_tool")

    span = one(exporter, "tool.unknown")
    values = attrs(span)
    assert is_unset(span)
    assert "tool.name" not in values
    assert values["support.tool.permission"] == "denied_unknown_tool"
    assert values["support.tool.disposition"] == "permission_denied"
    assert values["support.tool.error_code"] == "unknown_tool"
    assert "SENTINEL" not in exported_text(finished(exporter))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "permission", "disposition", "error_code", "guard_reason"),
    [
        pytest.param(
            {"agent": AgentName.POLICY_AGENT},
            "denied_not_allowlisted",
            "permission_denied",
            "permission_denied",
            None,
            id="not-allowlisted",
        ),
        pytest.param(
            {"auth": None},
            "denied_auth_required",
            "permission_denied",
            "auth_required",
            None,
            id="auth-required",
        ),
        pytest.param(
            {"guard": _DenyGuard(run_scope.WRITE_LIMIT_REACHED)},
            "denied_by_run_guard",
            "guard_denied",
            "call_not_permitted",
            "write_limit_reached",
            id="guard-known",
        ),
        pytest.param(
            {"guard": _DenyGuard("custom SENTINEL reason")},
            "denied_by_run_guard",
            "guard_denied",
            "call_not_permitted",
            "other",
            id="guard-unknown",
        ),
    ],
)
async def test_refusals_are_unset_with_closed_disposition(
    kwargs: dict[str, Any],
    permission: str,
    disposition: str,
    error_code: str,
    guard_reason: str | None,
) -> None:
    exporter, recorder = await _invoke("search_policy", **kwargs)

    (record,) = recorder.records()
    span = one(exporter, "tool.search_policy")
    values = attrs(span)
    assert is_unset(span)
    assert values["support.tool.permission"] == permission
    assert values["support.tool.handler_invoked"] is False
    assert values["support.tool.disposition"] == disposition
    assert values["support.tool.error_code"] == record.error_code
    assert record.error_code is not None
    assert record.error_code.value == error_code
    assert values.get("support.tool.guard_reason") == guard_reason
    assert "SENTINEL" not in exported_text(finished(exporter))


@pytest.mark.asyncio
async def test_invalid_arguments_keep_only_declared_or_trusted_field_names() -> None:
    exporter, _ = await _invoke(
        "search_policy",
        {"value": "not-int", "customer_id": "CUST-SENTINEL-1", "zz_SENTINEL_key": "x"},
    )

    span = one(exporter, "tool.search_policy")
    values = attrs(span)
    assert is_unset(span)
    assert values["support.tool.disposition"] == "invalid_arguments"
    assert values["support.tool.error_code"] == "invalid_arguments"
    assert set(values["support.tool.rejected_arg_fields"]) == {"value", "customer_id"}
    assert values["support.tool.rejected_arg_unknown_count"] == 1
    assert "SENTINEL" not in exported_text(finished(exporter))


@pytest.mark.asyncio
async def test_business_failure_is_unset_and_dependency_failure_is_error() -> None:
    not_found, _ = await _invoke("get_order")
    unavailable, _ = await _invoke("list_customer_orders")
    mismatch, _ = await _invoke("get_action_status")

    business = one(not_found, "tool.get_order")
    assert is_unset(business)
    assert attrs(business)["support.tool.disposition"] == "handler_failed"
    assert attrs(business)["support.tool.error_code"] == "not_found"
    assert attrs(business)["support.tool.exception_type"] == "OrderNotFoundError"

    dependency = one(unavailable, "tool.list_customer_orders")
    assert is_error(dependency)
    assert dependency.status.description is None
    assert attrs(dependency)["error.type"] == "unavailable"

    internal = one(mismatch, "tool.get_action_status")
    assert is_error(internal)
    assert attrs(internal)["error.type"] == "internal_error"
    assert attrs(internal)["support.tool.exception_type"] == "OutputTypeMismatchError"

    for exporter in (not_found, unavailable, mismatch):
        assert "SENTINEL" not in exported_text(finished(exporter))


@pytest.mark.asyncio
async def test_cancellation_is_recorded_then_span_is_error_cancelled() -> None:
    context, recorder = _context()
    with capture_spans() as exporter, pytest.raises(asyncio.CancelledError):
        await _REGISTRY.invoke(
            context,
            agent=AgentName.ORDER_AGENT,
            tool_name="retrieve_policy_section",
            arguments={"value": 1},
        )

    (record,) = recorder.records()
    span = one(exporter, "tool.retrieve_policy_section")
    assert record.error_code is ToolErrorCode.INTERNAL_ERROR
    assert is_error(span)
    assert attrs(span)["error.type"] == "cancelled"
    assert attrs(span)["support.tool.disposition"] == "cancelled"


@pytest.mark.asyncio
async def test_tool_call_identifiers_are_never_exported() -> None:
    exporter, recorder = await _invoke("search_policy")

    (record,) = recorder.records()
    text = exported_text(finished(exporter))
    assert "support.tool.call_id" not in text
    assert record.tool_call_id not in text
    assert _PROVIDER_CALL_ID not in text
    assert "trace-caller-SENTINEL" not in text
    assert "CUST-SENTINEL-77" not in text


@pytest.mark.asyncio
async def test_registry_without_active_tracing_records_identically() -> None:
    context, recorder = _context()
    result = await _REGISTRY.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name="search_policy", arguments={"value": 1}
    )

    (record,) = recorder.records()
    assert result.status.value == "ok"
    assert record.handler_invoked is True
