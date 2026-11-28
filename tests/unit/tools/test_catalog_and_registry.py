from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from support_ops.domain.actions import ProposedAction
from support_ops.domain.enums import Role
from support_ops.domain.models import AuthContext, DomainModel
from support_ops.services.clock import FixedClock
from support_ops.services.errors import ActionNotFoundError
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolExecutionContext, ToolInvocationGuard
from support_ops.tools.errors import ToolErrorCode
from support_ops.tools.recorder import InMemoryToolRecorder
from support_ops.tools.registry import DuplicateToolError, ToolRegistry
from support_ops.tools.spec import (
    AgentName,
    AuthRequirement,
    SideEffect,
    ToolClass,
    ToolName,
    ToolSpec,
    TrustedInput,
)


class EchoInput(DomainModel):
    value: int


class EchoOutput(DomainModel):
    ok: bool


class OtherOutput(DomainModel):
    ok: bool


async def _echo(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
    return EchoOutput(ok=True)


def _context(
    auth: AuthContext | None = None,
    *,
    guard: ToolInvocationGuard | None = None,
) -> tuple[ToolExecutionContext, InMemoryToolRecorder]:
    recorder = InMemoryToolRecorder()
    context = ToolExecutionContext(
        auth=auth,
        trace_id="trace-1",
        case_id=None,
        services=object(),  # type: ignore[arg-type]
        recorder=recorder,
        clock=FixedClock(datetime(2026, 11, 1, 12, 0, tzinfo=UTC)),
        guard=guard,
    )
    return context, recorder


def _spec(
    *,
    name: ToolName = ToolName.SEARCH_POLICY,
    tool_class: ToolClass = ToolClass.READ,
    side_effect: SideEffect = SideEffect.NONE,
    auth: AuthRequirement = AuthRequirement.CUSTOMER,
    handler: Any = _echo,
    input_model: type[DomainModel] = EchoInput,
    output_model: type[DomainModel] = EchoOutput,
) -> ToolSpec[Any, Any]:
    return ToolSpec(
        name=name,
        description="test",
        tool_class=tool_class,
        side_effect=side_effect,
        allowed_agents=(AgentName.ORDER_AGENT,),
        auth=auth,
        requires_authorized_action=False,
        input_model=input_model,
        output_model=output_model,
        handler=handler,
        critical_args=("value",) if input_model is EchoInput else tuple(input_model.model_fields),
        trusted_inputs=(TrustedInput.CUSTOMER_ID,),
        result_metadata_fields=("ok",) if output_model is EchoOutput else tuple(),
    )


def test_catalog_registers_nine_tools_and_allowlist_matrix() -> None:
    registry = build_tool_registry()
    assert registry.names() == (
        "calculate_refund_amount",
        "escalate_to_human",
        "execute_action",
        "get_action_status",
        "get_order",
        "list_customer_orders",
        "propose_action",
        "retrieve_policy_section",
        "search_policy",
    )
    assert registry.tools_for(AgentName.TRIAGE_AGENT) == ()
    assert registry.tools_for(AgentName.ORDER_AGENT) == (
        "get_order",
        "list_customer_orders",
    )
    assert registry.tools_for(AgentName.POLICY_AGENT) == (
        "retrieve_policy_section",
        "search_policy",
    )
    assert registry.tools_for(AgentName.RESOLUTION_AGENT) == (
        "calculate_refund_amount",
        "escalate_to_human",
        "propose_action",
    )
    assert registry.tools_for(AgentName.ACTION_AGENT) == (
        "escalate_to_human",
        "execute_action",
        "get_action_status",
    )
    mutate = [
        registry.get(name)
        for name in registry.names()
        if registry.get(name) is not None and registry.get(name).tool_class is ToolClass.MUTATE
    ]
    assert len(mutate) == 1
    assert mutate[0].name is ToolName.EXECUTE_ACTION
    assert mutate[0].critical_args == ("action_id",)
    assert registry.get("search_policy").critical_args == ("query",)


def test_duplicate_registration_fails() -> None:
    spec = _spec()
    with pytest.raises(DuplicateToolError):
        ToolRegistry((spec, spec))


@pytest.mark.asyncio
async def test_denials_do_not_call_handler() -> None:
    called = False

    async def spy(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        nonlocal called
        called = True
        return EchoOutput(ok=True)

    spec = _spec(handler=spy)
    registry = ToolRegistry((spec,))
    customer = AuthContext(role=Role.CUSTOMER, customer_id="CUST-10")
    supervisor = AuthContext(role=Role.SUPERVISOR, supervisor_id="SUP-1")

    context, recorder = _context(customer)
    denied = await registry.invoke(
        context,
        agent=AgentName.POLICY_AGENT,
        tool_name=spec.name.value,
        arguments={"value": 1},
    )
    assert denied.error.code is ToolErrorCode.PERMISSION_DENIED
    assert not called

    unknown = await registry.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name="missing_tool", arguments={"value": 1}
    )
    assert unknown.error.code is ToolErrorCode.UNKNOWN_TOOL
    assert not called

    no_auth_context, _ = _context(None)
    missing_auth = await registry.invoke(
        no_auth_context,
        agent=AgentName.ORDER_AGENT,
        tool_name=spec.name.value,
        arguments={"value": 1},
    )
    assert missing_auth.error.code is ToolErrorCode.AUTH_REQUIRED
    assert not called

    supervisor_context, _ = _context(supervisor)
    supervisor_denied = await registry.invoke(
        supervisor_context,
        agent=AgentName.ORDER_AGENT,
        tool_name=spec.name.value,
        arguments={"value": 1},
    )
    assert supervisor_denied.error.code is ToolErrorCode.AUTH_REQUIRED
    assert not called

    assert len(recorder.records()) == 2


@pytest.mark.asyncio
async def test_strict_input_rejection_and_recording() -> None:
    registry = build_tool_registry()
    context, recorder = _context(AuthContext(role=Role.CUSTOMER, customer_id="CUST-10"))

    result = await registry.invoke(
        context,
        agent=AgentName.ORDER_AGENT,
        tool_name="list_customer_orders",
        arguments={"customer_id": "CUST-99", "limit": 2},
    )
    assert result.error.code is ToolErrorCode.INVALID_ARGUMENTS
    assert "customer_id" in result.error.fields
    assert recorder.records()[-1].rejected_arg_fields == ("customer_id",)

    bad_json = await registry.invoke(
        context,
        agent=AgentName.ORDER_AGENT,
        tool_name="list_customer_orders",
        arguments="{not_json}",
    )
    assert bad_json.error.code is ToolErrorCode.INVALID_ARGUMENTS


@pytest.mark.asyncio
async def test_proposed_amount_string_is_decimal_and_forbidden_extras_are_rejected() -> None:
    seen: list[ProposedAction] = []

    class Result(DomainModel):
        ok: bool

    async def spy(_: ToolExecutionContext, proposal: ProposedAction) -> Result:
        seen.append(proposal)
        return Result(ok=True)

    spec = ToolSpec(
        name=ToolName.PROPOSE_ACTION,
        description="propose",
        tool_class=ToolClass.PROPOSE,
        side_effect=SideEffect.INTERNAL_WRITE,
        allowed_agents=(AgentName.RESOLUTION_AGENT,),
        auth=AuthRequirement.CUSTOMER,
        requires_authorized_action=False,
        input_model=ProposedAction,
        output_model=Result,
        handler=spy,
        critical_args=("action_type", "order_id", "reason", "items"),
        trusted_inputs=(TrustedInput.CUSTOMER_ID,),
        result_metadata_fields=("ok",),
    )
    registry = ToolRegistry((spec,))
    context, recorder = _context(AuthContext(role=Role.CUSTOMER, customer_id="CUST-10"))
    base = {
        "action_type": "refund",
        "order_id": "ORD-UNIT-1",
        "reason": "damaged_item",
        "items": [{"order_item_id": "ITEM-1", "quantity": 1}],
    }

    accepted = await registry.invoke(
        context,
        agent=AgentName.RESOLUTION_AGENT,
        tool_name="propose_action",
        arguments={**base, "proposed_amount": "42.50"},
    )
    assert accepted.status.value == "ok"
    assert seen[-1].proposed_amount == Decimal("42.50")

    rejected_float = await registry.invoke(
        context,
        agent=AgentName.RESOLUTION_AGENT,
        tool_name="propose_action",
        arguments={**base, "proposed_amount": 42.50},
    )
    assert rejected_float.error.code is ToolErrorCode.INVALID_ARGUMENTS

    forbidden = (
        "amount",
        "refund_amount",
        "authoritative_amount",
        "authorized_amount",
        "decision",
        "authorization_decision",
        "approved",
        "approval_status",
        "execution_permitted",
    )
    called_count = len(seen)
    for field in forbidden:
        denied = await registry.invoke(
            context,
            agent=AgentName.RESOLUTION_AGENT,
            tool_name="propose_action",
            arguments={**base, field: "x"},
        )
        assert denied.error.code is ToolErrorCode.INVALID_ARGUMENTS
        assert field in denied.error.fields
    assert len(seen) == called_count
    assert recorder.records()


@pytest.mark.asyncio
async def test_recording_for_success_denial_exception_mismatch_sequence_and_cancelled() -> None:
    context, recorder = _context(AuthContext(role=Role.CUSTOMER, customer_id="CUST-10"))

    async def ok(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        return EchoOutput(ok=True)

    async def boom(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        raise ActionNotFoundError("ACT-1")

    async def mismatch(_: ToolExecutionContext, __: EchoInput) -> DomainModel:
        return OtherOutput(ok=True)

    async def cancelled(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        raise asyncio.CancelledError()

    specs = (
        _spec(name=ToolName.SEARCH_POLICY, auth=AuthRequirement.NONE, handler=ok),
        _spec(name=ToolName.GET_ORDER, handler=boom),
        _spec(name=ToolName.LIST_CUSTOMER_ORDERS, handler=mismatch),
        _spec(name=ToolName.GET_ACTION_STATUS, handler=cancelled),
    )
    registry = ToolRegistry(specs)

    success = await registry.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name="search_policy", arguments={"value": 1}
    )
    assert success.status.value == "ok"

    denied = await registry.invoke(
        context,
        agent=AgentName.POLICY_AGENT,
        tool_name="get_order",
        arguments={"value": 1},
    )
    assert denied.error.code is ToolErrorCode.PERMISSION_DENIED

    not_found = await registry.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name="get_order", arguments={"value": 1}
    )
    assert not_found.error.code is ToolErrorCode.NOT_FOUND

    mismatch_out = await registry.invoke(
        context,
        agent=AgentName.ORDER_AGENT,
        tool_name="list_customer_orders",
        arguments={"value": 1},
    )
    assert mismatch_out.error.code is ToolErrorCode.INTERNAL_ERROR

    with pytest.raises(asyncio.CancelledError):
        await registry.invoke(
            context,
            agent=AgentName.ORDER_AGENT,
            tool_name="get_action_status",
            arguments={"value": 1},
        )

    assert tuple(record.sequence for record in recorder.records()) == (1, 2, 3, 4, 5)
    assert recorder.records()[-1].error_type == "CancelledError"


@pytest.mark.asyncio
async def test_unavailable_retryable_for_read_not_for_mutate() -> None:
    class Out(DomainModel):
        ok: bool

    async def operational(_: ToolExecutionContext, __: EchoInput) -> Out:
        raise OperationalError("select 1", {}, Exception("down"))

    read_spec = _spec(name=ToolName.SEARCH_POLICY, auth=AuthRequirement.NONE, handler=operational)
    mutate_spec = _spec(
        name=ToolName.EXECUTE_ACTION,
        tool_class=ToolClass.MUTATE,
        side_effect=SideEffect.EXTERNAL_MUTATION,
        handler=operational,
    )
    registry = ToolRegistry((read_spec, mutate_spec))
    context, _ = _context(AuthContext(role=Role.CUSTOMER, customer_id="CUST-10"))

    read = await registry.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name="search_policy", arguments={"value": 1}
    )
    mutate = await registry.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name="execute_action", arguments={"value": 1}
    )
    assert read.error.code is ToolErrorCode.UNAVAILABLE
    assert read.error.retryable
    assert mutate.error.code is ToolErrorCode.UNAVAILABLE
    assert not mutate.error.retryable


@pytest.mark.asyncio
async def test_guard_denial_records_args_reason_and_skips_handler() -> None:
    called = False

    class DenyGuard:
        def admit(
            self, *, agent: AgentName, spec: ToolSpec[Any, Any], arguments: DomainModel
        ) -> str | None:
            assert agent is AgentName.ORDER_AGENT
            assert spec.name is ToolName.SEARCH_POLICY
            assert isinstance(arguments, EchoInput)
            return "write_limit_reached"

    async def handler(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        nonlocal called
        called = True
        return EchoOutput(ok=True)

    registry = ToolRegistry((_spec(handler=handler, auth=AuthRequirement.NONE),))
    context, recorder = _context(guard=DenyGuard())

    result = await registry.invoke(
        context,
        agent=AgentName.ORDER_AGENT,
        tool_name="search_policy",
        arguments={"value": 7},
    )
    assert result.error.code is ToolErrorCode.CALL_NOT_PERMITTED
    assert not called
    record = recorder.records()[-1]
    assert record.permission.value == "denied_by_run_guard"
    assert record.guard_reason == "write_limit_reached"
    assert record.llm_supplied_args == {"value": 7}


@pytest.mark.asyncio
async def test_no_guard_keeps_existing_behavior() -> None:
    called = False

    async def handler(_: ToolExecutionContext, args: EchoInput) -> EchoOutput:
        nonlocal called
        called = True
        assert args.value == 9
        return EchoOutput(ok=True)

    registry = ToolRegistry((_spec(handler=handler, auth=AuthRequirement.NONE),))
    context, recorder = _context()
    result = await registry.invoke(
        context,
        agent=AgentName.ORDER_AGENT,
        tool_name="search_policy",
        arguments={"value": 9},
    )
    assert result.status.value == "ok"
    assert called
    assert recorder.records()[-1].guard_reason is None


def test_tool_spec_invariants_and_forbidden_scan() -> None:
    with pytest.raises(ValueError, match="allowlisted"):
        ToolSpec(
            name=ToolName.SEARCH_POLICY,
            description="x",
            tool_class=ToolClass.READ,
            side_effect=SideEffect.NONE,
            allowed_agents=(AgentName.TRIAGE_AGENT,),
            auth=AuthRequirement.NONE,
            requires_authorized_action=False,
            input_model=EchoInput,
            output_model=EchoOutput,
            handler=_echo,
            critical_args=("value",),
            trusted_inputs=(),
            result_metadata_fields=("ok",),
        )

    class BadInput(DomainModel):
        amount: Decimal

    with pytest.raises(ValueError, match="forbidden"):
        _spec(input_model=BadInput)


def test_output_hygiene_forbidden_provider_fields_absent() -> None:
    forbidden = {
        "provider_reference",
        "provider_operation",
        "provider_diagnostic",
        "idempotency_key",
    }
    registry = build_tool_registry()
    for name in registry.names():
        spec = registry.get(name)
        schema = spec.output_model.model_json_schema()
        serialized = str(schema)
        for field in forbidden:
            assert field not in serialized


def test_sdk_strict_json_schema_compatibility() -> None:
    from agents.strict_schema import ensure_strict_json_schema

    registry = build_tool_registry()
    for name in registry.names():
        spec = registry.get(name)
        ensure_strict_json_schema(spec.input_model.model_json_schema())
