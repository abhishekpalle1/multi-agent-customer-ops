from __future__ import annotations

import asyncio
import dataclasses
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from pydantic import Field
from sqlalchemy.exc import OperationalError

from support_ops.db.repositories.orders import OrderListRow
from support_ops.domain.actions import ProposedAction
from support_ops.domain.enums import Currency, OrderStatus, Role
from support_ops.domain.errors import (
    DomainInvariantError,
    PolicyEvaluationError,
    RefundCalculationError,
)
from support_ops.domain.models import AuthContext, DomainModel
from support_ops.rag.embeddings import EmbeddingRateLimitedError, EmbeddingUnavailableError
from support_ops.rag.errors import PolicySectionNotFoundError
from support_ops.services.clock import FixedClock
from support_ops.services.errors import (
    ActionNotFoundError,
    CaseNotFoundError,
    EscalationRejectedError,
    OrderNotFoundError,
)
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolExecutionContext, ToolInvocationGuard
from support_ops.tools.errors import ToolErrorCode, map_exception
from support_ops.tools.recorder import (
    InMemoryToolRecorder,
    ToolCallRecord,
    ToolCallStatus,
    ToolPermission,
)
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
        requires_authorized_action=tool_class is ToolClass.MUTATE,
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
async def test_list_customer_orders_maps_product_names_and_defaults_to_twenty() -> None:
    requested: list[int] = []

    class _OrderReads:
        def list_orders(
            self, *, customer_id: str, status: OrderStatus | None, limit: int
        ) -> tuple[OrderListRow, ...]:
            requested.append(limit)
            return tuple(
                OrderListRow(
                    order_id=f"ORD-T{index}",
                    status=OrderStatus.DELIVERED,
                    placed_at=datetime(2026, 10, 1, tzinfo=UTC),
                    delivered_at=None,
                    currency=Currency.USD,
                    amount_paid=Decimal("10.00"),
                    line_count=2,
                    shipment_status=None,
                    product_names=("Electric Gooseneck Kettle", "Knit Cotton Throw Blanket"),
                )
                for index in range(limit)
            )

    registry = build_tool_registry()
    context, recorder = _context(AuthContext(role=Role.CUSTOMER, customer_id="CUST-10"))
    context = dataclasses.replace(context, services=type("S", (), {"order_reads": _OrderReads()})())

    result = await registry.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name="list_customer_orders", arguments={}
    )

    assert requested == [21]
    assert result.output.returned_count == 20
    assert result.output.truncated is True
    assert result.output.orders[0].product_names == (
        "Electric Gooseneck Kettle",
        "Knit Cotton Throw Blanket",
    )
    assert set(result.output.orders[0].model_dump()) == {
        "order_id",
        "status",
        "placed_at",
        "delivered_at",
        "currency",
        "amount_paid",
        "line_count",
        "shipment_status",
        "product_names",
    }
    assert recorder.records()[-1].result_metadata == {"returned_count": 20, "truncated": True}
    spec = registry.get("list_customer_orders")
    assert spec is not None
    assert spec.critical_args == ("status",)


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


# --- Corrective patch: admission, audit trail and invoke-boundary robustness -------------

_CUSTOMER = AuthContext(role=Role.CUSTOMER, customer_id="CUST-10")


class _DenyGuard:
    def admit(
        self, *, agent: AgentName, spec: ToolSpec[Any, Any], arguments: DomainModel
    ) -> str | None:
        return "write_limit_reached"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth", "guarded", "agent", "tool_name", "arguments", "permission"),
    [
        pytest.param(
            _CUSTOMER,
            False,
            AgentName.ORDER_AGENT,
            "missing_tool",
            {"value": 1},
            ToolPermission.DENIED_UNKNOWN_TOOL,
            id="unknown-tool",
        ),
        pytest.param(
            _CUSTOMER,
            False,
            AgentName.POLICY_AGENT,
            "search_policy",
            {"value": 1},
            ToolPermission.DENIED_NOT_ALLOWLISTED,
            id="not-allowlisted",
        ),
        pytest.param(
            None,
            False,
            AgentName.ORDER_AGENT,
            "search_policy",
            {"value": 1},
            ToolPermission.DENIED_AUTH_REQUIRED,
            id="auth-required",
        ),
        pytest.param(
            _CUSTOMER,
            False,
            AgentName.ORDER_AGENT,
            "search_policy",
            {"value": "x"},
            ToolPermission.ALLOWED,
            id="invalid-arguments",
        ),
        pytest.param(
            _CUSTOMER,
            True,
            AgentName.ORDER_AGENT,
            "search_policy",
            {"value": 1},
            ToolPermission.DENIED_BY_RUN_GUARD,
            id="guard-denied",
        ),
    ],
)
async def test_rejected_calls_are_not_handler_invoked_and_inject_nothing(
    auth: AuthContext | None,
    guarded: bool,
    agent: AgentName,
    tool_name: str,
    arguments: dict[str, object],
    permission: ToolPermission,
) -> None:
    called = False

    async def spy(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        nonlocal called
        called = True
        return EchoOutput(ok=True)

    registry = ToolRegistry((_spec(handler=spy),))
    context, recorder = _context(auth, guard=_DenyGuard() if guarded else None)

    result = await registry.invoke(context, agent=agent, tool_name=tool_name, arguments=arguments)

    (record,) = recorder.records()
    assert result.status.value == "error"
    assert record.permission is permission
    assert record.handler_invoked is False
    assert record.trusted_injected_args == ()
    assert not called


@pytest.mark.asyncio
async def test_admitted_calls_are_handler_invoked_whatever_the_handler_outcome() -> None:
    async def ok(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        return EchoOutput(ok=True)

    async def boom(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        raise ActionNotFoundError("ACT-1")

    async def mismatch(_: ToolExecutionContext, __: EchoInput) -> DomainModel:
        return OtherOutput(ok=True)

    async def cancelled(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        raise asyncio.CancelledError()

    registry = ToolRegistry(
        (
            _spec(name=ToolName.SEARCH_POLICY, handler=ok),
            _spec(name=ToolName.GET_ORDER, handler=boom),
            _spec(name=ToolName.LIST_CUSTOMER_ORDERS, handler=mismatch),
            _spec(name=ToolName.GET_ACTION_STATUS, handler=cancelled),
        )
    )
    context, recorder = _context(_CUSTOMER)
    for name in ("search_policy", "get_order", "list_customer_orders"):
        await registry.invoke(
            context, agent=AgentName.ORDER_AGENT, tool_name=name, arguments={"value": 1}
        )
    with pytest.raises(asyncio.CancelledError):
        await registry.invoke(
            context,
            agent=AgentName.ORDER_AGENT,
            tool_name="get_action_status",
            arguments={"value": 1},
        )

    trusted = (TrustedInput.CUSTOMER_ID,)
    assert [
        (r.status, r.error_code, r.handler_invoked, r.trusted_injected_args)
        for r in recorder.records()
    ] == [
        (ToolCallStatus.OK, None, True, trusted),
        (ToolCallStatus.ERROR, ToolErrorCode.NOT_FOUND, True, trusted),
        (ToolCallStatus.ERROR, ToolErrorCode.INTERNAL_ERROR, True, trusted),
        (ToolCallStatus.ERROR, ToolErrorCode.INTERNAL_ERROR, True, trusted),
    ]


def _record(**overrides: Any) -> ToolCallRecord:
    now = datetime(2026, 11, 1, tzinfo=UTC)
    fields: dict[str, Any] = {
        "tool_call_id": "TC-0123456789abcdef0123456789abcdef",
        "provider_tool_call_id": None,
        "trace_id": "trace-1",
        "case_id": None,
        "sequence": 1,
        "agent_name": AgentName.ORDER_AGENT,
        "tool_name": "get_order",
        "tool_class": ToolClass.READ,
        "side_effect": SideEffect.NONE,
        "permission": ToolPermission.ALLOWED,
        "handler_invoked": True,
        "llm_supplied_args": {"order_id": "ORD-1"},
        "rejected_arg_fields": (),
        "trusted_injected_args": (TrustedInput.CUSTOMER_ID,),
        "status": ToolCallStatus.OK,
        "error_code": None,
        "error_type": None,
        "result_metadata": {},
        "started_at": now,
        "completed_at": now,
        "duration_ms": 0,
    }
    fields.update(overrides)
    return ToolCallRecord(**fields)


def test_record_invariants_tie_handler_invocation_to_admission() -> None:
    assert _record().handler_invoked
    assert _record(rejected_arg_paths=("items.customer_id",)).rejected_arg_paths
    with pytest.raises(ValueError, match="handler_invoked"):
        _record(permission=ToolPermission.DENIED_BY_RUN_GUARD)
    with pytest.raises(ValueError, match="trusted"):
        _record(handler_invoked=False)


@pytest.mark.asyncio
async def test_long_unknown_tool_name_is_recorded_bounded_and_distinguishable() -> None:
    registry = ToolRegistry((_spec(),))
    context, recorder = _context(_CUSTOMER)
    long_name = "probe_" + "x" * 500

    first = await registry.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name=long_name, arguments={"value": 1}
    )
    second = await registry.invoke(
        context, agent=AgentName.ORDER_AGENT, tool_name=long_name + "y", arguments={"value": 1}
    )

    records = recorder.records()
    assert [r.permission for r in records] == [ToolPermission.DENIED_UNKNOWN_TOOL] * 2
    assert first.error is not None
    assert first.error.code is ToolErrorCode.UNKNOWN_TOOL
    assert all(len(r.tool_name) <= 64 and r.tool_name.startswith("probe_x") for r in records)
    assert [first.tool_name, second.tool_name] == [r.tool_name for r in records]
    assert records[0].tool_name != records[1].tool_name


@pytest.mark.asyncio
async def test_unserializable_mapping_arguments_are_invalid_arguments() -> None:
    called = False

    async def spy(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        nonlocal called
        called = True
        return EchoOutput(ok=True)

    registry = ToolRegistry((_spec(handler=spy),))
    context, recorder = _context(_CUSTOMER)
    cyclic: dict[str, object] = {}
    cyclic["value"] = cyclic

    for arguments in ({"value": Decimal("1")}, cyclic):
        result = await registry.invoke(
            context, agent=AgentName.ORDER_AGENT, tool_name="search_policy", arguments=arguments
        )
        assert result.error is not None
        assert result.error.code is ToolErrorCode.INVALID_ARGUMENTS

    assert [(r.error_code, r.handler_invoked) for r in recorder.records()] == [
        (ToolErrorCode.INVALID_ARGUMENTS, False)
    ] * 2
    assert not called


def test_context_rejects_malformed_case_id_before_any_call() -> None:
    context, _ = _context(_CUSTOMER)
    assert dataclasses.replace(context, case_id="CASE-T1").case_id == "CASE-T1"
    with pytest.raises(ValueError, match="case_id"):
        dataclasses.replace(context, case_id="not-a-case")


@pytest.mark.parametrize(
    ("exc", "tool_class", "code", "retryable"),
    [
        pytest.param(
            ActionNotFoundError("ACT-1"), ToolClass.MUTATE, ToolErrorCode.NOT_FOUND, False
        ),
        pytest.param(OrderNotFoundError("ORD-1"), ToolClass.READ, ToolErrorCode.NOT_FOUND, False),
        pytest.param(
            CaseNotFoundError("CASE-1"), ToolClass.ESCALATE, ToolErrorCode.NOT_FOUND, False
        ),
        pytest.param(
            PolicySectionNotFoundError("X"), ToolClass.READ, ToolErrorCode.NOT_FOUND, False
        ),
        pytest.param(
            RefundCalculationError("x"),
            ToolClass.COMPUTE,
            ToolErrorCode.BUSINESS_RULE_VIOLATION,
            False,
        ),
        pytest.param(
            PolicyEvaluationError("x"),
            ToolClass.PROPOSE,
            ToolErrorCode.BUSINESS_RULE_VIOLATION,
            False,
        ),
        pytest.param(
            EscalationRejectedError("x"),
            ToolClass.ESCALATE,
            ToolErrorCode.BUSINESS_RULE_VIOLATION,
            False,
        ),
        pytest.param(
            DomainInvariantError("x"),
            ToolClass.PROPOSE,
            ToolErrorCode.INTERNAL_ERROR,
            False,
            id="domain-invariant-is-internal",
        ),
        pytest.param(
            EmbeddingUnavailableError("x"), ToolClass.READ, ToolErrorCode.UNAVAILABLE, True
        ),
        pytest.param(
            EmbeddingRateLimitedError("x"), ToolClass.READ, ToolErrorCode.UNAVAILABLE, True
        ),
        pytest.param(
            OperationalError("select 1", {}, Exception("down")),
            ToolClass.MUTATE,
            ToolErrorCode.UNAVAILABLE,
            False,
        ),
        pytest.param(RuntimeError("x"), ToolClass.READ, ToolErrorCode.INTERNAL_ERROR, False),
    ],
)
def test_exception_mapping_table(
    exc: Exception, tool_class: ToolClass, code: ToolErrorCode, retryable: bool
) -> None:
    error = map_exception(exc, tool_class=tool_class)
    assert (error.code, error.retryable, error.fields) == (code, retryable, ())


class _ForbiddenLeaf(DomainModel):
    customer_id: str


class _TupleNested(DomainModel):
    items: tuple[_ForbiddenLeaf, ...]


class _OptionalNested(DomainModel):
    detail: _ForbiddenLeaf | None = None


class _Aliased(DomainModel):
    who: str = Field(alias="customer_id")


@pytest.mark.parametrize(
    "input_model",
    [
        pytest.param(_TupleNested, id="tuple-of-models"),
        pytest.param(_OptionalNested, id="optional-model"),
        pytest.param(_Aliased, id="alias"),
    ],
)
def test_forbidden_field_scan_covers_nested_containers_and_aliases(
    input_model: type[DomainModel],
) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        _spec(input_model=input_model)


@pytest.mark.asyncio
async def test_forgery_records_dotted_paths_without_changing_model_facing_fields() -> None:
    registry = build_tool_registry()
    context, recorder = _context(_CUSTOMER)
    nested = await registry.invoke(
        context,
        agent=AgentName.RESOLUTION_AGENT,
        tool_name="calculate_refund_amount",
        arguments={
            "order_id": "ORD-UNIT-1",
            "reason": "damaged_item",
            "items": [{"order_item_id": "ITEM-1", "quantity": 1, "customer_id": "CUST-99"}],
        },
    )
    top_level = await registry.invoke(
        context,
        agent=AgentName.ORDER_AGENT,
        tool_name="list_customer_orders",
        arguments={"customer_id": "CUST-99", "case_id": "CASE-1"},
    )

    assert nested.error is not None
    assert nested.error.fields == ("items",)
    assert top_level.error is not None
    assert top_level.error.fields == ("customer_id", "case_id")
    # The rejected item also leaves ``items`` empty, so pydantic reports both paths.
    assert [(r.rejected_arg_fields, r.rejected_arg_paths) for r in recorder.records()] == [
        (("items",), ("items.customer_id", "items")),
        (("customer_id", "case_id"), ("customer_id", "case_id")),
    ]


@pytest.mark.parametrize(
    ("tool_class", "side_effect", "requires_authorized_action"),
    [
        (ToolClass.MUTATE, SideEffect.EXTERNAL_MUTATION, False),
        (ToolClass.READ, SideEffect.NONE, True),
    ],
)
def test_requires_authorized_action_marks_exactly_the_mutate_class(
    tool_class: ToolClass, side_effect: SideEffect, requires_authorized_action: bool
) -> None:
    with pytest.raises(ValueError, match="requires_authorized_action"):
        ToolSpec(
            name=ToolName.EXECUTE_ACTION,
            description="x",
            tool_class=tool_class,
            side_effect=side_effect,
            allowed_agents=(AgentName.ACTION_AGENT,),
            auth=AuthRequirement.CUSTOMER,
            requires_authorized_action=requires_authorized_action,
            input_model=EchoInput,
            output_model=EchoOutput,
            handler=_echo,
            critical_args=("value",),
            trusted_inputs=(),
            result_metadata_fields=("ok",),
        )


@pytest.mark.asyncio
async def test_concurrent_invocations_are_individually_sequenced_guarded_and_recorded() -> None:
    admitted: list[int] = []

    class CountingGuard:
        def admit(
            self, *, agent: AgentName, spec: ToolSpec[Any, Any], arguments: DomainModel
        ) -> str | None:
            assert isinstance(arguments, EchoInput)
            admitted.append(arguments.value)
            return None

    async def yielding(_: ToolExecutionContext, __: EchoInput) -> EchoOutput:
        await asyncio.sleep(0)
        return EchoOutput(ok=True)

    registry = ToolRegistry((_spec(handler=yielding),))
    base, recorder = _context(_CUSTOMER, guard=CountingGuard())
    valid = [i for i in range(200) if i % 4]

    results = await asyncio.gather(
        *(
            registry.invoke(
                dataclasses.replace(base, case_id=None),
                agent=AgentName.ORDER_AGENT,
                tool_name="search_policy",
                arguments={"value": i} if i % 4 else {"value": "bad"},
            )
            for i in range(200)
        )
    )

    records = recorder.records()
    assert len(records) == 200
    assert sorted(r.sequence for r in records) == list(range(1, 201))
    assert len({r.tool_call_id for r in records}) == 200
    assert sorted(admitted) == valid
    assert sum(r.handler_invoked for r in records) == len(valid)
    assert sum(r.status.value == "ok" for r in results) == len(valid)
