from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
from decimal import Decimal
from typing import Any

import _orchestrator_harness as h
import pytest
from agents.tool_context import ToolContext
from pydantic import Field
from sqlalchemy.exc import OperationalError

from support_ops.agents.contracts import RouteKind, RunErrorCode, StageName
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.run_scope import OperationRunScope, StageToolContext
from support_ops.agents.tool_adapter import (
    AgentBindingError,
    build_function_tool,
    serialize_tool_result,
)
from support_ops.db.repositories import orders as orders_repo
from support_ops.domain.actions import AuthorizationOutcome
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    Currency,
    EscalationReasonCode,
    RequestReason,
)
from support_ops.domain.models import DomainModel
from support_ops.services.clock import FixedClock
from support_ops.services.errors import OrderNotFoundError
from support_ops.services.order_read_service import OrderReadService
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.context import ToolExecutionContext
from support_ops.tools.contracts import (
    CustomerOrderList,
    GetActionStatusOutput,
    RefundPreviewOutput,
    SearchPolicyOutput,
)
from support_ops.tools.errors import ToolError, ToolErrorCode
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.results import ToolResult, ToolResultStatus
from support_ops.tools.spec import (
    AgentName,
    AuthRequirement,
    SideEffect,
    ToolClass,
    ToolName,
    ToolSpec,
    TrustedInput,
)


class Input(DomainModel):
    value: int = Field(ge=0)


class Output(DomainModel):
    ok: bool


def _registry() -> ToolRegistry:
    async def _handler(_: ToolExecutionContext, __: Input) -> Output:
        return Output(ok=True)

    return ToolRegistry(
        (
            ToolSpec(
                name=ToolName.SEARCH_POLICY,
                description="x",
                tool_class=ToolClass.READ,
                side_effect=SideEffect.NONE,
                allowed_agents=(AgentName.ORDER_AGENT,),
                auth=AuthRequirement.NONE,
                requires_authorized_action=False,
                input_model=Input,
                output_model=Output,
                handler=_handler,
                critical_args=("value",),
                trusted_inputs=(TrustedInput.CURRENT_TIME,),
                result_metadata_fields=("ok",),
            ),
        )
    )


def test_serialize_tool_result_shape() -> None:
    ok = serialize_tool_result(
        ToolResult(
            tool_call_id="TC-a",
            tool_name="x",
            status=ToolResultStatus.OK,
            output=Output(ok=True),
        )
    )
    assert json.loads(ok) == {"status": "ok", "output": {"ok": True}}
    err = serialize_tool_result(
        ToolResult(
            tool_call_id="TC-b",
            tool_name="x",
            status=ToolResultStatus.ERROR,
            error=ToolError(
                code=ToolErrorCode.INVALID_ARGUMENTS,
                message="bad",
                retryable=False,
                fields=("value",),
            ),
        )
    )
    assert json.loads(err)["error"]["code"] == "invalid_arguments"


@pytest.mark.asyncio
async def test_binding_mismatch_raises() -> None:
    tool = build_function_tool(_registry(), AgentName.ORDER_AGENT, "search_policy")
    context = type(
        "ctx",
        (),
        {"agent": AgentName.POLICY_AGENT, "invoke_tool": lambda *_args, **_kwargs: None},
    )()
    tc = ToolContext(
        context=context,
        tool_name="search_policy",
        tool_call_id="call-1",
        tool_arguments='{"value":1}',
    )
    with pytest.raises(AgentBindingError):
        await tool.on_invoke_tool(tc, '{"value":1}')


def test_build_function_tool_rejects_non_allowlisted_agent_at_build_time() -> None:
    with pytest.raises(ValueError, match="not allowlisted"):
        build_function_tool(_registry(), AgentName.POLICY_AGENT, "search_policy")


# --- Run scope: case adoption, sequence continuity, guard, budgets ---------------------


def _scope(
    registry: ToolRegistry | None = None,
    *,
    route: RouteKind = RouteKind.ACTION_REQUEST,
    run_budget: int = 12,
) -> OperationRunScope:
    scope = OperationRunScope(
        auth=h.CUSTOMER,
        trace_id="trace-scope",
        services=h.services(),
        registry=registry or h.registry_with(),
        clock=FixedClock(h.NOW),
        run_tool_budget=run_budget,
    )
    scope.enter_route(route)
    return scope


def _ok(output: object) -> ToolResult:
    return ToolResult(tool_call_id="TC-x", tool_name="x", status=ToolResultStatus.OK, output=output)  # type: ignore[arg-type]


def test_authorization_always_adopts_its_case_and_escalation_only_when_unset() -> None:
    scope = _scope()
    scope.capture(
        stage=StageName.RESOLUTION,
        result=_ok(h.escalation_output(EscalationReasonCode.POLICY_UNCLEAR)),
        raw_arguments={},
    )
    assert scope.case_id == h.CASE_ID

    duplicate_elsewhere = h.authorization(
        outcome=AuthorizationOutcome.DUPLICATE_EXISTING, case_id="CASE-OTHER"
    )
    scope.capture(
        stage=StageName.RESOLUTION, result=_ok(duplicate_elsewhere), raw_arguments=h.PROPOSAL_JSON
    )
    assert scope.case_id == "CASE-OTHER"
    assert scope.bound_action_id == h.ACTION_ID
    assert scope.proposal is not None
    assert scope.proposal.action_type is ActionType.REFUND

    scope.capture(
        stage=StageName.ACTION,
        result=_ok(h.escalation_output(EscalationReasonCode.ACTION_FAILED)),
        raw_arguments={},
    )
    assert scope.case_id == "CASE-OTHER"

    refused = h.authorization(outcome=AuthorizationOutcome.REFUSED_UNPERSISTED)
    scope.capture(stage=StageName.RESOLUTION, result=_ok(refused), raw_arguments=h.PROPOSAL_JSON)
    assert scope.case_id is None


@pytest.mark.asyncio
async def test_sequence_numbers_are_continuous_across_replaced_contexts() -> None:
    registry = h.registry_with(
        get_order=h.returning(h.order_details()),
        propose_action=h.returning(h.authorization()),
    )
    scope = _scope(registry)
    order = scope.stage_context(
        stage=StageName.ORDER, agent=AgentName.ORDER_AGENT, stage_tool_budget=4
    )
    resolution = scope.stage_context(
        stage=StageName.RESOLUTION, agent=AgentName.RESOLUTION_AGENT, stage_tool_budget=4
    )
    await order.invoke_tool("get_order", '{"order_id":"ORD-T1"}', provider_tool_call_id=None)
    await resolution.invoke_tool("propose_action", h.PROPOSAL_JSON, provider_tool_call_id=None)
    await order.invoke_tool("get_order", '{"order_id":"ORD-T1"}', provider_tool_call_id=None)

    records = scope.ordered_records()
    assert [record.sequence for record in records] == [1, 2, 3]
    assert [record.case_id for record in records] == [None, None, h.CASE_ID]


@pytest.mark.asyncio
async def test_guard_reasons_and_check_order() -> None:
    registry = h.registry_with(
        propose_action=h.returning(h.authorization()),
        execute_action=h.returning(h.execution()),
        get_action_status=h.returning(object()),
        escalate_to_human=h.returning(h.escalation_output(EscalationReasonCode.ACTION_FAILED)),
    )
    info = _scope(registry, route=RouteKind.ORDER_POLICY_INFO)
    info_resolution = info.stage_context(
        stage=StageName.RESOLUTION, agent=AgentName.RESOLUTION_AGENT, stage_tool_budget=10
    )
    await info_resolution.invoke_tool("propose_action", h.PROPOSAL_JSON, provider_tool_call_id=None)

    scope = _scope(registry)
    resolution = scope.stage_context(
        stage=StageName.RESOLUTION, agent=AgentName.RESOLUTION_AGENT, stage_tool_budget=10
    )
    action = scope.stage_context(
        stage=StageName.ACTION, agent=AgentName.ACTION_AGENT, stage_tool_budget=10
    )
    execute = json.dumps({"action_id": h.ACTION_ID})
    await action.invoke_tool("get_action_status", execute, provider_tool_call_id=None)
    await action.invoke_tool("execute_action", execute, provider_tool_call_id=None)
    await resolution.invoke_tool("propose_action", h.PROPOSAL_JSON, provider_tool_call_id=None)
    await resolution.invoke_tool("propose_action", h.PROPOSAL_JSON, provider_tool_call_id=None)
    await resolution.invoke_tool(
        "escalate_to_human", '{"reason_code":"policy_unclear"}', provider_tool_call_id=None
    )
    assert scope.permit_execution() == h.ACTION_ID
    await action.invoke_tool(
        "execute_action", json.dumps({"action_id": "ACT-OTHER"}), provider_tool_call_id=None
    )
    await action.invoke_tool("execute_action", execute, provider_tool_call_id=None)
    await action.invoke_tool("execute_action", execute, provider_tool_call_id=None)
    await action.invoke_tool(
        "escalate_to_human",
        json.dumps({"reason_code": "action_failed", "action_id": "ACT-OTHER"}),
        provider_tool_call_id=None,
    )

    def trail(run: OperationRunScope) -> list[tuple[str, str, str | None]]:
        return [
            (record.tool_name, record.permission.value, record.guard_reason)
            for record in run.ordered_records()
        ]

    assert trail(info) == [("propose_action", "denied_by_run_guard", "route_forbids_propose")]
    assert trail(scope) == [
        ("get_action_status", "denied_by_run_guard", "action_not_bound"),
        ("execute_action", "denied_by_run_guard", "action_not_bound"),
        ("propose_action", "allowed", None),
        ("propose_action", "denied_by_run_guard", "write_limit_reached"),
        ("escalate_to_human", "denied_by_run_guard", "write_limit_reached"),
        ("execute_action", "denied_by_run_guard", "action_not_bound"),
        ("execute_action", "allowed", None),
        ("execute_action", "denied_by_run_guard", "execute_limit_reached"),
        ("escalate_to_human", "denied_by_run_guard", "action_not_bound"),
    ]


def test_permit_execution_requires_an_execution_permitted_authorization() -> None:
    scope = _scope()
    with pytest.raises(RuntimeError):
        scope.permit_execution()
    pending = h.authorization(
        decision=AuthorizationDecision.REQUIRES_APPROVAL,
        status=ActionStatus.AWAITING_APPROVAL,
        approval_id="APR-1",
    )
    scope.capture(stage=StageName.RESOLUTION, result=_ok(pending), raw_arguments=h.PROPOSAL_JSON)
    with pytest.raises(RuntimeError):
        scope.permit_execution()
    assert scope.executable_action_id is None


@pytest.mark.asyncio
async def test_budget_refusal_aborts_stage_without_reaching_registry() -> None:
    scope = _scope(h.registry_with(get_order=h.returning(h.order_details())), run_budget=12)
    order = scope.stage_context(
        stage=StageName.ORDER, agent=AgentName.ORDER_AGENT, stage_tool_budget=1
    )
    args = '{"order_id":"ORD-T1"}'
    first = await order.invoke_tool("get_order", args, provider_tool_call_id=None)
    refused = await order.invoke_tool("get_order", args, provider_tool_call_id=None)
    after_abort = await order.invoke_tool("get_order", args, provider_tool_call_id=None)

    assert json.loads(first)["status"] == "ok"
    assert json.loads(refused)["error"]["code"] == "tool_budget_exhausted"
    assert after_abort == refused
    assert order.abort_code is RunErrorCode.TOOL_BUDGET_EXHAUSTED
    assert (order.admitted_calls, order.budget_refusals) == (1, 1)
    assert len(scope.records()) == 1


@pytest.mark.asyncio
async def test_run_budget_is_shared_across_stages() -> None:
    scope = _scope(h.registry_with(get_order=h.returning(h.order_details())), run_budget=1)
    order = scope.stage_context(
        stage=StageName.ORDER, agent=AgentName.ORDER_AGENT, stage_tool_budget=4
    )
    other = scope.stage_context(
        stage=StageName.ORDER, agent=AgentName.ORDER_AGENT, stage_tool_budget=4
    )
    await order.invoke_tool("get_order", '{"order_id":"ORD-T1"}', provider_tool_call_id=None)
    await other.invoke_tool("get_order", '{"order_id":"ORD-T1"}', provider_tool_call_id=None)

    assert other.abort_code is RunErrorCode.TOOL_BUDGET_EXHAUSTED
    assert len(scope.records()) == 1


@pytest.mark.asyncio
async def test_parallel_tool_calls_in_one_stage_are_serialized() -> None:
    active = 0
    peak = 0

    async def _slow(_context: Any, _args: Any) -> Any:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return h.order_details()

    scope = _scope(h.registry_with(get_order=_slow))
    order = scope.stage_context(
        stage=StageName.ORDER, agent=AgentName.ORDER_AGENT, stage_tool_budget=4
    )
    await asyncio.gather(
        *(
            order.invoke_tool("get_order", '{"order_id":"ORD-T1"}', provider_tool_call_id=None)
            for _ in range(3)
        )
    )
    assert peak == 1
    assert [record.sequence for record in scope.ordered_records()] == [1, 2, 3]


# --- Stage tool availability -----------------------------------------------------------

_ORDER_TOOLS = frozenset({"get_order", "list_customer_orders"})
_GET_ORDER_ARGS = '{"order_id":"ORD-T1"}'


def _order_stage(scope: OperationRunScope) -> StageToolContext:
    return scope.stage_context(
        stage=StageName.ORDER,
        agent=AgentName.ORDER_AGENT,
        stage_tool_budget=OrchestrationLimits().tool_budget_for(AgentName.ORDER_AGENT),
    )


def _offered(context: StageToolContext) -> set[str]:
    return {name for name in _ORDER_TOOLS if context.tool_enabled(name)}


async def _order_not_found(_context: Any, _args: Any) -> Any:
    raise OrderNotFoundError("ORD-T1")


async def _order_unavailable(_context: Any, _args: Any) -> Any:
    raise OperationalError("SELECT 1", {}, ConnectionError("database restarting"))


async def _order_internal_error(_context: Any, _args: Any) -> Any:
    raise RuntimeError("unexpected fault")


@pytest.mark.asyncio
async def test_successful_get_order_retires_both_order_tools() -> None:
    order = _order_stage(_scope(h.registry_with(get_order=h.returning(h.order_details()))))
    assert _offered(order) == _ORDER_TOOLS

    await order.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None)

    assert _offered(order) == set()


@pytest.mark.asyncio
async def test_successful_listing_retires_only_listing() -> None:
    registry = h.registry_with(
        list_customer_orders=h.returning(
            CustomerOrderList(orders=(), returned_count=0, truncated=False)
        ),
        get_order=h.returning(h.order_details()),
    )
    order = _order_stage(_scope(registry))

    listed = await order.invoke_tool("list_customer_orders", "{}", provider_tool_call_id=None)
    assert json.loads(listed)["status"] == "ok"
    assert _offered(order) == {"get_order"}

    await order.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None)
    assert _offered(order) == set()


@pytest.mark.asyncio
async def test_transient_get_order_error_keeps_recovery_tools() -> None:
    attempts = 0

    async def _fails_once(_context: Any, _args: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await _order_unavailable(_context, _args)
        return h.order_details()

    order = _order_stage(_scope(h.registry_with(get_order=_fails_once)))

    failed = await order.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None)
    assert json.loads(failed)["error"]["code"] == "unavailable"
    assert _offered(order) == _ORDER_TOOLS

    recovered = await order.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None)
    assert json.loads(recovered)["status"] == "ok"
    assert _offered(order) == set()


@pytest.mark.parametrize(
    ("handler", "code"),
    [
        pytest.param(_order_unavailable, "unavailable", id="unavailable"),
        pytest.param(_order_internal_error, "internal_error", id="internal_error"),
    ],
)
@pytest.mark.asyncio
async def test_transient_get_order_errors_retire_nothing(handler: Any, code: str) -> None:
    order = _order_stage(_scope(h.registry_with(get_order=handler)))

    failed = await order.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None)

    assert json.loads(failed)["error"]["code"] == code
    assert _offered(order) == _ORDER_TOOLS


@pytest.mark.asyncio
async def test_get_order_not_found_retires_both_order_tools() -> None:
    order = _order_stage(_scope(h.registry_with(get_order=_order_not_found)))

    failed = await order.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None)

    assert json.loads(failed)["error"]["code"] == "not_found"
    assert _offered(order) == set()


@pytest.mark.asyncio
async def test_not_owned_and_missing_orders_are_indistinguishable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real handler and service over a repository stub with the same customer-scoped filter
    as ``get_order_details_for_customer``: an order owned by someone else must look exactly
    like one that does not exist, in the model payload, the audit record and availability."""
    owners = {"ORD-OTHER-CUSTOMER": "CUST-20"}

    def _scoped_lookup(_session: Any, *, customer_id: str, order_id: str) -> None:
        assert owners.get(order_id) != customer_id
        return None

    monkeypatch.setattr(orders_repo, "get_order_details_for_customer", _scoped_lookup)
    session_factory = type("F", (), {"begin": lambda self: contextlib.nullcontext(object())})()
    services = dataclasses.replace(
        h.services(),
        order_reads=OrderReadService(session_factory),  # type: ignore[arg-type]
    )

    def _stage() -> StageToolContext:
        scope = OperationRunScope(
            auth=h.CUSTOMER,
            trace_id="trace-not-owned",
            services=services,
            registry=build_tool_registry(),
            clock=FixedClock(h.NOW),
            run_tool_budget=12,
        )
        return _order_stage(scope)

    not_owned, missing = _stage(), _stage()
    owned_elsewhere = await not_owned.invoke_tool(
        "get_order", '{"order_id":"ORD-OTHER-CUSTOMER"}', provider_tool_call_id=None
    )
    absent = await missing.invoke_tool(
        "get_order", '{"order_id":"ORD-MISSING-404"}', provider_tool_call_id=None
    )

    assert owned_elsewhere == absent
    assert json.loads(absent)["error"]["code"] == "not_found"
    (owned_record,) = not_owned.scope.records()
    (absent_record,) = missing.scope.records()
    assert (owned_record.status, owned_record.error_code, owned_record.error_type) == (
        absent_record.status,
        absent_record.error_code,
        absent_record.error_type,
    )
    assert _offered(not_owned) == _offered(missing) == set()


@pytest.mark.asyncio
async def test_failed_lookups_remain_bounded_by_the_stage_budget() -> None:
    order = _order_stage(_scope(h.registry_with(get_order=_order_unavailable)))
    for _ in range(order.stage_tool_budget):
        await order.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None)

    refused = await order.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None)

    assert json.loads(refused)["error"]["code"] == "tool_budget_exhausted"
    assert order.abort_code is RunErrorCode.TOOL_BUDGET_EXHAUSTED
    assert order.admitted_calls == order.stage_tool_budget
    assert _offered(order) == _ORDER_TOOLS


@pytest.mark.asyncio
async def test_availability_is_isolated_per_operation_and_stage() -> None:
    both_in_flight = asyncio.Barrier(2)

    async def _found(_context: Any, _args: Any) -> Any:
        await both_in_flight.wait()
        return h.order_details()

    async def _transient(_context: Any, _args: Any) -> Any:
        await both_in_flight.wait()
        await _order_unavailable(_context, _args)

    found = _order_stage(_scope(h.registry_with(get_order=_found)))
    failing = _order_stage(_scope(h.registry_with(get_order=_transient)))
    await asyncio.gather(
        found.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None),
        failing.invoke_tool("get_order", _GET_ORDER_ARGS, provider_tool_call_id=None),
    )

    assert _offered(found) == set()
    assert _offered(failing) == _ORDER_TOOLS
    assert _offered(_order_stage(found.scope)) == _ORDER_TOOLS


_REFUND_ARGS = (
    '{"order_id":"ORD-T1","reason":"damaged_item","items":[{"order_item_id":"OI-T1","quantity":1}]}'
)


@pytest.mark.parametrize(
    ("agent", "stage", "tool", "arguments", "output"),
    [
        pytest.param(
            AgentName.POLICY_AGENT,
            StageName.POLICY,
            "search_policy",
            '{"query":"damaged item refunds"}',
            SearchPolicyOutput(
                evidence=(), exact_match=False, section_ids=(), retrieval_config_version="v1"
            ),
            id="policy",
        ),
        pytest.param(
            AgentName.RESOLUTION_AGENT,
            StageName.RESOLUTION,
            "calculate_refund_amount",
            _REFUND_ARGS,
            RefundPreviewOutput(
                order_id=h.ORDER_ID,
                reason=RequestReason.DAMAGED_ITEM,
                currency=Currency.USD,
                lines=(),
                items_refund_amount=Decimal("0.00"),
                shipping_refund_amount=Decimal("0.00"),
                shipping_included=False,
                total_refund_amount=Decimal("0.00"),
                any_capped=False,
                rounding_policy="half_up",
                policy_eligible=False,
                policy_reason_codes=(),
                is_preview=True,
                calculated_at=h.NOW,
            ),
            id="resolution",
        ),
        pytest.param(
            AgentName.ACTION_AGENT,
            StageName.ACTION,
            "get_action_status",
            json.dumps({"action_id": h.ACTION_ID}),
            GetActionStatusOutput(
                action_id=h.ACTION_ID,
                case_id=h.CASE_ID,
                order_id=h.ORDER_ID,
                action_type=ActionType.REFUND,
                action_status=ActionStatus.AUTHORIZED,
                authorization_decision=AuthorizationDecision.ALLOW,
                approval_status=None,
                amount=Decimal("10.00"),
                shipping_amount=None,
                currency=Currency.USD,
                failure_code=None,
                reconciliation_required=False,
                decided_at=h.NOW,
                execution_started_at=None,
            ),
            id="action-status",
        ),
    ],
)
@pytest.mark.asyncio
async def test_repeated_successful_reads_of_other_agents_retire_nothing(
    agent: AgentName, stage: StageName, tool: str, arguments: str, output: object
) -> None:
    scope = _scope(h.registry_with(**{tool: h.returning(output)}))
    scope.capture(
        stage=StageName.RESOLUTION, result=_ok(h.authorization()), raw_arguments=h.PROPOSAL_JSON
    )
    context = scope.stage_context(stage=stage, agent=agent, stage_tool_budget=4)

    for _ in range(2):
        result = await context.invoke_tool(tool, arguments, provider_tool_call_id=None)
        assert json.loads(result)["status"] == "ok"

    assert all(context.tool_enabled(name) for name in scope.registry.tools_for(agent))
