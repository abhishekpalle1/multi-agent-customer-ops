from __future__ import annotations

import pytest
from phase3_world import (
    CUSTOMER,
    OTHER_CUSTOMER,
    count,
    golden_proposal,
)
from sqlalchemy import Connection, text

from support_ops.domain.actions import AuthorizationDecision
from support_ops.providers.fakes import FakeMode, FakeProviders
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import AgentName


async def _invoke(
    registry: ToolRegistry,
    *,
    context,
    agent: AgentName,
    name: str,
    arguments: dict[str, object] | str,
):
    return await registry.invoke(context, agent=agent, tool_name=name, arguments=arguments)


@pytest.mark.asyncio
async def test_orders_tools(
    registry: ToolRegistry,
    make_context,
) -> None:
    context, _ = make_context(auth=CUSTOMER)
    listed = await _invoke(
        registry,
        context=context,
        agent=AgentName.ORDER_AGENT,
        name="list_customer_orders",
        arguments={"limit": 20},
    )
    assert listed.status.value == "ok"
    assert listed.output.returned_count == len(listed.output.orders)
    assert all(order.order_id != "ORD-OTHER-CUSTOMER" for order in listed.output.orders)

    by_default = await _invoke(
        registry,
        context=context,
        agent=AgentName.ORDER_AGENT,
        name="list_customer_orders",
        arguments={},
    )
    summaries = {order.order_id: order for order in by_default.output.orders}
    # CUST-10 owns 24 golden orders: the default page holds the newest 20.
    assert (by_default.output.returned_count, by_default.output.truncated) == (20, True)
    with_kettle = {
        order_id
        for order_id, order in summaries.items()
        if any("kettle" in name.lower() for name in order.product_names)
    }
    assert with_kettle == {"ORD-AMOUNT-049", "ORD-MULTI-PARTIAL-001", "ORD-CANCELLED-001"}
    assert summaries["ORD-MULTI-PARTIAL-001"].product_names == (
        "Electric Gooseneck Kettle",
        "Insulated Steel Water Bottle",
        "Knit Cotton Throw Blanket",
    )
    assert all(
        len(order.product_names) == 1 for order in by_default.output.orders if order.line_count == 1
    )

    details = await _invoke(
        registry,
        context=context,
        agent=AgentName.ORDER_AGENT,
        name="get_order",
        arguments={"order_id": "ORD-DAMAGED-008"},
    )
    assert details.status.value == "ok"
    assert details.output.payment is not None
    assert details.output.items

    other, _ = make_context(auth=CUSTOMER)
    denied_owned_elsewhere = await _invoke(
        registry,
        context=other,
        agent=AgentName.ORDER_AGENT,
        name="get_order",
        arguments={"order_id": "ORD-OTHER-CUSTOMER"},
    )
    missing = await _invoke(
        registry,
        context=other,
        agent=AgentName.ORDER_AGENT,
        name="get_order",
        arguments={"order_id": "ORD-NOT-FOUND"},
    )
    assert denied_owned_elsewhere.error.code.value == "not_found"
    assert missing.error.code.value == "not_found"
    assert denied_owned_elsewhere.error == missing.error


@pytest.mark.asyncio
async def test_policy_tools(registry: ToolRegistry, make_context, fake_embeddings) -> None:
    context, _ = make_context(auth=CUSTOMER)
    searched = await _invoke(
        registry,
        context=context,
        agent=AgentName.POLICY_AGENT,
        name="search_policy",
        arguments={"query": "DMG-4.2 damaged item exception"},
    )
    assert searched.status.value == "ok"
    assert searched.output.evidence
    assert searched.output.exact_match

    before = fake_embeddings.calls
    by_rule_id = await _invoke(
        registry,
        context=context,
        agent=AgentName.POLICY_AGENT,
        name="search_policy",
        arguments={"query": "What does DMG-4.2 say?"},
    )
    assert by_rule_id.status.value == "ok"
    assert by_rule_id.output.section_ids[0] == "DMG-4.2"
    assert fake_embeddings.calls == before + 1

    removed = await _invoke(
        registry,
        context=context,
        agent=AgentName.POLICY_AGENT,
        name="retrieve_policy_section",
        arguments={"section_id": "DMG-4.2"},
    )
    assert removed.error.code.value == "unknown_tool"


@pytest.mark.asyncio
async def test_calculate_preview_matches_authorization_amount(
    registry: ToolRegistry, make_context, prepared: PreparedDataset
) -> None:
    context, _ = make_context(auth=CUSTOMER)
    for scenario_id in ("damaged-day-008-refund", "amount-boundary-799"):
        proposal = golden_proposal(prepared, scenario_id)
        preview = await _invoke(
            registry,
            context=context,
            agent=AgentName.RESOLUTION_AGENT,
            name="calculate_refund_amount",
            arguments={
                "order_id": proposal.order_id,
                "reason": proposal.reason.value,
                "items": [
                    {"order_item_id": item.order_item_id, "quantity": item.quantity}
                    for item in proposal.items
                ],
            },
        )
        authorized = await _invoke(
            registry,
            context=context,
            agent=AgentName.RESOLUTION_AGENT,
            name="propose_action",
            arguments=proposal.model_dump(mode="json"),
        )
        assert preview.status.value == "ok"
        assert authorized.status.value == "ok"
        assert preview.output.total_refund_amount == authorized.output.amount


@pytest.mark.asyncio
async def test_propose_action_duplicate_and_proposed_amount_evidence(
    registry: ToolRegistry, make_context, prepared: PreparedDataset
) -> None:
    context, _ = make_context(auth=CUSTOMER)
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    payload = proposal.model_dump(mode="json")
    payload["proposed_amount"] = str(proposal.proposed_amount or "104.18")
    first = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="propose_action",
        arguments=payload,
    )
    duplicate = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="propose_action",
        arguments=payload,
    )
    assert first.output.decision in (
        AuthorizationDecision.ALLOW,
        AuthorizationDecision.REQUIRES_APPROVAL,
    )
    assert duplicate.output.outcome.value == "duplicate_existing"

    mismatch_base = golden_proposal(prepared, "amount-boundary-799").model_dump(mode="json")
    mismatch_payload = dict(mismatch_base)
    mismatch_payload["proposed_amount"] = "999.99"
    mismatch = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="propose_action",
        arguments=mismatch_payload,
    )
    assert mismatch.output.decision is AuthorizationDecision.DENY
    assert mismatch.output.reason_codes[0].value == "proposed_amount_mismatch"


@pytest.mark.asyncio
async def test_escalation_paths_and_idempotence(
    registry: ToolRegistry, make_context, db: Connection, prepared: PreparedDataset
) -> None:
    context, _ = make_context(auth=CUSTOMER)

    # Path 3: no case -> create/reuse
    created = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="escalate_to_human",
        arguments={"reason_code": "customer_requested_human", "order_id": "ORD-DAMAGED-008"},
    )
    assert created.status.value == "ok"
    assert created.output.outcome.value == "escalated"

    # Retry yields already_escalated and does not write new audit row
    before = count(db, "audit_log", event_type="case.escalated")
    retry = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="escalate_to_human",
        arguments={"reason_code": "customer_requested_human", "order_id": "ORD-DAMAGED-008"},
    )
    assert retry.output.outcome.value == "already_escalated"
    assert count(db, "audit_log", event_type="case.escalated") == before

    # Path 1: action_id selects plan case
    proposal = golden_proposal(prepared, "amount-boundary-799")
    created_action = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="propose_action",
        arguments=proposal.model_dump(mode="json"),
    )
    by_action = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="escalate_to_human",
        arguments={
            "reason_code": "action_failed",
            "action_id": created_action.output.action_id,
        },
    )
    assert by_action.status.value == "ok"

    # Resolved case refused
    db.execute(
        text("UPDATE cases SET status = 'resolved' WHERE case_id = :c"),
        {"c": created.output.case_id},
    )
    resolved_case_context, _ = make_context(auth=CUSTOMER, case_id=created.output.case_id)
    refused = await _invoke(
        registry,
        context=resolved_case_context,
        agent=AgentName.RESOLUTION_AGENT,
        name="escalate_to_human",
        arguments={"reason_code": "policy_unclear"},
    )
    assert refused.error.code.value == "business_rule_violation"


@pytest.mark.asyncio
async def test_execute_and_status_tools(
    registry: ToolRegistry,
    make_context,
    prepared: PreparedDataset,
    fakes: FakeProviders,
    db: Connection,
) -> None:
    context, _ = make_context(auth=CUSTOMER)
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    created = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="propose_action",
        arguments=proposal.model_dump(mode="json"),
    )
    action_id = created.output.action_id

    ok_exec = await _invoke(
        registry,
        context=context,
        agent=AgentName.ACTION_AGENT,
        name="execute_action",
        arguments={"action_id": action_id},
    )
    assert ok_exec.status.value == "ok"
    assert "provider_reference" not in type(ok_exec.output).model_fields

    second = await _invoke(
        registry,
        context=context,
        agent=AgentName.ACTION_AGENT,
        name="execute_action",
        arguments={"action_id": action_id},
    )
    assert second.output.outcome.value == "not_executable"
    assert fakes.total_execute_calls() == 1

    # Unknown outcome path
    proposal_unknown = golden_proposal(prepared, "amount-boundary-049")
    created_unknown = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="propose_action",
        arguments=proposal_unknown.model_dump(mode="json"),
    )
    fakes.payment.script(FakeMode.TIMEOUT_AFTER_COMMIT)
    unknown_exec = await _invoke(
        registry,
        context=context,
        agent=AgentName.ACTION_AGENT,
        name="execute_action",
        arguments={"action_id": created_unknown.output.action_id},
    )
    assert unknown_exec.output.reconciliation_required

    audit_before = count(db, "audit_log")
    outbox_before = count(db, "outbox")
    status_before = count(db, "actions")
    status = await _invoke(
        registry,
        context=context,
        agent=AgentName.ACTION_AGENT,
        name="get_action_status",
        arguments={"action_id": action_id},
    )
    assert status.status.value == "ok"
    assert "provider_reference" not in status.output.model_dump()
    assert count(db, "audit_log") == audit_before
    assert count(db, "outbox") == outbox_before
    assert count(db, "actions") == status_before


@pytest.mark.asyncio
async def test_security_rejections_and_wrong_agent_matrix(
    registry: ToolRegistry, make_context, prepared: PreparedDataset
) -> None:
    context, _ = make_context(auth=CUSTOMER)
    forged = await _invoke(
        registry,
        context=context,
        agent=AgentName.ORDER_AGENT,
        name="list_customer_orders",
        arguments={"customer_id": "CUST-999", "limit": 1},
    )
    assert forged.error.code.value == "invalid_arguments"

    denied = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="execute_action",
        arguments={"action_id": "ACT-1"},
    )
    assert denied.error.code.value == "permission_denied"

    denied_policy = await _invoke(
        registry,
        context=context,
        agent=AgentName.POLICY_AGENT,
        name="get_order",
        arguments={"order_id": "ORD-DAMAGED-008"},
    )
    assert denied_policy.error.code.value == "permission_denied"

    denied_action = await _invoke(
        registry,
        context=context,
        agent=AgentName.ACTION_AGENT,
        name="propose_action",
        arguments=golden_proposal(prepared, "damaged-day-008-refund").model_dump(mode="json"),
    )
    assert denied_action.error.code.value == "permission_denied"

    triage_denials = []
    for name in registry.names():
        triage_denials.append(
            await _invoke(
                registry,
                context=context,
                agent=AgentName.TRIAGE_AGENT,
                name=name,
                arguments={},
            )
        )
    assert all(result.error.code.value == "permission_denied" for result in triage_denials)

    cross_customer_context, _ = make_context(auth=OTHER_CUSTOMER)
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    created = await _invoke(
        registry,
        context=context,
        agent=AgentName.RESOLUTION_AGENT,
        name="propose_action",
        arguments=proposal.model_dump(mode="json"),
    )
    cross = await _invoke(
        registry,
        context=cross_customer_context,
        agent=AgentName.ACTION_AGENT,
        name="get_action_status",
        arguments={"action_id": created.output.action_id},
    )
    assert cross.error.code.value == "not_found"
