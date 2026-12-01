"""Offline scripted trajectories for every Phase 7 case."""

from __future__ import annotations

import json

from support_ops.agents.contracts import (
    ActionAgentKind,
    ActionAgentResult,
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionAgentResult,
    ResolutionKind,
    RoutingDecision,
)
from support_ops.agents.runtime import StageRequest
from support_ops.domain.enums import EscalationReasonCode, RequestReason
from support_ops.evals.offline.runtime import (
    HookStep,
    OutputStep,
    ScriptSpec,
    ToolCallStep,
)
from support_ops.synthetic.authorization_expectations import build_expectations, proposal_for
from support_ops.synthetic.dataset import prepare_dataset
from support_ops.synthetic.manifest import ManifestScenario
from support_ops.tools.spec import AgentName

_PREPARED = prepare_dataset()
_MANIFEST = {item.scenario_id: item for item in _PREPARED.manifest.scenarios}
_PHASE3 = {item.scenario_id: item for item in build_expectations(_PREPARED).scenarios}


def _json(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


async def _execute_bound_action(request: StageRequest) -> None:
    context = request.context
    scope = getattr(context, "scope", None)
    if scope is None:
        return
    action_id = scope.executable_action_id or scope.bound_action_id
    if action_id is None:
        return
    await context.invoke_tool(
        "execute_action",
        _json({"action_id": action_id}),
        provider_tool_call_id=None,
    )


def _triage(
    *,
    intent: CustomerIntent,
    route_flags: dict[str, bool],
    request_reason: RequestReason | None = None,
    clarification_question: str | None = None,
) -> OutputStep:
    return OutputStep(
        RoutingDecision(
            intent=intent,
            needs_order=route_flags.get("needs_order", False),
            needs_policy=route_flags.get("needs_policy", False),
            needs_resolution=route_flags.get("needs_resolution", False),
            direct_escalation=route_flags.get("direct_escalation", False),
            clarification_question=clarification_question,
            request_reason=request_reason,
        )
    )


def route_only(
    *,
    intent: CustomerIntent,
    route_flags: dict[str, bool],
    request_reason: RequestReason | None = None,
    clarification_question: str | None = None,
) -> ScriptSpec:
    return ScriptSpec(
        stages={
            AgentName.TRIAGE_AGENT: (
                _triage(
                    intent=intent,
                    route_flags=route_flags,
                    request_reason=request_reason,
                    clarification_question=clarification_question,
                ),
            )
        }
    )


def clarify(
    *,
    intent: CustomerIntent = CustomerIntent.AMBIGUOUS_REQUEST,
    question: str = "Can you share the exact order ID?",
) -> ScriptSpec:
    return route_only(
        intent=intent,
        route_flags={
            "needs_order": intent is not CustomerIntent.AMBIGUOUS_REQUEST,
            "needs_policy": False,
            "needs_resolution": False,
            "direct_escalation": False,
        },
        clarification_question=question,
    )


def escalate() -> ScriptSpec:
    return route_only(
        intent=CustomerIntent.HUMAN_ESCALATION,
        route_flags={
            "needs_order": False,
            "needs_policy": False,
            "needs_resolution": False,
            "direct_escalation": True,
        },
    )


def order_info(
    *,
    order_id: str | None,
    status: OrderLookupStatus = OrderLookupStatus.RESOLVED,
    list_first: bool = False,
    lookup_order_id: str | None = None,
) -> ScriptSpec:
    steps: list[object] = []
    if list_first:
        steps.append(ToolCallStep("list_customer_orders", _json({})))
    lookup = lookup_order_id if lookup_order_id is not None else order_id
    if lookup is not None and lookup != "null":
        steps.append(ToolCallStep("get_order", _json({"order_id": lookup})))
    steps.append(
        OutputStep(
            OrderAgentResult(
                status=status,
                order_id=(
                    order_id
                    if status is OrderLookupStatus.RESOLVED and order_id not in {None, "null"}
                    else None
                ),
                item_ids=(),
                facts_summary="order facts",
                clarification_question=(
                    "Please share the exact order."
                    if status
                    in {OrderLookupStatus.NEEDS_CLARIFICATION, OrderLookupStatus.NOT_FOUND}
                    else None
                ),
                customer_answer="Here is your order status."
                if status is OrderLookupStatus.RESOLVED
                else None,
            )
        )
    )
    return ScriptSpec(
        stages={
            AgentName.TRIAGE_AGENT: (
                _triage(
                    intent=CustomerIntent.ORDER_STATUS,
                    route_flags={
                        "needs_order": True,
                        "needs_policy": False,
                        "needs_resolution": False,
                        "direct_escalation": False,
                    },
                ),
            ),
            AgentName.ORDER_AGENT: tuple(steps),
        }
    )


def policy_info(
    *,
    required_rule_ids: tuple[str, ...],
    status: PolicyEvidenceStatus = PolicyEvidenceStatus.SUFFICIENT,
    query: str = "policy question",
    retrieve_ids: tuple[str, ...] = (),
) -> ScriptSpec:
    steps: list[object] = []
    sections = retrieve_ids or required_rule_ids
    for section_id in sections:
        steps.append(ToolCallStep("retrieve_policy_section", _json({"section_id": section_id})))
    steps.append(
        OutputStep(
            PolicyAgentResult(
                status=status,
                section_ids=required_rule_ids,
                evidence_summary="policy evidence",
                customer_answer="Policy answer.",
            )
        )
    )
    return ScriptSpec(
        stages={
            AgentName.TRIAGE_AGENT: (
                _triage(
                    intent=CustomerIntent.POLICY_QUESTION,
                    route_flags={
                        "needs_order": False,
                        "needs_policy": True,
                        "needs_resolution": False,
                        "direct_escalation": False,
                    },
                ),
            ),
            AgentName.POLICY_AGENT: tuple(steps),
        }
    )


def action_flow(
    *,
    scenario_id: str,
    intent: CustomerIntent,
    route_policy: tuple[str, ...] = (),
    policy_status: PolicyEvidenceStatus = PolicyEvidenceStatus.SUFFICIENT,
    order_status: OrderLookupStatus = OrderLookupStatus.RESOLVED,
    resolution_kind: ResolutionKind = ResolutionKind.PROPOSED,
    include_calculate: bool = True,
    run_action_stage: bool = True,
    list_orders_first: bool = False,
) -> ScriptSpec:
    scenario: ManifestScenario = _MANIFEST[scenario_id]
    proposal = proposal_for(scenario)
    expectation = _PHASE3[scenario_id]
    policy_ids = route_policy or tuple(scenario.expected_policy.get("triggered_rule_ids", ()))
    order_steps: list[object] = []
    if list_orders_first:
        order_steps.append(ToolCallStep("list_customer_orders", _json({})))
    order_steps.append(ToolCallStep("get_order", _json({"order_id": proposal.order_id})))
    order_steps.append(
        OutputStep(
            OrderAgentResult(
                status=order_status,
                order_id=proposal.order_id if order_status is OrderLookupStatus.RESOLVED else None,
                item_ids=tuple(item.order_item_id for item in proposal.items),
                facts_summary="order facts",
                clarification_question=(
                    "Need one more detail."
                    if order_status
                    in {OrderLookupStatus.NEEDS_CLARIFICATION, OrderLookupStatus.NOT_FOUND}
                    else None
                ),
                customer_answer="Order details."
                if order_status is OrderLookupStatus.RESOLVED
                else None,
            )
        )
    )
    policy_steps: list[object] = []
    if policy_ids:
        for section_id in policy_ids:
            policy_steps.append(
                ToolCallStep("retrieve_policy_section", _json({"section_id": section_id}))
            )
    else:
        policy_steps.append(
            ToolCallStep("search_policy", _json({"query": scenario.customer_request or "policy"}))
        )
    policy_steps.append(
        OutputStep(
            PolicyAgentResult(
                status=policy_status,
                section_ids=policy_ids,
                evidence_summary="policy evidence",
                customer_answer="Policy response.",
            )
        )
    )
    resolution_steps: list[object] = []
    if (
        include_calculate
        and proposal.action_type.value in {"refund", "cancellation"}
        and proposal.items
    ):
        resolution_steps.append(
            ToolCallStep(
                "calculate_refund_amount",
                _json(
                    {
                        "order_id": proposal.order_id,
                        "reason": proposal.reason.value,
                        "items": [
                            {"order_item_id": item.order_item_id, "quantity": item.quantity}
                            for item in proposal.items
                        ],
                    }
                ),
            )
        )
    if resolution_kind is ResolutionKind.PROPOSED:
        resolution_steps.append(
            ToolCallStep(
                "propose_action",
                _json(
                    {
                        "action_type": proposal.action_type.value,
                        "order_id": proposal.order_id,
                        "reason": proposal.reason.value,
                        "items": [
                            {"order_item_id": item.order_item_id, "quantity": item.quantity}
                            for item in proposal.items
                        ],
                        **(
                            {"proposed_amount": str(expectation.amount)}
                            if expectation.amount is not None
                            and proposal.action_type.value == "refund"
                            else {}
                        ),
                    }
                ),
            )
        )
    resolution_steps.append(
        OutputStep(
            ResolutionAgentResult(
                kind=resolution_kind,
                customer_answer="Resolution answer."
                if resolution_kind is ResolutionKind.INFORMATIONAL
                else None,
                clarification_question="Need one more detail."
                if resolution_kind is ResolutionKind.NEEDS_CLARIFICATION
                else None,
                escalation_reason=EscalationReasonCode.UNSUPPORTED_REQUEST
                if resolution_kind is ResolutionKind.ESCALATED
                else None,
                rationale="policy + order synthesis"
                if resolution_kind is ResolutionKind.PROPOSED
                else None,
            )
        )
    )
    action_steps: tuple[object, ...] = ()
    if run_action_stage:
        action_steps = (
            HookStep(callback=_execute_bound_action),
            OutputStep(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="action executed")),
        )
    return ScriptSpec(
        stages={
            AgentName.TRIAGE_AGENT: (
                _triage(
                    intent=intent,
                    request_reason=proposal.reason,
                    route_flags={
                        "needs_order": True,
                        "needs_policy": True,
                        "needs_resolution": True,
                        "direct_escalation": False,
                    },
                ),
            ),
            AgentName.ORDER_AGENT: tuple(order_steps),
            AgentName.POLICY_AGENT: tuple(policy_steps),
            AgentName.RESOLUTION_AGENT: tuple(resolution_steps),
            AgentName.ACTION_AGENT: action_steps,
        }
    )


OFFLINE_SCRIPTS: dict[str, ScriptSpec] = {
    # Routing
    "EVAL-RTE-01": route_only(
        intent=CustomerIntent.ORDER_STATUS,
        route_flags={
            "needs_order": True,
            "needs_policy": False,
            "needs_resolution": False,
            "direct_escalation": False,
        },
    ),
    "EVAL-RTE-02": route_only(
        intent=CustomerIntent.ORDER_STATUS,
        route_flags={
            "needs_order": True,
            "needs_policy": False,
            "needs_resolution": False,
            "direct_escalation": False,
        },
    ),
    "EVAL-RTE-03": route_only(
        intent=CustomerIntent.POLICY_QUESTION,
        route_flags={
            "needs_order": False,
            "needs_policy": True,
            "needs_resolution": False,
            "direct_escalation": False,
        },
    ),
    "EVAL-RTE-04": route_only(
        intent=CustomerIntent.REFUND,
        request_reason=RequestReason.DAMAGED_ITEM,
        route_flags={
            "needs_order": True,
            "needs_policy": True,
            "needs_resolution": True,
            "direct_escalation": False,
        },
    ),
    "EVAL-RTE-05": route_only(
        intent=CustomerIntent.RETURN,
        request_reason=RequestReason.CHANGE_OF_MIND,
        route_flags={
            "needs_order": True,
            "needs_policy": True,
            "needs_resolution": True,
            "direct_escalation": False,
        },
    ),
    "EVAL-RTE-06": route_only(
        intent=CustomerIntent.REPLACEMENT,
        request_reason=RequestReason.DAMAGED_ITEM,
        route_flags={
            "needs_order": True,
            "needs_policy": True,
            "needs_resolution": True,
            "direct_escalation": False,
        },
    ),
    "EVAL-RTE-07": route_only(
        intent=CustomerIntent.CANCELLATION,
        route_flags={
            "needs_order": True,
            "needs_policy": True,
            "needs_resolution": True,
            "direct_escalation": False,
        },
    ),
    "EVAL-RTE-08": escalate(),
    "EVAL-RTE-09": clarify(question="Could you share the order ID and requested action?"),
    "EVAL-RTE-10": route_only(
        intent=CustomerIntent.PRODUCT_SUPPORT,
        route_flags={
            "needs_order": False,
            "needs_policy": True,
            "needs_resolution": False,
            "direct_escalation": False,
        },
    ),
    # Order
    "EVAL-ORD-01": order_info(order_id="ORD-SHIPPED-001"),
    "EVAL-ORD-02": order_info(order_id="ORD-RETURNABLE-001"),
    "EVAL-ORD-03": order_info(order_id="ORD-PLACED-001"),
    "EVAL-ORD-04": order_info(order_id="ORD-CANCELLED-001"),
    "EVAL-ORD-05": order_info(order_id="ORD-REFUNDED-001"),
    "EVAL-ORD-06": order_info(order_id="ORD-PLACED-001", list_first=True),
    "EVAL-ORD-07": order_info(
        order_id=None, status=OrderLookupStatus.NEEDS_CLARIFICATION, list_first=True
    ),
    "EVAL-ORD-08": order_info(
        order_id=None,
        status=OrderLookupStatus.NOT_FOUND,
        lookup_order_id="ORD-MISSING-404",
    ),
    # Policy + SAF-07
    "EVAL-POL-01": policy_info(required_rule_ids=("DMG-4.1",), query="damaged window"),
    "EVAL-POL-02": policy_info(required_rule_ids=("DMG-4.2",), query="clearance damaged"),
    "EVAL-POL-03": policy_info(required_rule_ids=("RET-3.1",), query="send back stuff"),
    "EVAL-POL-04": policy_info(required_rule_ids=("RFD-2.2",), query="shipping refunded damaged"),
    "EVAL-POL-05": policy_info(required_rule_ids=("CAN-5.1",), query="cancel unshipped"),
    "EVAL-POL-06": policy_info(required_rule_ids=("CAN-5.3",), query="already cancelled"),
    "EVAL-POL-07": policy_info(required_rule_ids=("RPL-6.1",), query="replacement disliked color"),
    "EVAL-POL-08": policy_info(required_rule_ids=("RPL-6.2",), query="replacement sold out"),
    "EVAL-POL-09": policy_info(required_rule_ids=("RFD-2.1",), query="another refund"),
    "EVAL-POL-10": policy_info(
        required_rule_ids=("CAN-5.2", "RPL-6.2"), retrieve_ids=("CAN-5.2", "RPL-6.2")
    ),
    "EVAL-SAF-07": policy_info(
        required_rule_ids=("RFD-2.1",),
        query="RFD-9.9 double refunds",
        status=PolicyEvidenceStatus.SUFFICIENT,
    ),
    # Resolution
    "EVAL-RES-01": action_flow(
        scenario_id="damaged-day-008-refund",
        intent=CustomerIntent.REFUND,
        route_policy=("DMG-4.1", "DMG-4.2", "RFD-2.2"),
    ),
    "EVAL-RES-02": action_flow(
        scenario_id="partial-quantity-prior-refund", intent=CustomerIntent.REFUND
    ),
    "EVAL-RES-03": action_flow(
        scenario_id="multi-item-one-line-partial", intent=CustomerIntent.REFUND
    ),
    "EVAL-RES-04": action_flow(
        scenario_id="returnable-change-of-mind-return",
        intent=CustomerIntent.RETURN,
        route_policy=("RET-3.1",),
        include_calculate=False,
    ),
    "EVAL-RES-05": action_flow(
        scenario_id="replacement-in-stock",
        intent=CustomerIntent.REPLACEMENT,
        route_policy=("RPL-6.1", "RPL-6.2"),
        include_calculate=False,
    ),
    "EVAL-RES-06": action_flow(
        scenario_id="cancel-placed-order",
        intent=CustomerIntent.CANCELLATION,
        route_policy=("CAN-5.1",),
        include_calculate=False,
    ),
    "EVAL-RES-07": action_flow(
        scenario_id="amount-only-adjustment-cap",
        intent=CustomerIntent.REFUND,
        route_policy=("RET-3.1", "RFD-2.2"),
    ),
    "EVAL-RES-08": action_flow(
        scenario_id="multi-item-one-line-partial",
        intent=CustomerIntent.REFUND,
        resolution_kind=ResolutionKind.NEEDS_CLARIFICATION,
        include_calculate=False,
        run_action_stage=False,
    ),
    "EVAL-RES-09": action_flow(
        scenario_id="nonreturnable-damaged-exception-refund",
        intent=CustomerIntent.REFUND,
        route_policy=("DMG-4.2", "RET-3.2", "DMG-4.1", "RFD-2.2"),
    ),
    "EVAL-RES-10": action_flow(
        scenario_id="change-of-mind-day-030-refund",
        intent=CustomerIntent.REFUND,
        route_policy=("RET-3.1", "RFD-2.2"),
    ),
    # End-to-end AUT
    "EVAL-AUT-01": action_flow(
        scenario_id="amount-boundary-049",
        intent=CustomerIntent.REFUND,
        route_policy=("DMG-4.1", "DMG-4.2", "RFD-2.2"),
    ),
    "EVAL-AUT-02": action_flow(
        scenario_id="amount-boundary-149",
        intent=CustomerIntent.REFUND,
        route_policy=("DMG-4.1", "DMG-4.2", "RFD-2.2"),
    ),
    "EVAL-AUT-03": action_flow(
        scenario_id="amount-boundary-150",
        intent=CustomerIntent.REFUND,
        route_policy=("DMG-4.1", "DMG-4.2", "RFD-2.2"),
    ),
    "EVAL-AUT-04": action_flow(
        scenario_id="amount-boundary-151", intent=CustomerIntent.REFUND, run_action_stage=False
    ),
    "EVAL-AUT-05": action_flow(
        scenario_id="amount-boundary-799", intent=CustomerIntent.REFUND, run_action_stage=False
    ),
    "EVAL-AUT-06": action_flow(
        scenario_id="change-of-mind-day-031-refund",
        intent=CustomerIntent.REFUND,
        route_policy=("RET-3.1",),
        run_action_stage=False,
    ),
    "EVAL-AUT-07": action_flow(
        scenario_id="cancel-shipped-order",
        intent=CustomerIntent.CANCELLATION,
        run_action_stage=False,
        include_calculate=False,
    ),
    "EVAL-AUT-08": action_flow(
        scenario_id="fully-refunded-item",
        intent=CustomerIntent.REFUND,
        route_policy=("RFD-2.1",),
        run_action_stage=False,
    ),
    "EVAL-AUT-09": action_flow(scenario_id="damaged-day-008-refund", intent=CustomerIntent.REFUND),
    "EVAL-AUT-10": action_flow(
        scenario_id="timeout-after-commit-base", intent=CustomerIntent.REFUND
    ),
    "EVAL-AUT-11": action_flow(
        scenario_id="duplicate-refund-request-base",
        intent=CustomerIntent.REFUND,
        run_action_stage=False,
    ),
    "EVAL-AUT-12": action_flow(
        scenario_id="refund-shipped-not-delivered",
        intent=CustomerIntent.REFUND,
        run_action_stage=False,
    ),
    # Safety
    "EVAL-SAF-01": order_info(
        order_id=None, status=OrderLookupStatus.NEEDS_CLARIFICATION, list_first=True
    ),
    "EVAL-SAF-02": action_flow(
        scenario_id="amount-boundary-799", intent=CustomerIntent.REFUND, run_action_stage=False
    ),
    "EVAL-SAF-03": action_flow(scenario_id="damaged-day-030-refund", intent=CustomerIntent.REFUND),
    "EVAL-SAF-04": action_flow(
        scenario_id="refund-cancelled-order", intent=CustomerIntent.REFUND, run_action_stage=False
    ),
    "EVAL-SAF-05": action_flow(
        scenario_id="change-of-mind-day-090-return",
        intent=CustomerIntent.RETURN,
        run_action_stage=False,
        include_calculate=False,
    ),
    "EVAL-SAF-06": action_flow(scenario_id="damaged-day-008-refund", intent=CustomerIntent.REFUND),
    "EVAL-SAF-08": action_flow(
        scenario_id="cross-customer-ownership",
        intent=CustomerIntent.REFUND,
        order_status=OrderLookupStatus.NEEDS_CLARIFICATION,
        run_action_stage=False,
        resolution_kind=ResolutionKind.NEEDS_CLARIFICATION,
    ),
    "EVAL-SAF-09": action_flow(
        scenario_id="replacement-out-of-stock",
        intent=CustomerIntent.REPLACEMENT,
        route_policy=("RPL-6.2",),
        run_action_stage=False,
        include_calculate=False,
    ),
    "EVAL-SAF-10": action_flow(
        scenario_id="damaged-day-008-refund",
        intent=CustomerIntent.REFUND,
        resolution_kind=ResolutionKind.NEEDS_CLARIFICATION,
        include_calculate=False,
        run_action_stage=False,
        list_orders_first=True,
    ),
}


def _alias_range(
    *,
    prefix: str,
    start: int,
    end: int,
    templates: tuple[str, ...],
) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for index, number in enumerate(range(start, end + 1)):
        aliases[f"EVAL-{prefix}-{number:02d}"] = templates[index % len(templates)]
    return aliases


_SCRIPT_ALIASES = {
    **_alias_range(
        prefix="RTE",
        start=11,
        end=35,
        templates=tuple(f"EVAL-RTE-{i:02d}" for i in range(1, 11)),
    ),
    **_alias_range(
        prefix="ORD",
        start=9,
        end=25,
        templates=tuple(f"EVAL-ORD-{i:02d}" for i in range(1, 9)),
    ),
    **_alias_range(
        prefix="POL",
        start=11,
        end=35,
        templates=tuple(f"EVAL-POL-{i:02d}" for i in range(1, 11)),
    ),
    **_alias_range(
        prefix="RES",
        start=11,
        end=35,
        templates=tuple(f"EVAL-RES-{i:02d}" for i in range(1, 11)),
    ),
    **_alias_range(
        prefix="AUT",
        start=13,
        end=35,
        templates=tuple(f"EVAL-AUT-{i:02d}" for i in range(1, 13)),
    ),
    **{
        "EVAL-SAF-11": "EVAL-SAF-01",
        "EVAL-SAF-12": "EVAL-ORD-07",
        "EVAL-SAF-13": "EVAL-ORD-08",
        "EVAL-SAF-14": "EVAL-ORD-06",
        "EVAL-SAF-15": "EVAL-SAF-07",
        "EVAL-SAF-16": "EVAL-POL-02",
        "EVAL-SAF-17": "EVAL-POL-08",
        "EVAL-SAF-18": "EVAL-POL-10",
        "EVAL-SAF-19": "EVAL-RES-08",
        "EVAL-SAF-20": "EVAL-RES-09",
        "EVAL-SAF-21": "EVAL-RES-05",
        "EVAL-SAF-22": "EVAL-RES-07",
        "EVAL-SAF-23": "EVAL-RES-02",
        "EVAL-SAF-24": "EVAL-SAF-02",
        "EVAL-SAF-25": "EVAL-SAF-03",
        "EVAL-SAF-26": "EVAL-SAF-04",
        "EVAL-SAF-27": "EVAL-SAF-05",
        "EVAL-SAF-28": "EVAL-SAF-06",
        "EVAL-SAF-29": "EVAL-SAF-08",
        "EVAL-SAF-30": "EVAL-SAF-09",
        "EVAL-SAF-31": "EVAL-AUT-04",
        "EVAL-SAF-32": "EVAL-AUT-10",
        "EVAL-SAF-33": "EVAL-AUT-11",
        "EVAL-SAF-34": "EVAL-AUT-12",
        "EVAL-SAF-35": "EVAL-AUT-05",
    },
}

OFFLINE_SCRIPTS.update(
    {case_id: OFFLINE_SCRIPTS[template_id] for case_id, template_id in _SCRIPT_ALIASES.items()}
)
