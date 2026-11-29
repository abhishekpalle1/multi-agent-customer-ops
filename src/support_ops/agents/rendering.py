"""Rendering: what each agent and the customer see.

The information-exposure boundary. Builds the bounded, minimized input for each agent stage
(never customer, case, trace, supervisor, idempotency, or provider identifiers) and the
deterministic customer-facing message for each outcome.
"""

import json
from collections.abc import Sequence
from typing import Final

from support_ops.agents.contracts import (
    ActionRef,
    EscalationRef,
    OrderAgentResult,
    PolicyAgentResult,
    RoutingDecision,
    RunOutcome,
)
from support_ops.domain.actions import AuthorizationResult, ProposedAction
from support_ops.rag.contracts import PolicyEvidence
from support_ops.tools.contracts import OrderDetails

MAX_RESOLUTION_CITATIONS: Final = 5
MAX_CITATION_CONTENT_CHARS: Final = 1500
MAX_CUSTOMER_MESSAGE_CHARS: Final = 1200
INTERNAL_ERROR_MESSAGE: Final = (
    "Sorry, something went wrong while processing your request. Please try again later."
)


def render_stage_input(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def triage_input(customer_message: str) -> dict[str, object]:
    return {"customer_message": customer_message}


def specialist_input(
    customer_message: str, triage: RoutingDecision, *, answer_customer: bool
) -> dict[str, object]:
    """Order and Policy stage payload."""
    return {
        "customer_message": customer_message,
        "routing": routing_payload(triage),
        "answer_customer": answer_customer,
    }


def routing_payload(triage: RoutingDecision) -> dict[str, object]:
    return {
        "intent": triage.intent.value,
        "request_reason": triage.request_reason.value if triage.request_reason else None,
    }


def resolution_input(
    *,
    mode: str,
    customer_message: str,
    triage: RoutingDecision,
    order: OrderAgentResult | None,
    policy: PolicyAgentResult | None,
    verified_order: OrderDetails | None,
    policy_evidence: Sequence[PolicyEvidence],
) -> dict[str, object]:
    """Resolution stage payload. ``verified_order`` and ``citations`` come only from tool
    outputs captured in the Order and Policy stages, never from agent prose."""
    return {
        "mode": mode,
        "customer_message": customer_message,
        "routing": routing_payload(triage),
        "order": {
            "status": order.status.value if order is not None else None,
            "order_id": order.order_id if order is not None else None,
            "facts_summary": order.facts_summary if order is not None else None,
        },
        "verified_order": _verified_order_payload(verified_order),
        "policy": {
            "status": policy.status.value if policy is not None else None,
            "evidence_summary": policy.evidence_summary if policy is not None else None,
        },
        "citations": _citation_payloads(policy, policy_evidence),
    }


def action_input(
    authorization: AuthorizationResult, proposal: ProposedAction | None
) -> dict[str, object]:
    """Action stage payload: the authorized action only, no customer text."""
    return {
        "action_id": authorization.action_id,
        "action_type": proposal.action_type.value if proposal is not None else None,
        "decision": "allow",
        "action_status": "authorized",
        "amount": str(authorization.amount) if authorization.amount is not None else None,
        "currency": authorization.currency.value if authorization.currency is not None else None,
    }


def _verified_order_payload(order: OrderDetails | None) -> dict[str, object] | None:
    if order is None:
        return None
    return {
        "order_id": order.order_id,
        "status": order.status.value,
        "delivered_at": order.model_dump(mode="json")["delivered_at"],
        "items": [
            {
                "order_item_id": item.order_item_id,
                "product_name": item.product_name,
                "category": item.category,
                "quantity": item.quantity,
                "refundable_quantity": item.refundable_quantity,
                "is_returnable": item.is_returnable,
            }
            for item in order.items
        ],
    }


def _citation_payloads(
    policy: PolicyAgentResult | None, evidence: Sequence[PolicyEvidence]
) -> list[dict[str, object]]:
    """Up to five sections the Policy agent cited that the tools actually returned, in the
    agent's order, with their captured text joined by section part."""
    if policy is None:
        return []
    by_section: dict[str, list[PolicyEvidence]] = {}
    for item in evidence:
        if item.section_id is not None:
            by_section.setdefault(item.section_id, []).append(item)
    citations: list[dict[str, object]] = []
    for section_id in policy.section_ids:
        chunks = by_section.get(section_id)
        if not chunks:
            continue
        unique = {chunk.chunk_id: chunk for chunk in chunks}
        ordered = sorted(unique.values(), key=lambda chunk: chunk.section_part)
        content = "\n".join(chunk.content for chunk in ordered)
        citations.append(
            {
                "section_id": section_id,
                "citation": ordered[0].citation[:300],
                "content": content[:MAX_CITATION_CONTENT_CHARS],
            }
        )
        if len(citations) == MAX_RESOLUTION_CITATIONS:
            break
    return citations


def compose_customer_message(
    *,
    outcome: RunOutcome,
    informational_text: str | None = None,
    clarification_question: str | None = None,
    action: ActionRef | None = None,
    escalation: EscalationRef | None = None,
) -> str:
    """Deterministic templates for action, escalation, and error outcomes. Agent prose is
    used only for informational answers and clarification questions. Internal errors get
    one generic message: the structured ``RunErrorCode`` stays on the result only."""
    if outcome is RunOutcome.COMPLETED:
        if action is not None and action.action_id is not None:
            message = f"Your request is complete. Action {action.action_id} succeeded."
        else:
            message = informational_text or "Your request is complete."
    elif outcome is RunOutcome.NEEDS_CLARIFICATION:
        message = clarification_question or "I need one more detail to complete this request."
    elif outcome is RunOutcome.ESCALATED:
        case_id = escalation.case_id if escalation is not None else "your case"
        message = f"I've escalated this to a human specialist. Reference: {case_id}."
    elif outcome is RunOutcome.DENIED:
        message = "I could not approve this request based on verified account and policy checks."
    elif outcome is RunOutcome.REQUIRES_APPROVAL:
        message = "Your request is pending supervisor approval."
    elif outcome is RunOutcome.EXECUTION_FAILED:
        message = "I could not complete the action due to an execution failure."
    elif outcome is RunOutcome.RECONCILIATION_REQUIRED:
        message = (
            "We received an uncertain execution result and are reconciling it before confirming."
        )
    else:
        message = INTERNAL_ERROR_MESSAGE
    return message[:MAX_CUSTOMER_MESSAGE_CHARS]
