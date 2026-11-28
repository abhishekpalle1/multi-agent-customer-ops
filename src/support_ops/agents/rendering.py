"""Input and customer-message rendering helpers."""

import json

from support_ops.agents.contracts import ActionRef, EscalationRef, RunErrorCode, RunOutcome


def render_stage_input(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def compose_customer_message(
    *,
    outcome: RunOutcome,
    informational_text: str | None = None,
    clarification_question: str | None = None,
    action: ActionRef | None = None,
    escalation: EscalationRef | None = None,
    error_code: RunErrorCode | None = None,
) -> str:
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
        suffix = f" ({error_code.value})" if error_code is not None else ""
        message = f"We hit an internal issue while processing your request{suffix}."
    return message[:1200]
