"""Assembly: how captured authoritative evidence becomes the final result.

Projects captured tool outputs and deterministic reads into ``ActionRef``,
``EscalationRef``, ``PolicyCitation``, and ``CustomerOperationResult``. Agent prose never
becomes authoritative state here.
"""

import uuid
from datetime import datetime

from support_ops.agents.contracts import (
    ActionRef,
    AgentOutputs,
    CustomerOperationResult,
    EscalationRef,
    PolicyCitation,
    RouteKind,
    RunErrorCode,
    RunOutcome,
    StageName,
    StageRecord,
)
from support_ops.agents.run_scope import OperationRunScope
from support_ops.domain.enums import ActionStatus
from support_ops.tools.contracts import EscalateToHumanOutput
from support_ops.tools.spec import AgentName


def new_run_id() -> str:
    return f"RUN-{uuid.uuid4().hex}"


def build_action_ref(scope: OperationRunScope) -> ActionRef | None:
    """The action as known from the captured authorization, execution, and status reads.
    The most recent authoritative status wins: execution, then status read, then
    authorization."""
    auth = scope.authorization
    execution = scope.execution
    last_status = scope.last_status
    if auth is None and execution is None and last_status is None:
        return None
    status: ActionStatus | None
    if execution is not None:
        status = execution.action_status
    elif last_status is not None:
        status = last_status.action_status
    else:
        status = auth.action_status if auth is not None else None
    return ActionRef(
        action_id=auth.action_id if auth is not None else None,
        case_id=auth.case_id if auth is not None else scope.case_id,
        action_type=scope.proposal.action_type if scope.proposal is not None else None,
        decision=auth.decision if auth is not None else None,
        authorization_outcome=auth.outcome.value if auth is not None else None,
        action_status=status,
        approval_id=auth.approval_id if auth is not None else None,
        amount=auth.amount if auth is not None else None,
        shipping_amount=auth.shipping_amount if auth is not None else None,
        currency=auth.currency if auth is not None else None,
        reason_codes=tuple(code.value for code in auth.reason_codes) if auth is not None else (),
        triggered_rule_ids=tuple(auth.triggered_rule_ids) if auth is not None else (),
        execution_outcome=execution.outcome if execution is not None else None,
        failure_code=execution.failure_code if execution is not None else None,
        reconciliation_required=(
            execution.reconciliation_required
            if execution is not None
            else (last_status.reconciliation_required if last_status is not None else False)
        ),
    )


def build_escalation_ref(
    escalation: EscalateToHumanOutput, *, source: AgentName | None
) -> EscalationRef:
    return EscalationRef(
        case_id=escalation.case_id,
        reason_code=escalation.reason_code,
        outcome=escalation.outcome,
        source=source,
    )


def build_policy_citations(scope: OperationRunScope) -> tuple[PolicyCitation, ...]:
    """Citations for every rule section the Policy stage's tools returned, de-duplicated by
    section (the last evidence for a section wins, in first-seen order)."""
    citations: dict[str, PolicyCitation] = {}
    for evidence in scope.policy_evidence(StageName.POLICY):
        if evidence.section_id is None:
            continue
        citations[evidence.section_id] = PolicyCitation(
            section_id=evidence.section_id,
            citation=evidence.citation[:300],
            policy_key=evidence.policy_key,
            policy_version=str(evidence.policy_version),
            ruleset_version=evidence.ruleset_version,
        )
    return tuple(citations.values())


def assemble_result(
    *,
    scope: OperationRunScope,
    agent_model: str,
    outcome: RunOutcome,
    error_code: RunErrorCode | None,
    route: RouteKind,
    action: ActionRef | None,
    escalation: EscalationRef | None,
    agent_outputs: AgentOutputs,
    stages: tuple[StageRecord, ...],
    customer_message: str,
    started_at: datetime,
    completed_at: datetime,
) -> CustomerOperationResult:
    return CustomerOperationResult(
        run_id=new_run_id(),
        trace_id=scope.trace_id,
        agent_model=agent_model,
        outcome=outcome,
        error_code=error_code,
        route=route,
        case_id=scope.case_id,
        action=action,
        escalation=escalation,
        policy_citations=build_policy_citations(scope),
        agent_outputs=agent_outputs,
        stages=stages,
        tool_calls=scope.ordered_records(),
        customer_message=customer_message,
        started_at=started_at,
        completed_at=completed_at,
    )
