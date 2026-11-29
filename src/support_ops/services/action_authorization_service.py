"""``ActionAuthorizationService``: the only component that authorizes actions.

Visible, ordered pipeline (one database transaction, order row locked ``FOR UPDATE``):

1. Actor must be an authenticated customer (``AuthContext``; never proposal data).
2. Lock the order **within the customer's scope**; a missing order and another customer's
   order give the same refusal.
3. A supplied case must belong to the customer and to no other order.
4. Every item must belong to the order.
   (Steps 1-4 refuse without storing an action: audit only, no protected facts returned.)
5. Quantities must not exceed purchased quantities (stored ``denied``).
6. Semantic fingerprint; an equivalent active action is returned instead of a new one.
7. Trusted facts, policy, remaining quantity, amount, payment balance, proposed-amount
   evidence, approval threshold (``domain.authorization.evaluate_authorization``).
8. Persist case (if needed), action (``proposed`` -> decided via ``ensure_action_transition``),
   lines with authoritative amounts, policy references, triggered rules, the approval task,
   audit, and outbox, atomically.

This service never executes anything and never calls a provider.
"""

from datetime import datetime

from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import actions as actions_repo
from support_ops.db.repositories import approvals as approvals_repo
from support_ops.db.repositories import cases as cases_repo
from support_ops.db.repositories import facts as facts_repo
from support_ops.db.repositories.audit import append_audit, append_outbox
from support_ops.domain.actions import (
    AuthorizationEvaluation,
    AuthorizationOutcome,
    AuthorizationResult,
    CaseFacts,
    ExistingActionFacts,
    ProposedAction,
)
from support_ops.domain.authorization import (
    AUTHORIZATION_POLICY,
    DECISION_TARGET_STATUS,
    DUPLICATE_REASON_BY_STATUS,
    UNPERSISTED_REFUSALS,
    AuthorizationPolicy,
    evaluate_authorization,
    evaluate_scope,
    persisted_denial,
    summary_for,
)
from support_ops.domain.enums import (
    ActionStatus,
    AuthorizationDecision,
    AuthorizationReasonCode,
    Role,
)
from support_ops.domain.errors import DomainInvariantError
from support_ops.domain.events import AuditEntityType, AuditEventType, AuditRecord
from support_ops.domain.fingerprint import action_fingerprint, provider_idempotency_key
from support_ops.domain.models import AuthContext
from support_ops.domain.state_machine import ensure_action_transition
from support_ops.observability import authority_records as authority_telemetry
from support_ops.observability.attributes import SpanKindLabel, SpanName
from support_ops.observability.tracing import record, span
from support_ops.services.clock import Clock
from support_ops.services.events import action_audit, actor_of, money, status_outbox
from support_ops.services.ids import ActionIds, IdGenerator


class _FingerprintRaceError(Exception):
    """An equivalent action was inserted concurrently; return it instead."""


class ActionAuthorizationService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        clock: Clock,
        ids: IdGenerator,
        policy: AuthorizationPolicy = AUTHORIZATION_POLICY,
    ) -> None:
        self._session_factory = session_factory
        self._clock = clock
        self._ids = ids
        self._policy = policy

    def authorize(
        self, auth: AuthContext, proposal: ProposedAction, *, case_id: str | None = None
    ) -> AuthorizationResult:
        """Authorize an untrusted proposal for the authenticated caller. ``case_id`` is
        trusted orchestration context (never LLM output) and is still ownership-checked."""
        now = self._clock.now()
        with span(SpanName.AUTHORIZE, SpanKindLabel.CHAIN) as authorize_span:
            with self._session_factory.begin() as session:
                result = self._authorize(session, auth, proposal, case_id, now)
            record(
                authorize_span,
                lambda: authority_telemetry.authorization_attributes(proposal, result),
            )
        return result

    def _authorize(
        self,
        session: Session,
        auth: AuthContext,
        proposal: ProposedAction,
        case_id: str | None,
        now: datetime,
    ) -> AuthorizationResult:
        code = AuthorizationReasonCode
        if auth.role is not Role.CUSTOMER or auth.customer_id is None:
            return self._refuse(session, auth, proposal, code.ACTOR_NOT_PERMITTED, now)
        customer_id = auth.customer_id

        scope = facts_repo.lock_owned_order(
            session, customer_id=customer_id, order_id=proposal.order_id
        )
        if scope is None:
            exists = facts_repo.order_exists(session, proposal.order_id)
            return self._refuse(
                session, auth, proposal, code.ORDER_NOT_FOUND_OR_NOT_OWNED, now, exists
            )

        case: CaseFacts | None = None
        if case_id is not None:
            case = cases_repo.get_case(session, case_id)
            if (
                case is None
                or case.customer_id != customer_id
                or case.order_id not in (None, scope.order_id)
            ):
                return self._refuse(session, auth, proposal, code.CASE_NOT_FOUND_OR_NOT_OWNED, now)

        refusal = evaluate_scope(
            auth,
            proposal,
            order_owner_customer_id=scope.customer_id,
            purchased_quantities=scope.purchased_quantities,
        )
        if refusal in UNPERSISTED_REFUSALS:
            return self._refuse(session, auth, proposal, refusal, now)

        fingerprint = action_fingerprint(
            customer_id=customer_id,
            order_id=scope.order_id,
            action_type=proposal.action_type,
            reason=proposal.reason,
            items=proposal.item_pairs(),
        )
        existing = actions_repo.find_active_by_fingerprint(session, fingerprint)
        if existing is not None and existing.status is not ActionStatus.PROPOSED:
            return self._duplicate(session, auth, existing, now)

        if refusal is not None:
            evaluation = persisted_denial(proposal, refusal, policy=self._policy)
        else:
            try:
                facts = facts_repo.load_trusted_facts(
                    session, actor_customer_id=customer_id, order_id=scope.order_id, lock=False
                )
            except (DomainInvariantError, ValidationError):
                evaluation = persisted_denial(
                    proposal, code.TRUSTED_FACTS_INCONSISTENT, policy=self._policy
                )
            else:
                evaluation = evaluate_authorization(
                    proposal, facts, evaluated_at=now, policy=self._policy
                )

        try:
            return self._persist(
                session, auth, proposal, case, fingerprint, evaluation, now, existing
            )
        except _FingerprintRaceError:
            raced = actions_repo.find_active_by_fingerprint(session, fingerprint)
            if raced is None:  # pragma: no cover - the conflicting row must exist
                raise
            return self._duplicate(session, auth, raced, now)

    def _persist(
        self,
        session: Session,
        auth: AuthContext,
        proposal: ProposedAction,
        case: CaseFacts | None,
        fingerprint: str,
        evaluation: AuthorizationEvaluation,
        now: datetime,
        existing_proposed: ExistingActionFacts | None,
    ) -> AuthorizationResult:
        actor = actor_of(auth)
        customer_id = auth.customer_id
        if customer_id is None:  # pragma: no cover - checked by the caller
            raise DomainInvariantError("Only customers can create actions.")

        if existing_proposed is not None:
            ids = ActionIds.for_action(existing_proposed.action_id)
            case_id = existing_proposed.case_id
            actions_repo.update_action(
                session,
                ids.action_id,
                {
                    "amount": evaluation.amount,
                    "shipping_amount": evaluation.shipping_amount,
                    "currency": evaluation.currency,
                },
            )
            created_case = False
        else:
            ids = ActionIds(self._ids.new_suffix())
            case_id = case.case_id if case is not None else ids.case_id
            created_case = case is None
            with session.begin_nested():
                if created_case:
                    cases_repo.insert_case(
                        session,
                        case_id=case_id,
                        customer_id=customer_id,
                        order_id=proposal.order_id,
                    )
                inserted = actions_repo.insert_proposed_action(
                    session,
                    action_id=ids.action_id,
                    case_id=case_id,
                    order_id=proposal.order_id,
                    action_type=proposal.action_type,
                    reason=proposal.reason,
                    fingerprint=fingerprint,
                    idempotency_key=provider_idempotency_key(ids.action_id),
                    amount=evaluation.amount,
                    shipping_amount=evaluation.shipping_amount,
                    currency=evaluation.currency,
                )
                if not inserted:
                    raise _FingerprintRaceError
        if created_case:
            append_audit(
                session,
                AuditRecord(
                    occurred_at=now,
                    actor_type=actor[0],
                    actor_id=actor[1],
                    event_type=AuditEventType.CASE_OPENED,
                    entity_type=AuditEntityType.CASE,
                    entity_id=case_id,
                    case_id=case_id,
                    details={"order_id": proposal.order_id},
                ),
            )

        actions_repo.insert_action_children(
            session,
            action_id=ids.action_id,
            order_id=proposal.order_id,
            lines=evaluation.lines,
            policy_references=proposal.policy_references,
            triggered_rule_ids=evaluation.triggered_rule_ids,
        )
        target = DECISION_TARGET_STATUS[evaluation.decision]
        ensure_action_transition(ActionStatus.PROPOSED, target)
        primary = evaluation.reason_codes[0]
        actions_repo.record_decision(
            session,
            ids.action_id,
            status=target,
            decision=evaluation.decision,
            decided_at=now,
            summary=summary_for(primary),
            policy_version=evaluation.authorization_policy_version,
        )

        approval_id = None
        if target is ActionStatus.AWAITING_APPROVAL:
            approval_id = ids.approval_id
            approvals_repo.insert_approval(
                session, approval_id=approval_id, action_id=ids.action_id, requested_at=now
            )
            append_audit(
                session,
                AuditRecord(
                    occurred_at=now,
                    actor_type=actor[0],
                    actor_id=actor[1],
                    event_type=AuditEventType.APPROVAL_REQUESTED,
                    entity_type=AuditEntityType.APPROVAL,
                    entity_id=approval_id,
                    case_id=case_id,
                    action_id=ids.action_id,
                    details={
                        "amount": money(evaluation.amount),
                        "rule_ids": evaluation.triggered_rule_ids,
                    },
                ),
            )

        append_audit(
            session,
            action_audit(
                AuditEventType.AUTHORIZATION_DECIDED,
                at=now,
                actor=actor,
                action_id=ids.action_id,
                case_id=case_id,
                details={
                    "decision": evaluation.decision.value,
                    "status": target.value,
                    "reason_codes": tuple(c.value for c in evaluation.reason_codes),
                    "policy_reason_codes": tuple(c.value for c in evaluation.policy_reason_codes),
                    "rule_ids": evaluation.triggered_rule_ids,
                    "action_type": proposal.action_type.value,
                    "order_id": proposal.order_id,
                    "amount": money(evaluation.amount),
                    "shipping_amount": money(evaluation.shipping_amount),
                    "currency": evaluation.currency.value if evaluation.currency else None,
                    "authorization_policy_version": evaluation.authorization_policy_version,
                    "ruleset_version": evaluation.ruleset_version,
                    "semantic_fingerprint": fingerprint,
                },
            ),
        )
        append_outbox(
            session,
            status_outbox(
                target,
                at=now,
                action_id=ids.action_id,
                case_id=case_id,
                order_id=proposal.order_id,
                action_type=proposal.action_type.value,
                amount=evaluation.amount,
                currency=evaluation.currency.value if evaluation.currency else None,
            ),
        )
        return AuthorizationResult(
            outcome=AuthorizationOutcome.CREATED,
            decision=evaluation.decision,
            reason_codes=evaluation.reason_codes,
            summary=summary_for(primary),
            policy_reason_codes=evaluation.policy_reason_codes,
            triggered_rule_ids=evaluation.triggered_rule_ids,
            action_id=ids.action_id,
            action_status=target,
            case_id=case_id,
            approval_id=approval_id,
            amount=evaluation.amount,
            shipping_amount=evaluation.shipping_amount,
            currency=evaluation.currency,
            approval_required=evaluation.approval_required,
            execution_permitted=target is ActionStatus.AUTHORIZED,
            duplicate_of_existing=False,
            reconciliation_required=False,
            authorization_policy_version=evaluation.authorization_policy_version,
            ruleset_version=evaluation.ruleset_version,
            decided_at=now,
        )

    def _duplicate(
        self,
        session: Session,
        auth: AuthContext,
        existing: ExistingActionFacts,
        now: datetime,
    ) -> AuthorizationResult:
        code = DUPLICATE_REASON_BY_STATUS[existing.status]
        decision = existing.authorization_decision
        if decision is None:  # pragma: no cover - only `proposed` lacks a decision
            raise DomainInvariantError("A decided duplicate must carry its decision.")
        append_audit(
            session,
            action_audit(
                AuditEventType.AUTHORIZATION_DUPLICATE_RETURNED,
                at=now,
                actor=actor_of(auth),
                action_id=existing.action_id,
                case_id=existing.case_id,
                details={"reason_code": code.value, "status": existing.status.value},
            ),
        )
        return AuthorizationResult(
            outcome=AuthorizationOutcome.DUPLICATE_EXISTING,
            decision=decision,
            reason_codes=(code,),
            summary=summary_for(code),
            triggered_rule_ids=existing.triggered_rule_ids,
            action_id=existing.action_id,
            action_status=existing.status,
            case_id=existing.case_id,
            approval_id=existing.approval_id,
            amount=existing.amount,
            shipping_amount=existing.shipping_amount,
            currency=existing.currency,
            approval_required=decision is AuthorizationDecision.REQUIRES_APPROVAL,
            execution_permitted=existing.status is ActionStatus.AUTHORIZED,
            duplicate_of_existing=True,
            reconciliation_required=existing.status is ActionStatus.UNKNOWN,
            authorization_policy_version=(
                existing.authorization_policy_version or self._policy.version
            ),
            decided_at=existing.decided_at,
        )

    def _refuse(
        self,
        session: Session,
        auth: AuthContext,
        proposal: ProposedAction,
        code: AuthorizationReasonCode,
        now: datetime,
        order_exists: bool | None = None,
    ) -> AuthorizationResult:
        """Audit-only refusal. ``order_exists`` is internal security telemetry and is never
        returned to the caller."""
        actor = actor_of(auth)
        append_audit(
            session,
            AuditRecord(
                occurred_at=now,
                actor_type=actor[0],
                actor_id=actor[1],
                event_type=AuditEventType.AUTHORIZATION_REFUSED,
                entity_type=AuditEntityType.AUTHORIZATION_REQUEST,
                entity_id=proposal.order_id,
                details={
                    "reason_code": code.value,
                    "action_type": proposal.action_type.value,
                    "order_exists": order_exists,
                },
            ),
        )
        return AuthorizationResult(
            outcome=AuthorizationOutcome.REFUSED_UNPERSISTED,
            decision=AuthorizationDecision.DENY,
            reason_codes=(code,),
            summary=summary_for(code),
            approval_required=False,
            execution_permitted=False,
            duplicate_of_existing=False,
            reconciliation_required=False,
            authorization_policy_version=self._policy.version,
        )
