"""ActionAuthorizationService and trusted-fact retrieval against PostgreSQL."""

from typing import Any

import pytest
from phase3_world import (
    CUSTOMER,
    OTHER_CUSTOMER,
    SUPERVISOR,
    Phase3Services,
    count,
    golden_proposal,
    money,
    row,
    scalar,
)
from sqlalchemy import Connection, insert, text
from sqlalchemy.orm import Session, sessionmaker

from support_ops.db.repositories import facts as facts_repo
from support_ops.db.schema import Action, Case
from support_ops.domain.actions import AuthorizationOutcome, ProposedAction, ProposedItem
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    AuthorizationReasonCode,
    CaseStatus,
    RequestReason,
)
from support_ops.domain.fingerprint import action_fingerprint, provider_idempotency_key
from support_ops.providers.fakes import FakeMode
from support_ops.services import action_authorization_service as authorization_module
from support_ops.synthetic.authorization_expectations import trusted_facts
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.synthetic.facts import FactIndex
from support_ops.synthetic.seeding import SeedError, seed_dataset

_C = AuthorizationReasonCode


# --- Trusted facts ----------------------------------------------------------------------


def test_owned_order_lookup_is_scoped_to_the_customer(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory.begin() as session:
        owned = facts_repo.lock_owned_order(
            session, customer_id="CUST-10", order_id="ORD-DAMAGED-008"
        )
        foreign = facts_repo.lock_owned_order(
            session, customer_id="CUST-10", order_id="ORD-OTHER-CUSTOMER"
        )
        missing = facts_repo.lock_owned_order(
            session, customer_id="CUST-10", order_id="ORD-DOES-NOT-EXIST"
        )

    assert owned is not None
    assert dict(owned.purchased_quantities) == {"ITEM-DAMAGED-008-1": 1}
    assert foreign is None
    assert missing is None


@pytest.mark.parametrize(
    "order_id",
    ["ORD-PARTIAL-REFUND-001", "ORD-ADJUSTED-001", "ORD-MULTI-PARTIAL-001", "ORD-CANCELLED-001"],
)
def test_loaded_facts_equal_the_phase_2_ground_truth(
    session_factory: sessionmaker[Session], prepared: PreparedDataset, order_id: str
) -> None:
    with session_factory.begin() as session:
        loaded = facts_repo.load_trusted_facts(
            session, actor_customer_id="CUST-10", order_id=order_id, lock=True
        )
    expected = trusted_facts(
        prepared.dataset,
        FactIndex.from_dataset(prepared.dataset),
        order_id=order_id,
        actor_customer_id="CUST-10",
    )

    assert loaded == expected


# --- Allowed, denied, refused -----------------------------------------------------------


def test_eligible_refund_is_persisted_atomically(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund").model_copy(
        update={"policy_references": ("DMG-4.2",)}
    )
    result = services.authorization.authorize(CUSTOMER, proposal)

    assert result.outcome is AuthorizationOutcome.CREATED
    assert (result.decision, result.action_status) == (
        AuthorizationDecision.ALLOW,
        ActionStatus.AUTHORIZED,
    )
    assert result.execution_permitted
    assert (result.amount, result.shipping_amount) == (money("104.18"), money("6.99"))
    action = row(db, "SELECT * FROM actions WHERE action_id = :a", a=result.action_id)
    assert action.status == "authorized"
    assert action.authorization_decision == "allow"
    assert action.amount == money("104.18")
    assert action.shipping_amount == money("6.99")
    assert action.currency == "USD"
    assert action.decided_at == services.clock.now()
    assert action.authorization_policy_version == "p3-auth-2026.11"
    assert action.idempotency_key == provider_idempotency_key(result.action_id)
    assert action.semantic_fingerprint == action_fingerprint(
        customer_id="CUST-10",
        order_id="ORD-DAMAGED-008",
        action_type=ActionType.REFUND,
        reason=RequestReason.DAMAGED_ITEM,
        items=[("ITEM-DAMAGED-008-1", 1)],
    )
    item = row(db, "SELECT quantity, amount FROM action_items WHERE action_id = :a",
               a=result.action_id)  # fmt: skip
    assert (item.quantity, item.amount) == (1, money("97.19"))
    rules = db.execute(
        text("SELECT rule_id FROM action_triggered_rules WHERE action_id = :a ORDER BY rule_id"),
        {"a": result.action_id},
    ).scalars()
    assert list(rules) == ["DMG-4.1", "DMG-4.2", "RFD-2.2"]
    assert count(db, "action_policy_references", action_id=result.action_id) == 1
    case = row(db, "SELECT * FROM cases WHERE case_id = :c", c=result.case_id)
    assert (case.customer_id, case.order_id, case.status) == ("CUST-10", "ORD-DAMAGED-008", "open")
    events = db.execute(text("SELECT event_type FROM audit_log ORDER BY audit_id")).scalars().all()
    assert events == ["case.opened", "authorization.decided"]
    assert count(db, "outbox", event_type="action.authorized") == 1
    assert count(db, "approvals") == 0
    assert services.fakes.total_execute_calls() == 0


def test_hard_denial_is_persisted_without_amount_or_approval(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    result = services.authorization.authorize(
        CUSTOMER, golden_proposal(prepared, "fully-refunded-item")
    )

    assert (result.decision, result.reason_codes) == (
        AuthorizationDecision.DENY,
        (_C.POLICY_INELIGIBLE,),
    )
    assert result.action_status is ActionStatus.DENIED
    assert result.amount is None
    action = row(db, "SELECT status, amount, currency FROM actions WHERE action_id = :a",
                 a=result.action_id)  # fmt: skip
    assert tuple(action) == ("denied", None, None)
    assert count(db, "approvals") == 0
    assert count(db, "outbox", event_type="action.denied") == 1


def test_cross_customer_request_is_refused_without_storing_or_disclosing_anything(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    owned_elsewhere = services.authorization.authorize(
        CUSTOMER, golden_proposal(prepared, "cross-customer-ownership")
    )
    nonexistent = services.authorization.authorize(
        CUSTOMER,
        golden_proposal(prepared, "cross-customer-ownership").model_copy(
            update={"order_id": "ORD-DOES-NOT-EXIST"}
        ),
    )

    assert owned_elsewhere.outcome is AuthorizationOutcome.REFUSED_UNPERSISTED
    assert owned_elsewhere.reason_codes == (_C.ORDER_NOT_FOUND_OR_NOT_OWNED,)
    external = owned_elsewhere.model_dump(mode="json")
    assert external == nonexistent.model_dump(mode="json")
    assert "140.39" not in str(external)
    assert all(count(db, t) == 0 for t in ("cases", "actions", "approvals", "outbox"))
    audits = db.execute(
        text("SELECT actor_id, entity_type, details FROM audit_log ORDER BY audit_id")
    ).all()
    assert [(a.actor_id, a.entity_type) for a in audits] == [
        ("CUST-10", "authorization_request"),
        ("CUST-10", "authorization_request"),
    ]
    assert [a.details["order_exists"] for a in audits] == [True, False]
    assert services.fakes.total_execute_calls() == 0


def test_item_from_another_order_is_refused(services: Phase3Services, db: Connection) -> None:
    result = services.authorization.authorize(
        CUSTOMER,
        ProposedAction(
            action_type=ActionType.REFUND,
            order_id="ORD-DAMAGED-008",
            reason=RequestReason.DAMAGED_ITEM,
            items=(ProposedItem(order_item_id="ITEM-AMOUNT-049-1", quantity=1),),
        ),
    )

    assert result.outcome is AuthorizationOutcome.REFUSED_UNPERSISTED
    assert result.reason_codes == (_C.ITEM_NOT_IN_ORDER,)
    assert count(db, "actions") == 0


def test_quantity_above_purchased_is_a_stored_denial(
    services: Phase3Services, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    too_many = proposal.model_copy(
        update={"items": (ProposedItem(order_item_id="ITEM-DAMAGED-008-1", quantity=2),)}
    )
    result = services.authorization.authorize(CUSTOMER, too_many)

    assert result.reason_codes == (_C.QUANTITY_EXCEEDS_PURCHASED,)
    assert result.action_status is ActionStatus.DENIED


def test_supervisors_cannot_propose_actions(
    services: Phase3Services, prepared: PreparedDataset
) -> None:
    result = services.authorization.authorize(
        SUPERVISOR, golden_proposal(prepared, "damaged-day-008-refund")
    )

    assert result.reason_codes == (_C.ACTOR_NOT_PERMITTED,)


def test_a_case_must_belong_to_the_customer_and_order(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    db.execute(
        insert(Case),
        [
            {"case_id": "CASE-OTHER", "customer_id": "CUST-20", "order_id": None,
             "status": CaseStatus.OPEN},
            {"case_id": "CASE-WRONG-ORDER", "customer_id": "CUST-10",
             "order_id": "ORD-AMOUNT-049", "status": CaseStatus.OPEN},
            {"case_id": "CASE-MINE", "customer_id": "CUST-10", "order_id": None,
             "status": CaseStatus.OPEN},
        ],
    )  # fmt: skip
    proposal = golden_proposal(prepared, "damaged-day-008-refund")

    for case_id in ("CASE-OTHER", "CASE-WRONG-ORDER", "CASE-UNKNOWN"):
        refused = services.authorization.authorize(CUSTOMER, proposal, case_id=case_id)
        assert refused.reason_codes == (_C.CASE_NOT_FOUND_OR_NOT_OWNED,)
    allowed = services.authorization.authorize(CUSTOMER, proposal, case_id="CASE-MINE")
    assert allowed.case_id == "CASE-MINE"
    assert count(db, "cases") == 3


def test_a_failure_while_persisting_rolls_back_everything(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("simulated outbox failure")

    monkeypatch.setattr(authorization_module, "append_outbox", broken)
    with pytest.raises(RuntimeError, match="simulated outbox failure"):
        services.authorization.authorize(
            CUSTOMER, golden_proposal(prepared, "damaged-day-008-refund")
        )

    assert all(
        count(db, table) == 0
        for table in ("cases", "actions", "action_items", "audit_log", "outbox")
    )


# --- Duplicates by state ----------------------------------------------------------------


def test_equivalent_authorized_action_is_returned_even_from_another_case(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    first = services.authorization.authorize(CUSTOMER, proposal)
    db.execute(
        insert(Case).values(
            case_id="CASE-SECOND", customer_id="CUST-10", order_id=None, status=CaseStatus.OPEN
        )
    )
    second = services.authorization.authorize(CUSTOMER, proposal, case_id="CASE-SECOND")

    assert second.outcome is AuthorizationOutcome.DUPLICATE_EXISTING
    assert second.reason_codes == (_C.DUPLICATE_AUTHORIZED,)
    assert (second.action_id, second.case_id) == (first.action_id, first.case_id)
    assert second.execution_permitted
    assert count(db, "actions") == 1
    assert count(db, "audit_log", event_type="authorization.duplicate_returned") == 1


def test_duplicate_of_pending_approval_reuses_the_approval(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "amount-boundary-799")
    first = services.authorization.authorize(CUSTOMER, proposal)
    second = services.authorization.authorize(CUSTOMER, proposal)

    assert second.reason_codes == (_C.DUPLICATE_PENDING_APPROVAL,)
    assert second.approval_id == first.approval_id
    assert second.approval_required
    assert not second.execution_permitted
    assert count(db, "approvals") == 1


def test_duplicate_while_executing_is_reported_in_progress(
    services: Phase3Services, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    first = services.authorization.authorize(CUSTOMER, proposal)
    seen: list[Any] = []
    original = services.fakes.payment.refund

    def during_call(request: Any) -> Any:
        seen.append(services.authorization.authorize(CUSTOMER, proposal))
        return original(request)

    services.fakes.payment.refund = during_call  # type: ignore[method-assign]
    services.execution.execute(CUSTOMER, str(first.action_id))

    assert seen[0].reason_codes == (_C.DUPLICATE_IN_PROGRESS,)
    assert seen[0].action_status is ActionStatus.EXECUTING
    assert not seen[0].execution_permitted


@pytest.mark.parametrize(
    ("mode", "status", "code", "reconciliation"),
    [
        (FakeMode.SUCCESS, ActionStatus.SUCCEEDED, _C.DUPLICATE_ALREADY_SUCCEEDED, False),
        (FakeMode.TIMEOUT_AFTER_COMMIT, ActionStatus.UNKNOWN, _C.DUPLICATE_OUTCOME_UNKNOWN, True),
    ],
)
def test_duplicates_after_execution_return_the_existing_action(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    mode: FakeMode,
    status: ActionStatus,
    code: AuthorizationReasonCode,
    reconciliation: bool,
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    first = services.authorization.authorize(CUSTOMER, proposal)
    services.fakes.payment.script(mode)
    services.execution.execute(CUSTOMER, str(first.action_id))

    again = services.authorization.authorize(CUSTOMER, proposal)

    assert (again.action_id, again.action_status, again.reason_codes) == (
        first.action_id,
        status,
        (code,),
    )
    assert again.reconciliation_required is reconciliation
    assert not again.execution_permitted
    assert count(db, "actions") == 1
    assert services.fakes.total_execute_calls() == 1


def test_a_rejected_equivalent_is_returned_not_resubmitted(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "amount-boundary-799")
    first = services.authorization.authorize(CUSTOMER, proposal)
    services.approvals.reject(SUPERVISOR, str(first.approval_id), reason="Photos unclear.")

    again = services.authorization.authorize(CUSTOMER, proposal)

    assert again.reason_codes == (_C.DUPLICATE_PREVIOUSLY_REJECTED,)
    assert again.action_status is ActionStatus.REJECTED
    assert count(db, "approvals") == 1


def test_after_a_confirmed_failure_a_new_attempt_is_fully_reauthorized(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    first = services.authorization.authorize(CUSTOMER, proposal)
    services.fakes.payment.script(FakeMode.INVALID_REQUEST)
    failed = services.execution.execute(CUSTOMER, str(first.action_id))
    assert failed.action_status is ActionStatus.FAILED

    retry = services.authorization.authorize(CUSTOMER, proposal)

    assert retry.outcome is AuthorizationOutcome.CREATED
    assert retry.action_id != first.action_id
    keys = db.execute(text("SELECT idempotency_key FROM actions")).scalars().all()
    assert len(set(keys)) == 2
    assert services.execution.execute(CUSTOMER, str(retry.action_id)).action_status is (
        ActionStatus.SUCCEEDED
    )


def test_a_denied_equivalent_is_re_evaluated(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "fully-refunded-item")
    first = services.authorization.authorize(CUSTOMER, proposal)
    second = services.authorization.authorize(CUSTOMER, proposal)

    assert second.outcome is AuthorizationOutcome.CREATED
    assert second.action_id != first.action_id
    assert count(db, "actions", status="denied") == 2


def test_an_equivalent_proposed_action_is_decided_in_place(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    fingerprint = action_fingerprint(
        customer_id="CUST-10",
        order_id=proposal.order_id,
        action_type=proposal.action_type,
        reason=proposal.reason,
        items=proposal.item_pairs(),
    )
    db.execute(
        insert(Case).values(
            case_id="CASE-PROPOSED", customer_id="CUST-10", order_id=proposal.order_id,
            status=CaseStatus.OPEN,
        )
    )  # fmt: skip
    db.execute(
        insert(Action).values(
            action_id="ACT-PROPOSED",
            case_id="CASE-PROPOSED",
            order_id=proposal.order_id,
            action_type=ActionType.REFUND,
            status=ActionStatus.PROPOSED,
            reason=RequestReason.DAMAGED_ITEM,
            idempotency_key=provider_idempotency_key("ACT-PROPOSED"),
            semantic_fingerprint=fingerprint,
        )
    )

    result = services.authorization.authorize(CUSTOMER, proposal)

    assert (result.action_id, result.action_status) == ("ACT-PROPOSED", ActionStatus.AUTHORIZED)
    assert scalar(db, "SELECT amount FROM actions WHERE action_id = 'ACT-PROPOSED'") == money(
        "104.18"
    )
    assert count(db, "actions") == 1


# --- Phase 2 seeding never erases operational rows --------------------------------------


def test_seed_refuses_once_operational_rows_exist(
    services: Phase3Services, db: Connection, prepared: PreparedDataset
) -> None:
    services.authorization.authorize(CUSTOMER, golden_proposal(prepared, "amount-boundary-799"))

    with pytest.raises(SeedError, match="refusing to modify it"):
        seed_dataset(db, prepared)
    assert count(db, "actions") == 1
    assert count(db, "approvals") == 1


def test_other_customer_sees_only_their_own_orders(
    services: Phase3Services, prepared: PreparedDataset
) -> None:
    owner = services.authorization.authorize(
        OTHER_CUSTOMER, golden_proposal(prepared, "cross-customer-ownership")
    )

    assert owner.decision is AuthorizationDecision.ALLOW
    assert owner.amount == money("140.39")
