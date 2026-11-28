"""Phase 3 contract validation: untrusted proposals, trusted facts, and results."""

import typing
from decimal import Decimal

import pytest
from action_factories import AT, d, facts, line, order, proposal
from pydantic import BaseModel, ValidationError

from support_ops.domain import actions as contracts
from support_ops.domain.actions import (
    ApprovalDecision,
    ApprovalDecisionRequest,
    AuthorizationEvaluation,
    AuthorizationOutcome,
    AuthorizationResult,
    AuthorizedLine,
    PaymentFacts,
    ProposedAction,
    TrustedActionFacts,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    AuthorizationReasonCode,
    Currency,
    PaymentStatus,
    RequestReason,
)
from support_ops.domain.errors import DomainInvariantError

_CODE = AuthorizationReasonCode


def _result(**overrides: object) -> AuthorizationResult:
    values: dict[str, object] = {
        "outcome": AuthorizationOutcome.CREATED,
        "decision": AuthorizationDecision.ALLOW,
        "reason_codes": (_CODE.WITHIN_AUTOMATIC_LIMIT,),
        "summary": "ok",
        "action_id": "ACT-1",
        "action_status": ActionStatus.AUTHORIZED,
        "case_id": "CASE-1",
        "amount": d("10.00"),
        "currency": Currency.USD,
        "approval_required": False,
        "execution_permitted": True,
        "duplicate_of_existing": False,
        "reconciliation_required": False,
        "authorization_policy_version": "p3-auth-2026.11",
        "decided_at": AT,
    }
    values.update(overrides)
    return AuthorizationResult.model_validate(values)


# --- ProposedAction (untrusted) ---------------------------------------------------------


@pytest.mark.parametrize("field", ["customer_id", "amount", "decision", "include_shipping"])
def test_proposal_cannot_carry_trusted_fields(field: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProposedAction.model_validate(
            {
                "action_type": "refund",
                "order_id": "ORD-1",
                "reason": "damaged_item",
                "items": [{"order_item_id": "ITEM-1", "quantity": 1}],
                field: "CUST-20",
            },
            strict=False,
        )


def test_proposal_json_round_trip_and_float_amount_rejected() -> None:
    raw = (
        '{"action_type":"refund","order_id":"ORD-1","reason":"damaged_item",'
        '"items":[{"order_item_id":"ITEM-1","quantity":1}],"proposed_amount":"12.50"}'
    )
    parsed = ProposedAction.model_validate_json(raw)
    assert parsed.proposed_amount == Decimal("12.50")
    with pytest.raises(ValidationError):
        ProposedAction.model_validate_json(raw.replace('"12.50"', "12.5"))


@pytest.mark.parametrize(
    ("action_type", "items", "message"),
    [
        (ActionType.CANCELLATION, (("ITEM-1", 1),), "must not name items"),
        (ActionType.REFUND, (), "at least one item"),
    ],
)
def test_proposal_shape_matches_action_type(
    action_type: ActionType, items: tuple[tuple[str, int], ...], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ProposedAction(
            action_type=action_type,
            order_id="ORD-1",
            reason=RequestReason.DAMAGED_ITEM,
            items=tuple(contracts.ProposedItem(order_item_id=i, quantity=q) for i, q in items),
        )


def test_proposal_rejects_duplicates_bad_quantities_and_amount_on_non_money_action() -> None:
    with pytest.raises(ValidationError, match="Duplicate proposed item"):
        proposal(ActionType.REFUND, ("ITEM-1", 1), ("ITEM-1", 2))
    with pytest.raises(ValidationError, match="Duplicate policy reference"):
        proposal(policy_references=("DMG-4.2", "DMG-4.2"))
    with pytest.raises(ValidationError):
        proposal(ActionType.REFUND, ("ITEM-1", 0))
    with pytest.raises(ValidationError, match="Only refund and cancellation"):
        proposal(ActionType.RETURN, proposed_amount=d("10.00"))
    with pytest.raises(ValidationError):
        proposal(policy_references=("not a rule",))


# --- Trusted facts ----------------------------------------------------------------------


def test_trusted_facts_must_belong_to_the_actor() -> None:
    base = facts(order(line()))
    with pytest.raises(DomainInvariantError, match="different customer"):
        TrustedActionFacts(
            actor_customer_id="CUST-20",
            order=base.order,
            payment=base.payment,
            line_fulfillment=base.line_fulfillment,
            inventory=base.inventory,
        )


def test_payment_status_must_match_refunded_balance() -> None:
    with pytest.raises(DomainInvariantError, match="status contradicts"):
        PaymentFacts(
            payment_id="PAY-1",
            order_id="ORD-1",
            currency=Currency.USD,
            amount=d("10.00"),
            amount_refunded=d("10.00"),
            status=PaymentStatus.PARTIALLY_REFUNDED,
        )


# --- Results ----------------------------------------------------------------------------


def test_unpersisted_refusal_discloses_nothing() -> None:
    refused = _result(
        outcome=AuthorizationOutcome.REFUSED_UNPERSISTED,
        decision=AuthorizationDecision.DENY,
        reason_codes=(_CODE.ORDER_NOT_FOUND_OR_NOT_OWNED,),
        action_id=None,
        action_status=None,
        case_id=None,
        amount=None,
        currency=None,
        execution_permitted=False,
        decided_at=None,
    )
    assert refused.action_id is None
    with pytest.raises(ValidationError, match="bare DENY"):
        _result(
            outcome=AuthorizationOutcome.REFUSED_UNPERSISTED,
            decision=AuthorizationDecision.DENY,
            action_id=None,
            action_status=None,
            case_id=None,
            execution_permitted=False,
            decided_at=None,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"execution_permitted": False},
        {"action_status": ActionStatus.AWAITING_APPROVAL},
        {"duplicate_of_existing": True},
        {"approval_required": True},
        {"reconciliation_required": True},
        {"currency": None},
    ],
)
def test_result_flags_must_agree_with_status_and_decision(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _result(**overrides)


def test_evaluation_lines_must_add_up_to_the_amount() -> None:
    with pytest.raises(ValidationError, match="must equal the amount"):
        AuthorizationEvaluation(
            decision=AuthorizationDecision.ALLOW,
            reason_codes=(_CODE.WITHIN_AUTOMATIC_LIMIT,),
            lines=(AuthorizedLine(order_item_id="ITEM-1", quantity=1, amount=d("9.99")),),
            amount=d("10.00"),
            shipping_amount=d("0.00"),
            currency=Currency.USD,
            authorization_policy_version="v",
        )


def test_rejection_requires_a_non_blank_reason() -> None:
    assert ApprovalDecisionRequest(decision=ApprovalDecision.APPROVE).reason is None
    with pytest.raises(ValidationError, match="requires a reason"):
        ApprovalDecisionRequest(decision=ApprovalDecision.REJECT)
    with pytest.raises(ValidationError):
        ApprovalDecisionRequest(decision=ApprovalDecision.REJECT, reason="   ")


def _annotations(model: type[BaseModel]) -> list[object]:
    found: list[object] = []
    pending = [field.annotation for field in model.model_fields.values()]
    while pending:
        annotation = pending.pop()
        found.append(annotation)
        pending.extend(typing.get_args(annotation))
    return found


def test_no_phase_3_contract_uses_float() -> None:
    models = [
        obj
        for obj in vars(contracts).values()
        if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel
    ]
    assert len(models) > 15
    for model in models:
        assert float not in _annotations(model), model.__name__
