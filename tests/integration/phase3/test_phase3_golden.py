"""Golden scenarios: the committed Phase 3 expectations, replayed against PostgreSQL."""

import pytest
from phase3_world import CUSTOMER, SUPERVISOR, Phase3Services, count, scenario
from sqlalchemy import Connection, insert

from support_ops.db.schema import Case
from support_ops.domain.actions import AuthorizationOutcome
from support_ops.domain.enums import CaseStatus, Role
from support_ops.domain.models import AuthContext
from support_ops.providers.fakes import FakeMode
from support_ops.synthetic.authorization_expectations import (
    EXPECTATIONS_PATH,
    ScenarioExpectation,
    SequenceExpectation,
    StepKind,
    parse_expectations,
    proposal_for,
    requester_for,
)
from support_ops.synthetic.dataset import PreparedDataset

EXPECTATIONS = parse_expectations(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
APPROVAL_SCENARIOS = [s for s in EXPECTATIONS.scenarios if s.approval_required]


def _requester(prepared: PreparedDataset, scenario_id: str) -> AuthContext:
    return AuthContext(
        role=Role.CUSTOMER, customer_id=requester_for(scenario(prepared, scenario_id))
    )


@pytest.mark.parametrize("expected", EXPECTATIONS.scenarios, ids=lambda s: s.scenario_id)
def test_golden_authorization_approval_and_execution(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    expected: ScenarioExpectation,
) -> None:
    golden = scenario(prepared, expected.scenario_id)
    auth = _requester(prepared, expected.scenario_id)
    result = services.authorization.authorize(auth, proposal_for(golden))

    assert result.outcome is expected.authorization_outcome
    assert result.decision is expected.decision
    assert result.reason_codes == expected.reason_codes
    assert (result.amount, result.shipping_amount) == (expected.amount, expected.shipping_amount)
    assert result.approval_required is expected.approval_required
    assert result.action_status is expected.initial_action_status
    if result.outcome is AuthorizationOutcome.REFUSED_UNPERSISTED:
        assert count(db, "actions") == 0
        assert count(db, "cases") == 0
        return
    assert count(db, "approvals") == int(expected.approval_required)

    if expected.approval_required:
        approved = services.approvals.approve(SUPERVISOR, str(result.approval_id))
        assert approved.action_status is expected.status_after_approval
    success = expected.fake_provider_success
    if success is None:
        assert services.execution.execute(auth, str(result.action_id)).outcome.value == (
            "not_executable"
        )
        assert services.fakes.total_execute_calls() == 0
        return
    executed = services.execution.execute(auth, str(result.action_id))

    assert executed.action_status is success.action_status
    assert count(db, "refunds", action_id=result.action_id) == success.refund_ledger_rows
    assert count(db, "returns", action_id=result.action_id) == success.return_rows
    assert count(db, "replacements", action_id=result.action_id) == success.replacement_rows
    assert services.fakes.total_execute_calls() == success.provider_execute_calls


@pytest.mark.parametrize("expected", APPROVAL_SCENARIOS, ids=lambda s: s.scenario_id)
def test_golden_rejection_has_no_side_effect(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    expected: ScenarioExpectation,
) -> None:
    golden = scenario(prepared, expected.scenario_id)
    result = services.authorization.authorize(CUSTOMER, proposal_for(golden))
    rejected = services.approvals.reject(SUPERVISOR, str(result.approval_id), reason="Declined.")

    assert rejected.action_status is expected.status_after_rejection
    assert services.execution.execute(CUSTOMER, str(result.action_id)).outcome.value == (
        "not_executable"
    )
    assert services.fakes.total_execute_calls() == 0
    assert count(db, "refunds", action_id=result.action_id) == 0


@pytest.mark.parametrize("sequence", EXPECTATIONS.sequences, ids=lambda s: s.sequence_id)
def test_golden_multi_step_fixtures(
    services: Phase3Services,
    db: Connection,
    prepared: PreparedDataset,
    sequence: SequenceExpectation,
) -> None:
    golden = scenario(prepared, sequence.scenario_id)
    assert golden.phase3_fixture is not None
    reserved_case = golden.phase3_fixture.reserved_case_id
    db.execute(
        insert(Case).values(
            case_id=reserved_case,
            customer_id=golden.customer_id,
            order_id=golden.order_id,
            status=CaseStatus.OPEN,
        )
    )
    proposal = proposal_for(golden)
    action_id: str | None = None
    for number, step in enumerate(sequence.steps, start=1):
        if step.step is StepKind.AUTHORIZE:
            authorized = services.authorization.authorize(
                CUSTOMER, proposal, case_id=reserved_case if step.use_reserved_case else None
            )
            action_id = action_id or authorized.action_id
            assert authorized.action_id == action_id, number
            assert authorized.case_id == reserved_case, number
            outcome, status = authorized.outcome.value, authorized.action_status
        elif step.step is StepKind.EXECUTE:
            if step.provider_mode is not None:
                services.fakes.payment.script(FakeMode(step.provider_mode))
            executed = services.execution.execute(CUSTOMER, str(action_id))
            outcome, status = executed.outcome.value, executed.action_status
        else:
            reconciled = services.reconciliation.reconcile(str(action_id))
            outcome, status = reconciled.outcome.value, reconciled.action_status

        assert (outcome, status) == (step.expect_outcome, step.expect_action_status), number
        assert count(db, "refunds", action_id=action_id) == step.expect_refund_ledger_rows, number
        assert services.fakes.total_execute_calls() == step.expect_provider_execute_calls, number
    assert count(db, "actions") == 1
    assert count(db, "cases") == 1
