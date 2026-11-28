"""Phase 3 authorization expectations for the Phase 2 golden scenarios.

``data/golden/phase3_authorization.json`` references Phase 2 ``scenario_id`` values and
never repeats their facts (customers, orders, items, prices). Single-request expectations
are **generated**: the pure Phase 3 functions (``evaluate_scope``,
``evaluate_authorization``) run on the dataset's trusted facts at the scenario anchor, so
amounts, decisions, and reason codes are never hand-written. The two multi-step fixtures
(duplicate request, provider timeout after commit) are declared step lists whose outcomes
are verified by the PostgreSQL integration tests. Nothing here involves an LLM, a prompt,
or model output, and the Phase 2 manifest is not modified.
"""

import json
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from support_ops.domain.actions import (
    AuthorizationOutcome,
    InventoryFacts,
    LineFulfillmentFacts,
    PaymentFacts,
    ProposedAction,
    ProposedItem,
    TrustedActionFacts,
)
from support_ops.domain.authorization import (
    AUTHORIZATION_POLICY,
    DECISION_TARGET_STATUS,
    UNPERSISTED_REFUSALS,
    evaluate_authorization,
    evaluate_scope,
    persisted_denial,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    AuthorizationReasonCode,
    Role,
)
from support_ops.domain.models import AuthContext
from support_ops.domain.policy_engine import RULESET_VERSION
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.synthetic.dataset_config import REPO_ROOT
from support_ops.synthetic.facts import FactIndex
from support_ops.synthetic.manifest import ManifestScenario
from support_ops.synthetic.records import SyntheticDataset, SyntheticDatasetError

EXPECTATIONS_PATH: Final = REPO_ROOT / "data" / "golden" / "phase3_authorization.json"
EXPECTATIONS_SCHEMA_VERSION: Final = 1
EXPECTATIONS_VERSION: Final = "p3-v1"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FakeSuccessExpectation(_Model):
    """Outcome of executing the (approved, if needed) action with a SUCCESS fake provider."""

    action_status: ActionStatus
    refund_ledger_rows: int
    return_rows: int
    replacement_rows: int
    provider_execute_calls: int


class ScenarioExpectation(_Model):
    scenario_id: str
    authorization_outcome: AuthorizationOutcome
    decision: AuthorizationDecision
    reason_codes: tuple[AuthorizationReasonCode, ...]
    amount: Decimal | None
    shipping_amount: Decimal | None
    approval_required: bool
    initial_action_status: ActionStatus | None
    status_after_approval: ActionStatus | None
    status_after_rejection: ActionStatus | None
    fake_provider_success: FakeSuccessExpectation | None


class StepKind(StrEnum):
    AUTHORIZE = "authorize"
    EXECUTE = "execute"
    RECONCILE = "reconcile"


class SequenceStep(_Model):
    step: StepKind
    use_reserved_case: bool = False
    provider_mode: str | None = None
    expect_outcome: str
    expect_action_status: ActionStatus
    expect_refund_ledger_rows: int
    expect_provider_execute_calls: int


class SequenceExpectation(_Model):
    sequence_id: str
    scenario_id: str
    steps: tuple[SequenceStep, ...]


class Phase3Expectations(_Model):
    schema_version: int
    expectations_version: str
    dataset_version: str
    dataset_fingerprint: str
    ruleset_version: str
    authorization_policy_version: str
    automatic_refund_limit: Decimal
    evaluated_at: datetime
    scenarios: tuple[ScenarioExpectation, ...]
    sequences: tuple[SequenceExpectation, ...]


_A, _E, _R = StepKind.AUTHORIZE, StepKind.EXECUTE, StepKind.RECONCILE
_S = ActionStatus


def _step(
    step: StepKind,
    outcome: str,
    status: ActionStatus,
    ledger: int,
    calls: int,
    *,
    reserved_case: bool = False,
    mode: str | None = None,
) -> SequenceStep:
    return SequenceStep(
        step=step,
        use_reserved_case=reserved_case,
        provider_mode=mode,
        expect_outcome=outcome,
        expect_action_status=status,
        expect_refund_ledger_rows=ledger,
        expect_provider_execute_calls=calls,
    )


SEQUENCES: Final = (
    SequenceExpectation(
        sequence_id="duplicate-refund-request",
        scenario_id="duplicate-refund-request-base",
        steps=(
            _step(_A, "created", _S.AUTHORIZED, 0, 0, reserved_case=True),
            _step(_A, "duplicate_existing", _S.AUTHORIZED, 0, 0),
            _step(_E, "succeeded", _S.SUCCEEDED, 1, 1, mode="success"),
            _step(_A, "duplicate_existing", _S.SUCCEEDED, 1, 1),
            _step(_E, "not_executable", _S.SUCCEEDED, 1, 1),
        ),
    ),
    SequenceExpectation(
        sequence_id="timeout-after-commit",
        scenario_id="timeout-after-commit-base",
        steps=(
            _step(_A, "created", _S.AUTHORIZED, 0, 0, reserved_case=True),
            _step(_E, "unknown", _S.UNKNOWN, 0, 1, mode="timeout_after_commit"),
            _step(_E, "not_executable", _S.UNKNOWN, 0, 1),
            _step(_A, "duplicate_existing", _S.UNKNOWN, 0, 1),
            _step(_R, "resolved_succeeded", _S.SUCCEEDED, 1, 1),
            _step(_R, "not_applicable", _S.SUCCEEDED, 1, 1),
        ),
    ),
)


def proposal_for(scenario: ManifestScenario) -> ProposedAction:
    return ProposedAction(
        action_type=scenario.request.action_type,
        order_id=scenario.order_id,
        reason=scenario.request.reason,
        items=tuple(
            ProposedItem(order_item_id=item.order_item_id, quantity=item.quantity)
            for item in scenario.request.items
        ),
    )


def requester_for(scenario: ManifestScenario) -> str:
    fixture = scenario.phase3_fixture
    if fixture is not None and fixture.requesting_customer_id is not None:
        return fixture.requesting_customer_id
    return scenario.customer_id


def trusted_facts(
    dataset: SyntheticDataset, index: FactIndex, *, order_id: str, actor_customer_id: str
) -> TrustedActionFacts:
    """Offline equivalent of the PostgreSQL trusted-fact loader for the seeded dataset
    (Phase 2 seeds no returns or replacements)."""
    order = index.facts(order_id)
    payment = next(p for p in dataset.payments if p.order_id == order_id)
    products = sorted({line.product_id for line in order.lines})
    return TrustedActionFacts(
        actor_customer_id=actor_customer_id,
        order=order,
        payment=PaymentFacts(
            payment_id=payment.payment_id,
            order_id=payment.order_id,
            currency=payment.currency,
            amount=payment.amount,
            amount_refunded=payment.amount_refunded,
            status=payment.status,
        ),
        line_fulfillment=tuple(
            LineFulfillmentFacts(
                order_item_id=line.order_item_id, returned_quantity=0, replaced_quantity=0
            )
            for line in order.lines
        ),
        inventory=tuple(
            InventoryFacts(
                product_id=product_id,
                available_quantity=index.inventory[product_id].available_quantity,
            )
            for product_id in products
        ),
    )


def expectation_for(
    scenario: ManifestScenario, dataset: SyntheticDataset, index: FactIndex, at: datetime
) -> ScenarioExpectation:
    proposal = proposal_for(scenario)
    requester = requester_for(scenario)
    auth = AuthContext(role=Role.CUSTOMER, customer_id=requester)
    owner = index.orders[scenario.order_id].customer_id
    refusal = evaluate_scope(
        auth,
        proposal,
        order_owner_customer_id=owner,
        purchased_quantities={
            item.order_item_id: item.quantity for item in index.items_by_order[scenario.order_id]
        },
    )
    if refusal in UNPERSISTED_REFUSALS:
        return ScenarioExpectation(
            scenario_id=scenario.scenario_id,
            authorization_outcome=AuthorizationOutcome.REFUSED_UNPERSISTED,
            decision=AuthorizationDecision.DENY,
            reason_codes=(refusal,) if refusal else (),
            amount=None,
            shipping_amount=None,
            approval_required=False,
            initial_action_status=None,
            status_after_approval=None,
            status_after_rejection=None,
            fake_provider_success=None,
        )
    if refusal is not None:
        evaluation = persisted_denial(proposal, refusal)
    else:
        evaluation = evaluate_authorization(
            proposal,
            trusted_facts(dataset, index, order_id=scenario.order_id, actor_customer_id=requester),
            evaluated_at=at,
        )
    approval = evaluation.approval_required
    executes = evaluation.decision is not AuthorizationDecision.DENY
    action_type = proposal.action_type
    return ScenarioExpectation(
        scenario_id=scenario.scenario_id,
        authorization_outcome=AuthorizationOutcome.CREATED,
        decision=evaluation.decision,
        reason_codes=evaluation.reason_codes,
        amount=evaluation.amount,
        shipping_amount=evaluation.shipping_amount,
        approval_required=approval,
        initial_action_status=DECISION_TARGET_STATUS[evaluation.decision],
        status_after_approval=ActionStatus.AUTHORIZED if approval else None,
        status_after_rejection=ActionStatus.REJECTED if approval else None,
        fake_provider_success=(
            FakeSuccessExpectation(
                action_status=ActionStatus.SUCCEEDED,
                refund_ledger_rows=int(action_type in (ActionType.REFUND, ActionType.CANCELLATION)),
                return_rows=int(action_type is ActionType.RETURN),
                replacement_rows=int(action_type is ActionType.REPLACEMENT),
                provider_execute_calls=1,
            )
            if executes
            else None
        ),
    )


def build_expectations(prepared: PreparedDataset) -> Phase3Expectations:
    manifest = prepared.manifest
    index = FactIndex.from_dataset(prepared.dataset)
    scenario_ids = {scenario.scenario_id for scenario in manifest.scenarios}
    for sequence in SEQUENCES:
        if sequence.scenario_id not in scenario_ids:
            raise SyntheticDatasetError(f"Sequence {sequence.sequence_id} has no scenario.")
    return Phase3Expectations(
        schema_version=EXPECTATIONS_SCHEMA_VERSION,
        expectations_version=EXPECTATIONS_VERSION,
        dataset_version=manifest.dataset_version,
        dataset_fingerprint=manifest.dataset_fingerprint,
        ruleset_version=RULESET_VERSION,
        authorization_policy_version=AUTHORIZATION_POLICY.version,
        automatic_refund_limit=AUTHORIZATION_POLICY.automatic_refund_limit,
        evaluated_at=manifest.anchor_time,
        scenarios=tuple(
            expectation_for(scenario, prepared.dataset, index, manifest.anchor_time)
            for scenario in manifest.scenarios
        ),
        sequences=SEQUENCES,
    )


def render_expectations(expectations: Phase3Expectations) -> str:
    return json.dumps(expectations.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def parse_expectations(text: str) -> Phase3Expectations:
    return Phase3Expectations.model_validate_json(text)


def write_expectations(expectations: Phase3Expectations, path: Path = EXPECTATIONS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_expectations(expectations), encoding="utf-8", newline="\n")


def check_committed_expectations(
    expectations: Phase3Expectations, path: Path = EXPECTATIONS_PATH
) -> None:
    """Fail unless the committed file is byte-identical to a fresh generation."""
    if not path.is_file():
        raise SyntheticDatasetError(f"Committed expectations {path.name} are missing.")
    if path.read_text(encoding="utf-8") != render_expectations(expectations):
        raise SyntheticDatasetError(
            "Committed Phase 3 expectations are out of date; regenerate them with the "
            "phase3-expectations task and review the diff."
        )
