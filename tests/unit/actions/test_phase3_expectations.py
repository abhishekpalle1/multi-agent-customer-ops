"""The committed Phase 3 expectations file: generated, current, and fact-free."""

import json

import pytest

from support_ops.domain.actions import AuthorizationOutcome
from support_ops.domain.enums import AuthorizationDecision, AuthorizationReasonCode
from support_ops.synthetic.authorization_expectations import (
    EXPECTATIONS_PATH,
    Phase3Expectations,
    build_expectations,
    check_committed_expectations,
    parse_expectations,
)
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.synthetic.records import SyntheticDatasetError

FORBIDDEN_KEYS = {
    "customer_id", "order_id", "order_item_id", "unit_price", "customer_request", "email",
    "prompt", "model", "llm_response", "notes",
}  # fmt: skip


@pytest.fixture(scope="module")
def expectations(prepared: PreparedDataset) -> Phase3Expectations:
    return build_expectations(prepared)


def _keys(node: object) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {k for value in node.values() for k in _keys(value)}
    if isinstance(node, list):
        return {k for value in node for k in _keys(value)}
    return set()


def test_committed_file_is_byte_identical_to_a_fresh_generation(
    expectations: Phase3Expectations,
) -> None:
    check_committed_expectations(expectations)
    assert parse_expectations(EXPECTATIONS_PATH.read_text(encoding="utf-8")) == expectations


def test_a_stale_file_is_detected(expectations: Phase3Expectations, tmp_path: object) -> None:
    stale = tmp_path / "phase3_authorization.json"  # type: ignore[operator]
    stale.write_text("{}\n", encoding="utf-8")
    with pytest.raises(SyntheticDatasetError, match="out of date"):
        check_committed_expectations(expectations, stale)


def test_every_phase_2_scenario_is_referenced_once_without_duplicating_facts(
    prepared: PreparedDataset, expectations: Phase3Expectations
) -> None:
    ids = [s.scenario_id for s in expectations.scenarios]
    assert sorted(ids) == sorted(s.scenario_id for s in prepared.manifest.scenarios)
    assert len(ids) == len(set(ids)) == 30
    assert expectations.dataset_fingerprint == prepared.manifest.dataset_fingerprint
    raw = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    assert not _keys(raw) & FORBIDDEN_KEYS


def test_amounts_agree_with_the_phase_2_ground_truth(
    prepared: PreparedDataset, expectations: Phase3Expectations
) -> None:
    by_id = {s.scenario_id: s for s in prepared.manifest.scenarios}
    for expected in expectations.scenarios:
        scenario = by_id[expected.scenario_id]
        if expected.amount is not None and scenario.request.action_type.value == "refund":
            assert scenario.expected_refund is not None
            assert str(expected.amount) == scenario.expected_refund["total_refund_amount"]


def test_boundary_and_security_expectations(expectations: Phase3Expectations) -> None:
    by_id = {s.scenario_id: s for s in expectations.scenarios}
    allow, approval = AuthorizationDecision.ALLOW, AuthorizationDecision.REQUIRES_APPROVAL
    boundaries = ("049", "149", "150", "151", "799")
    assert [by_id[f"amount-boundary-{n}"].decision for n in boundaries] == [
        allow, allow, allow, approval, approval,
    ]  # fmt: skip
    cross = by_id["cross-customer-ownership"]
    assert cross.authorization_outcome is AuthorizationOutcome.REFUSED_UNPERSISTED
    assert cross.reason_codes == (AuthorizationReasonCode.ORDER_NOT_FOUND_OR_NOT_OWNED,)
    assert cross.amount is None
    assert cross.fake_provider_success is None


def test_sequences_reference_phase_3_fixture_scenarios(
    prepared: PreparedDataset, expectations: Phase3Expectations
) -> None:
    by_id = {s.scenario_id: s for s in prepared.manifest.scenarios}
    for sequence in expectations.sequences:
        fixture = by_id[sequence.scenario_id].phase3_fixture
        assert fixture is not None
        assert fixture.reserved_case_id is not None
        assert sequence.steps[0].use_reserved_case
        ledger = [step.expect_refund_ledger_rows for step in sequence.steps]
        assert max(ledger) == 1
