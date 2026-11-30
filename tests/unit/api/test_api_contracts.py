"""Response projection, outcome-to-HTTP mapping, and request validation contracts."""

import json

import pytest
from api_fixtures import SENTINELS, result, results_by_outcome
from pydantic import ValidationError

from support_ops.agents.contracts import RunErrorCode, RunOutcome
from support_ops.api.contracts import (
    ChatRequest,
    OperationErrorCode,
    http_status_for,
    operation_error,
    project_result,
)


@pytest.mark.parametrize("outcome", sorted(set(RunOutcome) - {RunOutcome.INTERNAL_ERROR}))
def test_every_business_outcome_is_an_application_level_200(outcome: RunOutcome) -> None:
    operation = results_by_outcome()[outcome]

    assert http_status_for(operation) == 200
    assert project_result(operation).outcome is outcome
    assert project_result(operation).error_code is None


@pytest.mark.parametrize(
    ("code", "api_code", "status"),
    [
        (RunErrorCode.MODEL_UNAVAILABLE, OperationErrorCode.MODEL_UNAVAILABLE, 503),
        (RunErrorCode.MODEL_TIMEOUT, OperationErrorCode.MODEL_TIMEOUT, 504),
        (RunErrorCode.DEPENDENCY_UNAVAILABLE, OperationErrorCode.DEPENDENCY_UNAVAILABLE, 503),
        (RunErrorCode.INVALID_AGENT_OUTPUT, OperationErrorCode.AGENT_FAILURE, 502),
        (RunErrorCode.TOOL_BUDGET_EXHAUSTED, OperationErrorCode.AGENT_FAILURE, 502),
        (RunErrorCode.INTERNAL, OperationErrorCode.INTERNAL_ERROR, 500),
    ],
)
def test_contained_failures_map_to_closed_codes_and_5xx(
    code: RunErrorCode, api_code: OperationErrorCode, status: int
) -> None:
    operation = result(RunOutcome.INTERNAL_ERROR, error_code=code)

    assert http_status_for(operation) == status
    assert project_result(operation).error_code is api_code


def test_every_run_error_code_has_an_api_mapping() -> None:
    for code in RunErrorCode:
        api_code, status = operation_error(code)
        assert api_code in OperationErrorCode
        assert 500 <= status < 600


@pytest.mark.parametrize("outcome", list(RunOutcome))
def test_projection_never_exposes_internal_fields(outcome: RunOutcome) -> None:
    operation = (
        result(RunOutcome.INTERNAL_ERROR, error_code=RunErrorCode.INTERNAL)
        if outcome is RunOutcome.INTERNAL_ERROR
        else results_by_outcome()[outcome]
    )

    body = project_result(operation).model_dump(mode="json")
    text = json.dumps(body)

    assert not [sentinel for sentinel in SENTINELS if sentinel in text]
    for forbidden in ("agent_outputs", "stages", "tool_calls", "agent_model", "approval_id"):
        assert forbidden not in text
    assert "RFD-9.9" not in text


def test_projection_keeps_customer_safe_fields() -> None:
    operation = results_by_outcome()[RunOutcome.REQUIRES_APPROVAL]

    body = project_result(operation).model_dump(mode="json")

    assert body["trace_id"] == operation.trace_id
    assert body["run_id"] == operation.run_id
    assert body["customer_message"] == operation.customer_message
    assert body["action"]["approval_pending"] is True
    assert body["action"]["amount"] == "49.99"
    assert body["policy_citations"] == [
        {"section_id": "DMG-4.2", "citation": "Damaged items, section 4.2", "policy_version": "3"}
    ]


def test_reconciliation_projection_flags_the_unknown_outcome() -> None:
    body = project_result(results_by_outcome()[RunOutcome.RECONCILIATION_REQUIRED])

    assert body.action is not None
    assert body.action.reconciliation_required is True
    assert body.action.approval_pending is False


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": "   "},
        {"message": "x" * 2001},
        {"message": 5},
        {"message": "hi", "customer_id": "CUST-20"},
        {"message": "hi", "role": "supervisor"},
        {"message": "hi", "amount": "1.00"},
    ],
)
def test_chat_request_rejects_invalid_or_identity_bearing_bodies(payload: object) -> None:
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(payload)


def test_chat_request_strips_surrounding_whitespace() -> None:
    assert ChatRequest.model_validate({"message": "  Where is my order?  "}).message == (
        "Where is my order?"
    )
