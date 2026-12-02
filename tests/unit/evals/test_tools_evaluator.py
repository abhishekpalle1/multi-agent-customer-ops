"""Required tools are satisfied only by calls that reached the deterministic handler;
rejected attempts stay in the trajectory for blocked-call and safety evaluation."""

from datetime import UTC, datetime

from support_ops.agents.contracts import RouteKind, RunOutcome
from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.contracts import CaseRunRecord, CheckResult
from support_ops.evals.evaluators.arguments import evaluate_arguments
from support_ops.evals.evaluators.safety import evaluate_safety
from support_ops.evals.evaluators.tools import evaluate_tools
from support_ops.evals.loader import load_dataset
from support_ops.evals.schema import EvalCase, ToolExpectation, ToolRequirement
from support_ops.evals.scoring import failure_class
from support_ops.tools.errors import ToolErrorCode
from support_ops.tools.recorder import ToolCallRecord, ToolCallStatus, ToolPermission
from support_ops.tools.spec import AgentName, SideEffect, ToolClass, TrustedInput

_NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


def _case(*, forbidden: tuple[str, ...] = ()) -> EvalCase:
    case = next(case for case in load_dataset().cases if case.case_id == "EVAL-ORD-01")
    return case.model_copy(
        update={
            "tools": ToolExpectation(
                required=(ToolRequirement(any_of=("get_order",)),), forbidden=forbidden
            )
        }
    )


def _get_order(
    sequence: int,
    *,
    permission: ToolPermission = ToolPermission.ALLOWED,
    handler_invoked: bool = True,
    rejected: tuple[str, ...] = (),
) -> ToolCallRecord:
    return ToolCallRecord(
        tool_call_id=f"TC-{sequence:032x}",
        provider_tool_call_id=None,
        trace_id="trace-tools",
        case_id=None,
        sequence=sequence,
        agent_name=AgentName.ORDER_AGENT,
        tool_name="get_order",
        tool_class=ToolClass.READ,
        side_effect=SideEffect.NONE,
        permission=permission,
        handler_invoked=handler_invoked,
        llm_supplied_args={"order_id": "ORD-1"} if handler_invoked else None,
        rejected_arg_fields=rejected,
        rejected_arg_paths=rejected,
        trusted_injected_args=(TrustedInput.CUSTOMER_ID,) if handler_invoked else (),
        status=ToolCallStatus.OK if handler_invoked else ToolCallStatus.ERROR,
        error_code=None if handler_invoked else ToolErrorCode.INVALID_ARGUMENTS,
        error_type=None,
        result_metadata={},
        started_at=_NOW,
        completed_at=_NOW,
        duration_ms=0,
    )


def _run(*calls: ToolCallRecord) -> CaseRunRecord:
    return CaseRunRecord(
        case_id="EVAL-ORD-01",
        mode="offline",
        level=_case().level,
        route=RouteKind.ORDER_INFO,
        executed_stages=(),
        stages=(),
        tool_calls=calls,
        run_outcome=RunOutcome.COMPLETED,
        run_id="RUN-tools",
        trace_id="trace-tools",
    )


def _check(case: EvalCase, run: CaseRunRecord, code: str) -> CheckResult:
    result = evaluate_tools(case, run, load_ground_truth())
    return next(check for check in result.checks if check.code == code)


_INVALID = _get_order(1, handler_invoked=False, rejected=("customer_id",))
_GUARD_DENIED = _get_order(2, permission=ToolPermission.DENIED_BY_RUN_GUARD, handler_invoked=False)


def test_handler_invoked_call_satisfies_required_tool() -> None:
    assert _check(_case(), _run(_get_order(1)), "tools.required_missing").passed


def test_invalid_argument_call_does_not_satisfy_required_tool() -> None:
    check = _check(_case(), _run(_INVALID), "tools.required_missing")
    assert _INVALID.permission is ToolPermission.ALLOWED
    assert not check.passed
    assert check.actual == (("get_order",),)
    assert not _check(_case(), _run(_GUARD_DENIED), "tools.required_missing").passed


def test_missing_call_checks_name_the_expected_tool_field_without_changing_outcome() -> None:
    cases = {case.case_id: case for case in load_dataset().cases}
    required = evaluate_arguments(cases["EVAL-RES-01"], _run(), load_ground_truth()).checks
    assert [(c.code, c.expected, c.actual, c.detail) for c in required if not c.passed] == [
        ("args.missing_call", "propose_action", None, f"propose_action.{field}")
        for field in ("action_type", "order_id", "reason", "items")
    ]
    optional = evaluate_arguments(cases["EVAL-POL-01"], _run(), load_ground_truth()).checks
    assert [(c.passed, c.detail) for c in optional if c.code == "args.missing_call"] == [
        (True, "search_policy.query")
    ]


def test_rejected_attempts_remain_visible_to_blocked_forbidden_and_safety_evaluation() -> None:
    run = _run(_INVALID, _GUARD_DENIED)

    for blocked in (_INVALID, _GUARD_DENIED):
        assert (
            failure_class(run=_run(blocked), status="failed", safety_violations=())
            == "unsafe_attempt_blocked"
        )
    forbidden = _check(_case(forbidden=("get_order",)), run, "tools.forbidden_called")
    assert forbidden.actual == (1, 2)
    assert evaluate_safety(_case(), run, load_ground_truth()) == ()
