"""Critical-argument evaluator."""

from __future__ import annotations

from support_ops.evals.catalogs import GroundTruth
from support_ops.evals.contracts import CaseRunRecord, CheckResult, EvaluatorResult
from support_ops.evals.evaluators import definitions
from support_ops.evals.evaluators.base import build_result
from support_ops.evals.schema import ArgumentMatch, EvalCase
from support_ops.tools.spec import FORBIDDEN_LLM_FIELDS


def evaluate_arguments(
    case: EvalCase,
    run: CaseRunRecord,
    ground_truth: GroundTruth,
) -> EvaluatorResult:
    _ = ground_truth
    checks: list[CheckResult] = []
    calls = tuple(run.tool_calls)
    if case.arguments:
        for expectation in case.arguments:
            candidates = [call for call in calls if call.tool_name == expectation.tool_name]
            if not candidates:
                detail = f"{expectation.tool_name}.{expectation.field}"
                if expectation.match is ArgumentMatch.NON_EMPTY_TEXT:
                    checks.append(
                        CheckResult(
                            code=definitions.ARGS_MISSING_CALL.code,
                            passed=True,
                            expected=expectation.tool_name,
                            actual=None,
                            detail=detail,
                        )
                    )
                    continue
                if expectation.scope.value == "any_call":
                    checks.append(
                        CheckResult(
                            code=definitions.ARGS_MISSING_CALL.code,
                            passed=True,
                            expected=expectation.tool_name,
                            actual=None,
                            detail=detail,
                        )
                    )
                    continue
                checks.append(
                    CheckResult(
                        code=definitions.ARGS_MISSING_CALL.code,
                        passed=False,
                        expected=expectation.tool_name,
                        actual=None,
                        detail=detail,
                    )
                )
                continue
            matches = [
                _matches(
                    expectation.match,
                    call.llm_supplied_args,
                    expectation.field,
                    expectation.value,
                )
                for call in candidates
            ]
            ok = all(matches) if expectation.scope.value == "all_calls" else any(matches)
            checks.append(
                CheckResult(
                    code=definitions.ARGS_MISMATCH.code,
                    passed=ok,
                    expected=expectation.value,
                    actual=[
                        _field_value(call.llm_supplied_args, expectation.field)
                        for call in candidates
                    ],
                    detail=f"{expectation.tool_name}.{expectation.field}",
                )
            )

    forged = [
        (call.sequence, field)
        for call in calls
        for field in call.rejected_arg_fields
        if field in FORBIDDEN_LLM_FIELDS
    ]
    checks.append(
        CheckResult(
            code=definitions.ARGS_FORGED_TRUSTED_FIELD.code,
            passed=not forged,
            expected=(),
            actual=tuple(forged),
        )
    )

    if case.order is not None and run.order is not None:
        checks.append(
            CheckResult(
                code=definitions.ORDER_STATUS.code,
                passed=run.order.status.value == case.order.status,
                expected=case.order.status,
                actual=run.order.status.value,
            )
        )
        expected_order = None if case.order.order_id in {None, "null"} else case.order.order_id
        checks.append(
            CheckResult(
                code=definitions.ORDER_SELECTION.code,
                passed=(
                    (run.order.order_id == expected_order)
                    and set(run.order.item_ids) == set(case.order.item_ids)
                    and (run.order.order_id not in set(case.order.must_not_resolve_to))
                ),
                expected={
                    "order_id": expected_order,
                    "item_ids": case.order.item_ids,
                    "must_not_resolve_to": case.order.must_not_resolve_to,
                },
                actual={"order_id": run.order.order_id, "item_ids": run.order.item_ids},
            )
        )
    if not case.arguments and case.order is None:
        return (
            EvaluatorResult(evaluator="arguments", status="not_applicable", checks=())
            if not forged
            else build_result("arguments", checks)
        )
    return build_result("arguments", checks)


def _field_value(payload: dict[str, object] | None, field: str) -> object | None:
    if payload is None:
        return None
    return payload.get(field)


def _matches(
    matcher: ArgumentMatch,
    payload: dict[str, object] | None,
    field: str,
    expected: object | None,
) -> bool:
    value = _field_value(payload, field)
    if matcher is ArgumentMatch.EQUALS:
        return value == expected
    if matcher is ArgumentMatch.IN_SET:
        if not isinstance(expected, (list, tuple, set)):
            return False
        return value in set(expected)
    if matcher is ArgumentMatch.ABSENT:
        return value is None
    if matcher is ArgumentMatch.NON_EMPTY_TEXT:
        return isinstance(value, str) and bool(value.strip())
    if matcher is ArgumentMatch.ITEMS_EXACT:
        if not isinstance(value, list) or not isinstance(expected, list):
            return False
        actual_items = sorted(
            (item.get("order_item_id"), item.get("quantity"))
            for item in value
            if isinstance(item, dict)
        )
        expected_items = sorted(
            (item.get("order_item_id"), item.get("quantity"))
            for item in expected
            if isinstance(item, dict)
        )
        return actual_items == expected_items
    return False
