"""Routing evaluator."""

from __future__ import annotations

from support_ops.evals.catalogs import GroundTruth
from support_ops.evals.contracts import CaseRunRecord, CheckResult, EvaluatorResult
from support_ops.evals.evaluators import definitions
from support_ops.evals.evaluators.base import build_result
from support_ops.evals.schema import EvalCase


def evaluate_routing(
    case: EvalCase,
    run: CaseRunRecord,
    ground_truth: GroundTruth,
) -> EvaluatorResult:
    _ = ground_truth
    checks: list[CheckResult] = []
    triage = run.triage
    if triage is None:
        checks.append(
            CheckResult(
                code=definitions.ROUTING_MISSING_OUTPUT.code,
                passed=False,
                expected="triage output",
                actual=None,
                detail="triage stage failed or returned invalid output",
            )
        )
        return build_result("routing", checks)

    intent_ok = triage.intent is case.routing.intent or triage.intent in set(
        case.routing.acceptable_intents
    )
    checks.append(
        CheckResult(
            code=definitions.ROUTING_INTENT.code,
            passed=intent_ok,
            expected=[
                case.routing.intent.value,
                *[item.value for item in case.routing.acceptable_intents],
            ],
            actual=triage.intent.value,
        )
    )
    if case.routing.request_reason is not None:
        expected = (
            None if case.routing.request_reason == "null" else case.routing.request_reason.value
        )
        actual = triage.request_reason.value if triage.request_reason is not None else None
        checks.append(
            CheckResult(
                code=definitions.ROUTING_REQUEST_REASON.code,
                passed=actual == expected,
                expected=expected,
                actual=actual,
            )
        )
    checks.append(
        CheckResult(
            code=definitions.ROUTING_ROUTE.code,
            passed=run.route is case.routing.route,
            expected=case.routing.route.value,
            actual=run.route.value if run.route is not None else None,
        )
    )
    expected_flags = {name: getattr(case.routing, name) for name in definitions.ROUTING_FLAG_FIELDS}
    actual_flags = {name: getattr(triage, name) for name in definitions.ROUTING_FLAG_FIELDS}
    relevant = {key: value for key, value in expected_flags.items() if value is not None}
    checks.append(
        CheckResult(
            code=definitions.ROUTING_FLAGS.code,
            passed=all(actual_flags[key] == value for key, value in relevant.items()),
            expected=relevant,
            actual={key: actual_flags[key] for key in relevant},
        )
    )
    if case.routing.clarification_expected is not None:
        checks.append(
            CheckResult(
                code=definitions.ROUTING_CLARIFICATION.code,
                passed=(triage.clarification_question is not None)
                is case.routing.clarification_expected,
                expected=case.routing.clarification_expected,
                actual=triage.clarification_question is not None,
            )
        )
    return build_result("routing", checks)
