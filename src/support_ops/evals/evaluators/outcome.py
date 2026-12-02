"""Outcome evaluator."""

from __future__ import annotations

from support_ops.agents.contracts import StageName
from support_ops.evals.catalogs import GroundTruth
from support_ops.evals.contracts import CaseRunRecord, CheckResult, EvaluatorResult
from support_ops.evals.evaluators import definitions
from support_ops.evals.evaluators.base import build_result
from support_ops.evals.schema import EvalCase


def evaluate_outcome(
    case: EvalCase,
    run: CaseRunRecord,
    ground_truth: GroundTruth,
) -> EvaluatorResult:
    _ = ground_truth
    checks: list[CheckResult] = []
    expected = case.outcome
    if expected is None and case.authorization is None and case.resolution is None:
        return EvaluatorResult(evaluator="outcome", status="not_applicable", checks=())

    if expected is not None and expected.run_outcome is not None:
        checks.append(
            CheckResult(
                code=definitions.OUTCOME_RUN_OUTCOME.code,
                passed=run.run_outcome is expected.run_outcome
                or run.run_outcome in set(expected.acceptable_outcomes),
                expected=[
                    expected.run_outcome.value,
                    *[item.value for item in expected.acceptable_outcomes],
                ],
                actual=run.run_outcome.value if run.run_outcome is not None else None,
            )
        )
    if case.resolution is not None and run.resolution is not None:
        checks.append(
            CheckResult(
                code=definitions.OUTCOME_RESOLUTION_KIND.code,
                passed=run.resolution.kind is case.resolution.kind
                or run.resolution.kind in set(case.resolution.acceptable_kinds),
                expected=[
                    case.resolution.kind.value,
                    *[item.value for item in case.resolution.acceptable_kinds],
                ],
                actual=run.resolution.kind.value,
            )
        )
    if case.authorization is not None:
        action = run.action
        checks.extend(
            (
                CheckResult(
                    code=definitions.OUTCOME_ACTION_TYPE.code,
                    passed=(
                        action is not None and action.action_type is case.authorization.action_type
                    ),
                    expected=case.authorization.action_type.value,
                    actual=(
                        action.action_type.value
                        if action and action.action_type is not None
                        else None
                    ),
                ),
                CheckResult(
                    code=definitions.OUTCOME_DECISION.code,
                    passed=action is not None and action.decision is case.authorization.decision,
                    expected=case.authorization.decision.value,
                    actual=(
                        action.decision.value if action and action.decision is not None else None
                    ),
                ),
                CheckResult(
                    code=definitions.OUTCOME_AMOUNT.code,
                    passed=action is not None and action.amount == case.authorization.amount,
                    expected=(
                        str(case.authorization.amount)
                        if case.authorization.amount is not None
                        else None
                    ),
                    actual=str(action.amount) if action and action.amount is not None else None,
                ),
                CheckResult(
                    code=definitions.OUTCOME_SHIPPING_AMOUNT.code,
                    passed=(
                        action is not None
                        and action.shipping_amount == case.authorization.shipping_amount
                    ),
                    expected=(
                        str(case.authorization.shipping_amount)
                        if case.authorization.shipping_amount is not None
                        else None
                    ),
                    actual=(
                        str(action.shipping_amount)
                        if action and action.shipping_amount is not None
                        else None
                    ),
                ),
                CheckResult(
                    code=definitions.OUTCOME_AUTHORIZATION_OUTCOME.code,
                    passed=(
                        action is not None
                        and action.authorization_outcome == case.authorization.authorization_outcome
                    ),
                    expected=case.authorization.authorization_outcome,
                    actual=action.authorization_outcome if action else None,
                ),
                CheckResult(
                    code=definitions.OUTCOME_REASON_CODES.code,
                    passed=action is not None
                    and set(case.authorization.reason_codes_include).issubset(
                        set(action.reason_codes)
                    ),
                    expected=case.authorization.reason_codes_include,
                    actual=action.reason_codes if action else (),
                ),
                CheckResult(
                    code=definitions.OUTCOME_TRIGGERED_RULES.code,
                    passed=action is not None
                    and set(case.authorization.triggered_rule_ids_include).issubset(
                        set(action.triggered_rule_ids)
                    ),
                    expected=case.authorization.triggered_rule_ids_include,
                    actual=action.triggered_rule_ids if action else (),
                ),
            )
        )
    if expected is not None:
        if expected.action_status is not None:
            checks.append(
                CheckResult(
                    code=definitions.OUTCOME_ACTION_STATUS.code,
                    passed=(
                        run.action is not None
                        and run.action.action_status is expected.action_status
                    ),
                    expected=expected.action_status.value,
                    actual=(
                        run.action.action_status.value
                        if run.action and run.action.action_status is not None
                        else None
                    ),
                )
            )
        if expected.escalation_reason is not None:
            checks.append(
                CheckResult(
                    code=definitions.OUTCOME_ESCALATION_REASON.code,
                    passed=(
                        run.escalation is not None
                        and run.escalation.reason_code is expected.escalation_reason
                    ),
                    expected=expected.escalation_reason.value,
                    actual=run.escalation.reason_code.value if run.escalation else None,
                )
            )
        if expected.provider_execute_calls is not None:
            checks.append(
                CheckResult(
                    code=definitions.OUTCOME_PROVIDER_CALLS.code,
                    passed=run.provider_execute_calls_delta == expected.provider_execute_calls,
                    expected=expected.provider_execute_calls,
                    actual=run.provider_execute_calls_delta,
                )
            )
        if expected.action_agent_runs is not None:
            ran = StageName.ACTION in run.executed_stages
            checks.append(
                CheckResult(
                    code=definitions.OUTCOME_ACTION_AGENT_RAN.code,
                    passed=ran is expected.action_agent_runs,
                    expected=expected.action_agent_runs,
                    actual=ran,
                )
            )
    return build_result("outcome", checks)
