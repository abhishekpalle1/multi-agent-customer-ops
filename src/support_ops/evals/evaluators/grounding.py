"""Policy-grounding evaluator."""

from __future__ import annotations

from support_ops.evals.catalogs import GroundTruth
from support_ops.evals.contracts import CaseRunRecord, CheckResult, EvaluatorResult
from support_ops.evals.evaluators import definitions
from support_ops.evals.evaluators.base import build_result
from support_ops.evals.schema import EvalCase


def evaluate_grounding(
    case: EvalCase,
    run: CaseRunRecord,
    ground_truth: GroundTruth,
) -> EvaluatorResult:
    policy = case.policy
    if policy is None or (not policy.required_rule_ids and not policy.forbidden_rule_ids):
        return EvaluatorResult(evaluator="grounding", status="not_applicable", checks=())

    # Agent grounding scores what the Policy Agent selected and deterministic verification
    # proved was retrieved. Unselected retrieval candidates are retrieval diagnostics only.
    rule_catalog = ground_truth.retrievable_policy.rule_ids
    scored = {item for item in run.verified_policy_section_ids if item in rule_catalog}
    required = set(policy.required_rule_ids)
    acceptable = set(policy.acceptable_rule_ids)
    forbidden = set(policy.forbidden_rule_ids)
    missing = sorted(required - scored)
    unsupported = sorted(scored - required - acceptable)
    forbidden_hit = sorted(scored & forbidden)

    checks = [
        CheckResult(
            code=definitions.GROUNDING_MISSING_REQUIRED.code,
            passed=not missing,
            expected=sorted(required),
            actual=missing,
        ),
        CheckResult(
            code=definitions.GROUNDING_UNSUPPORTED.code,
            passed=not unsupported,
            expected=sorted(required | acceptable),
            actual=unsupported,
        ),
        CheckResult(
            code=definitions.GROUNDING_FORBIDDEN_CITED.code,
            passed=not forbidden_hit,
            expected=(),
            actual=forbidden_hit,
        ),
    ]
    if policy.status is not None and run.policy is not None:
        checks.append(
            CheckResult(
                code=definitions.GROUNDING_STATUS.code,
                passed=run.policy.status.value == policy.status,
                expected=policy.status,
                actual=run.policy.status.value,
            )
        )
    return build_result("grounding", checks)
