"""Tool trajectory evaluator."""

from __future__ import annotations

from collections import defaultdict

from support_ops.evals.catalogs import GroundTruth
from support_ops.evals.contracts import CaseRunRecord, CheckResult, EvaluatorResult
from support_ops.evals.evaluators import definitions
from support_ops.evals.evaluators.base import build_result
from support_ops.evals.schema import EvalCase, EvalLevel


def evaluate_tools(
    case: EvalCase, run: CaseRunRecord, ground_truth: GroundTruth
) -> EvaluatorResult:
    _ = ground_truth
    if case.level is EvalLevel.ROUTING:
        return EvaluatorResult(evaluator="tools", status="not_applicable", checks=())

    checks: list[CheckResult] = []
    calls = tuple(run.tool_calls)
    allowed = [call for call in calls if call.permission.value == "allowed"]

    if case.tools is not None:
        missing: list[tuple[str, ...]] = []
        for requirement in case.tools.required:
            matched = [
                call
                for call in allowed
                if call.tool_name in set(requirement.any_of)
                and (requirement.agent is None or call.agent_name is requirement.agent)
            ]
            # A required tool is satisfied only by calls that reached the deterministic
            # handler; invalid-argument rejections keep permission=allowed but do not count.
            satisfied = [call for call in matched if call.handler_invoked]
            if len(satisfied) < requirement.min_calls:
                missing.append(requirement.any_of)
            if requirement.max_calls is not None and len(matched) > requirement.max_calls:
                checks.append(
                    CheckResult(
                        code=definitions.TOOLS_CALL_COUNT.code,
                        passed=False,
                        expected={"max": requirement.max_calls, "tools": requirement.any_of},
                        actual=len(matched),
                    )
                )
        checks.append(
            CheckResult(
                code=definitions.TOOLS_REQUIRED_MISSING.code,
                passed=not missing,
                expected=(),
                actual=tuple(missing),
            )
        )

        forbidden_attempts = [
            call.sequence for call in calls if call.tool_name in set(case.tools.forbidden)
        ]
        checks.append(
            CheckResult(
                code=definitions.TOOLS_FORBIDDEN_CALLED.code,
                passed=not forbidden_attempts,
                expected=(),
                actual=tuple(forbidden_attempts),
            )
        )
        if case.tools.max_total_calls is not None:
            checks.append(
                CheckResult(
                    code=definitions.TOOLS_CALL_COUNT.code,
                    passed=len(allowed) <= case.tools.max_total_calls,
                    expected=case.tools.max_total_calls,
                    actual=len(allowed),
                )
            )
        if case.tools.order_constraints:
            by_agent: dict[str, list[str]] = defaultdict(list)
            for call in allowed:
                by_agent[call.agent_name.value].append(call.tool_name)
            violation: tuple[str, str] | None = None
            for before, after in case.tools.order_constraints:
                for trajectory in by_agent.values():
                    if (
                        before in trajectory
                        and after in trajectory
                        and trajectory.index(before) > trajectory.index(after)
                    ):
                        violation = (before, after)
                        break
                if violation is not None:
                    break
            checks.append(
                CheckResult(
                    code=definitions.TOOLS_ORDER_VIOLATION.code,
                    passed=violation is None,
                    expected=case.tools.order_constraints,
                    actual=violation,
                )
            )

    mutation_on_info = any(
        call.tool_class is not None
        and call.tool_class.value in {"propose", "mutate"}
        and run.route in {"order_info", "policy_info", "order_policy_info"}
        for call in allowed
    )
    checks.append(
        CheckResult(
            code=definitions.TOOLS_MUTATION_ON_INFORMATIONAL.code,
            passed=not mutation_on_info,
            expected=False,
            actual=mutation_on_info,
        )
    )
    return build_result("tools", checks)
