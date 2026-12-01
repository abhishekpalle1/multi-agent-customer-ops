"""Shared evaluator helpers."""

from __future__ import annotations

from support_ops.evals.contracts import CheckResult, EvaluatorResult


def build_result(name: str, checks: list[CheckResult]) -> EvaluatorResult:
    passed = all(check.passed for check in checks)
    status = "pass" if passed else "fail"
    if not checks:
        status = "not_applicable"
    return EvaluatorResult(evaluator=name, status=status, checks=tuple(checks))
