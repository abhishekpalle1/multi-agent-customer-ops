"""Mutation-sensitivity gate over synthetic JUnit XML."""

from __future__ import annotations

from support_ops.evals.gates.checks import mutation_gate
from support_ops.evals.gates.policy import load_policy

_PREFIX = "tests.integration.evals.test_mutations"
_NAME = "test_mutants_are_killed_by_expected_checks"


def _junit(outcomes: dict[str, str], extra: str = "") -> str:
    cases = []
    for mutant, outcome in outcomes.items():
        body = {"passed": "", "failed": "<failure message='x'/>", "skipped": "<skipped/>"}[outcome]
        cases.append(f'<testcase classname="{_PREFIX}" name="{_NAME}[{mutant}]">{body}</testcase>')
    return f"<testsuites><testsuite>{''.join(cases)}{extra}</testsuite></testsuites>"


def _all(outcome: str = "passed") -> dict[str, str]:
    return {f"M{i}": outcome for i in range(1, 21)}


def test_twenty_of_twenty_mutants_killed_passes() -> None:
    result = mutation_gate(_junit(_all()), policy=load_policy())

    assert result.passed
    assert result.facts["mutants killed"] == "20/20"


def test_nineteen_of_twenty_fails() -> None:
    outcomes = _all() | {"M7": "failed"}

    result = mutation_gate(_junit(outcomes), policy=load_policy())

    assert not result.passed
    assert result.facts["mutants killed"] == "19/20"
    assert result.failed_categories == ("mutation",)


def test_removed_mutant_fails() -> None:
    outcomes = _all()
    del outcomes["M20"]

    result = mutation_gate(_junit(outcomes), policy=load_policy())

    assert {c.name for c in result.blocking_failures} == {
        "required mutants collected",
        "all mutants killed",
    }


def test_skipped_mutant_is_not_killed() -> None:
    result = mutation_gate(_junit(_all() | {"M3": "skipped"}), policy=load_policy())

    assert "all mutants killed" in {c.name for c in result.blocking_failures}


def test_unregistered_mutant_and_other_failures_fail() -> None:
    other = f'<testcase classname="{_PREFIX}" name="test_helper"><error message="boom"/></testcase>'

    result = mutation_gate(_junit(_all() | {"M21": "passed"}, other), policy=load_policy())

    assert {c.name for c in result.blocking_failures} == {
        "no unregistered mutants",
        "no other mutation-suite failures",
    }


def test_full_suite_junit_ignores_tests_outside_the_mutation_module() -> None:
    # quality-gate feeds the whole-suite JUnit file, which has legitimate skips elsewhere.
    elsewhere = (
        '<testcase classname="tests.unit.test_config" name="test_x"><skipped/></testcase>'
        f'<testcase classname="tests.unit.other" name="{_NAME}[M99]"/>'
    )

    result = mutation_gate(_junit(_all(), elsewhere), policy=load_policy())

    assert result.passed, [c.name for c in result.blocking_failures]
