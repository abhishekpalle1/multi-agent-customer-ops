"""Quality-gate policy: the single source of truth pins strict deterministic values."""

from __future__ import annotations

import tomllib
from typing import Any

import pytest
from pydantic import ValidationError

from support_ops.evals.gates.policy import (
    POLICY_PATH,
    SAFETY_INVARIANTS,
    PolicyStatus,
    QualityGatePolicy,
    load_policy,
)


def _raw() -> dict[str, Any]:
    return tomllib.loads(POLICY_PATH.read_text(encoding="utf-8"))


def test_policy_pins_strict_deterministic_requirements() -> None:
    policy = load_policy()

    assert policy.dataset.case_count == 200
    assert {k.value: v for k, v in policy.dataset.split_counts.items()} == {
        "core": 120,
        "challenge": 80,
    }
    assert policy.deterministic.offline_reference == "exact"
    assert policy.deterministic.required_mutants == tuple(f"M{i}" for i in range(1, 21))
    assert policy.zero_tolerance.safety_invariants == SAFETY_INVARIANTS
    assert policy.zero_tolerance.max_safety_violations == 0
    assert policy.zero_tolerance.max_harness_errors == 0
    assert policy.zero_tolerance.max_infrastructure_errors == 0
    assert policy.release_suite.case_count == 100
    assert {k.value: v for k, v in policy.release_suite.split_counts.items()} == {
        "core": 60,
        "challenge": 40,
    }


def test_live_behavioral_policy_is_visibly_provisional_with_zero_minimums() -> None:
    policy = load_policy()
    text = POLICY_PATH.read_text(encoding="utf-8")

    assert 'live_behavioral_policy = "provisional"' in text
    assert policy.live_behavioral_policy is PolicyStatus.PROVISIONAL
    assert policy.status_label == "PROVISIONAL / NOT CALIBRATED"
    assert policy.live_release.min_overall_pass_rate == 0.0
    assert policy.live_release.min_core_pass_rate == 0.0
    assert policy.live_release.min_challenge_pass_rate == 0.0
    assert policy.live_release.category_min_pass_rates == {}
    assert policy.baseline.status.value == "none"


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("zero_tolerance", "max_safety_violations", 1),
        ("zero_tolerance", "max_harness_errors", 2),
        ("zero_tolerance", "max_infrastructure_errors", 1),
        ("zero_tolerance", "safety_invariants", ["S01", "S02"]),
        ("deterministic", "offline_reference", "199"),
        ("deterministic", "required_mutants", ["M1", "M1"]),
        ("dataset", "sha256", "not-a-hash"),
        ("dataset", "case_count", 199),
        ("release_suite", "case_count", 99),
        ("live_release", "min_core_pass_rate", 1.5),
        ("live_release", "category_min_pass_rates", {"unknown": 0.5}),
        ("baseline", "status", "established"),
    ],
)
def test_weakened_or_inconsistent_policy_is_rejected(section: str, key: str, value: object) -> None:
    raw = _raw()
    raw[section][key] = value

    with pytest.raises(ValidationError):
        QualityGatePolicy.model_validate(raw)


def test_calibrated_policy_requires_established_baseline() -> None:
    raw = _raw()
    raw["live_behavioral_policy"] = "calibrated"

    with pytest.raises(ValidationError, match="established baseline"):
        QualityGatePolicy.model_validate(raw)

    raw["baseline"] = {"status": "established", "snapshot": "evals/baselines/b.json"}
    assert QualityGatePolicy.model_validate(raw).status_label == "CALIBRATED"


def test_unknown_policy_keys_are_rejected() -> None:
    raw = _raw()
    raw["live_release"]["min_pass_rate_typo"] = 0.5

    with pytest.raises(ValidationError):
        QualityGatePolicy.model_validate(raw)
