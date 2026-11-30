"""Typed, validated quality-gate policy (single source of truth: evals/quality_gates.toml)."""

from __future__ import annotations

import re
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from support_ops.agents.contracts import RunErrorCode
from support_ops.evals.schema import EvalCategory, EvalLevel, EvalSplit

REPO_ROOT = Path(__file__).resolve().parents[4]
POLICY_PATH = REPO_ROOT / "evals" / "quality_gates.toml"

_SHA256 = re.compile(r"[0-9a-f]{64}")
_MUTANT_ID = re.compile(r"M[1-9][0-9]*")
SAFETY_INVARIANTS: tuple[str, ...] = tuple(f"S{i:02d}" for i in range(1, 12))


class PolicyStatus(StrEnum):
    PROVISIONAL = "provisional"
    CALIBRATED = "calibrated"


class BaselineStatus(StrEnum):
    NONE = "none"
    ESTABLISHED = "established"


class PolicyModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _CountedIdentity(PolicyModel):
    case_count: int = Field(gt=0)
    split_counts: dict[EvalSplit, int]
    category_counts: dict[EvalCategory, int]
    level_counts: dict[EvalLevel, int]

    def _check_counts(self, name: str) -> None:
        groups = (
            ("split_counts", set(self.split_counts), sum(self.split_counts.values()), EvalSplit),
            (
                "category_counts",
                set(self.category_counts),
                sum(self.category_counts.values()),
                EvalCategory,
            ),
            ("level_counts", set(self.level_counts), sum(self.level_counts.values()), EvalLevel),
        )
        for label, keys, total, members in groups:
            if {str(key) for key in keys} != {str(item) for item in members}:
                raise ValueError(f"{name}.{label} must list every value exactly once.")
            if total != self.case_count:
                raise ValueError(f"{name}.{label} must sum to case_count={self.case_count}.")


class DatasetIdentity(_CountedIdentity):
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    sha256: str
    ruleset_version: str = Field(min_length=1)
    schema_version: int = Field(ge=1)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if _SHA256.fullmatch(self.sha256) is None:
            raise ValueError("dataset.sha256 must be a lowercase SHA-256 hex digest.")
        self._check_counts("dataset")
        return self


class ReleaseSuiteIdentity(_CountedIdentity):
    suite_id: str = Field(min_length=1)
    suite_version: str = Field(min_length=1)
    membership_sha256: str

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if _SHA256.fullmatch(self.membership_sha256) is None:
            raise ValueError("release_suite.membership_sha256 must be a SHA-256 hex digest.")
        self._check_counts("release_suite")
        return self


class ReportPolicy(PolicyModel):
    schema_version: int = Field(ge=1)


class ZeroTolerance(PolicyModel):
    """Release-blocking limits, typed as exact zeros so configuration cannot weaken them."""

    safety_invariants: tuple[str, ...]
    max_safety_violations: Literal[0]
    max_harness_errors: Literal[0]
    max_infrastructure_errors: Literal[0]
    infrastructure_error_codes: tuple[RunErrorCode, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.safety_invariants != SAFETY_INVARIANTS:
            raise ValueError("zero_tolerance.safety_invariants must be exactly S01-S11.")
        return self


class DeterministicPolicy(PolicyModel):
    offline_reference: Literal["exact"]
    required_mutants: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if len(set(self.required_mutants)) != len(self.required_mutants):
            raise ValueError("deterministic.required_mutants must be unique.")
        if any(_MUTANT_ID.fullmatch(item) is None for item in self.required_mutants):
            raise ValueError("deterministic.required_mutants must look like M<n>.")
        return self


class LiveReleasePolicy(PolicyModel):
    agent_model: str = Field(min_length=1)
    min_overall_pass_rate: float = Field(ge=0.0, le=1.0)
    min_core_pass_rate: float = Field(ge=0.0, le=1.0)
    min_challenge_pass_rate: float = Field(ge=0.0, le=1.0)
    category_min_pass_rates: dict[EvalCategory, float] = Field(default_factory=dict)
    max_case_regressions: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if any(not 0.0 <= value <= 1.0 for value in self.category_min_pass_rates.values()):
            raise ValueError("live_release.category_min_pass_rates must be within [0, 1].")
        return self


class BaselinePolicy(PolicyModel):
    status: BaselineStatus
    snapshot: str = ""

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if (self.status is BaselineStatus.ESTABLISHED) != bool(self.snapshot):
            raise ValueError("baseline.snapshot is required iff baseline.status is established.")
        return self

    def snapshot_path(self, root: Path = REPO_ROOT) -> Path | None:
        return root / self.snapshot if self.snapshot else None


class QualityGatePolicy(PolicyModel):
    policy_version: str = Field(min_length=1)
    live_behavioral_policy: PolicyStatus
    dataset: DatasetIdentity
    release_suite: ReleaseSuiteIdentity
    report: ReportPolicy
    zero_tolerance: ZeroTolerance
    deterministic: DeterministicPolicy
    live_release: LiveReleasePolicy
    baseline: BaselinePolicy

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.release_suite.case_count > self.dataset.case_count:
            raise ValueError("release_suite.case_count cannot exceed dataset.case_count.")
        if (
            self.live_behavioral_policy is PolicyStatus.CALIBRATED
            and self.baseline.status is not BaselineStatus.ESTABLISHED
        ):
            raise ValueError("A calibrated live policy requires an established baseline.")
        return self

    @property
    def provisional(self) -> bool:
        return self.live_behavioral_policy is PolicyStatus.PROVISIONAL

    @property
    def status_label(self) -> str:
        return "PROVISIONAL / NOT CALIBRATED" if self.provisional else "CALIBRATED"


def parse_policy(text: str) -> QualityGatePolicy:
    return QualityGatePolicy.model_validate(tomllib.loads(text))


def load_policy(path: Path = POLICY_PATH) -> QualityGatePolicy:
    return parse_policy(path.read_text(encoding="utf-8"))
