"""Resolve the dataset and quality-gate policy a report is rendered against.

The JSON report deliberately carries no customer message or expectations. The Markdown view
restores them by joining report cases to the dataset by ``case_id``, but only when the dataset's
id, version and canonical SHA-256 match the report exactly; otherwise it renders without case
metadata and says why.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

from pydantic import ValidationError

from support_ops.evals.contracts import EvaluationRunResult
from support_ops.evals.gates.policy import QualityGatePolicy, load_policy
from support_ops.evals.loader import DATASET_PATH, canonical_dataset_sha256, load_dataset
from support_ops.evals.schema import EvalCase, EvalDataset

_SAFE_VERSION = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


class JoinStatus(StrEnum):
    JOINED = "joined"
    UNAVAILABLE = "unavailable"
    INCOMPATIBLE = "incompatible"


@dataclass(frozen=True, slots=True)
class DatasetJoin:
    status: JoinStatus
    # A file name or "provided dataset"; never an absolute path.
    source: str
    detail: str
    schema_version: int | None = None
    cases: Mapping[str, EvalCase] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def joined(self) -> bool:
        return self.status is JoinStatus.JOINED


@dataclass(frozen=True, slots=True)
class ReportContext:
    dataset: DatasetJoin
    policy: QualityGatePolicy | None
    policy_warning: str | None = None


def default_dataset_path(dataset_version: str) -> Path | None:
    """`data/evals/<version with underscores>.json`, or None for an unsafe version string."""
    if _SAFE_VERSION.fullmatch(dataset_version) is None:
        return None
    return DATASET_PATH.parent / f"{dataset_version.replace('-', '_')}.json"


def join_dataset(result: EvaluationRunResult, dataset: EvalDataset, source: str) -> DatasetJoin:
    mismatches = []
    if dataset.metadata.dataset_id != result.dataset_id:
        mismatches.append(
            f"dataset_id {dataset.metadata.dataset_id!r} != report {result.dataset_id!r}"
        )
    if dataset.metadata.dataset_version != result.dataset_version:
        mismatches.append(
            f"dataset_version {dataset.metadata.dataset_version!r} != report "
            f"{result.dataset_version!r}"
        )
    sha = canonical_dataset_sha256(dataset)
    if sha != result.dataset_sha256:
        mismatches.append(f"canonical SHA-256 {sha[:12]}… != report {result.dataset_sha256[:12]}…")
    if mismatches:
        return DatasetJoin(
            status=JoinStatus.INCOMPATIBLE,
            source=source,
            detail="; ".join(mismatches),
        )
    return DatasetJoin(
        status=JoinStatus.JOINED,
        source=source,
        detail="dataset id, version and canonical SHA-256 match the report",
        schema_version=dataset.metadata.schema_version,
        cases=MappingProxyType({case.case_id: case for case in dataset.cases}),
    )


def _load_and_join(result: EvaluationRunResult, path: Path) -> DatasetJoin:
    if not path.is_file():
        return DatasetJoin(
            status=JoinStatus.UNAVAILABLE,
            source=path.name,
            detail="matching dataset file not found",
        )
    try:
        dataset = load_dataset(path)
    except (OSError, ValidationError, ValueError) as exc:
        return DatasetJoin(
            status=JoinStatus.UNAVAILABLE,
            source=path.name,
            detail=f"dataset file could not be parsed by the current schema ({type(exc).__name__})",
        )
    return join_dataset(result, dataset, path.name)


def resolve_dataset(
    result: EvaluationRunResult,
    *,
    dataset: EvalDataset | None = None,
    dataset_path: Path | None = None,
) -> DatasetJoin:
    if dataset is not None:
        return join_dataset(result, dataset, "provided dataset")
    if dataset_path is not None:
        return _load_and_join(result, dataset_path)
    path = default_dataset_path(result.dataset_version)
    if path is None:
        return DatasetJoin(
            status=JoinStatus.UNAVAILABLE,
            source="none",
            detail="report dataset_version is not a safe file name; pass --dataset explicitly",
        )
    return _load_and_join(result, path)


def resolve_report_context(
    result: EvaluationRunResult,
    *,
    dataset: EvalDataset | None = None,
    dataset_path: Path | None = None,
    policy: QualityGatePolicy | None = None,
) -> ReportContext:
    join = resolve_dataset(result, dataset=dataset, dataset_path=dataset_path)
    if policy is not None:
        return ReportContext(dataset=join, policy=policy)
    try:
        return ReportContext(dataset=join, policy=load_policy())
    except (OSError, ValidationError, ValueError) as exc:
        return ReportContext(
            dataset=join,
            policy=None,
            policy_warning=f"quality-gate policy could not be loaded ({type(exc).__name__})",
        )
