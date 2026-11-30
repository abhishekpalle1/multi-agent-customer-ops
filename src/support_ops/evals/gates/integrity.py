"""Dataset and fixed release-suite integrity against the quality-gate policy."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from support_ops.evals.catalogs import GroundTruth
from support_ops.evals.gates.policy import QualityGatePolicy
from support_ops.evals.gates.results import CheckCategory, GateCheck, GateResult, check
from support_ops.evals.loader import canonical_dataset_sha256
from support_ops.evals.schema import EvalDataset
from support_ops.evals.validation import validate_dataset

_INTEGRITY = CheckCategory.INTEGRITY


def membership_sha256(case_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(case_ids)).encode("utf-8")).hexdigest()


def _plain[K: str](counts: Mapping[K, int]) -> dict[str, int]:
    return {str(key): value for key, value in sorted(counts.items()) if value}


def _counts_check[A: str, B: str](
    name: str, expected: Mapping[A, int], actual: Mapping[B, int]
) -> GateCheck:
    want, got = _plain(expected), _plain(actual)
    return check(name, _INTEGRITY, want == got, expected=want, actual=got)


def _duplicates(case_ids: Sequence[str]) -> list[str]:
    return sorted(case_id for case_id, count in Counter(case_ids).items() if count > 1)


def dataset_checks(
    dataset: EvalDataset, policy: QualityGatePolicy, ground_truth: GroundTruth
) -> list[GateCheck]:
    expected = policy.dataset
    meta = dataset.metadata
    issues = validate_dataset(dataset, ground_truth)
    ids = [case.case_id for case in dataset.cases]
    sha = canonical_dataset_sha256(dataset)
    return [
        check(
            "dataset validation (V1-V15)",
            _INTEGRITY,
            not issues,
            expected="0 issues",
            actual=f"{len(issues)} issues",
            detail="; ".join(f"{item.code} {item.case_id or 'dataset'}" for item in issues[:10]),
        ),
        check(
            "dataset identity",
            _INTEGRITY,
            (meta.dataset_id, meta.dataset_version, meta.ruleset_version, meta.schema_version)
            == (
                expected.dataset_id,
                expected.dataset_version,
                expected.ruleset_version,
                expected.schema_version,
            ),
            expected=f"{expected.dataset_id}/{expected.dataset_version}/"
            f"{expected.ruleset_version}/schema {expected.schema_version}",
            actual=f"{meta.dataset_id}/{meta.dataset_version}/{meta.ruleset_version}/"
            f"schema {meta.schema_version}",
        ),
        check(
            "dataset sha256",
            _INTEGRITY,
            sha == expected.sha256,
            expected=expected.sha256,
            actual=sha,
            detail="Intentional dataset changes must update the versioned policy evidence.",
        ),
        check(
            "dataset case count",
            _INTEGRITY,
            len(ids) == expected.case_count,
            expected=expected.case_count,
            actual=len(ids),
        ),
        check(
            "dataset unique case ids",
            _INTEGRITY,
            not _duplicates(ids),
            expected="no duplicates",
            actual=", ".join(_duplicates(ids)) or "no duplicates",
        ),
        _counts_check(
            "dataset split counts",
            expected.split_counts,
            Counter(case.split.value for case in dataset.cases),
        ),
        _counts_check(
            "dataset category counts",
            expected.category_counts,
            Counter(case.category.value for case in dataset.cases),
        ),
        _counts_check(
            "dataset level counts",
            expected.level_counts,
            Counter(case.level.value for case in dataset.cases),
        ),
    ]


def release_suite_checks(
    dataset: EvalDataset, policy: QualityGatePolicy, suite_ids: Sequence[str]
) -> list[GateCheck]:
    expected = policy.release_suite
    by_id = {case.case_id: case for case in dataset.cases}
    unknown = sorted(case_id for case_id in suite_ids if case_id not in by_id)
    members = [by_id[case_id] for case_id in suite_ids if case_id in by_id]
    sha = membership_sha256(suite_ids)
    return [
        check(
            "release suite case count",
            _INTEGRITY,
            len(suite_ids) == expected.case_count,
            expected=expected.case_count,
            actual=len(suite_ids),
        ),
        check(
            "release suite unique case ids",
            _INTEGRITY,
            not _duplicates(suite_ids),
            expected="no duplicates",
            actual=", ".join(_duplicates(suite_ids)) or "no duplicates",
        ),
        check(
            "release suite cases exist in dataset",
            _INTEGRITY,
            not unknown,
            expected="all present",
            actual=", ".join(unknown) or "all present",
        ),
        check(
            "release suite membership sha256",
            _INTEGRITY,
            sha == expected.membership_sha256,
            expected=expected.membership_sha256,
            actual=sha,
            detail="Release-suite membership changed; update the suite version and policy "
            "deliberately, never silently.",
        ),
        _counts_check(
            "release suite split counts",
            expected.split_counts,
            Counter(case.split.value for case in members),
        ),
        _counts_check(
            "release suite category counts",
            expected.category_counts,
            Counter(case.category.value for case in members),
        ),
        _counts_check(
            "release suite level counts",
            expected.level_counts,
            Counter(case.level.value for case in members),
        ),
    ]


def integrity_gate(
    *,
    policy: QualityGatePolicy,
    dataset: EvalDataset,
    ground_truth: GroundTruth,
    suite_ids: Sequence[str],
) -> GateResult:
    return GateResult(
        gate="integrity",
        policy_version=policy.policy_version,
        policy_status=policy.status_label,
        facts={
            "dataset": f"{policy.dataset.dataset_id} / {policy.dataset.dataset_version}",
            "release suite": f"{policy.release_suite.suite_version} "
            f"({policy.release_suite.case_count} cases)",
        },
        checks=(
            *dataset_checks(dataset, policy, ground_truth),
            *release_suite_checks(dataset, policy, suite_ids),
        ),
    )
