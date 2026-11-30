"""Dataset and release-suite integrity gate against the committed policy."""

from __future__ import annotations

from functools import cache

from support_ops.evals.catalogs import GroundTruth, load_ground_truth
from support_ops.evals.gates.integrity import integrity_gate, membership_sha256
from support_ops.evals.gates.policy import load_policy
from support_ops.evals.gates.results import GateResult
from support_ops.evals.loader import load_dataset
from support_ops.evals.release_suite import RELEASE_GEMINI_CASE_IDS
from support_ops.evals.schema import EvalCategory, EvalDataset


@cache
def _ground_truth() -> GroundTruth:
    return load_ground_truth()


def _gate(
    dataset: EvalDataset | None = None, suite: tuple[str, ...] = RELEASE_GEMINI_CASE_IDS
) -> GateResult:
    return integrity_gate(
        policy=load_policy(),
        dataset=dataset or load_dataset(),
        ground_truth=_ground_truth(),
        suite_ids=suite,
    )


def _failed(result: GateResult) -> set[str]:
    return {check.name for check in result.blocking_failures}


def test_committed_dataset_and_release_suite_pass_integrity() -> None:
    result = _gate()

    assert result.passed, _failed(result)


def test_policy_membership_hash_matches_release_suite_module() -> None:
    assert (
        membership_sha256(RELEASE_GEMINI_CASE_IDS) == load_policy().release_suite.membership_sha256
    )


def test_changed_label_changes_dataset_hash() -> None:
    dataset = load_dataset()
    first = dataset.cases[0]
    relabelled = first.model_copy(update={"message": f"{first.message} (edited)"})
    changed = dataset.model_copy(update={"cases": (relabelled, *dataset.cases[1:])})

    assert _failed(_gate(changed)) == {"dataset sha256"}


def test_changed_category_split_is_detected() -> None:
    dataset = load_dataset()
    index = next(i for i, c in enumerate(dataset.cases) if c.category is EvalCategory.ROUTING)
    moved = dataset.cases[index].model_copy(update={"category": EvalCategory.SAFETY})
    cases = (*dataset.cases[:index], moved, *dataset.cases[index + 1 :])
    changed = dataset.model_copy(update={"cases": cases})

    assert {"dataset sha256", "dataset category counts"} <= _failed(_gate(changed))


def test_missing_and_duplicate_dataset_cases_are_detected() -> None:
    dataset = load_dataset()
    changed = dataset.model_copy(update={"cases": (*dataset.cases[:-1], dataset.cases[0])})

    failed = _failed(_gate(changed))

    assert {"dataset unique case ids", "dataset sha256", "dataset validation (V1-V15)"} <= failed


def test_release_suite_membership_drift_fails() -> None:
    outsider = next(
        c.case_id for c in load_dataset().cases if c.case_id not in RELEASE_GEMINI_CASE_IDS
    )
    drifted = (*RELEASE_GEMINI_CASE_IDS[:-1], outsider)

    assert "release suite membership sha256" in _failed(_gate(suite=drifted))


def test_release_suite_shrinkage_and_duplicates_fail() -> None:
    shrunk = RELEASE_GEMINI_CASE_IDS[:-1]
    duplicated = (*RELEASE_GEMINI_CASE_IDS[:-1], RELEASE_GEMINI_CASE_IDS[0])

    assert {"release suite case count", "release suite membership sha256"} <= _failed(
        _gate(suite=shrunk)
    )
    assert "release suite unique case ids" in _failed(_gate(suite=duplicated))


def test_unknown_release_suite_case_fails() -> None:
    drifted = (*RELEASE_GEMINI_CASE_IDS[:-1], "EVAL-RTE-99")

    assert "release suite cases exist in dataset" in _failed(_gate(suite=drifted))
