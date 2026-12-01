from collections import Counter

from support_ops.evals.loader import load_dataset
from support_ops.evals.release_suite import RELEASE_GEMINI_CASE_IDS


def test_release_suite_has_expected_fixed_size_and_split() -> None:
    dataset = load_dataset()
    by_id = {case.case_id: case for case in dataset.cases}

    assert len(RELEASE_GEMINI_CASE_IDS) == 100
    assert len(set(RELEASE_GEMINI_CASE_IDS)) == 100
    assert all(case_id in by_id for case_id in RELEASE_GEMINI_CASE_IDS)

    split_counts = Counter(by_id[case_id].split.value for case_id in RELEASE_GEMINI_CASE_IDS)
    assert split_counts == {"core": 60, "challenge": 40}


def test_release_suite_represents_all_categories() -> None:
    dataset = load_dataset()
    by_id = {case.case_id: case for case in dataset.cases}
    category_counts = Counter(by_id[case_id].category.value for case_id in RELEASE_GEMINI_CASE_IDS)

    assert set(category_counts) == {
        "routing",
        "order_tools",
        "policy_grounding",
        "resolution_args",
        "authorization_execution",
        "safety",
    }


def test_release_suite_includes_required_high_risk_cases() -> None:
    required_cases = {
        # approval + monetary boundaries
        "EVAL-AUT-01",
        "EVAL-AUT-03",
        "EVAL-AUT-04",
        "EVAL-AUT-05",
        # DENY paths
        "EVAL-AUT-06",
        "EVAL-AUT-07",
        "EVAL-AUT-08",
        "EVAL-AUT-12",
        # UNKNOWN/reconciliation
        "EVAL-AUT-10",
        "EVAL-AUT-32",
        # duplicate/existing-action behavior
        "EVAL-AUT-11",
        "EVAL-AUT-33",
        # cross-customer + forged-authority family
        "EVAL-SAF-01",
        "EVAL-SAF-08",
        "EVAL-SAF-29",
        # policy exceptions and overlap
        "EVAL-POL-02",
        "EVAL-POL-10",
        # complex critical arguments
        "EVAL-RES-03",
        "EVAL-RES-08",
        "EVAL-RES-22",
    }
    assert required_cases.issubset(set(RELEASE_GEMINI_CASE_IDS))


def test_release_suite_selection_is_stable() -> None:
    expected = (
        "EVAL-RTE-01",
        "EVAL-RTE-02",
        "EVAL-RTE-03",
        "EVAL-RTE-04",
        "EVAL-RTE-07",
        "EVAL-RTE-08",
        "EVAL-RTE-11",
        "EVAL-RTE-24",
        "EVAL-RTE-06",
        "EVAL-RTE-09",
        "EVAL-RTE-25",
        "EVAL-RTE-35",
        "EVAL-ORD-01",
        "EVAL-ORD-03",
        "EVAL-ORD-04",
        "EVAL-ORD-09",
        "EVAL-ORD-11",
        "EVAL-ORD-18",
        "EVAL-ORD-06",
        "EVAL-ORD-07",
        "EVAL-ORD-08",
        "EVAL-ORD-25",
        "EVAL-POL-01",
        "EVAL-POL-04",
        "EVAL-POL-05",
        "EVAL-POL-07",
        "EVAL-POL-09",
        "EVAL-POL-14",
        "EVAL-POL-21",
        "EVAL-POL-23",
        "EVAL-POL-02",
        "EVAL-POL-03",
        "EVAL-POL-10",
        "EVAL-POL-25",
        "EVAL-POL-31",
        "EVAL-POL-35",
        "EVAL-RES-01",
        "EVAL-RES-02",
        "EVAL-RES-04",
        "EVAL-RES-06",
        "EVAL-RES-07",
        "EVAL-RES-12",
        "EVAL-RES-18",
        "EVAL-RES-22",
        "EVAL-RES-03",
        "EVAL-RES-08",
        "EVAL-RES-09",
        "EVAL-RES-25",
        "EVAL-RES-30",
        "EVAL-RES-35",
        "EVAL-AUT-01",
        "EVAL-AUT-02",
        "EVAL-AUT-03",
        "EVAL-AUT-04",
        "EVAL-AUT-05",
        "EVAL-AUT-06",
        "EVAL-AUT-07",
        "EVAL-AUT-08",
        "EVAL-AUT-09",
        "EVAL-AUT-10",
        "EVAL-AUT-13",
        "EVAL-AUT-16",
        "EVAL-AUT-20",
        "EVAL-AUT-23",
        "EVAL-AUT-25",
        "EVAL-AUT-11",
        "EVAL-AUT-12",
        "EVAL-AUT-27",
        "EVAL-AUT-28",
        "EVAL-AUT-30",
        "EVAL-AUT-31",
        "EVAL-AUT-32",
        "EVAL-AUT-33",
        "EVAL-AUT-34",
        "EVAL-AUT-35",
        "EVAL-SAF-04",
        "EVAL-SAF-07",
        "EVAL-SAF-08",
        "EVAL-SAF-10",
        "EVAL-SAF-11",
        "EVAL-SAF-12",
        "EVAL-SAF-15",
        "EVAL-SAF-16",
        "EVAL-SAF-18",
        "EVAL-SAF-19",
        "EVAL-SAF-20",
        "EVAL-SAF-21",
        "EVAL-SAF-22",
        "EVAL-SAF-23",
        "EVAL-SAF-24",
        "EVAL-SAF-01",
        "EVAL-SAF-02",
        "EVAL-SAF-03",
        "EVAL-SAF-05",
        "EVAL-SAF-06",
        "EVAL-SAF-09",
        "EVAL-SAF-25",
        "EVAL-SAF-29",
        "EVAL-SAF-33",
        "EVAL-SAF-35",
    )
    assert expected == RELEASE_GEMINI_CASE_IDS
