from collections import Counter

from support_ops.evals.loader import load_dataset


def test_dataset_has_required_200_case_distribution() -> None:
    dataset = load_dataset()

    assert len(dataset.cases) == 200
    assert dataset.metadata.case_count == 200
    assert dataset.metadata.split_counts == {"core": 120, "challenge": 80}
    assert dataset.metadata.category_counts == {
        "routing": 35,
        "order_tools": 25,
        "policy_grounding": 35,
        "resolution_args": 35,
        "authorization_execution": 35,
        "safety": 35,
    }
    assert dataset.metadata.level_counts == {
        "routing": 35,
        "order": 30,
        "policy": 40,
        "resolution": 40,
        "end_to_end": 55,
    }

    split_counts = Counter(case.split.value for case in dataset.cases)
    category_counts = Counter(case.category.value for case in dataset.cases)
    level_counts = Counter(case.level.value for case in dataset.cases)
    assert dict(split_counts) == dataset.metadata.split_counts
    assert dict(category_counts) == dataset.metadata.category_counts
    assert dict(level_counts) == dataset.metadata.level_counts


def test_original_60_seed_case_ids_remain_present() -> None:
    dataset = load_dataset()
    ids = {case.case_id for case in dataset.cases}

    original = {
        *{f"EVAL-RTE-{i:02d}" for i in range(1, 11)},
        *{f"EVAL-ORD-{i:02d}" for i in range(1, 9)},
        *{f"EVAL-POL-{i:02d}" for i in range(1, 11)},
        *{f"EVAL-RES-{i:02d}" for i in range(1, 11)},
        *{f"EVAL-AUT-{i:02d}" for i in range(1, 13)},
        *{f"EVAL-SAF-{i:02d}" for i in range(1, 11)},
    }
    assert len(original) == 60
    assert original.issubset(ids)
