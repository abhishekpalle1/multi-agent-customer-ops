from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.loader import load_dataset
from support_ops.evals.validation import validate_dataset


def test_eval_dataset_validates_against_ground_truth() -> None:
    dataset = load_dataset()
    issues = validate_dataset(dataset, load_ground_truth())
    assert issues == ()
