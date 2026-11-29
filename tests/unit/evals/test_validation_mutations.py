import copy

from support_ops.evals.catalogs import load_ground_truth
from support_ops.evals.loader import load_dataset
from support_ops.evals.validation import validate_dataset


def test_validation_rejects_mutated_propose_action_arguments() -> None:
    dataset = load_dataset()
    payload = copy.deepcopy(dataset.model_dump(mode="python"))
    case = next(item for item in payload["cases"] if item["case_id"] == "EVAL-RES-01")
    for argument in case["arguments"]:
        if (
            argument["tool_name"] == "propose_action"
            and argument["field"] == "order_id"
            and argument["match"] == "equals"
        ):
            argument["value"] = "ORD-PLACED-001"
            break
    mutated = dataset.model_validate(payload)
    issues = validate_dataset(mutated, load_ground_truth())
    assert any(issue.code == "V9" and issue.case_id == "EVAL-RES-01" for issue in issues)
