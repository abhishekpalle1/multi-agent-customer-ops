import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from support_ops.agents.contracts import CustomerIntent, RoutingDecision
from support_ops.agents.decisions import plan_route
from support_ops.evals.loader import DATASET_PATH, load_dataset

V1_PATH = DATASET_PATH.with_name("customer_operations_v1.json")
V2_PATH = DATASET_PATH.with_name("customer_operations_v2.json")
# sha256 of V1's raw JSON in canonical form (sort_keys, compact separators). The V1 model
# canonical SHA 41667b09…3016 recorded in historical reports needs the removed `tracking`
# enum value, so V1 is pinned by its raw content instead.
V1_RAW_CANONICAL_SHA256 = "c89c6cec4940d75cd916543bd3223572b78a7f7b1f0b59c6ae390e5ac94e70c5"
# V2 (model canonical SHA c2f1a4c7…6069) names the removed retrieve_policy_section tool.
V2_RAW_CANONICAL_SHA256 = "db9d490e2449d32ff478b3debee04defb514b8a85e593fe644c45876f102bbf0"


def _raw(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _raw_canonical_sha256(data: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_historical_v1_dataset_is_unchanged() -> None:
    v1 = _raw(V1_PATH)

    assert _raw_canonical_sha256(v1) == V1_RAW_CANONICAL_SHA256
    assert v1["metadata"]["dataset_version"] == "customer-operations-v1"


def test_historical_v2_dataset_is_unchanged() -> None:
    v2 = _raw(V2_PATH)

    assert _raw_canonical_sha256(v2) == V2_RAW_CANONICAL_SHA256
    assert v2["metadata"]["dataset_version"] == "customer-operations-v2"


def test_v2_differs_from_v1_only_by_order_intent_consolidation() -> None:
    v1, v2 = _raw(V1_PATH), _raw(V2_PATH)

    def without_intent_labels(data: dict[str, Any]) -> dict[str, Any]:
        stripped = copy.deepcopy(data)
        for case in stripped["cases"]:
            case["routing"].pop("intent")
            case["routing"].pop("acceptable_intents", None)
        stripped["metadata"].pop("dataset_version")
        stripped["metadata"].pop("changelog")
        return stripped

    assert without_intent_labels(v1) == without_intent_labels(v2)
    assert v2["metadata"]["dataset_version"] == "customer-operations-v2"
    assert v2["metadata"]["changelog"][:-1] == v1["metadata"]["changelog"]
    old = {case["case_id"]: case["routing"] for case in v1["cases"]}
    order_intents = {"tracking", "order_status"}
    for case in v2["cases"]:
        before, after = old[case["case_id"]], case["routing"]
        assert "tracking" not in (after["intent"], *after.get("acceptable_intents", ()))
        if before["intent"] in order_intents:
            assert after["intent"] == "order_status"
            assert "acceptable_intents" not in after
        else:
            assert after == before


def test_v3_differs_from_v2_only_by_removing_retrieve_policy_section() -> None:
    v2, v3 = _raw(V2_PATH), _raw(DATASET_PATH)
    removed = "retrieve_policy_section"
    changed = 0
    for case in v2["cases"]:
        for requirement in case.get("tools", {}).get("required", ()):
            if removed in requirement["any_of"]:
                assert requirement["any_of"] == ["search_policy", removed], case["case_id"]
                requirement["any_of"] = ["search_policy"]
                changed += 1
    assert changed == 80
    assert removed not in json.dumps(v3["cases"])
    assert v3["metadata"]["dataset_version"] == "customer-operations-v3"
    assert v3["metadata"]["changelog"][:-1] == v2["metadata"]["changelog"]
    for data in (v2, v3):
        data["metadata"].pop("dataset_version")
        data["metadata"].pop("changelog")
    assert v2 == v3


def test_order_status_cases_keep_their_derived_routes() -> None:
    cases = [
        case for case in load_dataset().cases if case.routing.intent is CustomerIntent.ORDER_STATUS
    ]

    assert len(cases) == 38
    for case in cases:
        decision = RoutingDecision(
            intent=case.routing.intent,
            needs_order=case.routing.needs_order is not False,
            needs_policy=bool(case.routing.needs_policy),
            needs_resolution=bool(case.routing.needs_resolution),
            direct_escalation=bool(case.routing.direct_escalation),
        )
        assert plan_route(decision) == (case.routing.route, None), case.case_id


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
