"""Dataset loading helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from support_ops.evals.schema import DEFAULT_DATASET_PATH, EvalDataset

DATASET_PATH = Path(__file__).resolve().parents[3] / DEFAULT_DATASET_PATH


def load_dataset(path: Path = DATASET_PATH) -> EvalDataset:
    return EvalDataset.model_validate_json(path.read_text(encoding="utf-8"))


def canonical_dataset_sha256(dataset: EvalDataset) -> str:
    payload = json.dumps(
        dataset.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
