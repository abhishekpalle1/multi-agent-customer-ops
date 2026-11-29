"""Ground-truth catalogs used by dataset validation and evaluators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from support_ops.rag.corpus import load_corpus
from support_ops.rag.evaluation import EVAL_DATASET_PATH
from support_ops.rag.evaluation import EvalDataset as PolicyEvalDataset
from support_ops.synthetic.authorization_expectations import (
    EXPECTATIONS_PATH,
    Phase3Expectations,
    parse_expectations,
)
from support_ops.synthetic.dataset import PreparedDataset, prepare_dataset
from support_ops.synthetic.manifest import ScenarioManifest, parse_manifest
from support_ops.tools.catalog import build_tool_registry
from support_ops.tools.spec import ToolSpec


@dataclass(frozen=True, slots=True)
class RetrievablePolicyCatalog:
    rule_ids: frozenset[str]
    overview_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class GroundTruth:
    prepared_dataset: PreparedDataset
    scenario_manifest: ScenarioManifest
    phase3_expectations: Phase3Expectations
    policy_eval: PolicyEvalDataset
    tool_specs: dict[str, ToolSpec[Any, Any]]
    retrievable_policy: RetrievablePolicyCatalog


def load_ground_truth(
    *,
    scenarios_path: Path | None = None,
    phase3_path: Path = EXPECTATIONS_PATH,
    policy_eval_path: Path = EVAL_DATASET_PATH,
) -> GroundTruth:
    prepared = prepare_dataset()
    if scenarios_path is None:
        manifest = prepared.manifest
    else:
        manifest = parse_manifest(scenarios_path.read_text(encoding="utf-8"))
    phase3 = parse_expectations(phase3_path.read_text(encoding="utf-8"))
    policy_eval = PolicyEvalDataset.model_validate_json(
        policy_eval_path.read_text(encoding="utf-8")
    )

    corpus = load_corpus()
    retrievable_rules = frozenset(
        section.section_id for document in corpus.documents for section in document.sections
    )
    retrievable_overviews = frozenset(
        document.family_id for document in corpus.documents if document.overview
    )

    registry = build_tool_registry()
    specs = {name: spec for name in registry.names() if (spec := registry.get(name)) is not None}
    return GroundTruth(
        prepared_dataset=prepared,
        scenario_manifest=manifest,
        phase3_expectations=phase3,
        policy_eval=policy_eval,
        tool_specs=specs,
        retrievable_policy=RetrievablePolicyCatalog(
            rule_ids=retrievable_rules, overview_ids=retrievable_overviews
        ),
    )
