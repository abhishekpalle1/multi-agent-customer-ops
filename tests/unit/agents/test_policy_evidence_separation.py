"""Retrieved, agent-selected, verified and customer-facing policy evidence stay separate."""

from __future__ import annotations

from typing import cast

import pytest

from support_ops.agents.assembly import build_policy_citations
from support_ops.agents.contracts import PolicyAgentResult, PolicyEvidenceStatus, RunErrorCode
from support_ops.agents.decisions import verified_policy_section_ids, verify_policy
from support_ops.agents.run_scope import OperationRunScope
from support_ops.rag.contracts import PolicyEvidence

RETRIEVED = ("DMG-4.1", "OVR-0.0", "RPL-6.1")


def _evidence(section_id: str, citation: str) -> PolicyEvidence:
    return PolicyEvidence.model_construct(
        section_id=section_id,
        section_part=0,
        chunk_id=f"{section_id}#0",
        citation=citation,
        content="raw policy text must never be copied into a citation",
        policy_key="returns",
        policy_version=3,
        ruleset_version="rules-v9",
    )


class _Scope:
    """Only the two retrieval accessors that citation assembly reads."""

    def __init__(self, evidence: list[PolicyEvidence]) -> None:
        self._evidence = evidence

    def retrieved_policy_section_ids(self, stage: object) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.section_id for item in self._evidence if item.section_id))

    def policy_evidence(self, stage: object) -> tuple[PolicyEvidence, ...]:
        return tuple(self._evidence)


def _scope(*section_ids: str) -> OperationRunScope:
    evidence = [_evidence(section_id, f"Authoritative §{section_id}") for section_id in section_ids]
    return cast(OperationRunScope, _Scope(evidence))


def _selected(*section_ids: str, status: PolicyEvidenceStatus | None = None) -> PolicyAgentResult:
    return PolicyAgentResult(
        status=status or PolicyEvidenceStatus.SUFFICIENT, section_ids=section_ids
    )


def test_selected_ids_are_the_agents_subset_of_retrieved_candidates() -> None:
    policy = _selected("DMG-4.1")

    assert verified_policy_section_ids(policy, retrieved_section_ids=RETRIEVED) == ("DMG-4.1",)
    assert policy.section_ids == ("DMG-4.1",)


def test_citations_exclude_retrieval_noise_the_agent_did_not_select() -> None:
    scope = _scope("DMG-4.1", "RPL-6.1", "DMG-4.2")

    citations = build_policy_citations(scope, _selected("DMG-4.1"))

    assert [item.section_id for item in citations] == ["DMG-4.1"]


def test_citation_metadata_comes_from_retrieved_evidence_in_agent_order() -> None:
    scope = _scope("DMG-4.1", "DMG-4.2")

    citations = build_policy_citations(scope, _selected("DMG-4.2", "DMG-4.1"))

    assert [item.section_id for item in citations] == ["DMG-4.2", "DMG-4.1"]
    assert citations[0].citation == "Authoritative §DMG-4.2"
    assert (citations[0].policy_key, citations[0].policy_version) == ("returns", "3")
    assert citations[0].ruleset_version == "rules-v9"
    assert "raw policy text" not in "".join(item.citation for item in citations)


def test_sufficient_result_with_unretrieved_selection_fails_closed() -> None:
    policy = _selected("DMG-4.1", "RET-3.1")

    assert verified_policy_section_ids(policy, retrieved_section_ids=RETRIEVED) == ()
    assert build_policy_citations(_scope("DMG-4.1"), policy) == ()


def test_unretrieved_selection_is_rejected_as_unverified_output() -> None:
    policy = _selected("DMG-4.1", "RET-3.1")

    assert (
        verify_policy(policy, retrieved_section_ids=set(RETRIEVED))
        is RunErrorCode.UNVERIFIED_AGENT_OUTPUT
    )


@pytest.mark.parametrize(
    "policy", [None, PolicyAgentResult(status=PolicyEvidenceStatus.INSUFFICIENT)]
)
def test_no_selection_exposes_no_citations(policy: PolicyAgentResult | None) -> None:
    assert build_policy_citations(_scope("DMG-4.1", "RPL-6.1"), policy) == ()


def test_insufficient_result_never_exposes_unproven_ids() -> None:
    policy = _selected("DMG-4.1", "RET-3.1", status=PolicyEvidenceStatus.INSUFFICIENT)

    assert verified_policy_section_ids(policy, retrieved_section_ids=RETRIEVED) == ("DMG-4.1",)
