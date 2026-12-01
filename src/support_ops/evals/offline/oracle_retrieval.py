"""Oracle policy evidence for offline reference scripts.

Offline mode validates the harness, deterministic services and evaluators, not retrieval
quality. Its embeddings are fake (``FakeEmbeddingProvider``), so a scripted ``search_policy``
call cannot be relied on to surface the case's rules. A script that needs specific evidence
therefore names oracle section IDs: its ``search_policy`` call still sends a realistic customer
query through the real tool, permission and recording path, but this wrapper ignores the query
text and returns the real active database chunks for exactly those sections.

This is intentional oracle behavior, confined to offline mode. Retrieval quality is measured
separately by the Phase 4 RAG benchmark and by live runs, which use the real service.
"""

from __future__ import annotations

from dataclasses import replace

from support_ops.evals.offline.scripts import OFFLINE_SCRIPTS
from support_ops.rag.contracts import (
    ExactMatch,
    PolicyQuery,
    RetrievalMethod,
    RetrievalResult,
    detect_rule_ids,
)
from support_ops.tools.context import PolicyEvidenceSource, ToolServices


def with_offline_policy_oracle(services: ToolServices, case_id: str) -> ToolServices:
    """Offline reference runs only: wrap policy retrieval when the case script names oracles."""
    spec = OFFLINE_SCRIPTS.get(case_id)
    if spec is None or not spec.policy_oracle_section_ids:
        return services
    return replace(
        services,
        policy_retrieval=OraclePolicyEvidence(
            services.policy_retrieval, spec.policy_oracle_section_ids
        ),
    )


class OraclePolicyEvidence:
    """Returns fixed sections for every query; never consults query text for ranking."""

    def __init__(self, inner: PolicyEvidenceSource, section_ids: tuple[str, ...]) -> None:
        if not section_ids:
            raise ValueError("Oracle policy evidence needs at least one section ID.")
        self._inner = inner
        self._section_ids = section_ids

    async def retrieve(self, query: PolicyQuery) -> RetrievalResult:
        oracle = await self._inner.retrieve(
            PolicyQuery(
                text=" ".join(self._section_ids),
                as_of=query.as_of,
                top_k=query.top_k,
                method=RetrievalMethod.EXACT,
            )
        )
        if oracle.exact_match.missing or len(oracle.evidence) != len(self._section_ids):
            raise RuntimeError(
                f"Oracle sections {self._section_ids} are not exactly the active policy chunks."
            )
        # Report exact-match metadata for the query actually sent, not for the oracle lookup.
        requested = detect_rule_ids(query.text)
        return oracle.model_copy(
            update={
                "query": query,
                "exact_match": ExactMatch(
                    requested=requested,
                    found=tuple(s for s in requested if s in self._section_ids),
                    missing=tuple(s for s in requested if s not in self._section_ids),
                ),
            }
        )
