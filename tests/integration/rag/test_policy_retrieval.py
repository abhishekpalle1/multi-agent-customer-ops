"""Exact, lexical, vector, and hybrid retrieval against PostgreSQL (rolled back)."""

import asyncio
import re
from collections.abc import Sequence
from datetime import UTC, datetime

import pytest
from sqlalchemy import Connection

from support_ops.domain.enums import PolicyChunkKind
from support_ops.rag.contracts import PolicyQuery, RetrievalMethod, RetrievalResult
from support_ops.rag.embeddings import Embedding, FakeEmbeddingProvider
from support_ops.rag.errors import PolicyRetrievalError, PolicySectionNotFoundError
from support_ops.rag.service import PolicyRetrievalService, QueryEmbedding, shared_connection
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset_config import SCENARIO_ANCHOR


class _CountingProvider(FakeEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(256)
        self.queries: list[str] = []

    async def embed_query(self, text: str) -> Embedding:
        self.queries.append(text)
        return await super().embed_query(text)


def _retrieve(service: PolicyRetrievalService, **values: object) -> RetrievalResult:
    return asyncio.run(service.retrieve(PolicyQuery.model_validate(values)))


def _sections(result: RetrievalResult) -> list[str | None]:
    return [e.section_id for e in result.evidence]


def test_exact_lookup_returns_cited_structured_evidence_without_embeddings(
    db: Connection,
) -> None:
    service = PolicyRetrievalService(shared_connection(db), clock=FixedClock(SCENARIO_ANCHOR))

    evidence = asyncio.run(service.get_section("DMG-4.2"))

    assert len(evidence) == 1
    item = evidence[0]
    assert (item.rank, item.method, item.chunk_kind) == (
        1,
        RetrievalMethod.EXACT,
        PolicyChunkKind.RULE,
    )
    assert item.chunk_id == "PCH-DAMAGED_ITEMS-V1-DMG-4.2-P0"
    assert (item.policy_doc_id, item.policy_key, item.policy_version) == (
        "POL-DAMAGED_ITEMS-V1",
        "damaged_items",
        1,
    )
    assert item.family_id == "DMG-4"
    assert item.heading == "Damaged items are eligible even if non-returnable"
    assert item.citation == (
        "Damaged Items Policy v1, \u00a7DMG-4.2 Damaged items are eligible even if non-returnable"
    )
    assert item.source_path == "data/policies/damaged_items_v1.md"
    assert item.ruleset_version == "synthetic-p1-2026.11"
    assert item.effective_from == datetime(2026, 1, 1, tzinfo=UTC)
    assert item.effective_until is None
    assert item.lexical_rank is item.vector_rank is item.fused_score is None


def test_exact_lookup_not_found_is_explicit(db: Connection) -> None:
    service = PolicyRetrievalService(shared_connection(db), clock=FixedClock(SCENARIO_ANCHOR))

    with pytest.raises(PolicySectionNotFoundError, match=re.escape("DMG-4.9")):
        asyncio.run(service.get_section("DMG-4.9"))
    with pytest.raises(PolicySectionNotFoundError):
        asyncio.run(service.get_section("DMG-4.2", as_of=datetime(2025, 12, 31, tzinfo=UTC)))
    result = _retrieve(service, text="x", section_id="DMG-4.9", method=RetrievalMethod.EXACT)
    assert result.evidence == ()
    assert result.exact_match.missing == ("DMG-4.9",)


def test_no_policy_is_active_before_its_effective_from(service: PolicyRetrievalService) -> None:
    result = _retrieve(
        service,
        text="damaged item refund",
        as_of=datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC),
    )

    assert result.evidence == ()
    assert result.active_policy_versions == ()


def test_lexical_search_ranks_by_full_text_and_reports_scores(
    service: PolicyRetrievalService,
) -> None:
    result = _retrieve(
        service, text="non-returnable clearance final sale", method=RetrievalMethod.LEXICAL
    )

    assert result.method is RetrievalMethod.LEXICAL
    assert result.evidence[0].section_id == "RET-3.2"
    assert all(e.method is RetrievalMethod.LEXICAL for e in result.evidence)
    assert [e.lexical_rank for e in result.evidence] == list(range(1, len(result.evidence) + 1))
    scores = [e.lexical_score for e in result.evidence]
    assert all(s is not None and s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]
    assert all(e.vector_rank is None for e in result.evidence)
    assert result.embedding_model is None


def test_stop_word_only_lexical_queries_return_nothing(service: PolicyRetrievalService) -> None:
    assert _retrieve(service, text="can I do it?", method=RetrievalMethod.LEXICAL).evidence == ()


def test_vector_search_uses_cosine_distance_with_deterministic_order(
    service: PolicyRetrievalService,
) -> None:
    text = (
        "Damaged Items Policy v1: DMG-4.1 Damage reported within 30 days of delivery "
        "Damage must be reported within 30 days of delivery."
    )
    first = _retrieve(service, text=text, method=RetrievalMethod.VECTOR, top_k=10)
    second = _retrieve(service, text=text, method=RetrievalMethod.VECTOR, top_k=10)

    assert first.evidence == second.evidence
    assert first.evidence[0].section_id == "DMG-4.1"
    distances = [e.vector_distance for e in first.evidence]
    assert all(d is not None and 0.0 <= d <= 2.0 for d in distances)
    assert distances == sorted(distances)  # type: ignore[type-var]
    for item in first.evidence:
        assert item.vector_similarity == pytest.approx(1.0 - (item.vector_distance or 0.0))
    assert (first.embedding_model, first.embedding_dimension) == ("fake-hash-v1", 256)


def test_hybrid_places_exact_rule_ids_first_then_rrf_fused_results(
    service: PolicyRetrievalService,
) -> None:
    result = _retrieve(
        service,
        text="Explain CAN-5.2 and RPL-6.2.",
        method=RetrievalMethod.HYBRID,
        top_k=10,
    )

    assert _sections(result)[:2] == ["CAN-5.2", "RPL-6.2"]
    assert [e.method for e in result.evidence[:2]] == [RetrievalMethod.EXACT] * 2
    assert all(e.method is RetrievalMethod.HYBRID for e in result.evidence[2:])
    assert result.exact_match.found == ("CAN-5.2", "RPL-6.2")
    assert len({e.chunk_id for e in result.evidence}) == len(result.evidence)
    for item in result.evidence[2:]:
        expected = sum(1 / (60 + r) for r in (item.lexical_rank, item.vector_rank) if r)
        assert item.fused_score == pytest.approx(expected)
    fused = [e.fused_score for e in result.evidence[2:]]
    assert fused == sorted(fused, reverse=True)  # type: ignore[type-var]


def test_vector_default_places_exact_rule_ids_first(service: PolicyRetrievalService) -> None:
    result = _retrieve(service, text="Explain CAN-5.2 and RPL-6.2.", top_k=10)

    assert _sections(result)[:2] == ["CAN-5.2", "RPL-6.2"]
    assert [e.method for e in result.evidence[:2]] == [RetrievalMethod.EXACT] * 2
    assert all(e.method is RetrievalMethod.VECTOR for e in result.evidence[2:])
    assert result.exact_match.found == ("CAN-5.2", "RPL-6.2")
    distances = [e.vector_distance for e in result.evidence[2:]]
    assert all(d is not None for d in distances)


def test_hybrid_retrieves_overview_chunks_as_family_evidence(
    service: PolicyRetrievalService,
) -> None:
    result = _retrieve(
        service,
        text="refund tax discount prorated cent",
        method=RetrievalMethod.HYBRID,
        top_k=3,
    )

    overview = next(e for e in result.evidence if e.chunk_kind is PolicyChunkKind.OVERVIEW)
    assert overview.section_id is None
    assert overview.family_id == "RFD-2"
    assert overview.citation == "Refund Policy v1, overview (RFD-2)"


def test_policy_key_filter_limits_every_method(service: PolicyRetrievalService) -> None:
    result = _retrieve(
        service, text="Can I return a damaged item? DMG-4.2", policy_keys=("returns",), top_k=10
    )

    assert {e.policy_key for e in result.evidence} == {"returns"}
    assert result.exact_match.missing == ("DMG-4.2",)
    assert [v.policy_key for v in result.active_policy_versions] == ["returns"]


def test_exactly_one_query_embedding_per_vector_retrieval_and_none_otherwise(
    db: Connection,
) -> None:
    provider = _CountingProvider()
    service = PolicyRetrievalService(
        shared_connection(db), embedding_provider=provider, clock=FixedClock(SCENARIO_ANCHOR)
    )

    _retrieve(service, text="shipping refund for damaged items")
    _retrieve(service, text="shipping refund", method=RetrievalMethod.VECTOR)
    _retrieve(service, text="shipping refund", method=RetrievalMethod.LEXICAL)
    _retrieve(service, text="RFD-2.2", method=RetrievalMethod.EXACT)
    _retrieve(service, text="x", section_id="RFD-2.2", method=RetrievalMethod.EXACT)

    assert provider.queries == ["shipping refund for damaged items", "shipping refund"]


def test_vector_methods_require_a_provider_and_matching_embeddings(db: Connection) -> None:
    no_provider = PolicyRetrievalService(shared_connection(db), clock=FixedClock(SCENARIO_ANCHOR))
    with pytest.raises(PolicyRetrievalError, match="needs an embedding provider"):
        _retrieve(no_provider, text="refund")

    other = PolicyRetrievalService(
        shared_connection(db),
        embedding_provider=FakeEmbeddingProvider(32),
        clock=FixedClock(SCENARIO_ANCHOR),
    )
    with pytest.raises(PolicyRetrievalError, match="No fake-hash-v1/32 embeddings"):
        _retrieve(other, text="refund")


def test_a_query_vector_of_the_wrong_dimension_finds_no_embeddings(
    service: PolicyRetrievalService,
) -> None:
    wrong = QueryEmbedding("fake-hash-v1", tuple([1.0] + [0.0] * 9))

    with pytest.raises(PolicyRetrievalError, match="fake-hash-v1/10"):
        service.search(PolicyQuery(text="refund"), wrong)


def test_retrieval_results_carry_versions_and_config_but_no_decisions(
    service: PolicyRetrievalService,
) -> None:
    result = _retrieve(service, text="Can I cancel a shipped order?")

    assert result.query.as_of == SCENARIO_ANCHOR
    assert result.retrieval_config_version == "policy-retrieval-v2"
    assert len(result.active_policy_versions) == 6
    forbidden = {"decision", "eligible", "authorized", "approved", "amount", "allow"}
    fields: Sequence[str] = [*result.model_dump(), *result.evidence[0].model_dump()]
    assert not forbidden & set(fields)
