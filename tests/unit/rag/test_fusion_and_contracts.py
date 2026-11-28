"""Reciprocal Rank Fusion and retrieval-contract validation (pure)."""

from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from support_ops.rag.contracts import (
    PolicyQuery,
    RetrievalMethod,
    citation_label,
    detect_rule_ids,
    lexical_terms,
)
from support_ops.rag.fusion import reciprocal_rank_fusion

# --- RRF ---------------------------------------------------------------------------------


def test_rrf_matches_the_formula_and_keeps_component_ranks() -> None:
    fused = reciprocal_rank_fusion({"lexical": ["a", "b"], "vector": ["b", "c"]}, k=60)

    scores = {item.item_id: item.score for item in fused}
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)
    assert [item.item_id for item in fused] == ["b", "a", "c"]
    assert dict(fused[0].ranks) == {"lexical": 2, "vector": 1}


def test_rrf_breaks_ties_by_best_component_rank_then_id() -> None:
    fused = reciprocal_rank_fusion({"lexical": ["z", "y"], "vector": ["y", "z"]}, k=60)

    assert [item.item_id for item in fused] == ["y", "z"]
    single = reciprocal_rank_fusion({"lexical": ["b"], "vector": ["a"]}, k=60)
    assert [item.item_id for item in single] == ["a", "b"]


def test_rrf_deduplicates_repeated_ids_within_a_source() -> None:
    fused = reciprocal_rank_fusion({"lexical": ["a", "a", "b"]}, k=60)

    assert [(i.item_id, dict(i.ranks)) for i in fused] == [
        ("a", {"lexical": 1}),
        ("b", {"lexical": 3}),
    ]


def test_rrf_rejects_a_non_positive_constant() -> None:
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion({"lexical": ["a"]}, k=0)


ids = st.lists(st.sampled_from("abcdefgh"), unique=True, max_size=8)


@given(ids, ids, st.integers(1, 100))
def test_rrf_is_independent_of_source_order_and_deterministic(
    lexical: list[str], vector: list[str], k: int
) -> None:
    a = reciprocal_rank_fusion({"lexical": lexical, "vector": vector}, k=k)
    b = reciprocal_rank_fusion({"vector": vector, "lexical": lexical}, k=k)

    assert [(i.item_id, i.score) for i in a] == [(i.item_id, i.score) for i in b]
    assert {i.item_id for i in a} == set(lexical) | set(vector)
    assert [i.score for i in a] == sorted((i.score for i in a), reverse=True)


@given(ids.filter(lambda v: len(v) >= 2), ids, st.integers(1, 100), st.data())
def test_promoting_an_item_in_one_source_never_lowers_its_fused_position(
    lexical: list[str], vector: list[str], k: int, data: st.DataObject
) -> None:
    position = data.draw(st.integers(1, len(lexical) - 1))
    item = lexical[position]
    promoted = [item, *[x for x in lexical if x != item]]

    before = [i.item_id for i in reciprocal_rank_fusion({"l": lexical, "v": vector}, k=k)]
    after = [i.item_id for i in reciprocal_rank_fusion({"l": promoted, "v": vector}, k=k)]

    assert after.index(item) <= before.index(item)


# --- Contracts ---------------------------------------------------------------------------


def test_query_text_is_normalized_and_defaults_are_applied() -> None:
    query = PolicyQuery(text="  Can I\n return\tthis?  ")

    assert query.text == "Can I return this?"
    assert query.top_k == 5
    assert query.method is RetrievalMethod.VECTOR
    assert query.as_of is None


def test_section_id_requires_the_exact_method() -> None:
    query = PolicyQuery(text="x", section_id="DMG-4.2", method=RetrievalMethod.EXACT)

    assert query.section_id == "DMG-4.2"
    with pytest.raises(ValidationError, match="method=exact"):
        PolicyQuery(text="x", section_id="DMG-4.2")
    with pytest.raises(ValidationError, match="method=exact"):
        PolicyQuery(text="x", section_id="DMG-4.2", method=RetrievalMethod.HYBRID)


@pytest.mark.parametrize(
    "values",
    [
        {"text": ""},
        {"text": "   "},
        {"text": "???"},
        {"text": "x" * 501},
        {"text": "bad\x00char"},
        {"text": "x", "top_k": 0},
        {"text": "x", "top_k": 11},
        {"text": "x", "section_id": "dmg-4.2"},
        {"text": "x", "section_id": "DMG-4"},
        {"text": "x", "section_id": "DMG-4.2; DROP TABLE"},
        {"text": "x", "policy_keys": ()},
        {"text": "x", "policy_keys": ("returns", "returns")},
        {"text": "x", "policy_keys": ("Returns",)},
        {"text": "x", "policy_keys": tuple(f"k{i}" for i in range(11))},
        {"text": "x", "as_of": datetime(2026, 1, 1)},
    ],
)
def test_invalid_queries_are_rejected(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PolicyQuery.model_validate(values)


def test_as_of_is_normalized_to_utc() -> None:
    query = PolicyQuery.model_validate_json('{"text": "x", "as_of": "2026-11-01T07:00:00-05:00"}')

    assert query.as_of == datetime(2026, 11, 1, 12, tzinfo=UTC)
    assert query.as_of is not None
    assert query.as_of.tzinfo is UTC


def test_rule_ids_are_detected_case_insensitively_in_order() -> None:
    assert detect_rule_ids("Explain CAN-5.2 and rpl-6.2. Also can-5.2 and DMG-4") == (
        "CAN-5.2",
        "RPL-6.2",
    )
    assert detect_rule_ids("version 3.1 of X") == ()


def test_lexical_terms_are_safe_alphanumeric_tokens() -> None:
    assert lexical_terms("Can't cancel CAN-5.2 | !(x) & 'y':*") == (
        "can",
        "t",
        "cancel",
        "5",
        "2",
        "x",
        "y",
    )
    assert len(lexical_terms(" ".join(f"w{i}" for i in range(50)))) == 32


def test_citation_labels_distinguish_rules_from_overviews() -> None:
    assert citation_label("Returns Policy", 1, "RET-3.1", "RET-3", "Window") == (
        "Returns Policy v1, \u00a7RET-3.1 Window"
    )
    assert citation_label("Returns Policy", 1, None, "RET-3", "Returns Policy") == (
        "Returns Policy v1, overview (RET-3)"
    )
