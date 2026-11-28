"""Rule-aware chunking: IDs, kinds, ordinals, splitting (no database, network, or LLM)."""

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from support_ops.domain.enums import PolicyChunkKind
from support_ops.domain.policy_engine import POLICY_RULES
from support_ops.rag.chunking import (
    CHUNK_ID_PATTERN,
    MAX_CHUNK_CHARS,
    chunk_document,
    chunk_id,
    split_text,
)
from support_ops.rag.corpus import PolicyCorpus, load_corpus
from support_ops.rag.documents import sha256_text
from support_ops.rag.errors import ChunkingError

EXPECTED_DAMAGED_CHUNKS = [
    ("PCH-DAMAGED_ITEMS-V1-OVERVIEW-P0", PolicyChunkKind.OVERVIEW, None, 0),
    ("PCH-DAMAGED_ITEMS-V1-DMG-4.1-P0", PolicyChunkKind.RULE, "DMG-4.1", 1),
    ("PCH-DAMAGED_ITEMS-V1-DMG-4.2-P0", PolicyChunkKind.RULE, "DMG-4.2", 2),
]


@pytest.fixture(scope="module")
def corpus() -> PolicyCorpus:
    return load_corpus()


def test_corpus_yields_19_chunks_one_per_rule_plus_one_overview_per_document(
    corpus: PolicyCorpus,
) -> None:
    chunks = [c for d in corpus.documents for c in chunk_document(d)]

    assert len(chunks) == 19
    rules = [c for c in chunks if c.chunk_kind is PolicyChunkKind.RULE]
    overviews = [c for c in chunks if c.chunk_kind is PolicyChunkKind.OVERVIEW]
    assert sorted(c.section_id for c in rules) == sorted(POLICY_RULES)
    assert len(overviews) == 6
    assert all(c.section_id is None for c in overviews)
    assert {c.family_id for c in overviews} == {d.family_id for d in corpus.documents}
    assert len({c.chunk_id for c in chunks}) == 19
    assert all(re.fullmatch(CHUNK_ID_PATTERN, c.chunk_id) for c in chunks)
    assert all(c.section_part == 0 for c in chunks)
    assert all(c.content_sha256 == sha256_text(c.content) for c in chunks)


def test_damaged_items_chunks_are_deterministic(corpus: PolicyCorpus) -> None:
    document = next(d for d in corpus.documents if d.policy_key == "damaged_items")
    chunks = chunk_document(document)

    assert [(c.chunk_id, c.chunk_kind, c.section_id, c.ordinal) for c in chunks] == (
        EXPECTED_DAMAGED_CHUNKS
    )
    assert chunks == chunk_document(document)
    assert chunks[2].heading == "Damaged items are eligible even if non-returnable"
    assert chunks[2].content.startswith("A damaged item reported within the window is eligible")
    assert chunks[2].embedding_title == (
        "Damaged Items Policy v1: DMG-4.2 Damaged items are eligible even if non-returnable"
    )
    assert chunks[0].embedding_title == "Damaged Items Policy v1: overview"
    assert "Synthetic policy" not in chunks[0].content


def test_refund_section_keeps_both_paragraphs_in_one_chunk(corpus: PolicyCorpus) -> None:
    refunds = next(d for d in corpus.documents if d.policy_key == "refunds")
    rfd_21 = next(c for c in chunk_document(refunds) if c.section_id == "RFD-2.1")

    assert rfd_21.content.count("\n\n") == 1
    assert len(rfd_21.content) < MAX_CHUNK_CHARS


def test_long_sections_split_at_paragraph_boundaries_keeping_the_section_id(
    corpus: PolicyCorpus,
) -> None:
    refunds = next(d for d in corpus.documents if d.policy_key == "refunds")
    chunks = chunk_document(refunds, max_chars=250)
    rfd_21 = [c for c in chunks if c.section_id == "RFD-2.1"]

    assert len(rfd_21) > 1
    assert [c.section_part for c in rfd_21] == list(range(len(rfd_21)))
    assert all(c.heading == rfd_21[0].heading for c in rfd_21)
    assert [c.chunk_id for c in rfd_21][:2] == [
        "PCH-REFUNDS-V1-RFD-2.1-P0",
        "PCH-REFUNDS-V1-RFD-2.1-P1",
    ]
    assert all(len(c.content) <= 250 for c in chunks)
    assert all(c.content.rstrip()[-1] in ".!?)" for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_long_paragraphs_split_only_at_sentence_boundaries() -> None:
    text = "First sentence is here. Second one follows! Third (aside) ends? Fourth."

    assert split_text(text, max_chars=45) == (
        "First sentence is here. Second one follows!",
        "Third (aside) ends? Fourth.",
    )
    assert split_text("Para one.\n\nPara two.", max_chars=100) == ("Para one.\n\nPara two.",)
    assert split_text("Para one.\n\nPara two.", max_chars=12) == ("Para one.", "Para two.")


def test_a_single_sentence_over_the_limit_is_rejected() -> None:
    with pytest.raises(ChunkingError, match="cannot be split at a sentence boundary"):
        split_text("One very long sentence without any boundary at all.", max_chars=10)


def test_chunk_ids_longer_than_64_characters_are_rejected() -> None:
    with pytest.raises(ChunkingError, match="exceeds 64"):
        chunk_id("x" * 60, 1, "RET-3.1", 0)


sentences = st.lists(
    st.text(alphabet="abcdefgh ", min_size=1, max_size=30).map(
        lambda s: "A" + s.strip().replace("  ", " ") + "."
    ),
    min_size=1,
    max_size=8,
)


@settings(deadline=None)
@given(st.lists(sentences, min_size=1, max_size=5), st.integers(40, 400))
def test_splitting_preserves_text_and_respects_the_limit(
    paragraphs: list[list[str]], max_chars: int
) -> None:
    text = "\n\n".join(" ".join(p) for p in paragraphs)
    parts = split_text(text, max_chars)

    assert all(0 < len(part) <= max_chars for part in parts)
    assert " ".join(" ".join(parts).split()) == " ".join(text.split())
    assert split_text(text, max_chars) == parts


@given(
    st.from_regex(r"[a-z0-9]{1,12}(_[a-z0-9]{1,6}){0,2}", fullmatch=True),
    st.integers(1, 99),
    st.integers(0, 9),
)
def test_chunk_ids_are_deterministic_and_well_formed(key: str, version: int, part: int) -> None:
    value = chunk_id(key, version, "RET-3.1", part)

    assert value == chunk_id(key, version, "RET-3.1", part)
    assert re.fullmatch(CHUNK_ID_PATTERN, value)
    assert value.endswith(f"-RET-3.1-P{part}")
