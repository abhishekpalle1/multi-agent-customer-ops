"""Parser, normalization, and corpus rule-parity checks (no database, network, or LLM)."""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from support_ops.domain.enums import ActionType
from support_ops.domain.models import PolicyRule
from support_ops.domain.policy_engine import POLICY_RULES, RULESET_VERSION
from support_ops.rag.corpus import PolicyCorpus, load_corpus, validate_corpus
from support_ops.rag.documents import (
    POLICY_DIR,
    PolicyDocument,
    load_policy_documents,
    normalize_text,
    parse_policy_document,
    sha256_text,
)
from support_ops.rag.errors import PolicyCorpusError, PolicyParseError, PolicyVersionError

CORPUS_FINGERPRINT = "b1890eca29080fc982d157736c663c4b8d39e78d516da7522ab7ae801206cf18"
FAMILIES = {
    "cancellations": "CAN-5",
    "damaged_items": "DMG-4",
    "order_eligibility": "ORD-1",
    "refunds": "RFD-2",
    "replacements": "RPL-6",
    "returns": "RET-3",
}
SOURCE = "data/policies/example_v1.md"

VALID = """---
policy_key: example
version: 1
title: Example Policy
effective_from: 2026-01-01T00:00:00Z
ruleset_version: synthetic-p1-2026.11
synthetic: true
---

# Example Policy

> Synthetic policy for a fictional demo store; not the policy of any real company.

Intro line one
continues here.

## RET-3.1 First heading

Body one wraps
over two lines.

Second paragraph.

## RET-3.2 Second heading

Body two.
"""


def _parse(text: str = VALID) -> PolicyDocument:
    return parse_policy_document(text, source_path=SOURCE)


@pytest.fixture(scope="module")
def corpus() -> PolicyCorpus:
    return load_corpus()


def test_valid_document_parses_into_normalized_sections() -> None:
    document = _parse()

    assert document.policy_doc_id == "POL-EXAMPLE-V1"
    assert document.effective_from == datetime(2026, 1, 1, tzinfo=UTC)
    assert document.effective_until is None
    assert document.synthetic is True
    assert document.family_id == "RET-3"
    assert document.overview == "Intro line one continues here."
    assert [s.section_id for s in document.sections] == ["RET-3.1", "RET-3.2"]
    assert [s.ordinal for s in document.sections] == [1, 2]
    assert document.sections[0].body == "Body one wraps over two lines.\n\nSecond paragraph."
    assert document.content_sha256 == sha256_text(normalize_text(VALID))


def test_line_endings_bom_and_trailing_whitespace_do_not_change_identity() -> None:
    windows = "\ufeff" + VALID.replace("\n", "  \r\n")
    old_mac = VALID.replace("\n", "\r")

    assert _parse(windows) == _parse()
    assert _parse(old_mac) == _parse()


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.text(alphabet=st.sampled_from("ab \t\n\ufeff\u00e9"), max_size=60))
def test_normalization_is_idempotent_and_line_ending_independent(raw: str) -> None:
    normalized = normalize_text(raw)

    assert normalize_text(normalized) == normalized
    assert normalize_text(raw.replace("\n", "\r\n")) == normalized
    assert normalize_text(raw.replace("\n", "\r")) == normalized
    assert "\r" not in normalized
    assert normalized.endswith("\n")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda t: t.replace("---\npolicy_key", "policy_key", 1), "missing front matter"),
        (lambda t: t.replace("synthetic: true\n---", "synthetic: true\n"), "unterminated"),
        (lambda t: t.replace("version: 1\n", "version: 1\nversion: 2\n"), "duplicate"),
        (lambda t: t.replace("version: 1\n", "version: 1\ncolor: red\n"), "unknown"),
        (lambda t: t.replace("version: 1\n", ""), "missing front-matter keys"),
        (lambda t: t.replace("version: 1", "version: 0"), "positive integer"),
        (lambda t: t.replace("synthetic: true", "synthetic: yes"), "true or false"),
        (lambda t: t.replace("policy_key: example", "policy_key: Example"), "snake case"),
        (lambda t: t.replace("00:00:00Z", "00:00:00"), "timezone-aware"),
        (lambda t: t.replace("2026-01-01T00:00:00Z", "January"), "ISO 8601"),
        (
            lambda t: t.replace(
                "synthetic: true", "synthetic: true\neffective_until: 2025-01-01T00:00:00Z"
            ),
            "after effective_from",
        ),
        (lambda t: t.replace("# Example Policy", "# Other Policy"), "first heading"),
        (lambda t: t.replace("> Synthetic policy", "Synthetic policy"), "synthetic banner"),
        (
            lambda t: t.replace("## RET-3.2 Second heading", "### RET-3.2 Second"),
            "unsupported heading",
        ),
        (lambda t: t.replace("## RET-3.2", "## RET-3.1"), "duplicate section RET-3.1"),
        (lambda t: t.replace("## RET-3.2", "## DMG-4.2"), "several rule families"),
        (lambda t: t.replace("Body two.", ""), "is empty"),
        (lambda t: t.replace("Body two.", "> quoted"), "block quote"),
        (lambda t: t.split("## RET-3.1")[0], "no '## <RULE-ID> <heading>'"),
    ],
)
def test_malformed_documents_are_rejected(mutate: Callable[[str], str], message: str) -> None:
    text = mutate(VALID)

    with pytest.raises(PolicyParseError, match=re.escape(message)):
        _parse(text)


def test_non_synthetic_documents_must_not_carry_the_banner() -> None:
    with pytest.raises(PolicyParseError, match="only allowed"):
        _parse(VALID.replace("synthetic: true", "synthetic: false"))


@pytest.mark.parametrize("path", ["C:\\abs\\x.md", "/abs/x.md", "data/../x.md"])
def test_source_path_must_be_repository_relative_posix(path: str) -> None:
    with pytest.raises(PolicyParseError, match="repository-relative"):
        parse_policy_document(VALID, source_path=path)


def test_real_corpus_parses_with_one_family_per_document(corpus: PolicyCorpus) -> None:
    assert len(corpus.documents) == 6
    for document in corpus.documents:
        assert document.family_id == FAMILIES[document.policy_key]
        assert document.source_path == f"data/policies/{document.policy_key}_v1.md"
        assert document.ruleset_version == RULESET_VERSION
        assert document.overview
        assert "Synthetic policy for a fictional demo store" not in document.overview
    sections = [s.section_id for d in corpus.documents for s in d.sections]
    assert sorted(sections) == sorted(POLICY_RULES)


def test_corpus_fingerprint_is_pinned_and_line_ending_independent(corpus: PolicyCorpus) -> None:
    # The Windows checkout of this repository uses CRLF; hashes use normalized text.
    assert corpus.fingerprint == CORPUS_FINGERPRINT


def test_family_ids_are_never_executable_rules(corpus: PolicyCorpus) -> None:
    assert not {d.family_id for d in corpus.documents} & set(POLICY_RULES)


def _replace(document: PolicyDocument, **changes: object) -> PolicyDocument:
    return document.model_copy(update=changes)


def test_unknown_rule_ids_are_rejected(corpus: PolicyCorpus) -> None:
    rules = dict(POLICY_RULES)
    del rules["CAN-5.3"]

    with pytest.raises(PolicyCorpusError, match=re.escape("unknown rule ID CAN-5.3")):
        validate_corpus(corpus.documents, rules=rules)


def test_missing_executable_rules_are_rejected(corpus: PolicyCorpus) -> None:
    rules = {
        **POLICY_RULES,
        "XYZ-9.1": PolicyRule(
            rule_id="XYZ-9.1", title="Extra", applies_to=frozenset({ActionType.REFUND})
        ),
    }

    with pytest.raises(PolicyCorpusError, match="without policy prose"):
        validate_corpus(corpus.documents, rules=rules)


def test_heading_must_match_the_catalog_title(corpus: PolicyCorpus) -> None:
    document = corpus.documents[0]
    section = document.sections[0].model_copy(update={"heading": "Changed"})
    changed = _replace(document, sections=(section, *document.sections[1:]))

    with pytest.raises(PolicyCorpusError, match="differs from the rule catalog"):
        validate_corpus([changed, *corpus.documents[1:]])


def test_ruleset_version_must_match_the_engine(corpus: PolicyCorpus) -> None:
    changed = _replace(corpus.documents[0], ruleset_version="other")

    with pytest.raises(PolicyCorpusError, match="executable ruleset"):
        validate_corpus([changed, *corpus.documents[1:]])


def test_a_rule_in_two_documents_is_rejected(corpus: PolicyCorpus) -> None:
    returns = next(d for d in corpus.documents if d.policy_key == "returns")
    copy = _replace(returns, policy_key="returns_copy", source_path="data/policies/x.md")

    with pytest.raises(PolicyCorpusError, match="appears in"):
        validate_corpus([*corpus.documents, copy])


def test_versions_of_one_key_must_cover_the_same_rules(corpus: PolicyCorpus) -> None:
    returns = next(d for d in corpus.documents if d.policy_key == "returns")
    v2 = _replace(
        returns,
        version=2,
        effective_from=datetime(2026, 6, 1, tzinfo=UTC),
        sections=returns.sections[:1],
    )

    with pytest.raises(PolicyCorpusError, match="different rule IDs"):
        validate_corpus([*corpus.documents, v2])


def test_overlapping_versions_are_rejected(corpus: PolicyCorpus) -> None:
    returns = next(d for d in corpus.documents if d.policy_key == "returns")
    v2 = _replace(returns, version=2, effective_from=returns.effective_from)

    with pytest.raises(PolicyVersionError, match="must start after"):
        validate_corpus([*corpus.documents, v2])


def test_duplicate_versions_are_rejected(corpus: PolicyCorpus) -> None:
    with pytest.raises(PolicyCorpusError, match="Duplicate"):
        validate_corpus([*corpus.documents, corpus.documents[0]])


def test_prose_may_reference_only_known_rule_ids(corpus: PolicyCorpus) -> None:
    damaged = next(d for d in corpus.documents if d.policy_key == "damaged_items")
    changed = _replace(damaged, overview=damaged.overview + " See XYZ-9.9.")
    others = [d for d in corpus.documents if d is not damaged]

    with pytest.raises(PolicyCorpusError, match="unknown rule IDs"):
        validate_corpus([*others, changed])


def test_file_name_must_match_key_and_version(tmp_path: Path) -> None:
    policies = tmp_path / "data" / "policies"
    policies.mkdir(parents=True)
    (policies / "wrong_v1.md").write_text(VALID, encoding="utf-8")

    with pytest.raises(PolicyParseError, match=re.escape("example_v1.md")):
        load_policy_documents(policies, repo_root=tmp_path)


def test_policy_directory_holds_exactly_the_six_documents() -> None:
    assert sorted(p.name for p in POLICY_DIR.glob("*.md")) == sorted(
        f"{key}_v1.md" for key in FAMILIES
    )
