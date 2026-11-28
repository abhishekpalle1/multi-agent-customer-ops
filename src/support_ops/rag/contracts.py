"""Pydantic retrieval contracts (structured policy evidence).

These contracts carry *evidence and citations only*. They contain no eligibility,
authorization, approval, amount, or state-transition fields, and nothing returned here may
change an authorization decision; the executable ``PolicyEngine`` stays authoritative.
ORM rows are never exposed.
"""

import re
import unicodedata
from enum import StrEnum
from typing import Annotated, Final, Self

from pydantic import Field, field_validator, model_validator

from support_ops.domain.enums import PolicyChunkKind
from support_ops.domain.models import DomainModel, UtcDatetime
from support_ops.rag.config import (
    DEFAULT_TOP_K,
    MAX_LEXICAL_TERMS,
    MAX_POLICY_KEY_FILTERS,
    MAX_QUERY_CHARS,
    MAX_TOP_K,
)
from support_ops.rag.documents import FamilyId, PolicyKey, RuleSectionId, Sha256

_CONTROL_CHARS: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RULE_ID_IN_TEXT: Final = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{2,5})-([0-9]+(?:\.[0-9]+)+)(?![0-9])"
)
_LEXICAL_TOKEN: Final = re.compile(r"[a-z0-9]+")


class RetrievalMethod(StrEnum):
    EXACT = "exact"
    LEXICAL = "lexical"
    VECTOR = "vector"
    HYBRID = "hybrid"


def normalize_query_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value)
    if _CONTROL_CHARS.search(text):
        raise ValueError("Query text must not contain control characters.")
    text = " ".join(text.split())
    if not text:
        raise ValueError("Query text must not be blank.")
    if len(text) > MAX_QUERY_CHARS:
        raise ValueError(f"Query text must be at most {MAX_QUERY_CHARS} characters.")
    if not any(character.isalnum() for character in text):
        raise ValueError("Query text must contain a letter or digit.")
    return text


def detect_rule_ids(text: str) -> tuple[str, ...]:
    """Rule IDs mentioned in free text (case-insensitive), upper-cased, first-seen order."""
    found = (f"{m.group(1).upper()}-{m.group(2)}" for m in _RULE_ID_IN_TEXT.finditer(text))
    return tuple(dict.fromkeys(found))


def lexical_terms(text: str) -> tuple[str, ...]:
    """Unique ``[a-z0-9]+`` terms combined with OR in ``to_tsquery``; the alphabet makes the
    tsquery syntax injection-safe, and the string is still passed as a bound parameter."""
    terms = dict.fromkeys(t for t in _LEXICAL_TOKEN.findall(text.lower()) if len(t) <= 64)
    return tuple(terms)[:MAX_LEXICAL_TERMS]


class PolicyQuery(DomainModel):
    text: str
    as_of: UtcDatetime | None = None
    """Effective-date instant; when omitted the service's injected clock is used."""
    top_k: Annotated[int, Field(ge=1, le=MAX_TOP_K)] = DEFAULT_TOP_K
    policy_keys: tuple[PolicyKey, ...] | None = None
    section_id: RuleSectionId | None = None
    """Exact rule lookup; requires ``method=exact``."""
    method: RetrievalMethod = RetrievalMethod.VECTOR

    @field_validator("text")
    @classmethod
    def _normalize_text(cls, value: str) -> str:
        return normalize_query_text(value)

    @field_validator("policy_keys")
    @classmethod
    def _check_keys(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        if not value or len(value) > MAX_POLICY_KEY_FILTERS:
            raise ValueError(f"policy_keys must list 1 to {MAX_POLICY_KEY_FILTERS} keys.")
        if len(set(value)) != len(value):
            raise ValueError("policy_keys must be unique.")
        return value

    @model_validator(mode="after")
    def _check_method(self) -> Self:
        if self.section_id is not None and self.method is not RetrievalMethod.EXACT:
            raise ValueError("section_id lookups use method=exact.")
        return self


class ActivePolicyVersion(DomainModel):
    policy_key: PolicyKey
    version: Annotated[int, Field(ge=1)]
    policy_doc_id: str


class ExactMatch(DomainModel):
    requested: tuple[RuleSectionId, ...]
    found: tuple[RuleSectionId, ...]
    missing: tuple[RuleSectionId, ...]


class PolicyEvidence(DomainModel):
    rank: Annotated[int, Field(ge=1)]
    method: RetrievalMethod
    """How this item was selected (``exact`` for a direct rule-ID match)."""
    chunk_id: str
    chunk_kind: PolicyChunkKind
    policy_doc_id: str
    policy_key: PolicyKey
    policy_version: Annotated[int, Field(ge=1)]
    policy_title: str
    section_id: RuleSectionId | None
    """Executable rule ID; ``None`` for overview chunks."""
    family_id: FamilyId
    section_part: Annotated[int, Field(ge=0)]
    heading: str
    content: str
    content_sha256: Sha256
    effective_from: UtcDatetime
    effective_until: UtcDatetime | None
    ruleset_version: str
    source_path: str
    citation: str
    lexical_rank: Annotated[int, Field(ge=1)] | None = None
    lexical_score: float | None = None
    vector_rank: Annotated[int, Field(ge=1)] | None = None
    vector_distance: float | None = None
    """Cosine distance (``<=>``); lower is closer."""
    vector_similarity: float | None = None
    """``1 - vector_distance``."""
    fused_score: float | None = None
    """Reciprocal Rank Fusion score (hybrid only)."""


class RetrievalResult(DomainModel):
    query: PolicyQuery
    """The normalized query with ``as_of`` resolved."""
    method: RetrievalMethod
    evidence: tuple[PolicyEvidence, ...]
    exact_match: ExactMatch
    active_policy_versions: tuple[ActivePolicyVersion, ...]
    embedding_model: str | None
    embedding_dimension: int | None
    retrieval_config_version: str


def citation_label(
    title: str, version: int, section_id: str | None, family_id: str, heading: str
) -> str:
    if section_id is None:
        return f"{title} v{version}, overview ({family_id})"
    return f"{title} v{version}, \u00a7{section_id} {heading}"
