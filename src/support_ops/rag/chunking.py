"""Rule-aware semantic chunking of parsed policy documents.

- One chunk per executable rule section (``chunk_kind="rule"``, ``section_id`` set), plus
  one overview chunk per document introduction (``chunk_kind="overview"``,
  ``section_id=None``, identified only by its rule family such as ``DMG-4``).
- Sections longer than ``MAX_CHUNK_CHARS`` are split only at paragraph boundaries, then
  at sentence boundaries; every part keeps the same section ID and heading. A single
  sentence longer than the limit is rejected rather than cut. There is no overlap.
- Identity is derived only from policy key, version, section/family and part:
  ``PCH-<KEY>-V<n>-<SECTION_ID>-P<part>`` and ``PCH-<KEY>-V<n>-OVERVIEW-P<part>``.
- ``ordinal`` runs across the document (overview first); ``section_part`` is 0-based
  within a section.

Chunk ``content`` is the normalized body only; the heading, document title, version,
dates, ruleset, source path, and hashes are metadata. The embedding input adds only the
document title, version, section ID, and heading (``embedding_title``).
"""

import re
from typing import Annotated, Final

from pydantic import Field
from pydantic.types import StringConstraints

from support_ops.domain.enums import PolicyChunkKind
from support_ops.domain.models import DomainModel
from support_ops.rag.documents import (
    FamilyId,
    PolicyDocument,
    RuleSectionId,
    Sha256,
    sha256_text,
)
from support_ops.rag.errors import ChunkingError

MAX_CHUNK_CHARS: Final = 1500
MAX_CHUNK_ID_LENGTH: Final = 64
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
CHUNK_ID_PATTERN: Final = r"^PCH-[A-Z0-9]+([._-][A-Z0-9]+)*$"


class PolicyChunkDraft(DomainModel):
    chunk_id: Annotated[
        str, StringConstraints(max_length=MAX_CHUNK_ID_LENGTH, pattern=CHUNK_ID_PATTERN)
    ]
    policy_doc_id: str
    chunk_kind: PolicyChunkKind
    section_id: RuleSectionId | None
    family_id: FamilyId
    ordinal: Annotated[int, Field(ge=0)]
    section_part: Annotated[int, Field(ge=0)]
    heading: Annotated[str, StringConstraints(min_length=1, max_length=255)]
    content: Annotated[str, StringConstraints(min_length=1)]
    content_sha256: Sha256
    embedding_title: str


def chunk_id(policy_key: str, version: int, label: str, part: int) -> str:
    value = f"PCH-{policy_key.upper()}-V{version}-{label}-P{part}"
    if len(value) > MAX_CHUNK_ID_LENGTH:
        raise ChunkingError(f"Chunk ID for {policy_key} v{version} {label} exceeds 64 chars.")
    return value


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> tuple[str, ...]:
    """Pack paragraphs (separated by a blank line) into parts of at most ``max_chars``."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive.")
    parts: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            parts.append("\n\n".join(current))
            current.clear()

    for paragraph in text.split("\n\n"):
        if len(paragraph) > max_chars:
            flush()
            parts.extend(_split_paragraph(paragraph, max_chars))
            continue
        candidate = "\n\n".join([*current, paragraph])
        if current and len(candidate) > max_chars:
            flush()
        current.append(paragraph)
    flush()
    return tuple(parts)


def _split_paragraph(paragraph: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for sentence in _SENTENCE_BOUNDARY.split(paragraph):
        if len(sentence) > max_chars:
            raise ChunkingError(
                f"A sentence of {len(sentence)} characters exceeds the {max_chars}-character "
                "chunk limit; it cannot be split at a sentence boundary."
            )
        candidate = f"{current} {sentence}" if current else sentence
        if current and len(candidate) > max_chars:
            parts.append(current)
            candidate = sentence
        current = candidate
    if current:
        parts.append(current)
    return parts


def chunk_document(
    document: PolicyDocument, *, max_chars: int = MAX_CHUNK_CHARS
) -> tuple[PolicyChunkDraft, ...]:
    chunks: list[PolicyChunkDraft] = []
    prefix = f"{document.title} v{document.version}"

    def add(
        kind: PolicyChunkKind,
        section_id: str | None,
        heading: str,
        text: str,
        label: str,
        title: str,
    ) -> None:
        for part, content in enumerate(split_text(text, max_chars)):
            chunks.append(
                PolicyChunkDraft(
                    chunk_id=chunk_id(document.policy_key, document.version, label, part),
                    policy_doc_id=document.policy_doc_id,
                    chunk_kind=kind,
                    section_id=section_id,
                    family_id=document.family_id,
                    ordinal=len(chunks),
                    section_part=part,
                    heading=heading,
                    content=content,
                    content_sha256=sha256_text(content),
                    embedding_title=title,
                )
            )

    if document.overview:
        add(
            PolicyChunkKind.OVERVIEW,
            None,
            document.title,
            document.overview,
            "OVERVIEW",
            f"{prefix}: overview",
        )
    for section in document.sections:
        add(
            PolicyChunkKind.RULE,
            section.section_id,
            section.heading,
            section.body,
            section.section_id,
            f"{prefix}: {section.section_id} {section.heading}",
        )
    return tuple(chunks)
