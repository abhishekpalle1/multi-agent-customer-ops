"""Deterministic parsing of the synthetic policy prose under ``data/policies/``.

Supported document structure (anything else is rejected)::

    ---
    policy_key: returns            (required, lowercase snake case)
    version: 1                     (required, positive integer; file is <key>_v<version>.md)
    title: Returns Policy          (required; must equal the H1 heading)
    effective_from: 2026-01-01T00:00:00Z   (required, timezone-aware ISO 8601)
    effective_until: ...           (optional, timezone-aware, after effective_from)
    ruleset_version: synthetic-p1-2026.11  (required)
    synthetic: true                (required, true|false)
    ---

    # Returns Policy

    > Synthetic policy for a fictional demo store; ...   (required iff synthetic: true)

    Overview paragraphs (optional).

    ## RET-3.1 Heading text
    Section paragraphs.

Text is normalized before hashing (BOM removed, CRLF/CR to LF, NFC, trailing whitespace
stripped, one final newline), so hashes are identical on Windows and Linux checkouts.
Paragraph line wraps are collapsed to single spaces; paragraphs are separated by a blank
line. Nothing here reads the clock or generates random identifiers.
"""

import hashlib
import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final

from pydantic import Field
from pydantic.types import StringConstraints

from support_ops.domain.models import DomainModel, UtcDatetime
from support_ops.rag.errors import PolicyParseError

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
POLICY_DIR: Final = REPO_ROOT / "data" / "policies"

POLICY_KEY_PATTERN: Final = r"^[a-z0-9]+(?:_[a-z0-9]+)*$"
RULE_SECTION_ID_PATTERN: Final = r"^[A-Z]{2,5}-[0-9]+(?:\.[0-9]+)+$"
FAMILY_ID_PATTERN: Final = r"^[A-Z]{2,5}-[0-9]+$"
SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"
SYNTHETIC_BANNER: Final = (
    "> Synthetic policy for a fictional demo store; not the policy of any real company."
)
MAX_TITLE_LENGTH: Final = 200
MAX_HEADING_LENGTH: Final = 255

REQUIRED_KEYS: Final = frozenset(
    {"policy_key", "version", "title", "effective_from", "ruleset_version", "synthetic"}
)
OPTIONAL_KEYS: Final = frozenset({"effective_until"})

_FRONT_MATTER_LINE = re.compile(r"^([a-z_]+): (\S(?:.*\S)?)$")
_SECTION_HEADING = re.compile(r"^## ([A-Z]{2,5}-[0-9]+(?:\.[0-9]+)+) (\S(?:.*\S)?)$")

PolicyKey = Annotated[str, StringConstraints(max_length=64, pattern=POLICY_KEY_PATTERN)]
RuleSectionId = Annotated[str, StringConstraints(max_length=64, pattern=RULE_SECTION_ID_PATTERN)]
"""Executable rule ID with at least one dotted component, e.g. ``DMG-4.2``."""
FamilyId = Annotated[str, StringConstraints(max_length=64, pattern=FAMILY_ID_PATTERN)]
"""Rule family, e.g. ``DMG-4``. Never an executable rule ID."""
Sha256 = Annotated[str, StringConstraints(pattern=SHA256_PATTERN)]


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def family_of(section_id: str) -> str:
    return section_id.split(".", 1)[0]


def normalize_text(raw: str) -> str:
    """Platform-independent text normalization applied before parsing and hashing."""
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def collapse_whitespace(value: str) -> str:
    return " ".join(value.split())


class PolicySection(DomainModel):
    section_id: RuleSectionId
    family_id: FamilyId
    heading: Annotated[str, StringConstraints(min_length=1, max_length=MAX_HEADING_LENGTH)]
    body: Annotated[str, StringConstraints(min_length=1)]
    ordinal: Annotated[int, Field(ge=1)]
    """1-based position among the document's rule sections."""
    section_sha256: Sha256


class PolicyDocument(DomainModel):
    policy_key: PolicyKey
    version: Annotated[int, Field(ge=1)]
    title: Annotated[str, StringConstraints(min_length=1, max_length=MAX_TITLE_LENGTH)]
    effective_from: UtcDatetime
    effective_until: UtcDatetime | None
    ruleset_version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    synthetic: bool
    source_path: Annotated[str, StringConstraints(min_length=1, max_length=255)]
    """Repository-relative POSIX path (never an absolute or machine-specific path)."""
    content_sha256: Sha256
    """SHA-256 of the whole normalized file, front matter included."""
    family_id: FamilyId
    overview: str
    """Normalized introduction (banner removed); may be empty."""
    sections: tuple[PolicySection, ...]

    @property
    def policy_doc_id(self) -> str:
        return policy_doc_id(self.policy_key, self.version)


def policy_doc_id(policy_key: str, version: int) -> str:
    return f"POL-{policy_key.upper()}-V{version}"


def section_sha256(section_id: str, heading: str, body: str) -> str:
    return sha256_text(canonical_json({"body": body, "heading": heading, "section_id": section_id}))


def _fail(source_path: str, message: str) -> PolicyParseError:
    return PolicyParseError(f"{source_path}: {message}")


def _parse_instant(value: str, key: str, source_path: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise _fail(source_path, f"{key} is not an ISO 8601 timestamp.") from None
    if parsed.tzinfo is None or "T" not in value:
        raise _fail(source_path, f"{key} must be a timezone-aware ISO 8601 timestamp.")
    return parsed.astimezone(UTC)


def _front_matter(lines: list[str], source_path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        match = _FRONT_MATTER_LINE.fullmatch(line)
        if match is None:
            raise _fail(source_path, f"malformed front-matter line {line!r}.")
        key, value = match.groups()
        if key not in REQUIRED_KEYS | OPTIONAL_KEYS:
            raise _fail(source_path, f"unknown front-matter key {key!r}.")
        if key in values:
            raise _fail(source_path, f"duplicate front-matter key {key!r}.")
        values[key] = value
    missing = sorted(REQUIRED_KEYS - values.keys())
    if missing:
        raise _fail(source_path, f"missing front-matter keys {missing}.")
    return values


def _paragraphs(lines: list[str]) -> list[str]:
    paragraphs: list[str] = []
    current: list[str] = []
    for line in [*lines, ""]:
        if line.strip():
            current.append(line.strip())
        elif current:
            paragraphs.append(collapse_whitespace(" ".join(current)))
            current = []
    return paragraphs


def parse_policy_document(raw: str, *, source_path: str) -> PolicyDocument:
    """Parse one policy document. Catalog parity is checked by ``validate_corpus``."""
    if "\\" in source_path or source_path.startswith("/") or ".." in source_path.split("/"):
        raise _fail(source_path, "source_path must be a repository-relative POSIX path.")
    text = normalize_text(raw)
    lines = text.split("\n")[:-1]
    if not lines or lines[0] != "---":
        raise _fail(source_path, "missing front matter.")
    try:
        end = lines.index("---", 1)
    except ValueError:
        raise _fail(source_path, "unterminated front matter.") from None
    meta = _front_matter(lines[1:end], source_path)

    if not re.fullmatch(r"[1-9][0-9]*", meta["version"]):
        raise _fail(source_path, "version must be a positive integer.")
    if meta["synthetic"] not in {"true", "false"}:
        raise _fail(source_path, "synthetic must be true or false.")
    if not re.fullmatch(POLICY_KEY_PATTERN, meta["policy_key"]):
        raise _fail(source_path, "policy_key must be lowercase snake case.")
    synthetic = meta["synthetic"] == "true"
    effective_from = _parse_instant(meta["effective_from"], "effective_from", source_path)
    effective_until = (
        _parse_instant(meta["effective_until"], "effective_until", source_path)
        if "effective_until" in meta
        else None
    )
    if effective_until is not None and effective_until <= effective_from:
        raise _fail(source_path, "effective_until must be after effective_from.")

    body = lines[end + 1 :]
    start = next((i for i, line in enumerate(body) if line), None)
    if start is None or body[start] != f"# {meta['title']}":
        raise _fail(source_path, "the first heading must be '# <title>' matching front matter.")

    preamble: list[str] = []
    raw_sections: list[tuple[str, str, list[str]]] = []
    for line in body[start + 1 :]:
        if line.startswith("#"):
            match = _SECTION_HEADING.fullmatch(line)
            if match is None:
                raise _fail(source_path, f"unsupported heading {line!r}.")
            raw_sections.append((match.group(1), match.group(2), []))
        elif raw_sections:
            raw_sections[-1][2].append(line)
        else:
            preamble.append(line)

    overview_paragraphs = _paragraphs(preamble)
    banners = [p for p in overview_paragraphs if p == SYNTHETIC_BANNER]
    if synthetic and len(banners) != 1:
        raise _fail(source_path, "a synthetic document needs exactly one synthetic banner.")
    if not synthetic and banners:
        raise _fail(source_path, "the synthetic banner is only allowed when synthetic: true.")
    overview_paragraphs = [p for p in overview_paragraphs if p != SYNTHETIC_BANNER]
    if any(p.startswith(">") for p in overview_paragraphs):
        raise _fail(source_path, "unsupported block quote in the introduction.")

    if not raw_sections:
        raise _fail(source_path, "no '## <RULE-ID> <heading>' sections found.")
    sections: list[PolicySection] = []
    seen: set[str] = set()
    for ordinal, (section_id, heading, section_lines) in enumerate(raw_sections, start=1):
        if section_id in seen:
            raise _fail(source_path, f"duplicate section {section_id}.")
        seen.add(section_id)
        paragraphs = _paragraphs(section_lines)
        if not paragraphs:
            raise _fail(source_path, f"section {section_id} is empty.")
        if any(p.startswith(">") for p in paragraphs):
            raise _fail(source_path, f"unsupported block quote in section {section_id}.")
        section_body = "\n\n".join(paragraphs)
        sections.append(
            PolicySection(
                section_id=section_id,
                family_id=family_of(section_id),
                heading=heading,
                body=section_body,
                ordinal=ordinal,
                section_sha256=section_sha256(section_id, heading, section_body),
            )
        )
    families = {section.family_id for section in sections}
    if len(families) != 1:
        raise _fail(source_path, f"sections span several rule families {sorted(families)}.")

    return PolicyDocument(
        policy_key=meta["policy_key"],
        version=int(meta["version"]),
        title=meta["title"],
        effective_from=effective_from,
        effective_until=effective_until,
        ruleset_version=meta["ruleset_version"],
        synthetic=synthetic,
        source_path=source_path,
        content_sha256=sha256_text(text),
        family_id=families.pop(),
        overview="\n\n".join(overview_paragraphs),
        sections=tuple(sections),
    )


def read_policy_file(path: Path, *, repo_root: Path = REPO_ROOT) -> PolicyDocument:
    try:
        source_path = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        raise PolicyParseError(f"{path.name}: policy file is outside the repository.") from None
    try:
        raw = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise _fail(source_path, "file is not valid UTF-8.") from None
    document = parse_policy_document(raw, source_path=source_path)
    expected_name = f"{document.policy_key}_v{document.version}.md"
    if path.name != expected_name:
        raise _fail(source_path, f"file name must be {expected_name}.")
    return document


def load_policy_documents(
    directory: Path = POLICY_DIR, *, repo_root: Path = REPO_ROOT
) -> tuple[PolicyDocument, ...]:
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise PolicyParseError("No policy documents found.")
    return tuple(read_policy_file(path, repo_root=repo_root) for path in paths)
