"""Corpus-level validation: structural rule parity with the executable rule catalog.

Parity is explicit rule-ID/version coverage plus deterministic structural checks; nothing
here (or anywhere) judges whether prose is semantically equivalent to the Python rules.
The executable ``PolicyEngine`` remains the behavior oracle.

Checks:

- every document declares the executable ``RULESET_VERSION``;
- ``(policy_key, version)`` pairs are unique and their effective windows are valid;
- every section ID is a known executable rule and its heading equals the catalog title;
- within each policy key every version covers the same rule IDs, and no rule ID or rule
  family belongs to two policy keys;
- the union of section IDs is exactly the executable rule catalog;
- every rule ID referenced anywhere in the prose is a known executable rule.
"""

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final

from support_ops.domain.models import DomainModel, PolicyRule
from support_ops.domain.policy_engine import POLICY_RULES, RULESET_VERSION
from support_ops.rag.documents import (
    POLICY_DIR,
    PolicyDocument,
    canonical_json,
    load_policy_documents,
    sha256_text,
)
from support_ops.rag.errors import PolicyCorpusError
from support_ops.rag.versions import VersionWindow, validate_version_windows

RULE_REFERENCE: Final = re.compile(r"\b[A-Z]{2,5}-[0-9]+(?:\.[0-9]+)+\b")


class PolicyCorpus(DomainModel):
    documents: tuple[PolicyDocument, ...]

    @property
    def fingerprint(self) -> str:
        """SHA-256 over the sorted ``(policy_doc_id, content_sha256)`` pairs."""
        pairs = sorted((d.policy_doc_id, d.content_sha256) for d in self.documents)
        return sha256_text(canonical_json(pairs))

    def version_windows(self) -> tuple[VersionWindow, ...]:
        return tuple(window_of(d) for d in self.documents)


def window_of(document: PolicyDocument) -> VersionWindow:
    return VersionWindow(
        policy_key=document.policy_key,
        version=document.version,
        effective_from=document.effective_from,
        effective_until=document.effective_until,
    )


def validate_corpus(
    documents: Iterable[PolicyDocument],
    *,
    rules: Mapping[str, PolicyRule] = POLICY_RULES,
    ruleset_version: str = RULESET_VERSION,
) -> PolicyCorpus:
    ordered = tuple(sorted(documents, key=lambda d: (d.policy_key, d.version)))
    if not ordered:
        raise PolicyCorpusError("The policy corpus is empty.")

    identities = [(d.policy_key, d.version) for d in ordered]
    if len(identities) != len(set(identities)):
        raise PolicyCorpusError("Duplicate (policy_key, version) in the corpus.")
    validate_version_windows(window_of(d) for d in ordered)

    rules_by_key: dict[str, frozenset[str]] = {}
    family_owner: dict[str, str] = {}
    rule_owner: dict[str, str] = {}
    for document in ordered:
        label = f"{document.policy_key} v{document.version}"
        if document.ruleset_version != ruleset_version:
            raise PolicyCorpusError(
                f"{label} declares ruleset {document.ruleset_version}; the executable "
                f"ruleset is {ruleset_version}."
            )
        section_ids = frozenset(s.section_id for s in document.sections)
        for section in document.sections:
            rule = rules.get(section.section_id)
            if rule is None:
                raise PolicyCorpusError(f"{label}: unknown rule ID {section.section_id}.")
            if section.heading != rule.title:
                raise PolicyCorpusError(
                    f"{label}: heading of {section.section_id} differs from the rule catalog."
                )
        previous = rules_by_key.setdefault(document.policy_key, section_ids)
        if previous != section_ids:
            raise PolicyCorpusError(
                f"{label}: versions of {document.policy_key} cover different rule IDs."
            )
        owner = family_owner.setdefault(document.family_id, document.policy_key)
        if owner != document.policy_key:
            raise PolicyCorpusError(
                f"Rule family {document.family_id} appears in {owner} and {document.policy_key}."
            )
        for section_id in section_ids:
            if rule_owner.setdefault(section_id, document.policy_key) != document.policy_key:
                raise PolicyCorpusError(f"Rule {section_id} appears in two policy documents.")
        prose = "\n".join(
            [document.overview, *(f"{s.heading}\n{s.body}" for s in document.sections)]
        )
        unknown = sorted(set(RULE_REFERENCE.findall(prose)) - set(rules))
        if unknown:
            raise PolicyCorpusError(f"{label} references unknown rule IDs {unknown}.")

    covered = set(rule_owner)
    missing = sorted(set(rules) - covered)
    if missing:
        raise PolicyCorpusError(f"Executable rules without policy prose: {missing}.")
    return PolicyCorpus(documents=ordered)


def load_corpus(directory: Path = POLICY_DIR) -> PolicyCorpus:
    return validate_corpus(load_policy_documents(directory))
