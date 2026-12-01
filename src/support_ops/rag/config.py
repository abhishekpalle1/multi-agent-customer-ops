"""Versioned Phase 4 retrieval configuration (change ``RETRIEVAL_CONFIG_VERSION`` with it)."""

from dataclasses import dataclass
from typing import Final

RETRIEVAL_CONFIG_VERSION: Final = "policy-retrieval-v2"
REQUIRED_SCHEMA_REVISION: Final = "0004_policy_retrieval"

TEXT_SEARCH_CONFIG: Final = "english"
"""Must match the generated ``policy_chunks.search_vector`` expression in migration 0004."""
RRF_K: Final = 60
CANDIDATE_DEPTH: Final = 20
DEFAULT_TOP_K: Final = 5
MAX_TOP_K: Final = 10
MAX_QUERY_CHARS: Final = 500
MAX_LEXICAL_TERMS: Final = 32
MAX_POLICY_KEY_FILTERS: Final = 10

CANDIDATE_DIMENSIONS: Final = (768, 1536, 3072)
"""Gemini-recommended Matryoshka output sizes benchmarked in Phase 4."""
SELECTED_EMBEDDING_DIMENSION: Final[int | None] = 768
"""Production dimension chosen by the approved live benchmark."""
GEMINI_EMBEDDING_BATCH_SIZE: Final = 1
"""One text per request until the live probe verifies list-input semantics."""

FAKE_EMBEDDING_MODEL: Final = "fake-hash-v1"
FAKE_EMBEDDING_DIMENSION: Final = 256


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    version: str = RETRIEVAL_CONFIG_VERSION
    rrf_k: int = RRF_K
    candidate_depth: int = CANDIDATE_DEPTH

    def __post_init__(self) -> None:
        if self.rrf_k < 1 or self.candidate_depth < 1:
            raise ValueError("rrf_k and candidate_depth must be positive.")


DEFAULT_RETRIEVAL_CONFIG: Final = RetrievalConfig()
