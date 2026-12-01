"""Policy-corpus and retrieval errors. Messages never contain credentials or URLs."""


class PolicyCorpusError(RuntimeError):
    """The policy corpus is malformed or inconsistent with the executable rules."""


class PolicyParseError(PolicyCorpusError):
    """A policy document does not follow the supported structure."""


class PolicyVersionError(PolicyCorpusError):
    """Policy versions or effective-date windows are invalid or overlap."""


class ChunkingError(PolicyCorpusError):
    """A section cannot be chunked at a sentence boundary within the size limit."""


class PolicyVersionConflictError(PolicyCorpusError):
    """An immutable, already-ingested policy version differs from the source file."""


class PolicyIngestionError(PolicyCorpusError):
    """Ingestion could not complete or post-ingest verification failed."""


class PolicyRetrievalError(RuntimeError):
    """Retrieval could not run (for example, no embeddings for the configured model)."""


class PolicySectionNotFoundError(PolicyRetrievalError):
    """No active policy section has the requested rule ID."""
