"""``PolicyRetrievalService``: the single policy-evidence entry point for later phases.

``retrieve(query)``:

1. validates the query (``PolicyQuery``) and resolves ``as_of`` (query or injected clock);
2. obtains **at most one** query embedding, before any database work, when the method
   needs vector search;
3. in one read-only REPEATABLE READ snapshot: resolves the policy versions active at
   ``as_of``, performs exact rule lookup (requested ``section_id`` or rule IDs mentioned in
   the text), lexical search, and vector search;
4. fuses lexical and vector rankings with Reciprocal Rank Fusion (hybrid), placing exact
   rule-ID matches first;
5. returns structured, cited ``PolicyEvidence``.

There is no LLM generation and no authorization here: retrieved text is evidence only.
"""

import asyncio
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Connection, Engine, text

from support_ops.db.repositories import policy_corpus as repo
from support_ops.observability.attributes import Attr, SpanKindLabel, SpanName
from support_ops.observability.tracing import Attributes, record, span
from support_ops.rag.config import DEFAULT_RETRIEVAL_CONFIG, RetrievalConfig
from support_ops.rag.contracts import (
    ActivePolicyVersion,
    ExactMatch,
    PolicyEvidence,
    PolicyQuery,
    RetrievalMethod,
    RetrievalResult,
    citation_label,
    detect_rule_ids,
    lexical_terms,
)
from support_ops.rag.embeddings import Embedding, EmbeddingProvider, validate_embedding
from support_ops.rag.errors import PolicyRetrievalError, PolicySectionNotFoundError
from support_ops.rag.fusion import reciprocal_rank_fusion
from support_ops.services.clock import Clock, SystemClock

ConnectionSource = Callable[[], AbstractContextManager[Connection]]

_LEXICAL = "lexical"
_VECTOR = "vector"


def read_only_snapshot(engine: Engine) -> ConnectionSource:
    """One read-only REPEATABLE READ transaction per retrieval, so every query in a
    retrieval sees the same snapshot and never a half-ingested policy version."""

    @contextmanager
    def source() -> Iterator[Connection]:
        with engine.connect() as raw:
            connection = raw.execution_options(isolation_level="REPEATABLE READ")
            with connection.begin():
                connection.execute(text("SET TRANSACTION READ ONLY"))
                yield connection

    return source


def shared_connection(connection: Connection) -> ConnectionSource:
    """Use an existing connection/transaction (tests and rolled-back evaluations)."""

    @contextmanager
    def source() -> Iterator[Connection]:
        yield connection

    return source


@dataclass(frozen=True, slots=True)
class QueryEmbedding:
    model_id: str
    vector: Embedding

    @property
    def dimension(self) -> int:
        return len(self.vector)


@dataclass(slots=True)
class _Scores:
    lexical_rank: int | None = None
    lexical_score: float | None = None
    vector_rank: int | None = None
    vector_distance: float | None = None
    fused_score: float | None = None
    exact: bool = False


def _needs_vector(method: RetrievalMethod) -> bool:
    return method in {RetrievalMethod.VECTOR, RetrievalMethod.HYBRID}


def _retrieval_attributes(result: RetrievalResult) -> Attributes:
    rulesets = {item.ruleset_version for item in result.evidence}
    return {
        Attr.RAG_RESULT_COUNT: len(result.evidence),
        Attr.RAG_RULESET_VERSION: next(iter(rulesets)) if len(rulesets) == 1 else None,
    }


class PolicyRetrievalService:
    def __init__(
        self,
        connections: ConnectionSource,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        config: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG,
        clock: Clock | None = None,
    ) -> None:
        self._connections = connections
        self._provider = embedding_provider
        self._config = config
        self._clock = clock or SystemClock()

    async def retrieve(self, query: PolicyQuery) -> RetrievalResult:
        with span(
            SpanName.RAG_POLICY_SEARCH,
            SpanKindLabel.RETRIEVER,
            {Attr.RAG_METHOD: query.method.value, Attr.RAG_TOP_K: query.top_k},
        ) as search_span:
            query_embedding: QueryEmbedding | None = None
            if _needs_vector(query.method) and query.section_id is None:
                if self._provider is None:
                    raise PolicyRetrievalError(
                        f"Method {query.method.value} needs an embedding provider."
                    )
                with span(
                    SpanName.RAG_EMBED_QUERY,
                    SpanKindLabel.EMBEDDING,
                    {Attr.EMBEDDING_MODEL_NAME: self._provider.model_id},
                ):
                    vector = await self._provider.embed_query(query.text)
                query_embedding = QueryEmbedding(
                    self._provider.model_id, validate_embedding(vector, self._provider.dimension)
                )
            result = await asyncio.to_thread(self.search, query, query_embedding)
            record(search_span, lambda: _retrieval_attributes(result))
        return result

    async def get_section(
        self, section_id: str, *, as_of: datetime | None = None
    ) -> tuple[PolicyEvidence, ...]:
        """Exact rule lookup (no embedding call). Raises ``PolicySectionNotFoundError``."""
        with span(SpanName.RAG_SECTION_LOOKUP, SpanKindLabel.RETRIEVER) as lookup_span:
            query = PolicyQuery(
                text=section_id, section_id=section_id, as_of=as_of, method=RetrievalMethod.EXACT
            )
            result = await asyncio.to_thread(self.search, query, None)
            # A missing section is an expected business answer, not an operational failure.
            record(
                lookup_span,
                lambda: {
                    Attr.RAG_SECTION_FOUND: bool(result.evidence),
                    **_retrieval_attributes(result),
                },
            )
        if not result.evidence:
            raise PolicySectionNotFoundError(f"No active policy section {query.section_id}.")
        return result.evidence

    def search(self, query: PolicyQuery, query_embedding: QueryEmbedding | None) -> RetrievalResult:
        """Synchronous core used by ``retrieve`` and by evaluations with precomputed
        query embeddings."""
        as_of = query.as_of or self._clock.now()
        query = PolicyQuery.model_validate({**query.model_dump(), "as_of": as_of})
        method = query.method
        if query.section_id is not None:
            requested: tuple[str, ...] = (query.section_id,)
        elif method in {RetrievalMethod.EXACT, RetrievalMethod.VECTOR, RetrievalMethod.HYBRID}:
            requested = detect_rule_ids(query.text)
        else:
            requested = ()
        needs_vector = _needs_vector(method) and query.section_id is None
        if needs_vector and query_embedding is None:
            raise PolicyRetrievalError(f"Method {method.value} needs a query embedding.")

        with self._connections() as connection:
            documents = repo.active_documents(
                connection, as_of=as_of, policy_keys=query.policy_keys
            )
            doc_ids = [d.policy_doc_id for d in documents]
            exact = (
                repo.exact_section_chunks(connection, doc_ids=doc_ids, section_ids=requested)
                if requested
                else []
            )
            lexical: list[repo.Ranked] = []
            vector: list[repo.Ranked] = []
            depth = max(self._config.candidate_depth, query.top_k)
            if method in {RetrievalMethod.LEXICAL, RetrievalMethod.HYBRID}:
                lexical = repo.lexical_ranking(
                    connection, doc_ids=doc_ids, terms=lexical_terms(query.text), limit=depth
                )
            if needs_vector and query_embedding is not None:
                if doc_ids and not repo.count_embeddings(
                    connection,
                    doc_ids=doc_ids,
                    model=query_embedding.model_id,
                    dimension=query_embedding.dimension,
                ):
                    raise PolicyRetrievalError(
                        f"No {query_embedding.model_id}/{query_embedding.dimension} embeddings "
                        "exist for the active policies; run policy ingestion."
                    )
                vector = repo.vector_ranking(
                    connection,
                    doc_ids=doc_ids,
                    model=query_embedding.model_id,
                    vector=query_embedding.vector,
                    limit=depth,
                )
            ranked_ids, scores = self._rank(method, exact, lexical, vector)
            selected = ranked_ids[: query.top_k]
            chunks = repo.chunks_by_id(connection, selected)

        by_doc = {d.policy_doc_id: d for d in documents}
        found = tuple(dict.fromkeys(c.section_id for c in exact if c.section_id is not None))
        evidence = tuple(
            self._evidence(rank, chunks[chunk_id], by_doc, scores[chunk_id], method)
            for rank, chunk_id in enumerate(selected, start=1)
        )
        return RetrievalResult(
            query=query,
            method=method,
            evidence=evidence,
            exact_match=ExactMatch(
                requested=requested,
                found=tuple(s for s in requested if s in found),
                missing=tuple(s for s in requested if s not in found),
            ),
            active_policy_versions=tuple(
                ActivePolicyVersion(
                    policy_key=d.policy_key, version=d.version, policy_doc_id=d.policy_doc_id
                )
                for d in documents
            ),
            embedding_model=query_embedding.model_id if needs_vector and query_embedding else None,
            embedding_dimension=(
                query_embedding.dimension if needs_vector and query_embedding else None
            ),
            retrieval_config_version=self._config.version,
        )

    def _rank(
        self,
        method: RetrievalMethod,
        exact: Sequence[repo.StoredChunk],
        lexical: Sequence[repo.Ranked],
        vector: Sequence[repo.Ranked],
    ) -> tuple[list[str], dict[str, _Scores]]:
        scores: dict[str, _Scores] = {}
        for position, row in enumerate(lexical, start=1):
            entry = scores.setdefault(row.chunk_id, _Scores())
            entry.lexical_rank, entry.lexical_score = position, row.score
        for position, row in enumerate(vector, start=1):
            entry = scores.setdefault(row.chunk_id, _Scores())
            entry.vector_rank, entry.vector_distance = position, row.score
        exact_ids = list(dict.fromkeys(c.chunk_id for c in exact))
        for chunk_id in exact_ids:
            scores.setdefault(chunk_id, _Scores()).exact = True

        if method is RetrievalMethod.EXACT:
            return exact_ids, scores
        if method is RetrievalMethod.LEXICAL:
            return [r.chunk_id for r in lexical], scores
        if method is RetrievalMethod.VECTOR:
            boosted = set(exact_ids)
            return exact_ids + [r.chunk_id for r in vector if r.chunk_id not in boosted], scores
        fused = reciprocal_rank_fusion(
            {
                _LEXICAL: [r.chunk_id for r in lexical],
                _VECTOR: [r.chunk_id for r in vector],
            },
            k=self._config.rrf_k,
        )
        for item in fused:
            scores[item.item_id].fused_score = item.score
        boosted = set(exact_ids)
        ordered = exact_ids + [i.item_id for i in fused if i.item_id not in boosted]
        return ordered, scores

    @staticmethod
    def _evidence(
        rank: int,
        chunk: repo.StoredChunk,
        documents: dict[str, repo.StoredDocument],
        scores: _Scores,
        method: RetrievalMethod,
    ) -> PolicyEvidence:
        document = documents[chunk.policy_doc_id]
        distance = scores.vector_distance
        return PolicyEvidence(
            rank=rank,
            method=RetrievalMethod.EXACT if scores.exact else method,
            chunk_id=chunk.chunk_id,
            chunk_kind=chunk.chunk_kind,
            policy_doc_id=document.policy_doc_id,
            policy_key=document.policy_key,
            policy_version=document.version,
            policy_title=document.title,
            section_id=chunk.section_id,
            family_id=chunk.family_id,
            section_part=chunk.section_part,
            heading=chunk.heading,
            content=chunk.content,
            content_sha256=chunk.content_sha256,
            effective_from=document.effective_from,
            effective_until=document.effective_until,
            ruleset_version=document.ruleset_version,
            source_path=document.source_path,
            citation=citation_label(
                document.title, document.version, chunk.section_id, chunk.family_id, chunk.heading
            ),
            lexical_rank=scores.lexical_rank,
            lexical_score=scores.lexical_score,
            vector_rank=scores.vector_rank,
            vector_distance=distance,
            vector_similarity=None if distance is None else 1.0 - distance,
            fused_score=scores.fused_score,
        )
