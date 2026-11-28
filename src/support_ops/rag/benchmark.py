"""Evaluation runner and embedding-configuration benchmark.

Runs against the ``TEST_DATABASE_URL`` database only, inside one transaction that is
**always rolled back** (the corpus and every candidate embedding set are inserted, evaluated,
and discarded), while holding the shared test-database advisory lock so it never overlaps a
destructive test. Document and query embeddings are computed before the transaction opens.

Configurations: lexical-only, and vector-only + hybrid for every embedding provider
(model/dimension). Exact rule lookup accuracy is measured over every executable rule ID.
Latency is database retrieval time per query (embedding calls are timed separately).
"""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, func, select, text

from support_ops.db.locks import TEST_DATABASE_LOCK_KEY
from support_ops.domain.policy_engine import POLICY_RULES
from support_ops.rag.config import (
    DEFAULT_RETRIEVAL_CONFIG,
    REQUIRED_SCHEMA_REVISION,
    RetrievalConfig,
)
from support_ops.rag.contracts import PolicyQuery, RetrievalMethod
from support_ops.rag.corpus import PolicyCorpus
from support_ops.rag.embeddings import EmbeddingProvider, validate_embedding
from support_ops.rag.errors import PolicyRetrievalError
from support_ops.rag.evaluation import (
    RANK_DEPTH,
    ConfigResult,
    EvalDataset,
    QualityGate,
    Selection,
    evidence_target,
    gate_failures,
    latency_stats,
    score_query,
    select_configuration,
    summarize,
)
from support_ops.rag.ingestion import (
    ChunkEmbedding,
    PreparedChunk,
    embed_chunks,
    persist_corpus,
    prepare_chunks,
)
from support_ops.rag.service import PolicyRetrievalService, QueryEmbedding, shared_connection
from support_ops.services.clock import FixedClock


def require_policy_schema(connection: Connection) -> None:
    exists = connection.execute(text("SELECT to_regclass('alembic_version')")).scalar()
    revision = (
        connection.execute(text("SELECT version_num FROM alembic_version")).scalar()
        if exists is not None
        else None
    )
    if revision != REQUIRED_SCHEMA_REVISION:
        raise PolicyRetrievalError(
            f"Database schema revision is {revision!r}; policy retrieval requires "
            f"{REQUIRED_SCHEMA_REVISION}. Migrate the database first."
        )


def exact_lookup_accuracy(service: PolicyRetrievalService, dataset: EvalDataset) -> float:
    correct = 0
    for rule_id in sorted(POLICY_RULES):
        result = service.search(
            PolicyQuery(
                text=rule_id,
                section_id=rule_id,
                as_of=dataset.as_of,
                method=RetrievalMethod.EXACT,
            ),
            None,
        )
        correct += bool(result.evidence) and all(
            e.section_id == rule_id and e.method is RetrievalMethod.EXACT for e in result.evidence
        )
    return correct / len(POLICY_RULES)


def evaluate_configuration(
    connection: Connection,
    dataset: EvalDataset,
    *,
    label: str,
    method: RetrievalMethod,
    query_embeddings: Mapping[str, QueryEmbedding] | None,
    config: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG,
) -> ConfigResult:
    service = PolicyRetrievalService(
        shared_connection(connection), config=config, clock=FixedClock(dataset.as_of)
    )
    outcomes = []
    latencies: list[float] = []
    for query in dataset.queries:
        policy_query = PolicyQuery(
            text=query.text, as_of=dataset.as_of, top_k=RANK_DEPTH, method=method
        )
        embedding = query_embeddings[query.query_id] if query_embeddings is not None else None
        started = time.perf_counter()
        result = service.search(policy_query, embedding)
        latencies.append((time.perf_counter() - started) * 1000.0)
        outcomes.append(score_query(query, [evidence_target(e) for e in result.evidence]))
    median, p95 = latency_stats(latencies)
    first = next(iter(query_embeddings.values()), None) if query_embeddings else None
    return ConfigResult(
        label=label,
        method=method,
        embedding_model=first.model_id if first else None,
        embedding_dimension=first.dimension if first else None,
        summary=summarize(outcomes),
        outcomes=tuple(outcomes),
        exact_lookup_accuracy=exact_lookup_accuracy(service, dataset),
        latency_ms_median=median,
        latency_ms_p95=p95,
    )


async def embed_queries(
    provider: EmbeddingProvider, dataset: EvalDataset
) -> tuple[dict[str, QueryEmbedding], list[float]]:
    embeddings: dict[str, QueryEmbedding] = {}
    latencies: list[float] = []
    for query in dataset.queries:
        started = time.perf_counter()
        vector = await provider.embed_query(PolicyQuery(text=query.text).text)
        latencies.append((time.perf_counter() - started) * 1000.0)
        embeddings[query.query_id] = QueryEmbedding(
            provider.model_id, validate_embedding(vector, provider.dimension)
        )
    return embeddings, latencies


@dataclass(frozen=True, slots=True)
class _ProviderRun:
    provider: EmbeddingProvider
    chunks: tuple[PreparedChunk, ...]
    chunk_embeddings: Mapping[str, ChunkEmbedding]
    query_embeddings: Mapping[str, QueryEmbedding]


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    dataset_version: str
    dataset_sha256: str
    corpus_fingerprint: str
    chunk_count: int
    retrieval_config_version: str
    gate: QualityGate
    results: tuple[ConfigResult, ...]
    selection: Selection
    embedding_model: str | None
    embedding_texts: int
    embedding_latency_ms_median: float
    """Per single query-embedding request (document embeddings are not timed)."""
    embedding_latency_ms_p95: float


def method_label(method: RetrievalMethod, dimension: int | None) -> str:
    return method.value if dimension is None else f"{method.value}@{dimension}"


async def run_benchmark(
    engine: Engine,
    corpus: PolicyCorpus,
    dataset: EvalDataset,
    dataset_sha256: str,
    providers: Sequence[EmbeddingProvider],
    gate: QualityGate,
    *,
    config: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG,
) -> BenchmarkReport:
    runs: list[_ProviderRun] = []
    embedding_latencies: list[float] = []
    texts = 0
    for provider in providers:
        chunks = prepare_chunks(corpus, provider.format_document)
        chunk_embeddings = await embed_chunks(provider, chunks)
        query_embeddings, query_latencies = await embed_queries(provider, dataset)
        embedding_latencies.extend(query_latencies)
        texts += len(chunks) + len(query_embeddings)
        runs.append(_ProviderRun(provider, chunks, chunk_embeddings, query_embeddings))

    results: list[ConfigResult] = []
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(select(func.pg_advisory_xact_lock_shared(TEST_DATABASE_LOCK_KEY)))
            require_policy_schema(connection)
            for run in runs:
                persist_corpus(
                    connection,
                    corpus,
                    run.chunks,
                    run.chunk_embeddings,
                    model=run.provider.model_id,
                    dimension=run.provider.dimension,
                )
            results.append(
                evaluate_configuration(
                    connection,
                    dataset,
                    label=method_label(RetrievalMethod.LEXICAL, None),
                    method=RetrievalMethod.LEXICAL,
                    query_embeddings=None,
                    config=config,
                )
            )
            for run in runs:
                for method in (RetrievalMethod.VECTOR, RetrievalMethod.HYBRID):
                    results.append(
                        evaluate_configuration(
                            connection,
                            dataset,
                            label=method_label(method, run.provider.dimension),
                            method=method,
                            query_embeddings=run.query_embeddings,
                            config=config,
                        )
                    )
        finally:
            transaction.rollback()

    median, p95 = latency_stats(embedding_latencies)
    return BenchmarkReport(
        dataset_version=dataset.dataset_version,
        dataset_sha256=dataset_sha256,
        corpus_fingerprint=corpus.fingerprint,
        chunk_count=len(runs[0].chunks) if runs else 0,
        retrieval_config_version=config.version,
        gate=gate,
        results=tuple(results),
        selection=select_configuration(results, gate),
        embedding_model=providers[0].model_id if providers else None,
        embedding_texts=texts,
        embedding_latency_ms_median=median,
        embedding_latency_ms_p95=p95,
    )


# --- Reporting ----------------------------------------------------------------------------


def _r(value: float) -> float:
    return round(value, 4)


def format_report(report: BenchmarkReport) -> str:
    lines = [
        f"Eval dataset {report.dataset_version} (sha256 {report.dataset_sha256[:12]}), corpus "
        f"{report.corpus_fingerprint[:12]}, {report.chunk_count} chunks, config "
        f"{report.retrieval_config_version}, gate {report.gate.name}",
        "",
        f"{'configuration':<14} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>6} {'nDCG@5':>7} "
        f"{'exact':>6} {'intr':>5} {'adv1':>5} {'p50ms':>7} {'p95ms':>7}  gate",
    ]
    for result in report.results:
        s = result.summary
        failures = gate_failures(result, report.gate)
        lines.append(
            f"{result.label:<14} {s.recall_at_1:>6.3f} {s.recall_at_3:>6.3f} "
            f"{s.recall_at_5:>6.3f} {s.mrr:>6.3f} {s.ndcg_at_5:>7.3f} "
            f"{result.exact_lookup_accuracy:>6.3f} {s.distractor_intrusions:>5} "
            f"{s.adversarial_rank_1_distractors:>5} {result.latency_ms_median:>7.2f} "
            f"{result.latency_ms_p95:>7.2f}  {'PASS' if not failures else 'FAIL'}"
        )
    for result in report.results:
        failed = [o for o in result.outcomes if o.failed]
        lines.append("")
        lines.append(f"Per-query failures for {result.label}: {len(failed)}")
        for o in failed:
            lines.append(
                f"  {o.query_id} [{o.category}] missing@5={list(o.missing_at_5)} "
                f"first_relevant_rank={o.first_relevant_rank} "
                f"distractor_intrusion={o.distractor_intrusion} top5={list(o.ranked_targets[:5])}"
            )
    lines.append("")
    lines.append(
        f"Embedding: model={report.embedding_model} texts={report.embedding_texts} "
        f"query-embedding latency p50={report.embedding_latency_ms_median:.1f} ms "
        f"p95={report.embedding_latency_ms_p95:.1f} ms"
    )
    selection = report.selection
    lines.append(
        f"Selection: {selection.selected_label or 'none'}"
        f"{' (DECISION REQUIRED)' if selection.decision_required else ''} - {selection.rationale}"
    )
    return "\n".join(lines)


def benchmark_artifact(
    report: BenchmarkReport,
    *,
    generated_on: date,
    candidate_dimensions: Sequence[int],
    batch_size: int,
) -> dict[str, Any]:
    """Small, non-secret record: metrics, failures, selection. No vectors or responses."""
    configurations = []
    for result in report.results:
        dimension = result.embedding_dimension
        configurations.append(
            {
                "label": result.label,
                "method": result.method.value,
                "embedding_dimension": dimension,
                "vector_bytes_per_chunk": None if dimension is None else 4 * dimension + 8,
                "metrics": {
                    k: (_r(v) if isinstance(v, float) else v)
                    for k, v in asdict(result.summary).items()
                },
                "exact_lookup_accuracy": _r(result.exact_lookup_accuracy),
                "latency_ms": {
                    "median": _r(result.latency_ms_median),
                    "p95": _r(result.latency_ms_p95),
                },
                "gate_failures": list(gate_failures(result, report.gate)),
                "first_relevant_rank": {o.query_id: o.first_relevant_rank for o in result.outcomes},
                "failures": [
                    {
                        "query_id": o.query_id,
                        "category": o.category,
                        "missing_at_5": list(o.missing_at_5),
                        "distractor_intrusion": o.distractor_intrusion,
                        "top5": list(o.ranked_targets[:5]),
                    }
                    for o in result.outcomes
                    if o.failed
                ],
            }
        )
    return {
        "benchmark_version": "policy-retrieval-benchmark-v1",
        "generated_on": generated_on.isoformat(),
        "embedding_model": report.embedding_model,
        "candidate_dimensions": list(candidate_dimensions),
        "embedding_batch_size": batch_size,
        "embedding_texts": report.embedding_texts,
        "embedding_latency_ms": {
            "median": _r(report.embedding_latency_ms_median),
            "p95": _r(report.embedding_latency_ms_p95),
        },
        "eval_dataset_version": report.dataset_version,
        "eval_dataset_sha256": report.dataset_sha256,
        "corpus_fingerprint": report.corpus_fingerprint,
        "chunk_count": report.chunk_count,
        "retrieval_config_version": report.retrieval_config_version,
        "distance_metric": "cosine",
        "ann_index": None,
        "gate": asdict(report.gate),
        "configurations": configurations,
        "selection": asdict(report.selection),
    }


def write_artifact(artifact: Mapping[str, Any], path: Path) -> None:
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
