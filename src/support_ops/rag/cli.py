"""Command-line entry point: ``python -m support_ops.rag <command>``.

Targets are named (``--target development|test``); no command accepts a database URL.
Guards run before any engine is created; output never contains hosts, URLs, or keys.

- ``parse``: parse + validate the corpus; print chunk IDs, hashes, fingerprint (offline).
- ``ingest``: idempotent ingestion. ``development`` requires ``APP_ENV=development``,
  Gemini embeddings, and a selected production dimension. ``test`` requires
  ``APP_ENV=test`` (fake embeddings by default).
- ``retrieve``: read-only retrieval against a target.
- ``eval``: evaluation on the test database inside a rolled-back transaction (fake by
  default; ``--embeddings gemini`` is the live regression). Exit 1 if the gate fails.
- ``probe``: live Gemini embedding-contract probe (exit 1 if the contract differs).
- ``benchmark``: live matrix over all candidate dimensions (rolled back); ``--write``
  records ``data/golden/policy_retrieval_benchmark.json`` only when the selection rule
  selects a configuration.
"""

import argparse
import asyncio
import hashlib
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import Engine
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

from support_ops.agents.model_provider import (
    ProviderConfigError,
    open_gemini_client,
    open_policy_embedding_providers,
)
from support_ops.config import (
    DatabaseConfigError,
    Settings,
    UnsafeTestDatabaseError,
    database_identity,
    get_settings,
    resolve_development_database_url,
    resolve_test_database_url,
)
from support_ops.db.session import create_db_engine
from support_ops.rag.benchmark import (
    BenchmarkReport,
    benchmark_artifact,
    format_report,
    require_policy_schema,
    run_benchmark,
    write_artifact,
)
from support_ops.rag.chunking import chunk_document
from support_ops.rag.config import (
    CANDIDATE_DIMENSIONS,
    FAKE_EMBEDDING_DIMENSION,
    GEMINI_EMBEDDING_BATCH_SIZE,
    SELECTED_EMBEDDING_DIMENSION,
)
from support_ops.rag.contracts import PolicyQuery, RetrievalMethod, RetrievalResult
from support_ops.rag.corpus import PolicyCorpus, load_corpus
from support_ops.rag.embeddings import EmbeddingError, EmbeddingProvider, FakeEmbeddingProvider
from support_ops.rag.errors import PolicyCorpusError, PolicyRetrievalError
from support_ops.rag.evaluation import (
    BENCHMARK_PATH,
    LIVE_GATE,
    OFFLINE_GATE,
    EvalDataset,
    QualityGate,
    gate_failures,
    load_eval_dataset,
    validate_eval_dataset,
)
from support_ops.rag.ingestion import IngestReport, ingest_corpus
from support_ops.rag.probe import ProbeReport, format_probe, probe_embedding_contract
from support_ops.rag.service import PolicyRetrievalService, read_only_snapshot


class PolicyTarget(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"


class EmbeddingChoice(StrEnum):
    FAKE = "fake"
    GEMINI = "gemini"


def resolve_policy_target(target: PolicyTarget, settings: Settings) -> URL:
    if target is PolicyTarget.DEVELOPMENT:
        return resolve_development_database_url(settings)
    if settings.app_env != "test":
        raise UnsafeTestDatabaseError("The test policy target requires APP_ENV=test.")
    return resolve_test_database_url(settings)


def describe_target(target: PolicyTarget, url: URL) -> str:
    identity = hashlib.sha256(repr(database_identity(url)).encode("utf-8")).hexdigest()[:12]
    return f"target={target.value} database={url.database or '?'} identity={identity}"


def resolve_gemini_dimension(dimension: int | None) -> int:
    selected = dimension or SELECTED_EMBEDDING_DIMENSION
    if selected is None:
        raise PolicyRetrievalError(
            "No production embedding dimension is selected yet; pass --dimension or set "
            "SELECTED_EMBEDDING_DIMENSION after the approved live benchmark."
        )
    return selected


@asynccontextmanager
async def open_provider(
    choice: EmbeddingChoice, dimension: int | None, settings: Settings
) -> AsyncIterator[EmbeddingProvider]:
    """The selected embedding provider. A Gemini client it needs is created inside the
    running event loop and closed, awaited, before this scope exits."""
    if choice is EmbeddingChoice.FAKE:
        yield FakeEmbeddingProvider(dimension or FAKE_EMBEDDING_DIMENSION)
        return
    selected = resolve_gemini_dimension(dimension)
    async with open_policy_embedding_providers(settings, dimensions=[selected]) as providers:
        yield providers[0]


@asynccontextmanager
async def _open_single(
    choice: EmbeddingChoice, dimension: int | None, settings: Settings
) -> AsyncIterator[list[EmbeddingProvider]]:
    async with open_provider(choice, dimension, settings) as provider:
        yield [provider]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m support_ops.rag", description="Policy retrieval (Phase 4)."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    targets = [t.value for t in PolicyTarget]
    choices = [c.value for c in EmbeddingChoice]

    commands.add_parser("parse", help="Parse and validate the policy corpus (offline).")

    ingest = commands.add_parser("ingest", help="Idempotent policy ingestion.")
    ingest.add_argument("--target", required=True, choices=targets)
    ingest.add_argument("--embeddings", choices=choices)
    ingest.add_argument("--dimension", type=int)

    retrieve = commands.add_parser("retrieve", help="Read-only policy retrieval.")
    retrieve.add_argument("--target", required=True, choices=targets)
    retrieve.add_argument("--query", required=True)
    retrieve.add_argument("--method", choices=[m.value for m in RetrievalMethod], default="vector")
    retrieve.add_argument("--top-k", type=int, default=5)
    retrieve.add_argument("--as-of")
    retrieve.add_argument("--section-id")
    retrieve.add_argument("--embeddings", choices=choices)
    retrieve.add_argument("--dimension", type=int)

    evaluate = commands.add_parser("eval", help="Retrieval evaluation (rolled back).")
    evaluate.add_argument("--embeddings", choices=choices, default="fake")
    evaluate.add_argument("--dimension", type=int)

    commands.add_parser("probe", help="Live Gemini embedding-contract probe.")

    benchmark = commands.add_parser("benchmark", help="Live benchmark of all candidates.")
    benchmark.add_argument("--write", action="store_true")
    return parser


def _parse(_: argparse.Namespace) -> int:
    corpus = load_corpus()
    total = 0
    for document in corpus.documents:
        print(
            f"{document.policy_doc_id} {document.source_path} family={document.family_id} "
            f"effective_from={document.effective_from.isoformat()} sha256={document.content_sha256}"
        )
        for chunk in chunk_document(document):
            total += 1
            print(
                f"  {chunk.ordinal:>2} {chunk.chunk_id} kind={chunk.chunk_kind.value} "
                f"section={chunk.section_id} chars={len(chunk.content)} "
                f"sha256={chunk.content_sha256[:12]}"
            )
    print(
        f"{len(corpus.documents)} documents, {total} chunks; "
        f"corpus fingerprint {corpus.fingerprint}"
    )
    return 0


def _engine(target: PolicyTarget, settings: Settings) -> tuple[Engine, str]:
    url = resolve_policy_target(target, settings)
    return create_db_engine(url), describe_target(target, url)


async def _ingest_corpus(
    engine: Engine,
    corpus: PolicyCorpus,
    choice: EmbeddingChoice,
    dimension: int | None,
    settings: Settings,
) -> IngestReport:
    async with open_provider(choice, dimension, settings) as provider:
        return await ingest_corpus(engine, corpus, provider)


def _ingest(args: argparse.Namespace, settings: Settings) -> int:
    target = PolicyTarget(args.target)
    default = EmbeddingChoice.GEMINI if target is PolicyTarget.DEVELOPMENT else EmbeddingChoice.FAKE
    choice = EmbeddingChoice(args.embeddings or default)
    if target is PolicyTarget.DEVELOPMENT and choice is EmbeddingChoice.FAKE:
        raise PolicyRetrievalError("Fake embeddings are never ingested into development.")
    if target is PolicyTarget.DEVELOPMENT and args.dimension is not None:
        raise PolicyRetrievalError("Development ingestion uses SELECTED_EMBEDDING_DIMENSION.")
    url = resolve_policy_target(target, settings)
    if choice is EmbeddingChoice.GEMINI:
        resolve_gemini_dimension(args.dimension)
    corpus = load_corpus()
    print(f"Ingest policy corpus {corpus.fingerprint[:12]}: {describe_target(target, url)}")
    engine = create_db_engine(url)
    try:
        with engine.connect() as connection:
            require_policy_schema(connection)
        report = asyncio.run(_ingest_corpus(engine, corpus, choice, args.dimension, settings))
    finally:
        engine.dispose()
    print(
        f"{report.outcome.value}: {report.document_count} documents, {report.chunk_count} "
        f"chunks; inserted {report.documents_inserted} documents, {report.chunks_inserted} "
        f"chunks, {report.embeddings_inserted} embeddings ({report.embedding_model}/"
        f"{report.embedding_dimension}); verification passed."
    )
    return 0


async def _retrieve_evidence(
    engine: Engine,
    query: PolicyQuery,
    choice: EmbeddingChoice | None,
    dimension: int | None,
    settings: Settings,
) -> RetrievalResult:
    async with AsyncExitStack() as stack:
        provider = (
            None
            if choice is None
            else await stack.enter_async_context(open_provider(choice, dimension, settings))
        )
        service = PolicyRetrievalService(read_only_snapshot(engine), embedding_provider=provider)
        return await service.retrieve(query)


def _retrieve(args: argparse.Namespace, settings: Settings) -> int:
    target = PolicyTarget(args.target)
    method = RetrievalMethod.EXACT if args.section_id else RetrievalMethod(args.method)
    query = PolicyQuery(
        text=args.query,
        top_k=args.top_k,
        as_of=datetime.fromisoformat(args.as_of) if args.as_of else None,
        section_id=args.section_id,
        method=method,
    )
    choice: EmbeddingChoice | None = None
    if query.method in {RetrievalMethod.VECTOR, RetrievalMethod.HYBRID}:
        default = (
            EmbeddingChoice.GEMINI if target is PolicyTarget.DEVELOPMENT else EmbeddingChoice.FAKE
        )
        choice = EmbeddingChoice(args.embeddings or default)
        if choice is EmbeddingChoice.GEMINI:
            resolve_gemini_dimension(args.dimension)
    engine, description = _engine(target, settings)
    print(f"Retrieve ({query.method.value}): {description}")
    try:
        result = asyncio.run(_retrieve_evidence(engine, query, choice, args.dimension, settings))
    finally:
        engine.dispose()
    print(
        f"as_of={result.query.as_of.isoformat() if result.query.as_of else None} "
        f"active={[f'{v.policy_key}@v{v.version}' for v in result.active_policy_versions]} "
        f"exact={result.exact_match.model_dump(mode='json')} "
        f"embedding={result.embedding_model}/{result.embedding_dimension}"
    )
    for e in result.evidence:
        print(
            f"{e.rank:>2}. [{e.method.value}] {e.citation} ({e.chunk_id}) "
            f"lexical_rank={e.lexical_rank} vector_rank={e.vector_rank} "
            f"vector_distance={None if e.vector_distance is None else round(e.vector_distance, 4)} "
            f"fused={None if e.fused_score is None else round(e.fused_score, 5)}"
        )
    return 0


def _eval(args: argparse.Namespace, settings: Settings) -> int:
    choice = EmbeddingChoice(args.embeddings)
    gate = OFFLINE_GATE if choice is EmbeddingChoice.FAKE else LIVE_GATE
    if choice is EmbeddingChoice.GEMINI:
        resolve_gemini_dimension(args.dimension)
    return _run_matrix(
        lambda: _open_single(choice, args.dimension, settings), gate, settings, write=False
    )


def _benchmark(args: argparse.Namespace, settings: Settings) -> int:
    return _run_matrix(
        lambda: open_policy_embedding_providers(settings, dimensions=CANDIDATE_DIMENSIONS),
        LIVE_GATE,
        settings,
        write=args.write,
    )


async def _benchmark_report(
    engine: Engine,
    corpus: PolicyCorpus,
    dataset: EvalDataset,
    dataset_sha: str,
    open_providers: Callable[[], AbstractAsyncContextManager[Sequence[EmbeddingProvider]]],
    gate: QualityGate,
) -> tuple[BenchmarkReport, list[int]]:
    async with open_providers() as providers:
        report = await run_benchmark(engine, corpus, dataset, dataset_sha, providers, gate)
        return report, [p.dimension for p in providers]


def _run_matrix(
    open_providers: Callable[[], AbstractAsyncContextManager[Sequence[EmbeddingProvider]]],
    gate: QualityGate,
    settings: Settings,
    *,
    write: bool,
) -> int:
    corpus = load_corpus()
    dataset, dataset_sha = load_eval_dataset()
    validate_eval_dataset(dataset, corpus)
    engine, description = _engine(PolicyTarget.TEST, settings)
    print(f"Evaluate (rolled back): {description}")
    try:
        report, dimensions = asyncio.run(
            _benchmark_report(engine, corpus, dataset, dataset_sha, open_providers, gate)
        )
    finally:
        engine.dispose()
    print(format_report(report))
    if write and report.selection.decision_required:
        print("Not writing the benchmark artifact: no configuration was selected.")
    elif write:
        write_artifact(
            benchmark_artifact(
                report,
                generated_on=datetime.now(UTC).date(),
                candidate_dimensions=dimensions,
                batch_size=GEMINI_EMBEDDING_BATCH_SIZE,
            ),
            BENCHMARK_PATH,
        )
        print(f"Wrote {BENCHMARK_PATH.relative_to(BENCHMARK_PATH.parents[2]).as_posix()}.")
    if len(dimensions) == 1:
        method = RetrievalMethod.HYBRID if gate is OFFLINE_GATE else RetrievalMethod.VECTOR
        targets = [r for r in report.results if r.method is method]
        return 1 if any(gate_failures(r, gate) for r in targets) else 0
    return 1 if report.selection.decision_required else 0


async def _probe_contract(settings: Settings, model: str) -> ProbeReport:
    async with open_gemini_client(settings) as client:
        return await probe_embedding_contract(client, model, CANDIDATE_DIMENSIONS)


def _probe(settings: Settings) -> int:
    if not settings.embedding_model:
        raise ProviderConfigError("EMBEDDING_MODEL is not set.")
    report = asyncio.run(_probe_contract(settings, settings.embedding_model))
    print(format_probe(report))
    return 0 if report.contract_holds else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "parse":
            return _parse(args)
        settings = get_settings()
        if args.command == "ingest":
            return _ingest(args, settings)
        if args.command == "retrieve":
            return _retrieve(args, settings)
        if args.command == "eval":
            return _eval(args, settings)
        if args.command == "probe":
            return _probe(settings)
        return _benchmark(args, settings)
    except (
        DatabaseConfigError,
        PolicyCorpusError,
        PolicyRetrievalError,
        EmbeddingError,
        ProviderConfigError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        # Driver messages can include the host; report only the failure type.
        print(f"error: database operation failed ({type(exc).__name__}).", file=sys.stderr)
        return 1
