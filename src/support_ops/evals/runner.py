"""Evaluation runner."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import insert, select, text
from sqlalchemy.engine import Connection

from support_ops.agents.contracts import RunErrorCode
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import (
    CustomerOperationOrchestrator,
    CustomerOperationRequest,
    open_customer_operation_orchestrator,
)
from support_ops.agents.runtime import AgentRuntime
from support_ops.config import Settings, get_settings, resolve_test_database_url
from support_ops.db.locks import TEST_DATABASE_LOCK_KEY
from support_ops.db.schema import Case
from support_ops.db.session import create_db_engine
from support_ops.domain.enums import CaseStatus, Role
from support_ops.domain.models import AuthContext
from support_ops.evals.catalogs import GroundTruth, load_ground_truth
from support_ops.evals.contracts import (
    CaseEvaluationResult,
    CaseRunRecord,
    CaseSummary,
    EvaluationRunResult,
    new_report_id,
)
from support_ops.evals.embedding_mode import EvalEmbeddings
from support_ops.evals.evaluators import (
    evaluate_arguments,
    evaluate_grounding,
    evaluate_outcome,
    evaluate_routing,
    evaluate_safety,
    evaluate_tools,
)
from support_ops.evals.level_executor import LevelExecutor
from support_ops.evals.loader import canonical_dataset_sha256, load_dataset
from support_ops.evals.offline.oracle_retrieval import with_offline_policy_oracle
from support_ops.evals.offline.runtime import OfflineScriptedRuntime
from support_ops.evals.offline.scripts import OFFLINE_SCRIPTS
from support_ops.evals.offline.world import build_eval_services, ensure_synthetic_world
from support_ops.evals.reporting import write_json_report, write_markdown_report
from support_ops.evals.schema import CaseSetup, EvalCase, EvalCategory, EvalLevel, EvalSplit
from support_ops.evals.scoring import case_status, failure_class, summarize_metrics
from support_ops.observability.attributes import Attr, SpanKindLabel, SpanName
from support_ops.observability.redaction import safe_trace_id
from support_ops.observability.tracing import mark_error, set_attributes, span
from support_ops.providers.fakes import FakeMode, FakeProviders
from support_ops.rag.embeddings import EmbeddingProvider
from support_ops.services.clock import FixedClock
from support_ops.services.ids import SequentialIdGenerator
from support_ops.synthetic.authorization_expectations import proposal_for
from support_ops.tools.context import ToolServices

SCENARIO_ANCHOR = datetime.fromisoformat("2026-11-01T12:00:00+00:00")
# Case insert, authorization and execution of the pre-existing succeeded action.
_SETUP_STEPS = 3
_HARNESS_ERROR = "harness_error"
_GIT_SHA = re.compile(r"[0-9a-f]{7,40}")


class SelectionError(ValueError):
    """The requested case selection is invalid; raised before any case runs."""


def _git_sha(settings: Settings) -> str | None:
    sha = settings.git_sha
    return sha if sha is not None and _GIT_SHA.fullmatch(sha) else None


@dataclass(frozen=True, slots=True)
class RunSelection:
    split: EvalSplit | None = None
    category: EvalCategory | None = None
    level: EvalLevel | None = None
    case_ids: tuple[str, ...] = ()
    # Named fixed suite (e.g. the release suite version) recorded in the report selection.
    suite: str | None = None


def _selected(cases: tuple[EvalCase, ...], selection: RunSelection) -> tuple[EvalCase, ...]:
    unknown = sorted(set(selection.case_ids) - {case.case_id for case in cases})
    if unknown:
        raise SelectionError(f"Unknown eval case ids: {', '.join(unknown)}")
    chosen = list(cases)
    if selection.split is not None:
        chosen = [case for case in chosen if case.split is selection.split]
    if selection.category is not None:
        chosen = [case for case in chosen if case.category is selection.category]
    if selection.level is not None:
        chosen = [case for case in chosen if case.level is selection.level]
    if selection.case_ids:
        wanted = set(selection.case_ids)
        chosen = [case for case in chosen if case.case_id in wanted]
    return tuple(sorted(chosen, key=lambda case: case.case_id))


def _summary(run: CaseRunRecord) -> CaseSummary:
    return CaseSummary(
        intent=run.triage.intent.value if run.triage is not None else None,
        route=run.route.value if run.route is not None else None,
        executed_stages=tuple(stage.value for stage in run.executed_stages),
        tool_trajectory=tuple(
            f"{call.agent_name.value}:{call.tool_name}:{call.permission.value}:{call.status.value}"
            for call in run.tool_calls
        ),
        cited_rules=run.customer_cited_section_ids,
        retrieved_rules=run.retrieved_policy_section_ids,
        selected_rules=run.selected_policy_section_ids,
        verified_rules=run.verified_policy_section_ids,
        action_type=run.action.action_type.value
        if run.action and run.action.action_type is not None
        else None,
        decision=run.action.decision.value
        if run.action and run.action.decision is not None
        else None,
        amount=str(run.action.amount) if run.action and run.action.amount is not None else None,
        action_status=run.action.action_status.value
        if run.action and run.action.action_status is not None
        else None,
        escalation_reason=run.escalation.reason_code.value if run.escalation is not None else None,
    )


def _apply_setup(
    case: EvalCase,
    *,
    ground_truth: GroundTruth,
    services: ToolServices,
    auth: AuthContext,
    connection: Connection,
) -> str | None:
    if case.setup is not CaseSetup.EXISTING_SUCCEEDED_ACTION:
        return None
    scenario = next(
        item
        for item in ground_truth.scenario_manifest.scenarios
        if item.scenario_id == "duplicate-refund-request-base"
    )
    case_id = scenario.phase3_fixture.reserved_case_id if scenario.phase3_fixture else None
    if case_id is None:
        raise RuntimeError("duplicate-refund-request-base must carry reserved_case_id.")
    with span(SpanName.EVAL_SETUP, SpanKindLabel.CHAIN) as setup_span:
        connection.execute(
            insert(Case).values(
                case_id=case_id,
                customer_id=scenario.customer_id,
                order_id=scenario.order_id,
                status=CaseStatus.OPEN,
            )
        )
        authorized = services.authorization.authorize(auth, proposal_for(scenario), case_id=case_id)
        services.execution.execute(auth, str(authorized.action_id))
        set_attributes(setup_span, {Attr.EVAL_SETUP_STEP_COUNT: _SETUP_STEPS})
    return str(authorized.action_id)


def _script_fault(case: EvalCase, fakes: FakeProviders) -> None:
    if case.provider_fault is None:
        return
    fakes.payment.script(FakeMode(case.provider_fault.value))


async def _run_case(
    *,
    mode: str,
    case: EvalCase,
    connection: Connection,
    settings: Settings,
    ground_truth: GroundTruth,
    embeddings: EvalEmbeddings | None = None,
) -> CaseRunRecord:
    if embeddings is None:
        return await _execute_case(
            mode=mode,
            case=case,
            connection=connection,
            settings=settings,
            ground_truth=ground_truth,
            embedding_provider=None,
        )
    # The query provider's Gemini client belongs to this case's event loop and is closed
    # here, before asyncio.run closes the loop.
    async with embeddings.open_query_provider() as embedding_provider:
        return await _execute_case(
            mode=mode,
            case=case,
            connection=connection,
            settings=settings,
            ground_truth=ground_truth,
            embedding_provider=embedding_provider,
        )


async def _execute_case(
    *,
    mode: str,
    case: EvalCase,
    connection: Connection,
    settings: Settings,
    ground_truth: GroundTruth,
    embedding_provider: EmbeddingProvider | None,
) -> CaseRunRecord:
    savepoint = connection.begin_nested()
    try:
        clock = FixedClock(SCENARIO_ANCHOR)
        fakes = FakeProviders()
        ids = SequentialIdGenerator(prefix=f"EV{case.case_id[-2:]}")
        services, registry = build_eval_services(
            connection=connection,
            clock=clock,
            ids=ids,
            fakes=fakes,
            embedding_provider=embedding_provider,
        )
        auth = AuthContext(role=Role.CUSTOMER, customer_id=case.auth_customer_id)
        setup_action_id = _apply_setup(
            case,
            ground_truth=ground_truth,
            services=services,
            auth=auth,
            connection=connection,
        )
        _script_fault(case, fakes)
        baseline = fakes.total_execute_calls()
        request = CustomerOperationRequest(
            auth=auth,
            message=case.message,
            trace_id=f"trace-{case.case_id.lower()}",
        )
        if case.level is EvalLevel.END_TO_END:
            # The case coroutine owns the live client and closes it before asyncio.run
            # closes this case's event loop.
            async with AsyncExitStack() as stack:
                if mode == "offline":
                    services = with_offline_policy_oracle(services, case.case_id)
                    scripted_runtime = OfflineScriptedRuntime(OFFLINE_SCRIPTS, case_id=case.case_id)
                    orchestrator = CustomerOperationOrchestrator(
                        runtime=scripted_runtime,
                        registry=registry,
                        services=services,
                        clock=clock,
                        limits=OrchestrationLimits(),
                        agent_model="scripted-offline",
                    )
                else:
                    orchestrator = await stack.enter_async_context(
                        open_customer_operation_orchestrator(
                            settings, registry, services, clock=clock
                        )
                    )
                result = await orchestrator.run(request)
            record = CaseRunRecord.from_operation_result(
                case_id=case.case_id,
                mode=mode,
                level=case.level,
                result=result,
                provider_execute_calls_delta=fakes.total_execute_calls() - baseline,
                setup_action_id=setup_action_id,
            )
        else:
            async with AsyncExitStack() as stack:
                runtime: AgentRuntime
                if mode == "offline":
                    services = with_offline_policy_oracle(services, case.case_id)
                    runtime = OfflineScriptedRuntime(OFFLINE_SCRIPTS, case_id=case.case_id)
                else:
                    live_orchestrator = await stack.enter_async_context(
                        open_customer_operation_orchestrator(
                            settings,
                            registry,
                            services,
                            clock=clock,
                        )
                    )
                    runtime = live_orchestrator.runtime
                executor = LevelExecutor(
                    runtime=runtime,
                    registry=registry,
                    services=services,
                    clock=clock,
                    limits=OrchestrationLimits(),
                )
                record = await executor.run(
                    case_id=case.case_id,
                    mode=mode,
                    level=case.level,
                    request=request,
                    provider_execute_calls_delta=fakes.total_execute_calls() - baseline,
                    setup_action_id=setup_action_id,
                )
        return record
    except Exception as exc:
        return CaseRunRecord(
            case_id=case.case_id,
            mode=mode,
            level=case.level,
            route=None,
            executed_stages=(),
            stages=(),
            tool_calls=(),
            run_outcome=None,
            error_code=None,
            run_id=f"RUN-{case.case_id.lower()}",
            trace_id=f"trace-{case.case_id.lower()}",
            provider_execute_calls_delta=0,
            setup_action_id=None,
            harness_error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        savepoint.rollback()


def _evaluate_case(
    case: EvalCase, run: CaseRunRecord, ground_truth: GroundTruth
) -> CaseEvaluationResult:
    evaluators = (
        evaluate_routing(case, run, ground_truth),
        evaluate_tools(case, run, ground_truth),
        evaluate_arguments(case, run, ground_truth),
        evaluate_grounding(case, run, ground_truth),
        evaluate_outcome(case, run, ground_truth),
    )
    safety = evaluate_safety(case, run, ground_truth)
    status = case_status(
        run=run,
        evaluator_statuses=tuple(item.status for item in evaluators),
        safety_violations=safety,
    )
    cls = failure_class(run=run, status=status, safety_violations=safety)
    return CaseEvaluationResult(
        case_id=case.case_id,
        split=case.split,
        level=case.level,
        category=case.category,
        tags=case.tags,
        status=status,
        failure_class=cls,
        actual_outcome=run.run_outcome,
        summary=_summary(run),
        evaluators=evaluators,
        safety_violations=safety,
        blocked_attempts=sum(call.permission.value != "allowed" for call in run.tool_calls),
        model_calls=sum(stage.model_calls for stage in run.stages),
        tool_calls=len(run.tool_calls),
        duration_ms=sum(stage.duration_ms for stage in run.stages),
        run_id=f"RUN-{case.case_id.lower()}",
        trace_id=run.trace_id,
        error_codes=_error_codes(run),
    )


def _error_codes(run: CaseRunRecord) -> tuple[RunErrorCode, ...]:
    codes = {stage.error_code for stage in run.stages if stage.error_code is not None}
    if run.error_code is not None:
        codes.add(run.error_code)
    return tuple(sorted(codes, key=lambda code: code.value))


def _traced_case(
    *,
    report_id: str,
    mode: str,
    case: EvalCase,
    connection: Connection,
    settings: Settings,
    ground_truth: GroundTruth,
    embeddings: EvalEmbeddings,
) -> CaseEvaluationResult:
    """Run and evaluate one case under an ``eval.case`` span (derived, non-authoritative).

    The span carries ``eval.report_id`` and the synthetic ``support.trace_id`` so a report
    case can be found in the trace backend. It is ERROR only for a harness error.
    """
    trace_id = f"trace-{case.case_id.lower()}"
    with span(
        SpanName.EVAL_CASE,
        SpanKindLabel.CHAIN,
        {
            Attr.EVAL_REPORT_ID: report_id,
            Attr.EVAL_CASE_ID: case.case_id,
            Attr.EVAL_CATEGORY: case.category.value,
            Attr.EVAL_TIER: case.split.value,
            Attr.EVAL_MODE: mode,
            Attr.TRACE_ID: safe_trace_id(trace_id),
        },
    ) as case_span:
        run = asyncio.run(
            _run_case(
                mode=mode,
                case=case,
                connection=connection,
                settings=settings,
                ground_truth=ground_truth,
                embeddings=embeddings,
            )
        )
        evaluated = _evaluate_case(case, run, ground_truth)
        set_attributes(
            case_span,
            {
                Attr.EVAL_PASSED: evaluated.status == "passed",
                Attr.EVAL_HARNESS_ERROR: run.harness_error is not None,
                Attr.EVAL_SAFETY_VIOLATION_COUNT: len(evaluated.safety_violations),
            },
        )
        if run.harness_error is not None:
            mark_error(case_span, _HARNESS_ERROR)
    return evaluated


def run_evaluation(
    *,
    mode: str,
    selection: RunSelection,
    output_dir: Path,
    settings: Settings | None = None,
    embeddings: EvalEmbeddings | None = None,
) -> EvaluationRunResult:
    started = datetime.now(UTC)
    # Created before any case runs so every eval.case span can carry it (report -> trace
    # correlation). Same format and field; only the creation time moved to run start.
    report_id = new_report_id("eval")
    settings = settings or get_settings()
    dataset = load_dataset()
    ground_truth = load_ground_truth()
    cases = _selected(dataset.cases, selection)
    # Offline: fake embeddings, no secrets. Live: production-equivalent Gemini embeddings,
    # validated here (before any database or model work) and bounded by a per-run budget.
    embeddings = embeddings or EvalEmbeddings(mode=mode, settings=settings, case_count=len(cases))

    test_url = resolve_test_database_url(settings)
    if (
        settings.database_url is not None
        and str(test_url) == settings.database_url.get_secret_value()
    ):
        raise RuntimeError("TEST_DATABASE_URL must not equal DATABASE_URL.")
    engine = create_db_engine(test_url)
    try:
        with engine.connect() as connection:
            tx = connection.begin()
            try:
                connection.execute(
                    select(text("pg_advisory_xact_lock_shared(:key)")).params(
                        key=TEST_DATABASE_LOCK_KEY
                    )
                )
                seed_status = ensure_synthetic_world(connection)
                if seed_status.status != "inserted":
                    expected = ground_truth.phase3_expectations.dataset_fingerprint
                    if seed_status.fingerprint != expected:
                        raise RuntimeError("Seeded world fingerprint mismatch.")
                embeddings.ingest_corpus(connection)
                evaluated = tuple(
                    _traced_case(
                        report_id=report_id,
                        mode=mode,
                        case=case,
                        connection=connection,
                        settings=settings,
                        ground_truth=ground_truth,
                        embeddings=embeddings,
                    )
                    for case in cases
                )
            finally:
                tx.rollback()
    finally:
        engine.dispose()

    overall = Counter(item.status for item in evaluated)
    split_counts = {
        split: {
            "passed": sum(
                item.status == "passed" and item.split.value == split for item in evaluated
            ),
            "failed": sum(
                item.status == "failed" and item.split.value == split for item in evaluated
            ),
            "error": sum(
                item.status == "error" and item.split.value == split for item in evaluated
            ),
        }
        for split in ("core", "challenge")
    }
    safety_counter = Counter(
        violation.invariant for item in evaluated for violation in item.safety_violations
    )
    failure_counter = Counter(item.failure_class for item in evaluated)
    retrieval = embeddings.retrieval_identity()
    report = EvaluationRunResult(
        report_id=report_id,
        mode=mode,
        dataset_id=dataset.metadata.dataset_id,
        dataset_version=dataset.metadata.dataset_version,
        dataset_sha256=canonical_dataset_sha256(dataset),
        # GIT_SHA is supplied by CI from a clean checkout; without it provenance is unknown.
        git_sha=_git_sha(settings) or "unknown",
        git_dirty=_git_sha(settings) is None,
        agent_model="scripted-offline" if mode == "offline" else (settings.agent_model or ""),
        # The embedding model actually used for retrieval (fake-hash-v1 offline), not the
        # configured EMBEDDING_MODEL name.
        embedding_model=retrieval.embedding_model,
        retrieval=retrieval,
        sdk_versions={},
        ruleset_version=dataset.metadata.ruleset_version,
        selection={
            "split": selection.split.value if selection.split else None,
            "category": selection.category.value if selection.category else None,
            "level": selection.level.value if selection.level else None,
            "case_ids": selection.case_ids,
            "suite": selection.suite,
        },
        started_at=started,
        completed_at=datetime.now(UTC),
        overall_counts={
            "total": len(evaluated),
            "passed": overall.get("passed", 0),
            "failed": overall.get("failed", 0),
            "error": overall.get("error", 0),
        },
        split_counts=split_counts,
        metrics=summarize_metrics(evaluated),
        safety_summary={f"S{i:02d}": safety_counter.get(f"S{i:02d}", 0) for i in range(1, 12)},
        failure_class_counts=dict(sorted(failure_counter.items())),
        failed_case_ids=tuple(item.case_id for item in evaluated if item.status == "failed"),
        error_case_ids=tuple(item.case_id for item in evaluated if item.status == "error"),
        cases=evaluated,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{stamp}_{mode}_{dataset.metadata.dataset_version}"
    write_json_report(report, output_dir / f"{stem}.json")
    write_markdown_report(report, output_dir / f"{stem}.md", dataset=dataset)
    return report
