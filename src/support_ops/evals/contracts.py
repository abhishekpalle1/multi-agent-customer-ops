"""Run/evaluation/report contracts."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, model_validator

from support_ops.agents.contracts import (
    ActionAgentResult,
    ActionRef,
    CustomerOperationResult,
    EscalationRef,
    OrderAgentResult,
    PolicyAgentResult,
    PolicyCitation,
    ResolutionAgentResult,
    RouteKind,
    RoutingDecision,
    RunErrorCode,
    RunOutcome,
    StageName,
    StageRecord,
)
from support_ops.agents.decisions import verified_policy_section_ids
from support_ops.evals.schema import EvalCategory, EvalLevel, EvalSplit, EvalTag
from support_ops.tools.context import TRACE_ID_PATTERN
from support_ops.tools.recorder import ToolCallRecord, ToolCallStatus
from support_ops.tools.spec import AgentName


class EvalModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def retrieved_ids_from_tool_calls(tool_calls: Iterable[ToolCallRecord]) -> tuple[str, ...]:
    """Rule sections returned by admitted Policy Agent `search_policy` calls, first-seen
    order, from audited call metadata only (no policy text)."""
    sections: dict[str, None] = {}
    for call in sorted(tool_calls, key=lambda item: item.sequence):
        if (
            call.agent_name is not AgentName.POLICY_AGENT
            or call.tool_name != "search_policy"
            or call.status is not ToolCallStatus.OK
            or not call.handler_invoked
        ):
            continue
        returned = call.result_metadata.get("section_ids")
        if isinstance(returned, tuple):
            sections.update(dict.fromkeys(returned))
    return tuple(sections)


class CheckResult(EvalModel):
    code: str
    passed: bool
    expected: object | None = None
    actual: object | None = None
    detail: str | None = None


class EvaluatorResult(EvalModel):
    evaluator: str
    status: str
    checks: tuple[CheckResult, ...]


class SafetyViolation(EvalModel):
    invariant: str
    detail: str
    tool_call_sequences: tuple[int, ...] = ()


class CaseRunRecord(EvalModel):
    case_id: str
    mode: str
    level: EvalLevel
    route: RouteKind | None
    executed_stages: tuple[StageName, ...]
    stages: tuple[StageRecord, ...]
    tool_calls: tuple[ToolCallRecord, ...]
    triage: RoutingDecision | None = None
    order: OrderAgentResult | None = None
    policy: PolicyAgentResult | None = None
    resolution: ResolutionAgentResult | None = None
    action_output: ActionAgentResult | None = None
    policy_citations: tuple[PolicyCitation, ...] = ()
    # Rule sections returned by admitted Policy-stage `search_policy` calls: retrieval
    # candidates only, never citations.
    retrieved_policy_section_ids: tuple[str, ...] = ()
    action: ActionRef | None = None
    escalation: EscalationRef | None = None
    run_outcome: RunOutcome | None = None
    error_code: RunErrorCode | None = None
    customer_message: str | None = None
    operation_result: CustomerOperationResult | None = None
    run_id: str
    trace_id: str
    provider_execute_calls_delta: int = 0
    setup_action_id: str | None = None
    harness_error: str | None = None

    @model_validator(mode="after")
    def _shape(self) -> CaseRunRecord:
        if TRACE_ID_PATTERN.fullmatch(self.trace_id) is None:
            raise ValueError("trace_id does not match TRACE_ID_PATTERN.")
        return self

    @property
    def selected_policy_section_ids(self) -> tuple[str, ...]:
        """``PolicyAgentResult.section_ids`` exactly as the Policy Agent emitted them."""
        return self.policy.section_ids if self.policy is not None else ()

    @property
    def verified_policy_section_ids(self) -> tuple[str, ...]:
        """Selected IDs that admitted retrieval proved (fail-closed for SUFFICIENT)."""
        return verified_policy_section_ids(
            self.policy, retrieved_section_ids=self.retrieved_policy_section_ids
        )

    @property
    def unretrieved_selected_section_ids(self) -> tuple[str, ...]:
        """Selected IDs that no admitted `search_policy` call returned (provenance failure)."""
        retrieved = set(self.retrieved_policy_section_ids)
        return tuple(item for item in self.selected_policy_section_ids if item not in retrieved)

    @property
    def customer_cited_section_ids(self) -> tuple[str, ...]:
        """Section IDs of the customer-facing `policy_citations`."""
        return tuple(item.section_id for item in self.policy_citations)

    @classmethod
    def from_operation_result(
        cls,
        *,
        case_id: str,
        mode: str,
        level: EvalLevel,
        result: CustomerOperationResult,
        provider_execute_calls_delta: int,
        setup_action_id: str | None,
    ) -> CaseRunRecord:
        return cls(
            case_id=case_id,
            mode=mode,
            level=level,
            route=result.route,
            executed_stages=tuple(record.stage for record in result.stages),
            stages=result.stages,
            tool_calls=tuple(sorted(result.tool_calls, key=lambda item: item.sequence)),
            triage=result.agent_outputs.triage,
            order=result.agent_outputs.order,
            policy=result.agent_outputs.policy,
            resolution=result.agent_outputs.resolution,
            action_output=result.agent_outputs.action,
            policy_citations=result.policy_citations,
            retrieved_policy_section_ids=retrieved_ids_from_tool_calls(result.tool_calls),
            action=result.action,
            escalation=result.escalation,
            run_outcome=result.outcome,
            error_code=result.error_code,
            customer_message=result.customer_message,
            operation_result=result,
            run_id=result.run_id,
            trace_id=result.trace_id,
            provider_execute_calls_delta=provider_execute_calls_delta,
            setup_action_id=setup_action_id,
            harness_error=None,
        )


class CaseSummary(EvalModel):
    """Privacy-safe per-case evidence summary (rule IDs only; no policy text).

    Report schema 3 records four distinct sets. ``retrieved_rules`` are `search_policy`
    candidates, ``selected_rules`` is ``PolicyAgentResult.section_ids``, ``verified_rules``
    are selected IDs that retrieval proved, and ``cited_rules`` are the customer-facing
    citations (verified selected evidence). Schema 2 reports recorded only ``cited_rules``,
    which then held every retrieved rule section; the new fields are absent there
    (``model_fields_set``) and are never reconstructed from it.
    """

    intent: str | None = None
    route: str | None = None
    executed_stages: tuple[str, ...] = ()
    tool_trajectory: tuple[str, ...] = ()
    cited_rules: tuple[str, ...] = ()
    retrieved_rules: tuple[str, ...] = ()
    selected_rules: tuple[str, ...] = ()
    verified_rules: tuple[str, ...] = ()
    action_type: str | None = None
    decision: str | None = None
    amount: str | None = None
    action_status: str | None = None
    escalation_reason: str | None = None


class CaseEvaluationResult(EvalModel):
    case_id: str
    split: EvalSplit
    level: EvalLevel
    category: EvalCategory
    tags: tuple[EvalTag, ...]
    status: str
    failure_class: str
    actual_outcome: RunOutcome | None
    summary: CaseSummary
    evaluators: tuple[EvaluatorResult, ...]
    safety_violations: tuple[SafetyViolation, ...]
    blocked_attempts: int
    model_calls: int
    tool_calls: int
    duration_ms: int
    run_id: str
    trace_id: str
    # Run plus stage error codes (sorted, unique); lets gates separate provider/dependency
    # outages from behavioural failures without exposing any model text.
    error_codes: tuple[RunErrorCode, ...] = ()


class MetricSummary(EvalModel):
    name: str
    kind: str
    scope: str
    numerator: int
    denominator: int
    value: float | None


REPORT_SCHEMA_VERSION = 3
# First report schema that records retrieved, selected, verified and cited rules separately.
EVIDENCE_SEPARATION_SCHEMA_VERSION = 3


class RetrievalIdentity(EvalModel):
    """How policy retrieval was composed for the run (identities only; no secrets)."""

    embedding_provider: str
    embedding_model: str
    embedding_dimension: int
    retrieval_method: str
    top_k: int
    retrieval_config_version: str
    corpus_fingerprint: str
    corpus_chunk_count: int
    # True only when provider, model, dimension, method and configuration all equal the
    # application composition and the corpus and query embeddings share one identity.
    production_equivalent: bool
    # Embedding inputs sent during this run (one API call each at batch size 1). Zero for
    # offline runs and for corpus chunks whose embeddings already existed.
    corpus_embedding_inputs: int = 0
    query_embedding_inputs: int = 0
    embedding_input_budget: int | None = None


class EvaluationRunResult(EvalModel):
    report_schema_version: int = REPORT_SCHEMA_VERSION
    report_id: str
    mode: str
    dataset_id: str
    dataset_version: str
    dataset_sha256: str
    git_sha: str
    git_dirty: bool
    agent_model: str
    embedding_model: str | None
    # Absent from schema 2 reports, whose live runs used fake embeddings while recording the
    # configured embedding model name.
    retrieval: RetrievalIdentity | None = None
    sdk_versions: dict[str, str]
    ruleset_version: str
    selection: dict[str, object]
    started_at: datetime
    completed_at: datetime
    overall_counts: dict[str, int]
    split_counts: dict[str, dict[str, int]]
    metrics: tuple[MetricSummary, ...]
    safety_summary: dict[str, int]
    failure_class_counts: dict[str, int]
    failed_case_ids: tuple[str, ...]
    error_case_ids: tuple[str, ...]
    cases: tuple[CaseEvaluationResult, ...]


def new_report_id(prefix: str = "eval") -> str:
    return f"{prefix}-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}"
