"""Stages: how one stage executes.

The shared stage-execution seam for Phase 6 orchestration and the Phase 7 level executor.
Runs agent stages through an ``AgentRuntime`` and the deterministic ESCALATION and
ACTION_STATUS_CHECK stages, applies timeouts and error mapping, and always produces a valid
``StageRecord``.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Final, TypeVar

from sqlalchemy.exc import OperationalError

from support_ops.agents.contracts import (
    RunErrorCode,
    StageName,
    StageRecord,
    StageStatus,
)
from support_ops.agents.definitions import (
    AGENT_STAGES,
    OrchestrationLimits,
    definition_for,
)
from support_ops.agents.rendering import render_stage_input
from support_ops.agents.run_scope import OperationRunScope
from support_ops.agents.runtime import AgentRuntime, StageFailure, StageRequest
from support_ops.domain.enums import ActionStatus, EscalationReasonCode
from support_ops.observability import records as telemetry_records
from support_ops.observability.attributes import Attr, SpanKindLabel, SpanName, agent_span_name
from support_ops.observability.tracing import Span, mark_error, span
from support_ops.observability.tracing import record as record_telemetry
from support_ops.services.clock import Clock
from support_ops.tools.contracts import EscalateToHumanOutput, GetActionStatusOutput
from support_ops.tools.spec import AgentName

T = TypeVar("T")

_DETERMINISTIC_COUNTS: Final = {"model_calls": 0, "tool_calls": 0, "budget_refusals": 0}


@dataclass(frozen=True, slots=True)
class StageOutcome[T]:
    """One finished stage: its record and either a typed output or an error code."""

    record: StageRecord
    output: T | None
    error: RunErrorCode | None


@dataclass(frozen=True, slots=True)
class StageRunner:
    runtime: AgentRuntime
    clock: Clock
    limits: OrchestrationLimits

    async def run_agent(
        self,
        scope: OperationRunScope,
        agent: AgentName,
        payload: dict[str, object],
        expected_type: type[T],
    ) -> StageOutcome[T]:
        stage = AGENT_STAGES[agent]
        with span(
            agent_span_name(stage.value),
            SpanKindLabel.AGENT,
            {Attr.STAGE: stage.value, Attr.AGENT: agent.value},
        ) as stage_span:
            outcome = await self._run_agent(scope, stage, agent, payload, expected_type)
            _observe_stage(stage_span, outcome.record)
            return outcome

    async def _run_agent(
        self,
        scope: OperationRunScope,
        stage: StageName,
        agent: AgentName,
        payload: dict[str, object],
        expected_type: type[T],
    ) -> StageOutcome[T]:
        context = scope.stage_context(
            stage=stage,
            agent=agent,
            stage_tool_budget=self.limits.tool_budget_for(agent),
        )
        started = self.clock.now()
        error: RunErrorCode | None = None
        output: T | None = None
        model_calls = 0
        try:
            async with asyncio.timeout(self.limits.stage_timeout_seconds):
                result = await self.runtime.run_stage(
                    StageRequest(
                        agent=agent,
                        input_text=render_stage_input(payload),
                        max_turns=definition_for(agent).max_turns,
                        context=context,
                    )
                )
            if isinstance(result.output, expected_type):
                output = result.output
                model_calls = result.model_calls
            else:
                error = RunErrorCode.INVALID_AGENT_OUTPUT
        except TimeoutError:
            error = RunErrorCode.MODEL_TIMEOUT
        except StageFailure as exc:
            error = exc.code
            model_calls = exc.model_calls
        except Exception:
            error = RunErrorCode.INTERNAL
        record = self._record(
            stage,
            agent,
            started,
            error,
            model_calls=model_calls,
            tool_calls=context.admitted_calls,
            budget_refusals=context.budget_refusals,
        )
        return StageOutcome(record=record, output=output, error=error)

    async def escalate(
        self, scope: OperationRunScope, reason_code: EscalationReasonCode
    ) -> StageOutcome[EscalateToHumanOutput]:
        """Deterministic escalation without an agent. Records no ToolCallRecord."""
        with span(
            SpanName.ESCALATION, SpanKindLabel.CHAIN, {Attr.STAGE: StageName.ESCALATION.value}
        ) as stage_span:
            outcome = await self._escalate(scope, reason_code)
            _observe_stage(stage_span, outcome.record)
            return outcome

    async def _escalate(
        self, scope: OperationRunScope, reason_code: EscalationReasonCode
    ) -> StageOutcome[EscalateToHumanOutput]:
        started = self.clock.now()
        escalation: EscalateToHumanOutput | None = None
        error: RunErrorCode | None = None
        try:
            result = await asyncio.to_thread(
                scope.services.case_escalation.escalate,
                scope.auth,
                reason_code=reason_code,
                context_case_id=scope.case_id,
                order_id=None,
                action_id=None,
            )
            escalation = EscalateToHumanOutput(
                case_id=result.case_id,
                case_status=result.case_status,
                outcome=result.outcome,
                reason_code=result.reason_code,
            )
            scope.record_escalation(escalation, source=None)
        except OperationalError:
            error = RunErrorCode.DEPENDENCY_UNAVAILABLE
        except Exception:
            error = RunErrorCode.INTERNAL
        record = self._record(StageName.ESCALATION, None, started, error, **_DETERMINISTIC_COUNTS)
        return StageOutcome(record=record, output=escalation, error=error)

    async def check_action_status(
        self, scope: OperationRunScope
    ) -> StageOutcome[GetActionStatusOutput]:
        """Deterministic read of the bound action's persisted status, used when an admitted
        ``execute_action`` produced no captured result. Never retries execution."""
        with span(
            SpanName.ACTION_STATUS_CHECK,
            SpanKindLabel.CHAIN,
            {Attr.STAGE: StageName.ACTION_STATUS_CHECK.value},
        ) as stage_span:
            outcome = await self._check_action_status(scope)
            _observe_stage(stage_span, outcome.record)
            return outcome

    async def _check_action_status(
        self, scope: OperationRunScope
    ) -> StageOutcome[GetActionStatusOutput]:
        started = self.clock.now()
        status: GetActionStatusOutput | None = None
        error: RunErrorCode | None = None
        if scope.bound_action_id is None:
            error = RunErrorCode.INTERNAL
        else:
            try:
                snapshot = await asyncio.to_thread(
                    scope.services.action_status.get_status,
                    scope.auth,
                    scope.bound_action_id,
                )
                status = GetActionStatusOutput(
                    action_id=snapshot.action_id,
                    case_id=snapshot.case_id,
                    order_id=snapshot.order_id,
                    action_type=snapshot.action_type,
                    action_status=snapshot.action_status,
                    authorization_decision=snapshot.authorization_decision,
                    approval_status=snapshot.approval_status,
                    amount=snapshot.amount,
                    shipping_amount=snapshot.shipping_amount,
                    currency=snapshot.currency,
                    failure_code=snapshot.failure_code,
                    reconciliation_required=snapshot.action_status is ActionStatus.UNKNOWN,
                    decided_at=snapshot.decided_at,
                    execution_started_at=snapshot.execution_started_at,
                )
                scope.record_status_check(status)
            except OperationalError:
                error = RunErrorCode.DEPENDENCY_UNAVAILABLE
            except Exception:
                error = RunErrorCode.INTERNAL
        record = self._record(
            StageName.ACTION_STATUS_CHECK, None, started, error, **_DETERMINISTIC_COUNTS
        )
        return StageOutcome(record=record, output=status, error=error)

    def _record(
        self,
        stage: StageName,
        agent: AgentName | None,
        started: datetime,
        error: RunErrorCode | None,
        *,
        model_calls: int,
        tool_calls: int,
        budget_refusals: int,
    ) -> StageRecord:
        completed = self.clock.now()
        return StageRecord(
            stage=stage,
            agent=agent,
            status=StageStatus.FAILED if error is not None else StageStatus.SUCCEEDED,
            error_code=error,
            started_at=started,
            completed_at=completed,
            duration_ms=max(0, int((completed - started).total_seconds() * 1000)),
            model_calls=model_calls,
            tool_calls=tool_calls,
            budget_refusals=budget_refusals,
        )


def _observe_stage(stage_span: Span, stage_record: StageRecord) -> None:
    """Derived view of the authoritative ``StageRecord``; never changes the outcome."""
    record_telemetry(stage_span, lambda: telemetry_records.stage_attributes(stage_record))
    code = stage_record.error_code
    if code is not None and telemetry_records.is_operational_run_error(code):
        mark_error(stage_span, code.value)
