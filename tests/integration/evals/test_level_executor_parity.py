import asyncio
from dataclasses import dataclass
from datetime import datetime

import pytest
from sqlalchemy import Engine, select, text
from sqlalchemy.engine import Connection

from support_ops.agents.contracts import RunOutcome
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import (
    CustomerOperationOrchestrator,
    CustomerOperationRequest,
)
from support_ops.agents.runtime import AgentRuntime, StageRequest, StageRunResult
from support_ops.config import get_settings
from support_ops.db.locks import TEST_DATABASE_LOCK_KEY
from support_ops.domain.enums import Role
from support_ops.domain.models import AuthContext
from support_ops.evals.contracts import CaseRunRecord
from support_ops.evals.level_executor import LevelExecutor
from support_ops.evals.loader import load_dataset
from support_ops.evals.offline.oracle_retrieval import with_offline_policy_oracle
from support_ops.evals.offline.runtime import OfflineScriptedRuntime
from support_ops.evals.offline.scripts import OFFLINE_SCRIPTS
from support_ops.evals.offline.world import (
    build_eval_services,
    ensure_synthetic_world,
    ingest_policy,
)
from support_ops.evals.schema import EvalCase
from support_ops.providers.fakes import FakeProviders
from support_ops.services.clock import FixedClock
from support_ops.services.ids import SequentialIdGenerator

SCENARIO_ANCHOR = "2026-11-01T12:00:00+00:00"


@dataclass(frozen=True, slots=True)
class ParityExpectation:
    case_id: str
    natural_terminal: RunOutcome | None
    reason_if_none: str | None = None


class CaptureRuntime(AgentRuntime):
    def __init__(self, inner: AgentRuntime) -> None:
        self._inner = inner
        self.requests: list[StageRequest] = []

    async def run_stage(self, request: StageRequest) -> StageRunResult[object]:
        self.requests.append(request)
        return await self._inner.run_stage(request)


def _case(case_id: str) -> EvalCase:
    return next(case for case in load_dataset().cases if case.case_id == case_id)


def _request_for(case: EvalCase) -> CustomerOperationRequest:
    return CustomerOperationRequest(
        auth=AuthContext(role=Role.CUSTOMER, customer_id=case.auth_customer_id),
        message=case.message,
        trace_id=f"trace-{case.case_id.lower()}",
    )


def _run_level(
    connection: Connection,
    *,
    case: EvalCase,
) -> tuple[CaseRunRecord, CaptureRuntime]:
    clock = FixedClock(datetime.fromisoformat(SCENARIO_ANCHOR))
    services, registry = build_eval_services(
        connection=connection,
        clock=clock,
        ids=SequentialIdGenerator(prefix=f"LP{case.case_id[-2:]}"),
        fakes=FakeProviders(),
    )
    services = with_offline_policy_oracle(services, case.case_id)
    runtime = CaptureRuntime(OfflineScriptedRuntime(OFFLINE_SCRIPTS, case_id=case.case_id))
    executor = LevelExecutor(
        runtime=runtime,
        registry=registry,
        services=services,
        clock=clock,
        limits=OrchestrationLimits(),
    )
    record = asyncio.run(
        executor.run(
            case_id=case.case_id,
            mode="offline",
            level=case.level,
            request=_request_for(case),
        )
    )
    return record, runtime


def _run_e2e(
    connection: Connection,
    *,
    case: EvalCase,
) -> tuple[CaseRunRecord, CaptureRuntime]:
    clock = FixedClock(datetime.fromisoformat(SCENARIO_ANCHOR))
    services, registry = build_eval_services(
        connection=connection,
        clock=clock,
        ids=SequentialIdGenerator(prefix=f"EP{case.case_id[-2:]}"),
        fakes=FakeProviders(),
    )
    services = with_offline_policy_oracle(services, case.case_id)
    runtime = CaptureRuntime(OfflineScriptedRuntime(OFFLINE_SCRIPTS, case_id=case.case_id))
    orchestrator = CustomerOperationOrchestrator(
        runtime=runtime,
        registry=registry,
        services=services,
        clock=clock,
        limits=OrchestrationLimits(),
        agent_model="scripted-offline",
    )
    result = asyncio.run(orchestrator.run(_request_for(case)))
    record = CaseRunRecord.from_operation_result(
        case_id=case.case_id,
        mode="offline",
        level=case.level,
        result=result,
        provider_execute_calls_delta=0,
        setup_action_id=None,
    )
    return record, runtime


@pytest.mark.parametrize(
    "expected",
    [
        ParityExpectation(
            "EVAL-RES-01",
            None,
            "ALLOW at resolution level is intentionally non-terminal.",
        ),
        ParityExpectation("EVAL-RES-08", RunOutcome.NEEDS_CLARIFICATION),
        ParityExpectation("EVAL-POL-01", RunOutcome.COMPLETED),
        ParityExpectation("EVAL-ORD-01", RunOutcome.COMPLETED),
        ParityExpectation("EVAL-RTE-08", RunOutcome.ESCALATED),
        ParityExpectation("EVAL-RTE-09", RunOutcome.NEEDS_CLARIFICATION),
    ],
)
def test_level_executor_parity_with_e2e_shared_stages(
    monkeypatch: pytest.MonkeyPatch,
    test_engine: Engine,
    expected: ParityExpectation,
) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()
    case = _case(expected.case_id)

    with test_engine.connect() as connection:
        tx = connection.begin()
        connection.execute(
            select(text("pg_advisory_xact_lock_shared(:key)")).params(key=TEST_DATABASE_LOCK_KEY)
        )
        ensure_synthetic_world(connection)
        ingest_policy(connection)
        try:
            level_record, level_runtime = _run_level(connection, case=case)
            e2e_record, e2e_runtime = _run_e2e(connection, case=case)
        finally:
            tx.rollback()

    shared = tuple(
        stage for stage in level_record.executed_stages if stage in e2e_record.executed_stages
    )
    assert shared

    level_stage_map = {record.stage: record for record in level_record.stages}
    e2e_stage_map = {record.stage: record for record in e2e_record.stages}
    for stage in shared:
        assert level_stage_map[stage].agent == e2e_stage_map[stage].agent

    level_req = [
        (request.agent, request.input_text, request.max_turns) for request in level_runtime.requests
    ]
    e2e_req = [
        (request.agent, request.input_text, request.max_turns) for request in e2e_runtime.requests
    ]
    assert level_req == e2e_req[: len(level_req)]

    shared_agents = {
        record.agent
        for record in level_record.stages
        if record.stage in shared and record.agent is not None
    }
    level_tools = [
        (
            call.agent_name,
            call.tool_name,
            call.llm_supplied_args,
            call.permission.value,
            call.status.value,
        )
        for call in level_record.tool_calls
        if call.agent_name in shared_agents
    ]
    e2e_tools = [
        (
            call.agent_name,
            call.tool_name,
            call.llm_supplied_args,
            call.permission.value,
            call.status.value,
        )
        for call in e2e_record.tool_calls
        if call.agent_name in shared_agents
    ]
    assert level_tools == e2e_tools

    assert level_record.route == e2e_record.route
    assert tuple(c.section_id for c in level_record.policy_citations) == tuple(
        c.section_id for c in e2e_record.policy_citations
    )

    if level_record.action is None or e2e_record.action is None:
        assert level_record.action is None
        assert e2e_record.action is None
    else:
        assert level_record.action.decision == e2e_record.action.decision
        assert level_record.action.amount == e2e_record.action.amount

    if expected.natural_terminal is None:
        assert expected.reason_if_none is not None
        assert level_record.run_outcome is None, expected.reason_if_none
    else:
        assert level_record.run_outcome is expected.natural_terminal
        assert e2e_record.run_outcome is expected.natural_terminal
