from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from phase3_world import CUSTOMER
from sqlalchemy import Connection

from support_ops.agents.contracts import PolicyAgentResult, StageName
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.openai_sdk_runtime import (
    build_chat_model,
    build_policy_embedding_provider,
)
from support_ops.agents.orchestrator import CustomerOperationOrchestrator, CustomerOperationRequest
from support_ops.agents.rendering import render_stage_input
from support_ops.agents.run_scope import OperationRunScope
from support_ops.agents.runtime import StageRequest
from support_ops.agents.sdk_runtime import OpenAIAgentsRuntime
from support_ops.config import Settings, get_settings
from support_ops.rag.config import SELECTED_EMBEDDING_DIMENSION
from support_ops.rag.corpus import PolicyCorpus, load_corpus
from support_ops.rag.ingestion import ingest_on_connection
from support_ops.rag.service import PolicyRetrievalService, shared_connection
from support_ops.services.clock import FixedClock
from support_ops.services.ids import SequentialIdGenerator
from support_ops.tools.catalog import build_tool_registry, build_tool_services
from support_ops.tools.contracts import RetrievePolicySectionOutput, SearchPolicyOutput
from support_ops.tools.spec import AgentName, SideEffect

pytestmark = [
    pytest.mark.live_llm,
    pytest.mark.skipif(get_settings().gemini_api_key is None, reason="GEMINI_API_KEY is not set"),
]


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    settings = get_settings()
    if not settings.agent_model:
        pytest.fail("Live agent tests require AGENT_MODEL.", pytrace=False)
    if not settings.embedding_model:
        pytest.fail("Live agent tests require EMBEDDING_MODEL.", pytrace=False)
    if SELECTED_EMBEDDING_DIMENSION is None:
        pytest.skip("No selected embedding dimension configured.")
    return settings


@pytest.fixture(scope="module")
def live_corpus() -> PolicyCorpus:
    return load_corpus()


@pytest.fixture
def live_tool_services(
    db: Connection,
    session_factory,
    clock: FixedClock,
    fakes,
    live_settings: Settings,
    live_corpus: PolicyCorpus,
):
    provider = build_policy_embedding_provider(
        live_settings,
        dimension=SELECTED_EMBEDDING_DIMENSION or 768,
    )
    asyncio.run(ingest_on_connection(db, live_corpus, provider))
    retrieval = PolicyRetrievalService(
        shared_connection(db),
        embedding_provider=provider,
        clock=clock,
    )
    return build_tool_services(
        session_factory,
        clock=clock,
        ids=SequentialIdGenerator("LIVE"),
        providers=fakes.as_providers(),
        policy=None,
        policy_retrieval=retrieval,
    )


@pytest.fixture
def live_registry():
    return build_tool_registry()


@pytest.fixture
def live_clock() -> FixedClock:
    return FixedClock(datetime(2026, 11, 1, 12, 0, tzinfo=UTC))


@pytest.mark.asyncio
async def test_live_policy_agent_cites_retrieved_sections_only(
    live_settings: Settings,
    live_registry,
    live_tool_services,
    live_clock: FixedClock,
) -> None:
    runtime = OpenAIAgentsRuntime(
        model=build_chat_model(live_settings),
        registry=live_registry,
    )
    scope = OperationRunScope(
        auth=CUSTOMER,
        trace_id="trace-live-policy-agent",
        services=live_tool_services,
        registry=live_registry,
        clock=live_clock,
        run_tool_budget=12,
    )
    stage_context = scope.stage_context(
        stage=StageName.POLICY,
        agent=AgentName.POLICY_AGENT,
        stage_tool_budget=4,
    )
    stage_input = render_stage_input(
        {
            "customer_message": "What policy section covers damaged item refunds?",
            "routing": {"intent": "policy_question", "request_reason": "damaged_item"},
            "answer_customer": True,
        }
    )
    result = await runtime.run_stage(
        StageRequest(
            agent=AgentName.POLICY_AGENT,
            input_text=stage_input,
            max_turns=6,
            context=stage_context,
        )
    )
    output = result.output
    assert isinstance(output, PolicyAgentResult)
    assert any(
        record.tool_name in {"search_policy", "retrieve_policy_section"}
        for record in scope.records()
    )
    retrieved: set[str] = set()
    for tool_result in scope.stage_results.get(StageName.POLICY, []):
        if tool_result.status.value != "ok" or tool_result.output is None:
            continue
        if isinstance(tool_result.output, SearchPolicyOutput):
            retrieved.update(tool_result.output.section_ids)
        elif isinstance(tool_result.output, RetrievePolicySectionOutput):
            retrieved.add(tool_result.output.section_id)
    assert set(output.section_ids).issubset(retrieved)


@pytest.mark.asyncio
async def test_live_policy_only_orchestrator_run_is_non_mutating(
    live_settings: Settings,
    live_registry,
    live_tool_services,
    live_clock: FixedClock,
) -> None:
    runtime = OpenAIAgentsRuntime(
        model=build_chat_model(live_settings),
        registry=live_registry,
    )
    orchestrator = CustomerOperationOrchestrator(
        runtime=runtime,
        registry=live_registry,
        services=live_tool_services,
        clock=live_clock,
        limits=OrchestrationLimits(),
        agent_model=live_settings.agent_model or "",
    )
    result = await orchestrator.run(
        CustomerOperationRequest(
            auth=CUSTOMER,
            message="What does your policy say about damaged-item refunds?",
        )
    )
    assert result.outcome.value == "completed"
    assert all(
        record.tool_name not in {"propose_action", "execute_action"} for record in result.tool_calls
    )
    assert all(
        record.side_effect is not SideEffect.EXTERNAL_MUTATION for record in result.tool_calls
    )
