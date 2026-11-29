"""L6: RAG and deterministic-authority spans under a DB-backed orchestrator run.

Spans observe; they never decide. Business refusals (DENY, REQUIRES_APPROVAL, provider
rejection, missing section) stay UNSET; only an indeterminate provider outcome is ERROR.
"""

from __future__ import annotations

import json

import pytest
from phase3_world import CUSTOMER, golden_proposal

from scripted_agent_runtime import Hook, Output, ScriptedAgentRuntime, ToolCall
from span_capture import attrs, finished, is_error, is_unset, named, one, parent_of
from support_ops.agents.contracts import (
    ActionAgentKind,
    ActionAgentResult,
    CustomerIntent,
    OrderAgentResult,
    OrderLookupStatus,
    PolicyAgentResult,
    PolicyEvidenceStatus,
    ResolutionAgentResult,
    ResolutionKind,
    RoutingDecision,
    RunOutcome,
)
from support_ops.agents.definitions import OrchestrationLimits
from support_ops.agents.orchestrator import CustomerOperationOrchestrator, CustomerOperationRequest
from support_ops.domain.actions import ProposedAction
from support_ops.observability.tracing import capture_spans
from support_ops.providers.fakes import FakeMode
from support_ops.rag.contracts import PolicyQuery, RetrievalMethod
from support_ops.rag.errors import PolicySectionNotFoundError
from support_ops.services.clock import FixedClock
from support_ops.synthetic.dataset import PreparedDataset
from support_ops.tools.spec import AgentName


def _orchestrator(runtime, registry, tool_services, clock: FixedClock):
    return CustomerOperationOrchestrator(
        runtime=runtime,
        registry=registry,
        services=tool_services,
        clock=clock,
        limits=OrchestrationLimits(),
        agent_model="gemini-test",
    )


def _refund_runtime(
    proposal: ProposedAction, *, section: str, execute: bool
) -> ScriptedAgentRuntime:
    script = {
        AgentName.TRIAGE_AGENT: [
            Output(
                RoutingDecision(
                    intent=CustomerIntent.REFUND,
                    needs_order=True,
                    needs_policy=True,
                    needs_resolution=True,
                    direct_escalation=False,
                    request_reason=proposal.reason,
                )
            )
        ],
        AgentName.ORDER_AGENT: [
            ToolCall("get_order", json.dumps({"order_id": proposal.order_id}), "tool-order"),
            Output(
                OrderAgentResult(
                    status=OrderLookupStatus.RESOLVED,
                    order_id=proposal.order_id,
                    item_ids=tuple(item.order_item_id for item in proposal.items),
                    facts_summary="Order verified.",
                )
            ),
        ],
        AgentName.POLICY_AGENT: [
            ToolCall("search_policy", json.dumps({"query": section}), "tool-policy"),
            Output(
                PolicyAgentResult(
                    status=PolicyEvidenceStatus.SUFFICIENT,
                    section_ids=(section,),
                    evidence_summary="Policy evidence found.",
                )
            ),
        ],
        AgentName.RESOLUTION_AGENT: [
            ToolCall("propose_action", proposal.model_dump_json(), "tool-propose"),
            Output(ResolutionAgentResult(kind=ResolutionKind.PROPOSED, rationale="Proposed.")),
        ],
    }
    if execute:
        script[AgentName.ACTION_AGENT] = [
            Hook(
                callback=lambda request: request.context.invoke_tool(
                    "execute_action",
                    json.dumps({"action_id": request.context.scope.bound_action_id}),
                    provider_tool_call_id="tool-exec",
                )
            ),
            Output(ActionAgentResult(kind=ActionAgentKind.EXECUTED, summary="Executed.")),
        ]
    return ScriptedAgentRuntime(script)


async def _traced_run(runtime, registry, tool_services, clock):
    with capture_spans() as exporter:
        result = await _orchestrator(runtime, registry, tool_services, clock).run(
            CustomerOperationRequest(auth=CUSTOMER, message="Refund my damaged order.")
        )
    return result, exporter


@pytest.mark.asyncio
async def test_executed_refund_nests_rag_and_authority_spans_under_tools(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset
) -> None:
    proposal = golden_proposal(prepared, "damaged-day-008-refund")
    result, exporter = await _traced_run(
        _refund_runtime(proposal, section="DMG-4.2", execute=True), registry, tool_services, clock
    )

    assert result.outcome is RunOutcome.COMPLETED
    assert not [s.name for s in finished(exporter) if is_error(s)]
    search = one(exporter, "rag.policy_search")
    authorize = one(exporter, "authority.authorize")
    execute = one(exporter, "authority.execute")
    provider = one(exporter, "provider.call")
    assert parent_of(exporter, search) is one(exporter, "tool.search_policy")
    assert parent_of(exporter, authorize) is one(exporter, "tool.propose_action")
    assert parent_of(exporter, execute) is one(exporter, "tool.execute_action")
    assert parent_of(exporter, provider) is execute
    for embed in named(exporter, "rag.embed_query"):
        assert parent_of(exporter, embed) is search

    assert attrs(search)["support.rag.result_count"] >= 1
    assert attrs(authorize) == {
        "openinference.span.kind": "CHAIN",
        "support.action.type": "refund",
        "support.authorization.decision": "allow",
        "support.authorization.reason_code": attrs(authorize)["support.authorization.reason_code"],
        "support.authorization.replayed": False,
    }
    assert attrs(execute) == {
        "openinference.span.kind": "CHAIN",
        "support.execution.status": "succeeded",
        "support.action.status": "succeeded",
        "support.execution.replayed": False,
        "support.provider.operation": "payment_refund",
    }
    assert attrs(provider) == {
        "openinference.span.kind": "CHAIN",
        "support.provider.operation": "payment_refund",
        "support.provider.outcome": "committed",
    }


@pytest.mark.asyncio
async def test_requires_approval_and_deny_are_unset_business_outcomes(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset
) -> None:
    approval = golden_proposal(prepared, "amount-boundary-799")
    result, exporter = await _traced_run(
        _refund_runtime(approval, section="RFD-2.2", execute=False), registry, tool_services, clock
    )
    assert result.outcome is RunOutcome.REQUIRES_APPROVAL
    authorize = one(exporter, "authority.authorize")
    assert is_unset(authorize)
    assert attrs(authorize)["support.authorization.decision"] == "requires_approval"
    assert named(exporter, "authority.execute") == []

    denied = golden_proposal(prepared, "damaged-day-031-refund")
    result, exporter = await _traced_run(
        _refund_runtime(denied, section="DMG-4.2", execute=False), registry, tool_services, clock
    )
    assert result.outcome is RunOutcome.DENIED
    authorize = one(exporter, "authority.authorize")
    assert is_unset(authorize)
    assert attrs(authorize)["support.authorization.decision"] == "deny"
    assert is_unset(one(exporter, "customer_operation"))


@pytest.mark.asyncio
async def test_provider_rejection_is_unset_with_closed_diagnostic(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "amount-boundary-049")
    fakes.payment.script(FakeMode.INVALID_REQUEST)
    result, exporter = await _traced_run(
        _refund_runtime(proposal, section="DMG-4.2", execute=True), registry, tool_services, clock
    )

    assert result.outcome is RunOutcome.EXECUTION_FAILED
    provider = one(exporter, "provider.call")
    execute = one(exporter, "authority.execute")
    assert is_unset(provider)
    assert is_unset(execute)
    assert attrs(provider)["support.provider.outcome"] == "rejected_not_committed"
    assert attrs(provider)["support.provider.diagnostic"] == "invalid_request"
    assert attrs(execute)["support.execution.status"] == "failed"


@pytest.mark.asyncio
async def test_indeterminate_provider_outcome_is_error(
    registry, tool_services, clock: FixedClock, prepared: PreparedDataset, fakes
) -> None:
    proposal = golden_proposal(prepared, "amount-boundary-049")
    fakes.payment.script(FakeMode.TIMEOUT_BEFORE_COMMIT)
    _result, exporter = await _traced_run(
        _refund_runtime(proposal, section="DMG-4.2", execute=True), registry, tool_services, clock
    )

    provider = one(exporter, "provider.call")
    execute = one(exporter, "authority.execute")
    assert is_error(provider)
    assert provider.status.description is None
    assert attrs(provider)["error.type"] == "indeterminate"
    assert attrs(provider)["support.provider.outcome"] == "indeterminate"
    assert attrs(provider)["support.provider.diagnostic"] == "timeout"
    assert is_unset(execute)
    assert attrs(execute)["support.execution.status"] == "unknown"


@pytest.mark.asyncio
async def test_retrieval_spans_and_missing_section_is_unset(tool_services) -> None:
    retrieval = tool_services.policy_retrieval
    with capture_spans() as exporter:
        result = await retrieval.retrieve(
            PolicyQuery(text="damaged item refund window", method=RetrievalMethod.HYBRID)
        )
        with pytest.raises(PolicySectionNotFoundError):
            await retrieval.get_section("DMG-99.9")

    search = one(exporter, "rag.policy_search")
    embed = one(exporter, "rag.embed_query")
    lookup = one(exporter, "rag.policy_section_lookup")
    assert parent_of(exporter, embed) is search
    assert attrs(embed)["openinference.span.kind"] == "EMBEDDING"
    assert attrs(embed)["embedding.model_name"] == retrieval._provider.model_id
    assert attrs(search)["support.rag.method"] == "hybrid"
    assert attrs(search)["support.rag.result_count"] == len(result.evidence)
    assert attrs(search)["support.ruleset_version"] == result.evidence[0].ruleset_version
    assert is_unset(lookup)
    assert attrs(lookup)["support.rag.section_found"] is False
    assert attrs(lookup)["support.rag.result_count"] == 0
