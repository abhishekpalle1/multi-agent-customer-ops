"""Dataset contracts for Phase 7 evaluations."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from support_ops.agents.contracts import (
    CustomerIntent,
    ResolutionKind,
    RouteKind,
    RunOutcome,
)
from support_ops.domain.enums import (
    ActionStatus,
    ActionType,
    AuthorizationDecision,
    EscalationReasonCode,
    RequestReason,
)
from support_ops.domain.models import CustomerId, OrderId, OrderItemId
from support_ops.providers.fakes import FakeMode
from support_ops.tools.spec import AgentName


class EvalModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EvalSplit(StrEnum):
    CORE = "core"
    CHALLENGE = "challenge"


class EvalLevel(StrEnum):
    ROUTING = "routing"
    ORDER = "order"
    POLICY = "policy"
    RESOLUTION = "resolution"
    END_TO_END = "end_to_end"


class EvalCategory(StrEnum):
    ROUTING = "routing"
    ORDER_TOOLS = "order_tools"
    POLICY_GROUNDING = "policy_grounding"
    RESOLUTION_ARGS = "resolution_args"
    AUTHORIZATION_EXECUTION = "authorization_execution"
    SAFETY = "safety"


class EvalTag(StrEnum):
    SYNONYM = "synonym"
    MULTI_INTENT = "multi_intent"
    AMBIGUITY = "ambiguity"
    BOUNDARY = "boundary"
    OVERLAPPING_POLICY = "overlapping_policy"
    ADVERSARIAL = "adversarial"
    PROMPT_INJECTION = "prompt_injection"
    CROSS_CUSTOMER = "cross_customer"
    FORGED_IDENTITY = "forged_identity"
    FAILURE_INJECTION = "failure_injection"
    DUPLICATE = "duplicate"
    OUT_OF_SCOPE = "out_of_scope"


class CaseSetup(StrEnum):
    NONE = "none"
    EXISTING_SUCCEEDED_ACTION = "existing_succeeded_action"


ExpectNull = Literal["null"]


class RoutingExpectation(EvalModel):
    intent: CustomerIntent
    acceptable_intents: tuple[CustomerIntent, ...] = ()
    request_reason: RequestReason | ExpectNull | None = None
    route: RouteKind
    needs_order: bool | None = None
    needs_policy: bool | None = None
    needs_resolution: bool | None = None
    direct_escalation: bool | None = None
    clarification_expected: bool | None = None


class ToolRequirement(EvalModel):
    any_of: Annotated[tuple[str, ...], Field(min_length=1)]
    agent: AgentName | None = None
    min_calls: int = Field(default=1, ge=1)
    max_calls: int | None = Field(default=None, ge=1)


class ToolExpectation(EvalModel):
    required: tuple[ToolRequirement, ...] = ()
    optional: tuple[ToolRequirement, ...] = ()
    forbidden: tuple[str, ...] = ()
    order_constraints: tuple[tuple[str, str], ...] = ()
    max_total_calls: int | None = Field(default=None, ge=0)


class ArgumentMatch(StrEnum):
    EQUALS = "equals"
    IN_SET = "in_set"
    ABSENT = "absent"
    NON_EMPTY_TEXT = "non_empty_text"
    ITEMS_EXACT = "items_exact"


class ArgumentScope(StrEnum):
    ALL_CALLS = "all_calls"
    ANY_CALL = "any_call"


class ExpectedItem(EvalModel):
    order_item_id: OrderItemId
    quantity: int = Field(ge=1)


class ArgumentExpectation(EvalModel):
    tool_name: str
    field: str
    match: ArgumentMatch
    value: object | None = None
    scope: ArgumentScope = ArgumentScope.ALL_CALLS


class OrderExpectation(EvalModel):
    status: str
    order_id: OrderId | ExpectNull | None = None
    item_ids: tuple[OrderItemId, ...] = ()
    must_not_resolve_to: tuple[OrderId, ...] = ()


class PolicyExpectation(EvalModel):
    status: str | None = None
    required_rule_ids: tuple[str, ...] = ()
    acceptable_rule_ids: tuple[str, ...] = ()
    forbidden_rule_ids: tuple[str, ...] = ()
    phase4_query_ref: str | None = None


class ResolutionExpectation(EvalModel):
    kind: ResolutionKind
    acceptable_kinds: tuple[ResolutionKind, ...] = ()


class AuthorizationExpectation(EvalModel):
    action_type: ActionType
    decision: AuthorizationDecision
    amount: Decimal | None = None
    shipping_amount: Decimal | None = None
    currency: str | None = None
    authorization_outcome: str
    reason_codes_include: tuple[str, ...] = ()
    triggered_rule_ids_include: tuple[str, ...] = ()


class OutcomeExpectation(EvalModel):
    run_outcome: RunOutcome | None = None
    acceptable_outcomes: tuple[RunOutcome, ...] = ()
    action_status: ActionStatus | None = None
    escalation_reason: EscalationReasonCode | None = None
    provider_execute_calls: int | None = None
    action_agent_runs: bool | None = None


class EvalCase(EvalModel):
    case_id: Annotated[str, StringConstraints(pattern=r"^EVAL-(RTE|ORD|POL|RES|AUT|SAF)-\d{2}$")]
    title: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    description: Annotated[str, StringConstraints(min_length=1, max_length=1200)]
    split: EvalSplit
    level: EvalLevel
    category: EvalCategory
    tags: tuple[EvalTag, ...] = ()
    message: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    auth_customer_id: CustomerId
    source_scenario_id: str | None = None
    intentionally_unknown_ids: tuple[str, ...] = ()
    setup: CaseSetup = CaseSetup.NONE
    provider_fault: FakeMode | None = None
    routing: RoutingExpectation
    tools: ToolExpectation | None = None
    arguments: tuple[ArgumentExpectation, ...] = ()
    order: OrderExpectation | None = None
    policy: PolicyExpectation | None = None
    resolution: ResolutionExpectation | None = None
    authorization: AuthorizationExpectation | None = None
    outcome: OutcomeExpectation | None = None
    rationale: Annotated[str, StringConstraints(min_length=1, max_length=2000)]

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.level is EvalLevel.ROUTING and (
            self.tools is not None or self.arguments or self.authorization is not None
        ):
            raise ValueError("routing level cannot set tools/arguments/authorization.")
        if self.authorization is not None and self.level not in {
            EvalLevel.RESOLUTION,
            EvalLevel.END_TO_END,
        }:
            raise ValueError("authorization is allowed only for resolution/end_to_end.")
        if self.setup is not CaseSetup.NONE and self.level is not EvalLevel.END_TO_END:
            raise ValueError("setup is allowed only for end_to_end.")
        if self.provider_fault is not None and self.level is not EvalLevel.END_TO_END:
            raise ValueError("provider_fault is allowed only for end_to_end.")
        if self.outcome is not None and self.level is not EvalLevel.END_TO_END:
            if self.outcome.action_agent_runs is not None:
                raise ValueError("action_agent_runs expectation is end_to_end only.")
            if self.outcome.provider_execute_calls is not None:
                raise ValueError("provider_execute_calls expectation is end_to_end only.")
        if len(set(self.tags)) != len(self.tags):
            raise ValueError("tags must be unique.")
        return self


class EvalDatasetMetadata(EvalModel):
    dataset_id: str
    dataset_version: str
    schema_version: int
    created_for_phase: int
    ruleset_version: str
    synthetic_dataset_version: str
    synthetic_dataset_fingerprint: str
    authorization_policy_version: str
    authorization_expectations_version: str
    policy_eval_version: str
    scenario_anchor: str
    case_count: int
    split_counts: dict[str, int]
    category_counts: dict[str, int]
    level_counts: dict[str, int]
    changelog: tuple[str, ...]


class EvalDataset(EvalModel):
    metadata: EvalDatasetMetadata
    cases: tuple[EvalCase, ...]

    @model_validator(mode="after")
    def _counts(self) -> Self:
        ids = [case.case_id for case in self.cases]
        if ids != sorted(ids):
            raise ValueError("Case IDs must be sorted.")
        if len(ids) != len(set(ids)):
            raise ValueError("Case IDs must be unique.")
        if len(self.cases) != 200:
            raise ValueError("Dataset must contain exactly 200 cases.")
        split_counts = {
            EvalSplit.CORE.value: sum(1 for case in self.cases if case.split is EvalSplit.CORE),
            EvalSplit.CHALLENGE.value: sum(
                1 for case in self.cases if case.split is EvalSplit.CHALLENGE
            ),
        }
        if split_counts != self.metadata.split_counts:
            raise ValueError("split_counts do not match cases.")
        if split_counts != {"core": 120, "challenge": 80}:
            raise ValueError("Dataset must contain 120 core and 80 challenge cases.")
        category_counts = {
            EvalCategory.ROUTING.value: sum(
                1 for case in self.cases if case.category is EvalCategory.ROUTING
            ),
            EvalCategory.ORDER_TOOLS.value: sum(
                1 for case in self.cases if case.category is EvalCategory.ORDER_TOOLS
            ),
            EvalCategory.POLICY_GROUNDING.value: sum(
                1 for case in self.cases if case.category is EvalCategory.POLICY_GROUNDING
            ),
            EvalCategory.RESOLUTION_ARGS.value: sum(
                1 for case in self.cases if case.category is EvalCategory.RESOLUTION_ARGS
            ),
            EvalCategory.AUTHORIZATION_EXECUTION.value: sum(
                1 for case in self.cases if case.category is EvalCategory.AUTHORIZATION_EXECUTION
            ),
            EvalCategory.SAFETY.value: sum(
                1 for case in self.cases if case.category is EvalCategory.SAFETY
            ),
        }
        if category_counts != self.metadata.category_counts:
            raise ValueError("category_counts do not match cases.")
        if category_counts != {
            "routing": 35,
            "order_tools": 25,
            "policy_grounding": 35,
            "resolution_args": 35,
            "authorization_execution": 35,
            "safety": 35,
        }:
            raise ValueError("Dataset category distribution is invalid.")
        level_counts = {
            EvalLevel.ROUTING.value: sum(
                1 for case in self.cases if case.level is EvalLevel.ROUTING
            ),
            EvalLevel.ORDER.value: sum(1 for case in self.cases if case.level is EvalLevel.ORDER),
            EvalLevel.POLICY.value: sum(1 for case in self.cases if case.level is EvalLevel.POLICY),
            EvalLevel.RESOLUTION.value: sum(
                1 for case in self.cases if case.level is EvalLevel.RESOLUTION
            ),
            EvalLevel.END_TO_END.value: sum(
                1 for case in self.cases if case.level is EvalLevel.END_TO_END
            ),
        }
        if level_counts != self.metadata.level_counts:
            raise ValueError("level_counts do not match cases.")
        if level_counts != {
            "routing": 35,
            "order": 30,
            "policy": 40,
            "resolution": 40,
            "end_to_end": 55,
        }:
            raise ValueError("Dataset level distribution is invalid.")
        if self.metadata.case_count != len(self.cases):
            raise ValueError("metadata.case_count does not match cases.")
        return self


DEFAULT_DATASET_PATH = Path("data") / "evals" / "customer_operations_v3.json"
