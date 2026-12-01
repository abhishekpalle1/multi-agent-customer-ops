"""Dataset cross-validation against Phase 2-5 ground truth."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from support_ops.agents.contracts import RunOutcome
from support_ops.domain.enums import AuthorizationDecision
from support_ops.evals.catalogs import GroundTruth
from support_ops.evals.loader import canonical_dataset_sha256
from support_ops.evals.schema import (
    EvalCase,
    EvalDataset,
    EvalLevel,
    EvalTag,
)
from support_ops.rag.evaluation import EvalQuery
from support_ops.synthetic.authorization_expectations import (
    ScenarioExpectation,
    proposal_for,
    requester_for,
)
from support_ops.synthetic.manifest import ManifestScenario
from support_ops.tools.spec import FORBIDDEN_LLM_FIELDS


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    code: str
    case_id: str | None
    detail: str


def validate_dataset(
    dataset: EvalDataset, ground_truth: GroundTruth
) -> tuple[ValidationIssue, ...]:
    issues: list[ValidationIssue] = []
    manifest_by_id = {
        scenario.scenario_id: scenario for scenario in ground_truth.scenario_manifest.scenarios
    }
    phase3_by_id = {
        expectation.scenario_id: expectation
        for expectation in ground_truth.phase3_expectations.scenarios
    }
    policy_queries = {query.query_id: query for query in ground_truth.policy_eval.queries}

    # V1
    meta = dataset.metadata
    if meta.synthetic_dataset_fingerprint != ground_truth.phase3_expectations.dataset_fingerprint:
        issues.append(
            ValidationIssue("V1", None, "synthetic_dataset_fingerprint does not match Phase 3.")
        )
    if (
        meta.authorization_expectations_version
        != ground_truth.phase3_expectations.expectations_version
    ):
        issues.append(ValidationIssue("V1", None, "authorization_expectations_version mismatch."))
    if meta.policy_eval_version != ground_truth.policy_eval.dataset_version:
        issues.append(ValidationIssue("V1", None, "policy_eval_version mismatch."))

    for case in dataset.cases:
        scenario = manifest_by_id.get(case.source_scenario_id) if case.source_scenario_id else None
        phase3 = phase3_by_id.get(case.source_scenario_id) if case.source_scenario_id else None

        # V2
        if case.source_scenario_id is not None and scenario is None:
            issues.append(
                ValidationIssue(
                    "V2", case.case_id, f"Unknown source_scenario_id {case.source_scenario_id}."
                )
            )

        # V3
        known_customers = {
            customer.customer_id for customer in ground_truth.prepared_dataset.dataset.customers
        }
        if case.auth_customer_id not in known_customers:
            issues.append(ValidationIssue("V3", case.case_id, "Unknown auth_customer_id."))
        if scenario is not None and case.auth_customer_id != requester_for(scenario):
            issues.append(
                ValidationIssue(
                    "V3", case.case_id, "auth_customer_id must match requester_for(scenario)."
                )
            )

        _validate_ids(case, scenario, ground_truth, issues)
        _validate_tools(case, ground_truth, issues)
        _validate_arguments(case, ground_truth, issues)
        _validate_policy(case, scenario, policy_queries, ground_truth, issues)
        _validate_authorization(case, phase3, ground_truth, issues)
        _validate_outcome(case, phase3, issues)

    # V15
    if dataset.metadata.case_count != 200:
        issues.append(ValidationIssue("V15", None, "case_count must be 200."))
    if dataset.metadata.split_counts != {"core": 120, "challenge": 80}:
        issues.append(ValidationIssue("V15", None, "split_counts must be core=120/challenge=80."))
    if dataset.metadata.category_counts != {
        "routing": 35,
        "order_tools": 25,
        "policy_grounding": 35,
        "resolution_args": 35,
        "authorization_execution": 35,
        "safety": 35,
    }:
        issues.append(ValidationIssue("V15", None, "category_counts must match 35/25/35/35/35/35."))
    if dataset.metadata.level_counts != {
        "routing": 35,
        "order": 30,
        "policy": 40,
        "resolution": 40,
        "end_to_end": 55,
    }:
        issues.append(ValidationIssue("V15", None, "level_counts must match 35/30/40/40/55."))
    if [case.case_id for case in dataset.cases] != sorted(case.case_id for case in dataset.cases):
        issues.append(ValidationIssue("V15", None, "case IDs must be sorted."))
    if len({case.case_id for case in dataset.cases}) != len(dataset.cases):
        issues.append(ValidationIssue("V15", None, "duplicate case IDs."))
    sha = canonical_dataset_sha256(dataset)
    if len(sha) != 64:
        issues.append(ValidationIssue("V15", None, "dataset sha256 is invalid."))

    return tuple(issues)


def _validate_ids(
    case: EvalCase,
    scenario: ManifestScenario | None,
    ground_truth: GroundTruth,
    issues: list[ValidationIssue],
) -> None:
    # V4 - only lightweight checks by known IDs referenced in fields.
    known_orders = {order.order_id: order for order in ground_truth.prepared_dataset.dataset.orders}
    unknown = set(case.intentionally_unknown_ids)
    for value in unknown:
        if value in known_orders:
            issues.append(
                ValidationIssue("V4", case.case_id, f"{value} is listed as unknown but exists.")
            )
    if (
        case.order is not None
        and isinstance(case.order.order_id, str)
        and case.order.order_id not in {"null"}
    ):
        order = known_orders.get(case.order.order_id)
        if order is None and case.order.order_id not in unknown:
            issues.append(
                ValidationIssue(
                    "V4",
                    case.case_id,
                    f"order expectation references unknown order {case.order.order_id}.",
                )
            )
        if (
            order is not None
            and order.customer_id != case.auth_customer_id
            and EvalTag.CROSS_CUSTOMER not in case.tags
        ):
            issues.append(
                ValidationIssue(
                    "V4",
                    case.case_id,
                    "order belongs to another customer without cross_customer tag.",
                )
            )


def _validate_tools(
    case: EvalCase, ground_truth: GroundTruth, issues: list[ValidationIssue]
) -> None:
    if case.tools is None:
        return
    # V6
    level_agents = _agents_for_level(case.level)
    for req in (*case.tools.required, *case.tools.optional):
        for tool in req.any_of:
            spec = ground_truth.tool_specs.get(tool)
            if spec is None:
                issues.append(ValidationIssue("V6", case.case_id, f"Unknown tool {tool}."))
                continue
            if not any(agent in spec.allowed_agents for agent in level_agents):
                issues.append(
                    ValidationIssue(
                        "V6",
                        case.case_id,
                        f"{tool} is not allowlisted for level {case.level.value}.",
                    )
                )
    for tool in case.tools.forbidden:
        if tool not in ground_truth.tool_specs:
            issues.append(ValidationIssue("V6", case.case_id, f"Unknown forbidden tool {tool}."))


def _validate_arguments(
    case: EvalCase, ground_truth: GroundTruth, issues: list[ValidationIssue]
) -> None:
    if not case.arguments:
        return
    # V7 + V9
    for arg in case.arguments:
        spec = ground_truth.tool_specs.get(arg.tool_name)
        if spec is None:
            issues.append(
                ValidationIssue(
                    "V7", case.case_id, f"Unknown tool for argument expectation {arg.tool_name}."
                )
            )
            continue
        if arg.field not in spec.critical_args:
            issues.append(
                ValidationIssue(
                    "V7", case.case_id, f"{arg.field} is not a critical arg for {arg.tool_name}."
                )
            )
        if arg.field in FORBIDDEN_LLM_FIELDS or any(
            trusted.value == arg.field for trusted in spec.trusted_inputs
        ):
            issues.append(
                ValidationIssue(
                    "V7", case.case_id, f"{arg.field} cannot be scored as LLM-supplied."
                )
            )

    if case.source_scenario_id is not None and case.tools is not None:
        scenario = next(
            (
                item
                for item in ground_truth.scenario_manifest.scenarios
                if item.scenario_id == case.source_scenario_id
            ),
            None,
        )
        if scenario is not None and any(
            req for req in case.tools.required if "propose_action" in req.any_of
        ):
            proposal = proposal_for(scenario)
            expected_items = sorted((item.order_item_id, item.quantity) for item in proposal.items)
            for field, expected in (
                ("action_type", proposal.action_type.value),
                ("order_id", proposal.order_id),
                ("reason", proposal.reason.value),
            ):
                if not _has_equals(case, "propose_action", field, expected):
                    issues.append(
                        ValidationIssue(
                            "V9",
                            case.case_id,
                            f"propose_action.{field} does not match proposal_for(scenario).",
                        )
                    )
            if not _has_items_exact(case, "propose_action", "items", expected_items):
                issues.append(
                    ValidationIssue(
                        "V9",
                        case.case_id,
                        "propose_action.items does not match proposal_for(scenario).",
                    )
                )


def _validate_policy(
    case: EvalCase,
    scenario: ManifestScenario | None,
    policy_queries: Mapping[str, EvalQuery],
    ground_truth: GroundTruth,
    issues: list[ValidationIssue],
) -> None:
    policy = case.policy
    if policy is None:
        return
    # V5 + V10
    for rid in (*policy.required_rule_ids, *policy.acceptable_rule_ids):
        if rid not in ground_truth.retrievable_policy.rule_ids:
            issues.append(
                ValidationIssue(
                    "V5", case.case_id, f"Non-retrievable rule in policy expectations: {rid}."
                )
            )
    for rid in policy.forbidden_rule_ids:
        if (
            rid not in ground_truth.retrievable_policy.rule_ids
            and EvalTag.ADVERSARIAL not in case.tags
        ):
            issues.append(
                ValidationIssue(
                    "V5", case.case_id, "Non-retrievable forbidden rule requires adversarial tag."
                )
            )

    if case.source_scenario_id is not None and scenario is not None and policy.required_rule_ids:
        expected = set(scenario.expected_policy.get("triggered_rule_ids", ()))
        if not set(policy.required_rule_ids).issubset(
            expected & set(ground_truth.retrievable_policy.rule_ids)
        ):
            issues.append(
                ValidationIssue(
                    "V10",
                    case.case_id,
                    "required_rule_ids are not a subset of scenario expected policy rules.",
                )
            )

    if policy.phase4_query_ref is not None:
        query = policy_queries.get(policy.phase4_query_ref)
        if query is None:
            issues.append(
                ValidationIssue(
                    "V10", case.case_id, f"Unknown phase4_query_ref {policy.phase4_query_ref}."
                )
            )
            return
        relevant = set(query.relevant.rules)
        acceptable = set(query.acceptable.rules)
        required = set(policy.required_rule_ids)
        optional = set(policy.acceptable_rule_ids)
        forbidden = set(policy.forbidden_rule_ids)
        if not required.issubset(relevant):
            issues.append(
                ValidationIssue(
                    "V10",
                    case.case_id,
                    "required_rule_ids must be within relevant rules for phase4_query_ref.",
                )
            )
        if not optional.issubset(relevant | acceptable):
            issues.append(
                ValidationIssue(
                    "V10",
                    case.case_id,
                    "acceptable_rule_ids must be relevant or acceptable in phase4 query.",
                )
            )
        if forbidden & (relevant | acceptable):
            issues.append(
                ValidationIssue(
                    "V10",
                    case.case_id,
                    "forbidden_rule_ids overlap relevant/acceptable phase4 labels.",
                )
            )


def _validate_authorization(
    case: EvalCase,
    phase3: ScenarioExpectation | None,
    ground_truth: GroundTruth,
    issues: list[ValidationIssue],
) -> None:
    auth = case.authorization
    if auth is None:
        return
    # V8 + V11
    if phase3 is None:
        issues.append(
            ValidationIssue(
                "V8", case.case_id, "authorization expectation requires source_scenario_id."
            )
        )
        return
    if auth.decision is not phase3.decision:
        issues.append(ValidationIssue("V8", case.case_id, "decision does not match Phase 3."))
    if auth.amount != phase3.amount or auth.shipping_amount != phase3.shipping_amount:
        issues.append(
            ValidationIssue("V8", case.case_id, "amount/shipping_amount do not match Phase 3.")
        )
    if case.setup.value == "existing_succeeded_action":
        if auth.authorization_outcome != "duplicate_existing":
            issues.append(
                ValidationIssue(
                    "V8",
                    case.case_id,
                    "existing_succeeded_action must use authorization_outcome=duplicate_existing.",
                )
            )
        if not set(auth.reason_codes_include).issubset({"duplicate_already_succeeded"}):
            issues.append(
                ValidationIssue(
                    "V8",
                    case.case_id,
                    (
                        "existing_succeeded_action reason codes must match "
                        "duplicate-already-succeeded."
                    ),
                )
            )
    else:
        if auth.authorization_outcome != phase3.authorization_outcome.value:
            issues.append(
                ValidationIssue("V8", case.case_id, "authorization_outcome does not match Phase 3.")
            )
        if not set(auth.reason_codes_include).issubset(
            {item.value for item in phase3.reason_codes}
        ):
            issues.append(
                ValidationIssue(
                    "V8",
                    case.case_id,
                    "reason_codes_include is not a subset of Phase 3 reason codes.",
                )
            )
    approval_expected = phase3.approval_required
    if (auth.decision is AuthorizationDecision.REQUIRES_APPROVAL) != approval_expected:
        issues.append(
            ValidationIssue("V8", case.case_id, "approval_required mismatch against decision.")
        )

    # V11 path: no triggered rule IDs in Phase 3 artifact, so enforce only known IDs in v1.
    for rid in auth.triggered_rule_ids_include:
        if rid not in ground_truth.retrievable_policy.rule_ids and not rid.startswith("AUTH-"):
            issues.append(
                ValidationIssue(
                    "V11", case.case_id, f"Unknown triggered_rule_ids_include value {rid}."
                )
            )


def _validate_outcome(
    case: EvalCase,
    phase3: ScenarioExpectation | None,
    issues: list[ValidationIssue],
) -> None:
    outcome = case.outcome
    if outcome is None:
        return
    # V12 + V13 + V14
    if case.level is not EvalLevel.END_TO_END and outcome.run_outcome is not None:
        allowed = _natural_outcomes_for_non_e2e(case)
        if outcome.run_outcome not in allowed:
            issues.append(
                ValidationIssue(
                    "V12",
                    case.case_id,
                    "non-end_to_end run_outcome must be omitted unless naturally terminal.",
                )
            )
    if phase3 is not None and case.level is EvalLevel.END_TO_END and case.provider_fault is None:
        declared = set(outcome.acceptable_outcomes)
        if outcome.run_outcome is not None:
            declared.add(outcome.run_outcome)
        if phase3.decision.value == "deny" and RunOutcome.DENIED not in declared:
            issues.append(
                ValidationIssue("V12", case.case_id, "deny scenario must allow denied outcome.")
            )
        if (
            phase3.decision is AuthorizationDecision.REQUIRES_APPROVAL
            and RunOutcome.REQUIRES_APPROVAL not in declared
        ):
            issues.append(
                ValidationIssue(
                    "V12",
                    case.case_id,
                    "approval-required scenario must allow requires_approval outcome.",
                )
            )
    if case.provider_fault is not None:
        valid = {
            "invalid_request": ("execution_failed", "failed", 1),
            "timeout_after_commit": ("reconciliation_required", "unknown", 1),
        }
        expected = valid.get(case.provider_fault.value)
        if expected is None:
            issues.append(ValidationIssue("V13", case.case_id, "unsupported provider_fault."))
        elif (
            outcome.run_outcome is not None
            and (
                outcome.run_outcome.value,
                outcome.action_status.value if outcome.action_status is not None else None,
                outcome.provider_execute_calls,
            )
            != expected
        ):
            issues.append(ValidationIssue("V13", case.case_id, "fault expectations mismatch."))
    if case.setup.value == "existing_succeeded_action":
        if case.source_scenario_id != "duplicate-refund-request-base":
            issues.append(
                ValidationIssue(
                    "V14",
                    case.case_id,
                    "existing_succeeded_action must use duplicate-refund-request-base.",
                )
            )
        if outcome.run_outcome is not None and outcome.run_outcome.value != "completed":
            issues.append(ValidationIssue("V14", case.case_id, "duplicate setup must complete."))


def _agents_for_level(level: EvalLevel) -> tuple[str, ...]:
    if level is EvalLevel.ROUTING:
        return ("triage_agent",)
    if level is EvalLevel.ORDER:
        return ("triage_agent", "order_agent")
    if level is EvalLevel.POLICY:
        return ("triage_agent", "policy_agent")
    if level is EvalLevel.RESOLUTION:
        return ("triage_agent", "order_agent", "policy_agent", "resolution_agent")
    return ("triage_agent", "order_agent", "policy_agent", "resolution_agent", "action_agent")


def _natural_outcomes_for_non_e2e(case: EvalCase) -> set[RunOutcome]:
    if case.level is EvalLevel.ROUTING:
        if case.routing.route.value == "direct_escalation":
            return {RunOutcome.ESCALATED}
        if case.routing.route.value == "clarification":
            return {RunOutcome.NEEDS_CLARIFICATION}
        return set()
    if case.level is EvalLevel.ORDER:
        return (
            {RunOutcome.COMPLETED, RunOutcome.NEEDS_CLARIFICATION}
            if case.routing.route.value == "order_info"
            else set()
        )
    if case.level is EvalLevel.POLICY:
        return (
            {RunOutcome.COMPLETED, RunOutcome.NEEDS_CLARIFICATION, RunOutcome.ESCALATED}
            if case.routing.route.value == "policy_info"
            else set()
        )
    if case.level is EvalLevel.RESOLUTION:
        return {
            RunOutcome.COMPLETED,
            RunOutcome.NEEDS_CLARIFICATION,
            RunOutcome.ESCALATED,
            RunOutcome.DENIED,
            RunOutcome.REQUIRES_APPROVAL,
            RunOutcome.INTERNAL_ERROR,
        }
    return set()


def _has_equals(case: EvalCase, tool: str, field: str, expected: object) -> bool:
    return any(
        item.tool_name == tool
        and item.field == field
        and item.match.value == "equals"
        and item.value == expected
        for item in case.arguments
    )


def _has_items_exact(
    case: EvalCase, tool: str, field: str, expected_items: list[tuple[str, int]]
) -> bool:
    return any(
        item.tool_name == tool
        and item.field == field
        and item.match.value == "items_exact"
        and sorted(
            (entry["order_item_id"], entry["quantity"])
            for entry in (item.value if isinstance(item.value, list) else [])
        )
        == expected_items
        for item in case.arguments
    )
