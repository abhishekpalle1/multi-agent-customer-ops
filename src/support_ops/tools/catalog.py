"""Tool service container and 9-tool registry."""

import asyncio

from sqlalchemy.orm import Session, sessionmaker

from support_ops.domain.actions import ExecutionResult
from support_ops.domain.enums import ActionStatus
from support_ops.domain.models import AuthContext
from support_ops.providers.contracts import Providers
from support_ops.rag.contracts import PolicyQuery
from support_ops.services.action_authorization_service import ActionAuthorizationService
from support_ops.services.action_execution_service import ActionExecutionService
from support_ops.services.action_status_service import ActionStatusService
from support_ops.services.case_service import CaseEscalationService
from support_ops.services.clock import Clock
from support_ops.services.ids import IdGenerator
from support_ops.services.order_read_service import OrderReadService
from support_ops.services.refund_preview_service import RefundPreviewService
from support_ops.tools.context import PolicyEvidenceSource, ToolExecutionContext, ToolServices
from support_ops.tools.contracts import (
    CalculateRefundAmountInput,
    CustomerOrderList,
    EscalateToHumanInput,
    EscalateToHumanOutput,
    ExecuteActionInput,
    ExecuteActionOutput,
    GetActionStatusInput,
    GetActionStatusOutput,
    GetOrderInput,
    ListCustomerOrdersInput,
    OrderDetails,
    OrderItemDetails,
    OrderPaymentDetails,
    OrderRefundDetails,
    OrderReplacementDetails,
    OrderReturnDetails,
    OrderShipmentDetails,
    OrderSummary,
    ProposeActionInput,
    ProposeActionOutput,
    RefundPreviewOutput,
    RetrievePolicySectionInput,
    RetrievePolicySectionOutput,
    SearchPolicyInput,
    SearchPolicyOutput,
)
from support_ops.tools.registry import ToolRegistry
from support_ops.tools.spec import (
    AgentName,
    AuthRequirement,
    SideEffect,
    ToolClass,
    ToolName,
    ToolSpec,
    TrustedInput,
)


def build_tool_services(
    session_factory: sessionmaker[Session],
    *,
    clock: Clock,
    ids: IdGenerator,
    providers: Providers,
    policy_retrieval: PolicyEvidenceSource,
) -> ToolServices:
    return ToolServices(
        order_reads=OrderReadService(session_factory),
        refund_preview=RefundPreviewService(session_factory, clock=clock),
        authorization=ActionAuthorizationService(session_factory, clock=clock, ids=ids),
        execution=ActionExecutionService(session_factory, clock=clock, providers=providers),
        action_status=ActionStatusService(session_factory),
        case_escalation=CaseEscalationService(session_factory, clock=clock, ids=ids),
        policy_retrieval=policy_retrieval,
    )


def build_tool_registry() -> ToolRegistry:
    specs = (
        ToolSpec(
            name=ToolName.LIST_CUSTOMER_ORDERS,
            description=(
                "Discovery tool: list recent orders for the authenticated customer when the "
                "requested order's identity is unknown. Do not use it when an explicit order ID "
                "is already known. Each order lists its product_names. For a request that "
                "describes a product, call it once with no status filter and limit 20. A match "
                "is unique only if exactly one listed order contains that product and truncated "
                "is false. If the list does not uniquely identify the intended order, "
                "return needs_clarification; do not inspect candidate orders one by one to "
                "guess the customer's intent."
            ),
            tool_class=ToolClass.READ,
            side_effect=SideEffect.NONE,
            allowed_agents=(AgentName.ORDER_AGENT,),
            auth=AuthRequirement.CUSTOMER,
            requires_authorized_action=False,
            input_model=ListCustomerOrdersInput,
            output_model=CustomerOrderList,
            handler=_list_customer_orders,
            critical_args=("status",),
            trusted_inputs=(TrustedInput.CUSTOMER_ID,),
            result_metadata_fields=("returned_count", "truncated"),
        ),
        ToolSpec(
            name=ToolName.GET_ORDER,
            description=(
                "Authoritative lookup of one customer-owned order by its known order ID: the "
                "order aggregate including items, shipment, payment, refunds, returns, and "
                "replacements. One successful lookup per order is sufficient for this "
                "operation; use the returned aggregate to produce your OrderAgentResult. "
                "Repeating the same successful lookup adds no information."
            ),
            tool_class=ToolClass.READ,
            side_effect=SideEffect.NONE,
            allowed_agents=(AgentName.ORDER_AGENT,),
            auth=AuthRequirement.CUSTOMER,
            requires_authorized_action=False,
            input_model=GetOrderInput,
            output_model=OrderDetails,
            handler=_get_order,
            critical_args=("order_id",),
            trusted_inputs=(TrustedInput.CUSTOMER_ID,),
            result_metadata_fields=("order_id", "status"),
        ),
        ToolSpec(
            name=ToolName.SEARCH_POLICY,
            description=(
                "Search policy evidence only. Returns cited policy snippets and metadata, "
                "and does not make eligibility or authorization decisions."
            ),
            tool_class=ToolClass.READ,
            side_effect=SideEffect.NONE,
            allowed_agents=(AgentName.POLICY_AGENT,),
            auth=AuthRequirement.NONE,
            requires_authorized_action=False,
            input_model=SearchPolicyInput,
            output_model=SearchPolicyOutput,
            handler=_search_policy,
            critical_args=("query",),
            trusted_inputs=(TrustedInput.CURRENT_TIME,),
            result_metadata_fields=(
                "exact_match",
                "section_ids",
                "retrieval_config_version",
            ),
        ),
        ToolSpec(
            name=ToolName.RETRIEVE_POLICY_SECTION,
            description="Retrieve one exact policy section by rule ID as cited evidence.",
            tool_class=ToolClass.READ,
            side_effect=SideEffect.NONE,
            allowed_agents=(AgentName.POLICY_AGENT,),
            auth=AuthRequirement.NONE,
            requires_authorized_action=False,
            input_model=RetrievePolicySectionInput,
            output_model=RetrievePolicySectionOutput,
            handler=_retrieve_policy_section,
            critical_args=("section_id",),
            trusted_inputs=(TrustedInput.CURRENT_TIME,),
            result_metadata_fields=("section_id",),
        ),
        ToolSpec(
            name=ToolName.CALCULATE_REFUND_AMOUNT,
            description=(
                "Preview deterministic refund amounts for selected items without writing state."
            ),
            tool_class=ToolClass.COMPUTE,
            side_effect=SideEffect.NONE,
            allowed_agents=(AgentName.RESOLUTION_AGENT,),
            auth=AuthRequirement.CUSTOMER,
            requires_authorized_action=False,
            input_model=CalculateRefundAmountInput,
            output_model=RefundPreviewOutput,
            handler=_calculate_refund_amount,
            critical_args=("order_id", "reason", "items"),
            trusted_inputs=(TrustedInput.CUSTOMER_ID, TrustedInput.CURRENT_TIME),
            result_metadata_fields=(
                "total_refund_amount",
                "shipping_included",
                "policy_eligible",
            ),
        ),
        ToolSpec(
            name=ToolName.PROPOSE_ACTION,
            description=(
                "Submit a proposed action for deterministic authorization. "
                "This tool never executes side effects."
            ),
            tool_class=ToolClass.PROPOSE,
            side_effect=SideEffect.INTERNAL_WRITE,
            allowed_agents=(AgentName.RESOLUTION_AGENT,),
            auth=AuthRequirement.CUSTOMER,
            requires_authorized_action=False,
            input_model=ProposeActionInput,
            output_model=ProposeActionOutput,
            handler=_propose_action,
            critical_args=("action_type", "order_id", "reason", "items"),
            trusted_inputs=(TrustedInput.CUSTOMER_ID, TrustedInput.CASE_ID),
            result_metadata_fields=(
                "outcome",
                "decision",
                "action_id",
                "case_id",
                "action_status",
                "amount",
                "approval_required",
                "execution_permitted",
            ),
        ),
        ToolSpec(
            name=ToolName.ESCALATE_TO_HUMAN,
            description=(
                "Escalate a support case to a human handler using structured reason codes."
            ),
            tool_class=ToolClass.ESCALATE,
            side_effect=SideEffect.INTERNAL_WRITE,
            allowed_agents=(AgentName.RESOLUTION_AGENT, AgentName.ACTION_AGENT),
            auth=AuthRequirement.CUSTOMER,
            requires_authorized_action=False,
            input_model=EscalateToHumanInput,
            output_model=EscalateToHumanOutput,
            handler=_escalate_to_human,
            critical_args=("reason_code",),
            trusted_inputs=(TrustedInput.CUSTOMER_ID, TrustedInput.CASE_ID),
            result_metadata_fields=("case_id", "outcome", "case_status"),
        ),
        ToolSpec(
            name=ToolName.EXECUTE_ACTION,
            description=(
                "Execute an already-authorized action by action_id. UNKNOWN outcomes "
                "require reconciliation; do not retry and use get_action_status or escalate."
            ),
            tool_class=ToolClass.MUTATE,
            side_effect=SideEffect.EXTERNAL_MUTATION,
            allowed_agents=(AgentName.ACTION_AGENT,),
            auth=AuthRequirement.CUSTOMER,
            requires_authorized_action=True,
            input_model=ExecuteActionInput,
            output_model=ExecuteActionOutput,
            handler=_execute_action,
            critical_args=("action_id",),
            trusted_inputs=(TrustedInput.CUSTOMER_ID, TrustedInput.STORED_ACTION_PLAN),
            result_metadata_fields=(
                "action_id",
                "outcome",
                "action_status",
                "reconciliation_required",
            ),
        ),
        ToolSpec(
            name=ToolName.GET_ACTION_STATUS,
            description="Read deterministic status for an action_id without mutating state.",
            tool_class=ToolClass.READ,
            side_effect=SideEffect.NONE,
            allowed_agents=(AgentName.ACTION_AGENT,),
            auth=AuthRequirement.CUSTOMER,
            requires_authorized_action=False,
            input_model=GetActionStatusInput,
            output_model=GetActionStatusOutput,
            handler=_get_action_status,
            critical_args=("action_id",),
            trusted_inputs=(TrustedInput.CUSTOMER_ID, TrustedInput.STORED_ACTION_PLAN),
            result_metadata_fields=(
                "action_id",
                "action_status",
                "reconciliation_required",
            ),
        ),
    )
    return ToolRegistry(specs)


async def _list_customer_orders(
    context: ToolExecutionContext, args: ListCustomerOrdersInput
) -> CustomerOrderList:
    customer_id = _require_customer_id(context)
    rows = await asyncio.to_thread(
        context.services.order_reads.list_orders,
        customer_id=customer_id,
        status=args.status,
        limit=args.limit + 1,
    )
    truncated = len(rows) > args.limit
    selected = rows[: args.limit]
    return CustomerOrderList(
        orders=tuple(
            OrderSummary(
                order_id=row.order_id,
                status=row.status,
                placed_at=row.placed_at,
                delivered_at=row.delivered_at,
                currency=row.currency,
                amount_paid=row.amount_paid,
                line_count=row.line_count,
                shipment_status=row.shipment_status,
                product_names=row.product_names,
            )
            for row in selected
        ),
        returned_count=len(selected),
        truncated=truncated,
    )


async def _get_order(context: ToolExecutionContext, args: GetOrderInput) -> OrderDetails:
    customer_id = _require_customer_id(context)
    row = await asyncio.to_thread(
        context.services.order_reads.get_order, customer_id=customer_id, order_id=args.order_id
    )
    return OrderDetails(
        order_id=row.order_id,
        status=row.status,
        currency=row.currency,
        placed_at=row.placed_at,
        shipped_at=row.shipped_at,
        delivered_at=row.delivered_at,
        shipping_amount=row.shipping_amount,
        shipping_refunded_amount=row.shipping_refunded_amount,
        items=tuple(
            OrderItemDetails(
                order_item_id=item.order_item_id,
                product_id=item.product_id,
                product_name=item.product_name,
                category=item.category,
                is_returnable=item.is_returnable,
                quantity=item.quantity,
                unit_price=item.unit_price,
                discount_amount=item.discount_amount,
                tax_amount=item.tax_amount,
                refunded_quantity=item.refunded_quantity,
                refunded_amount=item.refunded_amount,
                refundable_quantity=item.refundable_quantity,
            )
            for item in row.items
        ),
        payment=OrderPaymentDetails(
            status=row.payment.status,
            amount=row.payment.amount,
            amount_refunded=row.payment.amount_refunded,
            captured_at=row.payment.captured_at,
        ),
        shipment=(
            OrderShipmentDetails(
                carrier=row.shipment.carrier,
                tracking_number=row.shipment.tracking_number,
                status=row.shipment.status,
                shipped_at=row.shipment.shipped_at,
                estimated_delivery_date=row.shipment.estimated_delivery_date,
                delivered_at=row.shipment.delivered_at,
            )
            if row.shipment is not None
            else None
        ),
        refunds=tuple(
            OrderRefundDetails(
                refund_id=refund.refund_id,
                action_id=refund.action_id,
                amount=refund.amount,
                shipping_amount=refund.shipping_amount,
                refunded_at=refund.refunded_at,
            )
            for refund in row.refunds
        ),
        returns=tuple(
            OrderReturnDetails(
                return_id=item.return_id,
                status=item.status,
                reason=item.reason,
                label_code=item.label_code,
                label_created_at=item.label_created_at,
                created_at=item.created_at,
            )
            for item in row.returns
        ),
        replacements=tuple(
            OrderReplacementDetails(
                replacement_id=item.replacement_id,
                status=item.status,
                shipped_at=item.shipped_at,
                return_id=item.return_id,
            )
            for item in row.replacements
        ),
    )


async def _search_policy(
    context: ToolExecutionContext, args: SearchPolicyInput
) -> SearchPolicyOutput:
    retrieved = await context.services.policy_retrieval.retrieve(
        PolicyQuery(text=args.query, as_of=context.clock.now(), top_k=5)
    )
    return SearchPolicyOutput(
        evidence=retrieved.evidence,
        exact_match=bool(retrieved.exact_match.found),
        section_ids=tuple(
            section_id
            for section_id in dict.fromkeys(
                evidence.section_id
                for evidence in retrieved.evidence
                if evidence.section_id is not None
            )
        ),
        retrieval_config_version=retrieved.retrieval_config_version,
    )


async def _retrieve_policy_section(
    context: ToolExecutionContext, args: RetrievePolicySectionInput
) -> RetrievePolicySectionOutput:
    evidence = await context.services.policy_retrieval.get_section(
        args.section_id, as_of=context.clock.now()
    )
    return RetrievePolicySectionOutput(section_id=args.section_id, evidence=evidence)


async def _calculate_refund_amount(
    context: ToolExecutionContext, args: CalculateRefundAmountInput
) -> RefundPreviewOutput:
    customer_id = _require_customer_id(context)
    now = context.clock.now()
    computed = await asyncio.to_thread(
        context.services.refund_preview.preview,
        customer_id=customer_id,
        order_id=args.order_id,
        reason=args.reason,
        items=args.items,
    )
    return RefundPreviewOutput.from_computation(
        order_id=args.order_id, reason=args.reason, computed=computed, at=now
    )


async def _propose_action(
    context: ToolExecutionContext, args: ProposeActionInput
) -> ProposeActionOutput:
    auth = _require_auth(context)
    return await asyncio.to_thread(
        context.services.authorization.authorize, auth, args, case_id=context.case_id
    )


async def _escalate_to_human(
    context: ToolExecutionContext, args: EscalateToHumanInput
) -> EscalateToHumanOutput:
    auth = _require_auth(context)
    result = await asyncio.to_thread(
        context.services.case_escalation.escalate,
        auth,
        reason_code=args.reason_code,
        context_case_id=context.case_id,
        order_id=args.order_id,
        action_id=args.action_id,
    )
    return EscalateToHumanOutput(
        case_id=result.case_id,
        case_status=result.case_status,
        outcome=result.outcome,
        reason_code=result.reason_code,
    )


async def _execute_action(
    context: ToolExecutionContext, args: ExecuteActionInput
) -> ExecuteActionOutput:
    auth = _require_auth(context)
    result: ExecutionResult = await asyncio.to_thread(
        context.services.execution.execute, auth, args.action_id
    )
    return ExecuteActionOutput.from_execution(result)


async def _get_action_status(
    context: ToolExecutionContext, args: GetActionStatusInput
) -> GetActionStatusOutput:
    auth = _require_auth(context)
    status = await asyncio.to_thread(
        context.services.action_status.get_status, auth, args.action_id
    )
    return GetActionStatusOutput(
        action_id=status.action_id,
        case_id=status.case_id,
        order_id=status.order_id,
        action_type=status.action_type,
        action_status=status.action_status,
        authorization_decision=status.authorization_decision,
        approval_status=status.approval_status,
        amount=status.amount,
        shipping_amount=status.shipping_amount,
        currency=status.currency,
        failure_code=status.failure_code,
        reconciliation_required=status.action_status is ActionStatus.UNKNOWN,
        decided_at=status.decided_at,
        execution_started_at=status.execution_started_at,
    )


def _require_auth(context: ToolExecutionContext) -> AuthContext:
    if context.auth is None:
        raise ValueError("Tool requires auth context.")
    return context.auth


def _require_customer_id(context: ToolExecutionContext) -> str:
    auth = _require_auth(context)
    if auth.customer_id is None:
        raise ValueError("Customer tool requires customer_id.")
    return auth.customer_id
