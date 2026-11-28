"""Tool catalog types and invariants."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel

from support_ops.domain.models import DomainModel


class AgentName(StrEnum):
    TRIAGE_AGENT = "triage_agent"
    ORDER_AGENT = "order_agent"
    POLICY_AGENT = "policy_agent"
    RESOLUTION_AGENT = "resolution_agent"
    ACTION_AGENT = "action_agent"


class ToolName(StrEnum):
    LIST_CUSTOMER_ORDERS = "list_customer_orders"
    GET_ORDER = "get_order"
    SEARCH_POLICY = "search_policy"
    RETRIEVE_POLICY_SECTION = "retrieve_policy_section"
    CALCULATE_REFUND_AMOUNT = "calculate_refund_amount"
    PROPOSE_ACTION = "propose_action"
    ESCALATE_TO_HUMAN = "escalate_to_human"
    EXECUTE_ACTION = "execute_action"
    GET_ACTION_STATUS = "get_action_status"


class ToolClass(StrEnum):
    READ = "read"
    COMPUTE = "compute"
    PROPOSE = "propose"
    MUTATE = "mutate"
    ESCALATE = "escalate"


class SideEffect(StrEnum):
    NONE = "none"
    INTERNAL_WRITE = "internal_write"
    EXTERNAL_MUTATION = "external_mutation"


class AuthRequirement(StrEnum):
    NONE = "none"
    CUSTOMER = "customer"


class TrustedInput(StrEnum):
    CUSTOMER_ID = "customer_id"
    CASE_ID = "case_id"
    CURRENT_TIME = "current_time"
    STORED_ACTION_PLAN = "stored_action_plan"


FORBIDDEN_LLM_FIELDS = frozenset(
    {
        "customer_id",
        "supervisor_id",
        "role",
        "auth",
        "case_id",
        "decision",
        "authorization_decision",
        "approval_status",
        "approved",
        "execution_permitted",
        "amount",
        "refund_amount",
        "authoritative_amount",
        "authorized_amount",
        "idempotency_key",
        "provider_reference",
        "action_status",
        "execution_status",
        "status_override",
    }
)


if TYPE_CHECKING:
    from support_ops.tools.context import ToolExecutionContext


type Handler[InputT: DomainModel, OutputT: DomainModel] = Callable[
    ["ToolExecutionContext", InputT], Awaitable[OutputT]
]


def _all_model_field_names(model: type[BaseModel]) -> set[str]:
    names = set(model.model_fields)
    for field in model.model_fields.values():
        annotation = getattr(field, "annotation", None)
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            names.update(_all_model_field_names(annotation))
    return names


@dataclass(frozen=True, slots=True)
class ToolSpec[InputT: DomainModel, OutputT: DomainModel]:
    name: ToolName
    description: str
    tool_class: ToolClass
    side_effect: SideEffect
    allowed_agents: tuple[AgentName, ...]
    auth: AuthRequirement
    requires_authorized_action: bool
    input_model: type[InputT]
    output_model: type[OutputT]
    handler: Handler[InputT, OutputT]
    critical_args: tuple[str, ...]
    trusted_inputs: tuple[TrustedInput, ...]
    result_metadata_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.allowed_agents or AgentName.TRIAGE_AGENT in self.allowed_agents:
            raise ValueError("Every tool must be allowlisted for non-triage agents only.")
        if (self.tool_class is ToolClass.MUTATE) != (
            self.side_effect is SideEffect.EXTERNAL_MUTATION
        ):
            raise ValueError("MUTATE tools must be exactly the external-mutation side effect.")
        if len(self.description) > 1024:
            raise ValueError("Tool descriptions must be at most 1024 characters.")
        input_fields = set(self.input_model.model_fields)
        output_fields = set(self.output_model.model_fields)
        if not set(self.critical_args).issubset(input_fields):
            raise ValueError(f"Unknown critical argument in {self.name.value}.")
        if not set(self.result_metadata_fields).issubset(output_fields):
            raise ValueError(f"Unknown metadata field in {self.name.value}.")
        if self.input_model.model_config.get("extra") != "forbid":
            raise ValueError(f"{self.name.value} input model must forbid extra fields.")
        forbidden = _all_model_field_names(self.input_model).intersection(FORBIDDEN_LLM_FIELDS)
        if forbidden:
            raise ValueError(
                f"{self.name.value} input model declares forbidden LLM field(s): "
                f"{sorted(forbidden)}"
            )
