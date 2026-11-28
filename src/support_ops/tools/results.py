"""Tool invocation result envelope."""

from enum import StrEnum

from pydantic import SerializeAsAny, model_validator

from support_ops.domain.models import DomainModel
from support_ops.tools.errors import ToolError


class ToolResultStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class ToolResult(DomainModel):
    tool_call_id: str
    tool_name: str
    status: ToolResultStatus
    output: SerializeAsAny[DomainModel] | None = None
    error: ToolError | None = None

    @model_validator(mode="after")
    def _exactly_one_payload(self) -> "ToolResult":
        if (self.output is None) == (self.error is None):
            raise ValueError("Exactly one of output or error must be set.")
        return self
