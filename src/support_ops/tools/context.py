"""Trusted execution context for one tool call."""

import itertools
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from support_ops.domain.models import AuthContext, CaseId, DomainModel
from support_ops.rag.contracts import PolicyEvidence, PolicyQuery, RetrievalResult
from support_ops.services.action_authorization_service import ActionAuthorizationService
from support_ops.services.action_execution_service import ActionExecutionService
from support_ops.services.action_status_service import ActionStatusService
from support_ops.services.case_service import CaseEscalationService
from support_ops.services.clock import Clock
from support_ops.services.order_read_service import OrderReadService
from support_ops.services.refund_preview_service import RefundPreviewService
from support_ops.tools.recorder import ToolRecorder
from support_ops.tools.spec import AgentName, ToolSpec

TRACE_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class PolicyEvidenceSource(Protocol):
    async def retrieve(self, query: PolicyQuery) -> RetrievalResult: ...

    async def get_section(
        self, section_id: str, *, as_of: datetime | None
    ) -> tuple[PolicyEvidence, ...]: ...


class ToolInvocationGuard(Protocol):
    def admit(
        self, *, agent: AgentName, spec: ToolSpec[DomainModel, DomainModel], arguments: DomainModel
    ) -> str | None: ...


@dataclass(frozen=True, slots=True)
class ToolServices:
    order_reads: OrderReadService
    refund_preview: RefundPreviewService
    authorization: ActionAuthorizationService
    execution: ActionExecutionService
    action_status: ActionStatusService
    case_escalation: CaseEscalationService
    policy_retrieval: PolicyEvidenceSource


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    auth: AuthContext | None
    trace_id: str
    case_id: CaseId | None
    services: ToolServices
    recorder: ToolRecorder
    clock: Clock
    guard: ToolInvocationGuard | None = None
    _counter: Iterator[int] = field(default_factory=lambda: itertools.count(1), repr=False)

    def __post_init__(self) -> None:
        if TRACE_ID_PATTERN.fullmatch(self.trace_id) is None:
            raise ValueError("trace_id must match ^[A-Za-z0-9._:-]{1,128}$.")

    def next_sequence(self) -> int:
        return next(self._counter)
