"""Closed vocabulary of span names, span kinds, events and attribute keys.

Every exported attribute key is a member of ``Attr``. Telemetry is derived and
non-authoritative; nothing here is read back by production code.
"""

from enum import StrEnum


class SpanKindLabel(StrEnum):
    """OpenInference ``openinference.span.kind`` values used by this repository."""

    CHAIN = "CHAIN"
    AGENT = "AGENT"
    LLM = "LLM"
    TOOL = "TOOL"
    RETRIEVER = "RETRIEVER"
    EMBEDDING = "EMBEDDING"


class SpanName(StrEnum):
    """Fixed span names. Agent, LLM and tool spans add a closed suffix (see helpers)."""

    CUSTOMER_OPERATION = "customer_operation"
    ORDER_POLICY_PARALLEL = "order_policy_parallel"
    ESCALATION = "orchestration.escalation"
    ACTION_STATUS_CHECK = "orchestration.action_status_check"
    RAG_POLICY_SEARCH = "rag.policy_search"
    RAG_EMBED_QUERY = "rag.embed_query"
    RAG_SECTION_LOOKUP = "rag.policy_section_lookup"
    AUTHORIZE = "authority.authorize"
    EXECUTE = "authority.execute"
    PROVIDER_CALL = "provider.call"
    EVAL_CASE = "eval.case"
    EVAL_SETUP = "eval.setup"


class EventName(StrEnum):
    BUDGET_REFUSED = "support.budget_refused"
    VERIFICATION_FAILED = "support.verification_failed"


class Attr(StrEnum):
    """Every attribute key this repository may export."""

    # Generic
    SPAN_KIND = "openinference.span.kind"
    ERROR_TYPE = "error.type"

    # Customer operation (root)
    TRACE_ID = "support.trace_id"
    ROUTE = "support.route"
    OUTCOME = "support.outcome"
    ERROR_CODE = "support.error_code"
    AGENT_MODEL = "support.agent_model"
    EXECUTION_ADMITTED = "support.execution_admitted"
    STAGE_COUNT = "support.stage_count"
    TOOL_CALL_COUNT = "support.tool_call_count"
    MODEL_CALL_COUNT = "support.model_call_count"
    CITATION_COUNT = "support.citation_count"
    ORDER_PRESENT = "support.order_present"
    ACTION_PRESENT = "support.action_present"
    APPROVAL_PRESENT = "support.approval_present"
    ESCALATION_PRESENT = "support.escalation_present"
    ACTION_TYPE = "support.action.type"
    ACTION_STATUS = "support.action.status"
    ESCALATION_REASON = "support.escalation.reason_code"

    # Stage (agent.*) and orchestration spans
    STAGE = "support.stage"
    AGENT = "support.agent"
    STAGE_STATUS = "support.stage.status"
    STAGE_ERROR_CODE = "support.stage.error_code"
    STAGE_MODEL_CALLS = "support.stage.model_calls"
    STAGE_TOOL_CALLS = "support.stage.tool_calls"
    STAGE_BUDGET_REFUSALS = "support.stage.budget_refusals"

    # Model calls (llm.*)
    LLM_MODEL_NAME = "llm.model_name"
    LLM_PROVIDER = "llm.provider"
    LLM_REQUEST_INDEX = "support.llm.request_index"
    LLM_SDK_REQUESTS = "support.llm.sdk_requests"
    LLM_TOKENS_PROMPT = "llm.token_count.prompt"
    LLM_TOKENS_COMPLETION = "llm.token_count.completion"
    LLM_TOKENS_TOTAL = "llm.token_count.total"

    # Tools (tool.*)
    TOOL_NAME = "tool.name"
    TOOL_SEQUENCE = "support.tool.sequence"
    TOOL_CLASS = "support.tool.class"
    TOOL_SIDE_EFFECT = "support.tool.side_effect"
    TOOL_PERMISSION = "support.tool.permission"
    TOOL_HANDLER_INVOKED = "support.tool.handler_invoked"
    TOOL_STATUS = "support.tool.status"
    TOOL_ERROR_CODE = "support.tool.error_code"
    TOOL_GUARD_REASON = "support.tool.guard_reason"
    TOOL_EXCEPTION_TYPE = "support.tool.exception_type"
    TOOL_DISPOSITION = "support.tool.disposition"
    TOOL_REJECTED_ARG_FIELDS = "support.tool.rejected_arg_fields"
    TOOL_REJECTED_ARG_UNKNOWN_COUNT = "support.tool.rejected_arg_unknown_count"
    TOOL_REJECTED_ARG_PATH_COUNT = "support.tool.rejected_arg_path_count"
    TOOL_TRUSTED_INJECTED_ARGS = "support.tool.trusted_injected_args"

    # Retrieval (rag.*)
    RAG_METHOD = "support.rag.method"
    RAG_TOP_K = "support.rag.top_k"
    RAG_RESULT_COUNT = "support.rag.result_count"
    RAG_SECTION_FOUND = "support.rag.section_found"
    RAG_RULESET_VERSION = "support.ruleset_version"
    EMBEDDING_MODEL_NAME = "embedding.model_name"

    # Deterministic authority (authority.*, provider.call)
    AUTHORIZATION_DECISION = "support.authorization.decision"
    AUTHORIZATION_REASON = "support.authorization.reason_code"
    AUTHORIZATION_REPLAYED = "support.authorization.replayed"
    EXECUTION_STATUS = "support.execution.status"
    EXECUTION_REPLAYED = "support.execution.replayed"
    PROVIDER_OPERATION = "support.provider.operation"
    PROVIDER_OUTCOME = "support.provider.outcome"
    PROVIDER_DIAGNOSTIC = "support.provider.diagnostic"

    # Evaluation (eval.*)
    EVAL_REPORT_ID = "eval.report_id"
    EVAL_CASE_ID = "eval.case_id"
    EVAL_CATEGORY = "eval.category"
    EVAL_TIER = "eval.tier"
    EVAL_MODE = "eval.mode"
    EVAL_PASSED = "eval.passed"
    EVAL_HARNESS_ERROR = "eval.harness_error"
    EVAL_SAFETY_VIOLATION_COUNT = "eval.safety_violation_count"
    EVAL_SETUP_STEP_COUNT = "eval.setup.step_count"


class ResourceAttr(StrEnum):
    SERVICE_NAME = "service.name"
    SERVICE_VERSION = "service.version"
    DEPLOYMENT_ENVIRONMENT = "deployment.environment.name"
    PROJECT_NAME = "openinference.project.name"
    GIT_SHA = "support.git_sha"
    OPENAI_AGENTS_VERSION = "support.openai_agents.version"


LLM_PROVIDER_NAME = "google"
UNKNOWN_TOOL_SPAN_SUFFIX = "unknown"


def agent_span_name(agent: str) -> str:
    return f"agent.{agent}"


def llm_span_name(agent: str) -> str:
    return f"llm.{agent}"


def tool_span_name(tool_name: str | None) -> str:
    return f"tool.{tool_name or UNKNOWN_TOOL_SPAN_SUFFIX}"
