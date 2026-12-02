# Observability and agent tracing (Phase 8)

Phase 8 answers one debugging question:

> What happened during this customer operation, where was time spent, what
> model/tool/retrieval/deterministic work occurred, and why did the run or evaluation fail?

Telemetry is **derived, optional, non-authoritative, safe to lose and privacy-restricted**.
The authoritative records are unchanged: `StageRecord`, `ToolCallRecord`,
`CustomerOperationResult`, `CaseRunRecord` and the evaluation reports. No production code reads
exported telemetry or Phoenix to make a decision, and tracing failures never change a business
result.

## Design

| Concern | Choice |
|---|---|
| Instrumentation | Manual, repository-owned spans (`src/support_ops/observability/`) |
| API / SDK | `opentelemetry-api` + `opentelemetry-sdk` |
| Export | OTLP/HTTP protobuf (`opentelemetry-exporter-otlp-proto-http`) |
| Conventions | OpenInference span kinds (`openinference.span.kind`) and `llm.*` / `tool.name` / `embedding.model_name` keys, written as plain strings; no OpenInference package dependency |
| Model calls | Agents SDK `RunHooks` (`observability/model_hooks.py`) create `llm.<agent>` spans; **Agents SDK tracing stays disabled** |
| Trace UI | Arize Phoenix, local only, run outside the project through `uvx` (never in `pyproject.toml`/`uv.lock`) |
| Provider lifecycle | A private `TracerProvider` owned by `observability/tracing.py`; the global `trace.set_tracer_provider` is never called |

When `TRACING_ENABLED=false` (the default) every span helper is a no-op. Tests, the API and the
offline evaluation run without Phoenix.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `TRACING_ENABLED` | `false` | Master switch |
| `TRACING_EXPORTER` | `otlp_http` | `otlp_http` or `console` |
| `TRACING_SAMPLE_RATIO` | `1.0` | Parent-based ratio sampler, `0.0`–`1.0` |
| `OTEL_SERVICE_NAME` | `support-ops` | `service.name` resource attribute |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | `http://127.0.0.1:6006/v1/traces` | Plain `http` only for a loopback host; no embedded credentials |
| `OTEL_EXPORTER_OTLP_HEADERS` | unset | `key=value,...`; treated as a secret, never logged or exported |
| `PHOENIX_PROJECT_NAME` | `support-ops-local` | `openinference.project.name` resource attribute (the Phoenix project) |
| `GIT_SHA` | unset | Optional. When missing, tracing still initializes and `support.git_sha` is omitted. Task commands set it from `git rev-parse HEAD` |

Endpoint, header and `GIT_SHA` validation applies only when tracing is enabled. The OTLP
exporter itself still honors the standard `OTEL_EXPORTER_OTLP_*` certificate/compression
variables (an OpenTelemetry SDK behavior).

## Running Phoenix locally

Phoenix is pinned to **`arize-phoenix==21.0.0`** in one constant per task runner
(`$PhoenixVersion` in `tasks.ps1`, `PHOENIX_VERSION` in the `Makefile`; a unit test keeps them
equal). It runs on Python 3.12 through `uvx`, isolated from the project environment.

```powershell
# Terminal 1: Phoenix in the foreground (Ctrl+C stops it)
.\tasks.ps1 observability-start

# Terminal 2: verify Phoenix, then trace the offline smoke case EVAL-AUT-10
.\tasks.ps1 observability-smoke

# Any single offline eval case with tracing enabled
.\tasks.ps1 trace-eval-case EVAL-POL-03
```

`observability-start` sets, for the Phoenix process only:

| Variable | Value | Why |
|---|---|---|
| `PHOENIX_WORKING_DIR` | `%LOCALAPPDATA%\support-ops\phoenix` (Makefile: `~/.local/share/support-ops/phoenix`) | Trace data stays outside the repository |
| `PHOENIX_SQL_DATABASE_URL` | `sqlite:///<working dir>/phoenix.db` | Explicit SQLite, so ambient `PHOENIX_POSTGRES_*` variables can never redirect traces |
| `PHOENIX_HOST` / `PHOENIX_PORT` | `127.0.0.1` / `6006` | Loopback only (HTTP, OTLP gRPC and Prometheus bind here) |
| `PHOENIX_ALLOW_EXTERNAL_RESOURCES` | `false` | The UI loads no external assets |
| `PHOENIX_TELEMETRY_ENABLED` | `false` | Phoenix's own product telemetry is off |
| `PHOENIX_DISABLE_AGENT_ASSISTANT` / `PHOENIX_AGENTS_DISABLE_BASH` | `true` / `true` | Trace viewing only: no in-UI agent assistant and no server-side bash (the local server has no authentication) |
| `PHOENIX_ALLOWED_SANDBOX_PROVIDERS` | `NONE` | No code-execution sandboxes |
| `PHOENIX_ENABLE_MCP_SERVER` | `false` | No MCP endpoint |

`observability-smoke` fails fast unless `http://127.0.0.1:6006/arize_phoenix_version` answers
with the pinned version. Tracing variables are set only for the traced child process and restored
afterwards. Spans are exported to `http://127.0.0.1:6006/v1/traces`.

If Phoenix is not running, a traced run still completes normally; the OpenTelemetry SDK logs
`Failed to export spans batch ...` and the spans are dropped (telemetry is safe to lose).

## Span tree

```text
eval.case                                  (evaluation runs only)
├── eval.setup                             (cases with a pre-existing succeeded action)
│   ├── authority.authorize
│   └── authority.execute
│       └── provider.call
└── customer_operation                     (root for API/orchestrator runs)
    ├── agent.triage
    │   └── llm.triage                     (one per model request)
    ├── order_policy_parallel
    │   ├── agent.order
    │   │   ├── llm.order
    │   │   └── tool.<name>
    │   └── agent.policy
    │       ├── llm.policy
    │       └── tool.search_policy
    │           └── rag.policy_search
    │               └── rag.embed_query
    ├── agent.resolution
    │   └── tool.propose_action
    │       └── authority.authorize
    ├── agent.action
    │   └── tool.execute_action
    │       └── authority.execute
    │           └── provider.call
    ├── orchestration.escalation
    └── orchestration.action_status_check
```

Fixed span names live in `SpanName` (`observability/attributes.py`); agent, LLM and tool spans
use `agent.<agent>`, `llm.<agent>` and `tool.<tool name>` (`tool.unknown` for an unknown tool).
Events: `support.budget_refused`, `support.verification_failed`.

## Span status

OpenTelemetry status describes **operational/instrumentation failure**, not negative business
outcomes. Business results are attributes. Status descriptions are never set.

| Situation | Status | Where the outcome is visible |
|---|---|---|
| Authorization `deny` or `requires_approval` | UNSET | `support.authorization.decision`, `support.authorization.reason_code` |
| Provider returns a deterministic rejection | UNSET | `support.provider.outcome=rejected_not_committed`, `support.provider.diagnostic` |
| Provider raises/times out, outcome indeterminate | **ERROR** (`error.type=indeterminate`) | `support.provider.outcome=indeterminate` |
| Execution not executable / replayed / unknown | UNSET | `support.execution.status`, `support.execution.replayed` |
| Tool validation, permission, guard or business refusal | UNSET | `support.tool.status`, `support.tool.error_code`, `support.tool.guard_reason` |
| Tool `unavailable` / `internal_error` | **ERROR** | `support.tool.error_code` |
| Run/stage error `tool_budget_exhausted`, `unverified_agent_output`, `agent_contract_violation`, `action_not_executed` | UNSET | `support.error_code` / `support.stage.error_code` |
| Run/stage error `model_unavailable`, `model_timeout`, `invalid_agent_output`, `turn_limit_exceeded`, `dependency_unavailable`, `internal` | **ERROR** | same, plus `error.type` |
| Policy section not found | UNSET | `support.rag.section_found=false` |
| Unexpected exception crossing a span | **ERROR** (`error.type=<exception class>`) | — |
| Cancellation | **ERROR** (`error.type=cancelled`) | — |
| Eval harness error | **ERROR** (`error.type=harness_error`) on `eval.case` | `eval.harness_error=true` |

`error.type` is always a sanitized exception class name or a closed repository enum value.

## Attributes

Every exported key is a member of `Attr` / `ResourceAttr` in `observability/attributes.py`.

- **Resource:** `service.name`, `service.version`, `deployment.environment.name`,
  `openinference.project.name`, `support.git_sha` (optional), `support.openai_agents.version`.
- **Root (`customer_operation`):** `support.trace_id` (see below), `support.route`,
  `support.outcome`, `support.error_code`, `support.agent_model`, `support.execution_admitted`,
  stage/tool/model-call/citation counts, `support.{order,action,approval,escalation}_present`,
  `support.action.type`, `support.action.status`, `support.escalation.reason_code`.
- **Stages:** `support.stage`, `support.agent`, `support.stage.status`,
  `support.stage.error_code`, `support.stage.model_calls`, `support.stage.tool_calls`,
  `support.stage.budget_refusals`.
- **Model calls:** `llm.model_name`, `llm.provider`, `support.llm.request_index`,
  `support.llm.sdk_requests`, `llm.token_count.{prompt,completion,total}` (only when reported).
- **Tools:** `tool.name`, `support.tool.sequence`, `support.tool.{class,side_effect,permission,
  handler_invoked,status,error_code,guard_reason,exception_type,disposition}`,
  `support.tool.rejected_arg_fields` (catalog field names only),
  `support.tool.rejected_arg_unknown_count`, `support.tool.rejected_arg_path_count`,
  `support.tool.trusted_injected_args` (names only).
- **Retrieval:** `support.rag.{method,top_k,result_count,section_found}`,
  `support.ruleset_version`, `embedding.model_name`.
- **Authority:** `support.authorization.{decision,reason_code,replayed}`,
  `support.execution.{status,replayed}`, `support.provider.{operation,outcome,diagnostic}`.
- **Evaluation:** `eval.report_id`, `eval.case_id`, `eval.category`, `eval.tier`, `eval.mode`,
  `eval.passed`, `eval.harness_error`, `eval.safety_violation_count`, `eval.setup.step_count`.

`support.tool.handler_invoked=true` means the call crossed validation, permission and guards and
entered the deterministic handler; it does not mean an external mutation committed.
`ToolCallRecord.tool_call_id` stays in the application record only; tool spans are identified by
their span context plus `support.tool.sequence`, `tool.name`, `support.stage` and
`support.agent`. `support.provider.diagnostic` is exported because `ProviderDiagnostic` is a
closed repository enum.

## Privacy

Never exported (span names, attributes, events, status descriptions, resources or telemetry
logs): customer messages, prompts and instructions, model input/output, customer-facing
responses, policy/query text, embeddings, raw tool arguments/results, `result_metadata`,
customer/order/item/case/action/approval/run IDs, amounts, provider references, provider tool-call
IDs, `ToolCallRecord.tool_call_id`, idempotency keys, exception messages, stack traces, API keys,
database URLs and OTLP header values. Strings are capped at 128 characters and sequences at 10
items; span attribute/event/link limits are bounded.

**Trace IDs.** `support.trace_id` is exported only for repository-generated forms:
`trace-<32 lowercase hex>` and synthetic eval IDs `trace-eval-(rte|ord|pol|res|aut|saf)-NN`.
Caller-provided trace IDs remain valid for application behavior and authoritative records but are
omitted from telemetry unless they match one of those forms.

Sentinel tests (`tests/unit/observability/`, `tests/integration/agents/test_privacy_sentinels.py`)
fail if any of these values, including an `OTEL_EXPORTER_OTLP_HEADERS` sentinel, appears in
exported spans, resources, telemetry logs or stdout/stderr.

**Policy evidence.** Telemetry never carries raw policy text, tool payloads or retrieved chunk
content. Evaluation reports (not telemetry) record only rule IDs for the separated policy
evidence sets (retrieved, agent-selected, verified selected, customer-facing citations) and the
retrieval identity (embedding provider, model, dimension, method, top-k, configuration version,
corpus fingerprint and embedding-input counts); retrieved rule IDs are retrieval candidates, not
citations. Live embedding calls are bounded by a per-run input budget, and the privacy rule is
unchanged: no query or policy text is exported.

## Report → case → trace correlation

An evaluation report's `report_id` is created when `run_evaluation` starts (same format,
`eval-YYYYmmddHHMMSS`, and same field; only the creation time moved) so every `eval.case` span can
carry it while cases execute. Each `eval.case` span carries `eval.report_id`, `eval.case_id` and
the synthetic `support.trace_id`, and is the parent of that case's `customer_operation`.

## API request → trace correlation (Phase 10)

The API adds no span of its own; `customer_operation` is the root of every `POST /chat` run.
The API generates the trace ID server-side in the exportable `trace-<32 hex>` form and returns
it as `trace_id` in the response (also on a 504 deadline error), so
`support.trace_id == '<trace_id>'` finds the run. Request bodies, headers, demo tokens,
customer messages and business IDs are never exported. The deployable app configures and shuts
down the private tracer in its lifespan only when `TRACING_ENABLED=true`. See
[api-ui.md](api-ui.md).

## Phoenix queries

Open `http://127.0.0.1:6006`, select the `support-ops-local` project, open the **Spans** tab and
use the span filter box. Phoenix 21.0.0 pre-fills that box with `parent_id is None` (root spans
only); clear it first, otherwise filters on child spans (`provider.call`, `tool.*`) match nothing.
Bare dotted attribute names (`eval.case_id`) resolve to the nested attribute path (equivalently
`attributes['eval']['case_id']`); string literals use single quotes and booleans are the Python
literals `True` / `False`. Every filter below was verified against Phoenix 21.0.0.

| Goal | Filter |
|---|---|
| One evaluation case | `eval.case_id == 'EVAL-AUT-10'` |
| Every case of one report | `eval.report_id == 'eval-20261126120000'` |
| Failed evaluation cases | `name == 'eval.case' and eval.passed == False` |
| One application trace | `support.trace_id == 'trace-eval-aut-10'` |
| Operational errors only | `status_code == 'ERROR'` |
| Provider indeterminate outcomes | `support.provider.outcome == 'indeterminate'` |
| Authorization denials | `support.authorization.decision == 'deny'` |
| Refused tool calls | `span_kind == 'TOOL' and support.tool.status == 'error'` |
| Slow model calls | `span_kind == 'LLM' and latency_ms > 2000` |
