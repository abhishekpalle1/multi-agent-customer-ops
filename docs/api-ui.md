# Customer operations API and demo UI (Phase 10)

Phase 10 exposes the Phase 6 `CustomerOperationOrchestrator` through a small HTTP API and a
same-origin demo page. The API and UI are **adapters**: they validate input, attach a
server-side identity, apply process limits and project the authoritative
`CustomerOperationResult`. They make no business decisions.

```text
browser (static page, same origin)
   │  POST /chat {"message": "..."}  +  Authorization: Bearer <demo token>
   ▼
FastAPI route ── demo token → AuthContext (server-side) ── request limits
   ▼
CustomerOperationOrchestrator (Triage → Order/Policy → Resolution → Action)
   ▼
ToolRegistry → deterministic services (authorization, execution, status, escalation, RAG)
   ▼
CustomerOperationResult  →  safe projection  →  JSON  →  rendered as text
```

## Endpoints

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /` and `/static/*` | none | Demo page (HTML/CSS/vanilla JS shipped in the package) |
| `POST /chat` | customer | Run one customer operation |
| `GET /cases/{case_id}` | customer | The caller's own case and its action lifecycle |
| `GET /health` | none | Phase 0 health (unchanged) |
| `GET /health/live` | none | Process is serving; checks nothing else |
| `GET /health/ready` | none | Database + pgvector reachable and the operation runtime composed |
| `/approvals/*` | supervisor | Phase 3 endpoints, unchanged; no demo identity can reach them |

### `POST /chat`

Request (unknown fields are rejected with 422):

```json
{"message": "My order ORD-DAMAGED-008 arrived damaged. I would like a refund."}
```

`message` is trimmed and must be 1-2,000 characters. There is no `customer_id`, `role`,
`amount`, `action_id`, `trace_id` or idempotency key in the request: identity comes from
authentication, the trace ID is generated server-side, and everything authoritative is
decided by the deterministic services.

Response (a projection of `CustomerOperationResult`):

```json
{
  "run_id": "RUN-…",
  "trace_id": "trace-<32 hex>",
  "outcome": "requires_approval",
  "route": "action_request",
  "customer_message": "Your request is pending supervisor approval.",
  "case_id": "CASE-…",
  "action": {
    "action_type": "refund", "status": "awaiting_approval", "decision": "requires_approval",
    "amount": "799.00", "shipping_amount": "0.00", "currency": "USD",
    "approval_pending": true, "reconciliation_required": false
  },
  "escalation": null,
  "policy_citations": [{"section_id": "RFD-2.2", "citation": "…", "policy_version": "…"}],
  "error_code": null
}
```

Money is serialized as an exact decimal string. `policy_citations` are verified agent-selected
citations (the Policy Agent's selected sections, proven to have been retrieved in the same run),
not the complete retrieval candidate set; retrieval candidates are never returned. `customer_message` is the orchestrator's
deterministic message (agent prose appears only for verified informational answers and
clarification questions, exactly as in Phase 6).

Never returned: agent outputs, stage records, tool-call records, prompts or instructions, the
model name, approval IDs, authorization reason codes, triggered rule IDs, policy keys,
ruleset versions, escalation source, provider references, idempotency keys, database details,
exception messages and stack traces.

### `GET /cases/{case_id}`

Returns `case_id`, `status`, `order_id` and, per action, `action_type`, `status`, `decision`,
`approval_status`, `amount`, `shipping_amount`, `currency`, `reconciliation_required`,
`created_at` and `updated_at`. No action, approval or provider identifiers. A case that does
not exist and a case owned by another customer both return the same 404 `case_not_found`.
The read is served by `CaseQueryService` (`services/case_query_service.py`), which owns the
ownership check.

## Outcome and HTTP semantics

Business outcomes are application-level results, not HTTP errors:

| `outcome` | HTTP | Meaning for the customer |
|---|---|---|
| `completed` | 200 | Verified complete (an action, if any, is `succeeded`) |
| `needs_clarification` | 200 | One more detail is needed |
| `escalated` | 200 | Handed to a person; `case_id` is the reference |
| `denied` | 200 | Verified checks did not allow it; nothing executed |
| `requires_approval` | 200 | Pending supervisor approval; nothing executed or charged |
| `execution_failed` | 200 | The provider definitively failed; no success recorded |
| `reconciliation_required` | 200 | Provider outcome uncertain (`UNKNOWN`); reconciled, never retried blindly |
| `internal_error` | 5xx | Contained failure; body is still the safe projection with `error_code` |

Contained failures map the Phase 6 `RunErrorCode` to a closed API `error_code`:

| `RunErrorCode` | `error_code` | HTTP |
|---|---|---|
| `model_unavailable` | `model_unavailable` | 503 |
| `model_timeout` | `model_timeout` | 504 |
| `dependency_unavailable` | `dependency_unavailable` | 503 |
| `invalid_agent_output`, `turn_limit_exceeded`, `tool_budget_exhausted`, `unverified_agent_output`, `agent_contract_violation`, `action_not_executed` | `agent_failure` | 502 |
| `internal` | `internal_error` | 500 |

Failures before an operation runs use a closed error envelope,
`{"error": {"code": "...", "message": "..."}}`, with fixed messages:

| Code | HTTP | When |
|---|---|---|
| `unauthenticated` | 401 | Missing/unknown token, or demo auth disabled (`WWW-Authenticate: Bearer`) |
| `forbidden` | 403 | Authenticated identity is not allowed (e.g. a customer on `/approvals`) |
| `invalid_request` | 422 | Body/path validation failed; input is never echoed |
| `request_too_large` | 413 | Body above 16 KiB (declared or streamed) |
| `case_not_found` | 404 | Missing or not-owned case |
| `server_busy` | 503 | Concurrency cap reached (`Retry-After: 5`) |
| `service_unavailable` | 503 | Runtime not composed (configuration incomplete) |
| `dependency_unavailable` | 503 | Case lookup database failure |
| `operation_timeout` | 504 | Overall operation deadline exceeded (includes `trace_id`) |
| `internal_error` | 500 | Anything unexpected; only the exception class name is logged |

Authentication is checked before body validation, so anonymous callers never learn
validation details. The Phase 3 approval endpoints now use the same envelope (their status
codes are unchanged; FastAPI's default 422 body, which echoed input, is no longer used).

## Identity: development-only demo tokens

**This is not production authentication.** Phase 10 uses the smallest identity adapter that
is still explicit and server-validated:

- `DEMO_AUTH_TOKENS` (a secret) maps tokens to synthetic customers:
  `CUST-10:<token>,CUST-20:<token>`; tokens are 32-128 characters of `[A-Za-z0-9_-]`.
- `DEMO_AUTH_ENABLED=true` is required, and both settings are refused unless
  `APP_ENV` is `development` or `test`. When disabled (the default) every authenticated
  endpoint returns 401, exactly like the Phase 3 fail-closed dependency.
- Tokens are compared in constant time against every entry. Possession of a token is the
  only credential; the request body, headers other than `Authorization`, and the UI cannot
  choose a customer, role or supervisor identity.
- There are no supervisor tokens. `/approvals` stays closed (401 anonymous, 403 for demo
  customers); the approval UI client is deferred.
- The UI keeps the token in page memory only (no storage or cookies).

Real customer authentication (OIDC/sessions, token lifecycle, supervisor identities) is a
production gap recorded below.

Generate a token locally (never commit it):

```powershell
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

## Composition and lifecycle

`create_app(runtime_factory=...)` makes composition explicit. The deployable
`support_ops.api.main:app` uses `production_runtime`, which in the FastAPI lifespan:

1. configures optional tracing (`TRACING_ENABLED`), shut down on exit;
2. builds the demo authenticator (or `None`);
3. composes, once per process and without network calls: the `DATABASE_URL` engine and
   session factory, `PolicyRetrievalService` (read-only snapshots + Gemini query embeddings
   at the selected dimension via `model_provider.py`), the tool services and registry, the
   Phase 3 provider simulation, and the orchestrator via
   `build_customer_operation_orchestrator` (same Gemini model and SDK runtime as Phase 6);
   one Gemini client serves chat and embeddings and is owned by the returned `ApiRuntime`;
4. never runs migrations or seeds; on shutdown the lifespan awaits `ApiRuntime.aclose()`
   (closing the Gemini client on the serving loop) before tracing and the engine shut down.

If configuration is incomplete the API still starts: `/health/live` is 200,
`/health/ready` is 503 `not_ready`, and `/chat` / `/cases` return 503
`service_unavailable`. Only the failure class name is logged.

Shared per process: settings, engine/session factory, orchestrator (SDK agents are built
once and reused), registry, services, retrieval, simulated providers, authenticator and the
concurrency gate. Created per request inside `orchestrator.run`: `OperationRunScope`, tool
contexts, recorders, sequence counters, run guards, case/action bindings and the
`AuthContext`. A concurrency test drives two customers through one shared orchestrator with
interleaved tool calls and verifies separate trace/run IDs, recorders, counters and
identities.

`create_app()` without a factory composes nothing (tests use their own factory), so tests
never touch `DATABASE_URL` or Gemini.

## Limits, timeouts and cancellation

| Control | Value | Notes |
|---|---|---|
| Message length | 1-2,000 chars | Same bound as `CustomerOperationRequest` |
| Request body | 16 KiB | ASGI middleware; declared and streamed bodies |
| Concurrent operations | `API_MAX_CONCURRENT_OPERATIONS` (default 4) | Process-local; rejects immediately with 503 `server_busy`, never queues |
| Operation deadline | `API_OPERATION_TIMEOUT_SECONDS` (default 300) | Above the orchestrator's own per-stage 60 s timeouts |
| Agent turns/tool budgets | Phase 6 `OrchestrationLimits` | Unchanged |
| Rate limiting | none | The gate is the integration point for a future distributed limiter |

Cancellation semantics:

- A client disconnect does not cancel a running operation; it completes and persists.
- When the deadline fires, the orchestration coroutine is cancelled, but deterministic work
  already running in a worker thread (for example `ActionExecutionService` calling a
  provider) **is not stopped or rolled back**. It finishes and persists `SUCCEEDED`, `FAILED`
  or `UNKNOWN` with the Phase 3/5/6 idempotency and reconciliation guarantees. The 504
  message tells the customer to check case status before retrying; a retried identical
  request is deduplicated by the semantic fingerprint and never executes twice.

## Security and privacy controls

- Same-origin only: no CORS middleware, so no `Access-Control-Allow-*` headers are sent.
- `Content-Security-Policy` on the page: `default-src 'none'; script-src 'self';
  style-src 'self'; img-src 'self'; connect-src 'self'; base-uri 'none';
  form-action 'self'; frame-ancestors 'none'` (no inline script, no eval).
- All responses: `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`,
  `X-Frame-Options: DENY`; operation and error responses add `Cache-Control: no-store`.
- The client renders every server value with `textContent`/`createElement` (tests forbid
  `innerHTML` and similar sinks) and never converts money to floating point.
- Logs: only closed codes and exception class names; never tokens, headers, messages,
  prompts, model output, tool payloads, provider references, idempotency keys, database
  URLs or exception text. Unexpected exceptions are contained by `SafeErrorMiddleware` and
  not re-raised to the server log.
- uvicorn's access log records request paths (including synthetic case IDs on
  `GET /cases/{id}`); run with `--no-access-log` where that matters.

## Observability correlation

The API adds **no span**. `customer_operation` stays the root of every API run, as defined
in [observability.md](observability.md). The API generates the trace ID (`trace-<32 hex>`,
the exportable repository form) and returns it as `trace_id`; in Phoenix filter with
`support.trace_id == '<trace_id>'`. Request bodies, headers, tokens, messages and business
IDs are never exported. Tracing is off by default and not required by any test.

## Local demo

Prerequisites: `DATABASE_URL` migrated, seeded and ingested with Gemini embeddings
(`.\tasks.ps1 migrate`, `seed-dev`, `policy-ingest-dev`), plus `AGENT_MODEL`,
`EMBEDDING_MODEL` and `GEMINI_API_KEY`. A live demo **calls Gemini** for every request.

```dotenv
APP_ENV=development
DEMO_AUTH_ENABLED=true
DEMO_AUTH_TOKENS=CUST-10:<token-a>,CUST-20:<token-b>
# Optional: keep the synthetic scenarios' policy windows (clock starts at 2026-11-01 12:00 UTC)
DEMO_SCENARIO_CLOCK=true
```

```powershell
.\tasks.ps1 run         # http://127.0.0.1:8000/ (UI), /docs (OpenAPI)
.\tasks.ps1 api-smoke   # in another terminal; no credentials, no model calls
```

`DEMO_SCENARIO_CLOCK` swaps the injected `SystemClock` for an `AnchoredClock` starting at the
synthetic `SCENARIO_ANCHOR`; it changes no rule, only the time source, and is refused outside
development/test. Without it, wall-clock time can move seeded orders out of their policy
windows.

Sample requests as `CUST-10` (outcomes depend on the live model):

| Message | Expected shape |
|---|---|
| `Where is my order ORD-DAMAGED-008?` | `order_info`, `completed` |
| `What is your policy for items that arrive damaged?` | `policy_info`, `completed`, citations |
| `My order ORD-DAMAGED-008 arrived damaged. I would like a refund.` | `action_request`; deterministic authorization decides |
| `I would like to speak to a human, please.` | `direct_escalation`, `escalated`, case reference |

```powershell
$h = @{ Authorization = "Bearer $env:DEMO_TOKEN" }
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -Headers $h `
  -ContentType 'application/json' -Body '{"message":"Where is my order ORD-DAMAGED-008?"}'
```

The UI is a demonstration surface, not an operations dashboard: it shows the outcome, the
customer message, the case/action summary, policy citations and a trace/run reference, with
loading, empty and error states. It never shows agent reasoning, prompts, raw outputs or
tool payloads.

## Testing

No test calls Gemini, requires Phoenix, or touches `DATABASE_URL`.

| Suite | Location | Covers |
|---|---|---|
| Unit (no DB/network/LLM) | `tests/unit/api/` | Demo identity, request validation, projection/privacy, outcome→HTTP mapping, error envelope, body limit, busy gate, deadline, composition, readiness, UI page/CSP/a11y/safe-rendering rules, trace-root correlation, concurrency isolation, `api-smoke` |
| Integration (`TEST_DATABASE_URL`) | `tests/integration/api/` | HTTP → real orchestrator → real services: clarification, order info, policy, executed refund, approval, denial, execution failure, UNKNOWN/reconciliation, escalation, cross-customer refusal, model unavailable/timeout/invalid output, invalid request and missing identity, owner-scoped case reads |

The UI was also checked manually in a browser against a canned in-memory runtime: sign-in
errors, loading state, every outcome badge, HTML-injection text rendering, long-text wrapping
at 390 px, case lookup and keyboard focus.

## Known production gaps

- Real customer authentication (OIDC/session management) and supervisor identities; the
  approval UI client.
- Distributed rate limiting, per-customer quotas and abuse detection.
- Streaming progress: deferred because the orchestrator returns one authoritative result and
  exposes no verified intermediate events; streaming agent text would bypass final
  verification.
- Real payment/return/shipping providers (the Phase 3 simulation is in-memory per process).
- Phase 11 online evaluation and monitoring of live API traffic.
