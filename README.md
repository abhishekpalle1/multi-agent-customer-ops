# multi-agent-customer-ops

Policy-grounded multi-agent orchestration for transaction-safe customer operations.
The design is specified in [docs/architecture.md](docs/architecture.md); build status is
tracked in [docs/progress.md](docs/progress.md).

**Current phase: 10 (customer operations API and demo UI).**
Phase 0 provides configuration, PostgreSQL + pgvector connectivity, Alembic, `GET /health`,
the Gemini provider smoke test, and CI. Phase 1 adds the deterministic domain layer
(`src/support_ops/domain/`: enums, Pydantic contracts, refund calculator, executable policy
engine, action state machine), the PostgreSQL schema (`src/support_ops/db/schema.py`), and
migration `0002_create_domain_schema`. Phase 2 adds a deterministic synthetic store
(`src/support_ops/synthetic/`), golden-scenario ground truth (`data/golden/scenarios.json`),
and synthetic policy prose (`data/policies/`). Phase 3 adds deterministic action
authorization, supervisor approval (with the `/approvals` API), execution through fake
providers, idempotency, and reconciliation (`src/support_ops/services/`,
`src/support_ops/providers/`, migration `0003_action_execution_controls`). No Phase 1-3
behavior uses an LLM. Phase 4 adds policy-prose parsing, rule-aware chunking, embeddings,
PostgreSQL full-text + pgvector retrieval (vector default, lexical and hybrid retained), and a retrieval evaluation
(`src/support_ops/rag/`, migration `0004_policy_retrieval`); retrieved policy text is
evidence only and never decides anything.

## Multi-agent run (Phase 6)

Use the in-process orchestrator entry point in
[`src/support_ops/agents/orchestrator.py`](C:/dev/multi-agent-customer-ops/src/support_ops/agents/orchestrator.py).
It runs exactly five agents (Triage, Order, Policy, Resolution, Action) through the
Agents SDK runtime adapter while keeping all business authority in deterministic services
and the Phase 5 `ToolRegistry`.

## Customer operations API and demo UI (Phase 10)

`POST /chat` runs one customer operation through the Phase 6 orchestrator and returns a safe
projection of the verified result; `GET /cases/{case_id}` shows the caller's own case. A
same-origin static page at `/` (no CDN, no build step) is a client of those two endpoints.
Business outcomes such as `denied`, `requires_approval`, `escalated` and
`reconciliation_required` are HTTP 200 with an explicit `outcome`; contained model or
dependency failures are 5xx with a closed `error_code`. Liveness and readiness are
`/health/live` and `/health/ready`. See [docs/api-ui.md](docs/api-ui.md).

Identity uses **development-only demo bearer tokens** mapped server-side to synthetic
customers (`DEMO_AUTH_ENABLED`, `DEMO_AUTH_TOKENS`); it is disabled by default (401) and is
**not production authentication**. A live demo calls Gemini for every request; all tests use
scripted runtimes.

| Task | Windows | Linux / Codespaces |
|---|---|---|
| Start API + UI (http://127.0.0.1:8000/) | `.\tasks.ps1 run` | `make run` |
| Smoke-check a running server (no credentials, no model calls) | `.\tasks.ps1 api-smoke` | `make api-smoke` |
| API/UI unit tests | `uv run --locked pytest tests/unit/api` | same |
| API integration tests (`TEST_DATABASE_URL`) | `uv run --locked pytest tests/integration/api` | same |

## Observability (Phase 8)

Optional OpenTelemetry tracing of customer operations and eval cases (agents, model calls,
tools, retrieval, authorization, execution, provider calls), exported over OTLP/HTTP to a local
[Arize Phoenix](https://github.com/Arize-ai/phoenix) started through `uvx` (pinned version,
never a project dependency). Tracing is off by default (`TRACING_ENABLED=false`); telemetry is
derived, non-authoritative and never contains customer text, business IDs, amounts or secrets.
See [docs/observability.md](docs/observability.md).

| Task | Windows | Linux / Codespaces |
|---|---|---|
| Start local Phoenix (foreground) | `.\tasks.ps1 observability-start` | `make observability-start` |
| Trace offline smoke case into Phoenix | `.\tasks.ps1 observability-smoke` | `make observability-smoke` |
| Trace one offline eval case | `.\tasks.ps1 trace-eval-case EVAL-AUT-10` | `make trace-eval-case CASE=EVAL-AUT-10` |

## Quality gates and release evaluation (Phase 9)

Gate values live in one validated policy file,
[evals/quality_gates.toml](evals/quality_gates.toml), and are explained in
[docs/quality-gates.md](docs/quality-gates.md).

The following are release-blocking now:

- offline reference exactly 200/200 (120 core / 80 challenge);
- S01-S11 = 0;
- 20/20 mutants killed;
- 0 harness and 0 infrastructure errors;
- dataset and release-suite integrity;
- ruff, mypy --strict and tests.

**Live behavioral thresholds are PROVISIONAL / NOT CALIBRATED.** The Gemini pass rate is
recorded but not yet release-blocking until the first untouched 200-case baseline is captured.

| Trigger | What runs | Cost |
|---|---|---|
| PR or push to `develop`/`main` | `ci.yml`: Static and types, Unit tests, Integration tests, Offline reference and safety, Mutation sensitivity | Free, no secrets |
| Manual dispatch + Environment approval | `release-eval.yml`: preflight, then exactly the fixed 100-case release suite | **Paid** (Gemini) |

| Task | Windows | Linux / Codespaces |
|---|---|---|
| All deterministic CI gates locally | `.\tasks.ps1 quality-gate` | `make quality-gate` |
| Dataset + release-suite integrity | `.\tasks.ps1 eval-integrity` | `make eval-integrity` |
| Offline 200-case reference + safety gate | `.\tasks.ps1 eval-gate-offline` | `make eval-gate-offline` |
| Mutation suite + 20/20 gate | `.\tasks.ps1 eval-gate-mutation` | `make eval-gate-mutation` |
| **PAID** fixed release suite + live gate | `.\tasks.ps1 eval-run-release` | `make eval-run-release` |
| Other gate commands (compare, baseline, policy) | `.\tasks.ps1 eval-gate compare --baseline B --candidate C` | `make eval-gate ARGS="..."` |

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed by uv if needed)
- A PostgreSQL 17 database with the `vector` extension for development (`DATABASE_URL`)
  and a **separate** one for integration tests (`TEST_DATABASE_URL`). No Docker is needed.

## Setup

```powershell
Copy-Item .env.example .env   # then fill in .env locally; never commit it
.\tasks.ps1 install           # Linux/Codespaces: make install
.\tasks.ps1 migrate           # alembic upgrade head against DATABASE_URL
.\tasks.ps1 run               # http://127.0.0.1:8000/ (demo UI), /health, /docs
```

If script execution is blocked, run `powershell -ExecutionPolicy Bypass -File .\tasks.ps1 <task>`.

## Verify

| Task | Windows | Linux / Codespaces |
|---|---|---|
| Lint (ruff) | `.\tasks.ps1 lint` | `make lint` |
| Type-check (mypy strict) | `.\tasks.ps1 typecheck` | `make typecheck` |
| Tests, excluding `live_llm` | `.\tasks.ps1 test` | `make test` |
| All of the above | `.\tasks.ps1 check` | `make check` |
| Live Gemini smoke test | `.\tasks.ps1 test-live` | `make test-live` |
| Validate Phase 7 eval dataset | `.\tasks.ps1 eval-validate` | `make eval-validate` |
| Run Phase 7 offline eval harness | `.\tasks.ps1 eval-run-offline` | `make eval-run-offline` |
| Run Phase 7 offline smoke case | `.\tasks.ps1 eval-smoke-offline` | `make eval-smoke-offline` |
| Run Phase 7 live eval harness (`--all`, `--release-suite` or a selector required) | `.\tasks.ps1 eval-run-live -- ...` | `make eval-run-live ARGS='...'` |
| Render a saved eval report | `.\tasks.ps1 eval-report -- ...` | `make eval-report ARGS='...'` |

The active behavioral evaluation dataset is `customer-operations-v3` (200 cases): 120 core and
80 challenge. Distribution is 35 routing, 25 order/tools, 35 policy grounding, 35
resolution/arguments, 35 authorization/execution, and 35 safety/adversarial cases with level
coverage of 35 routing, 30 order, 40 policy, 40 resolution, and 55 end-to-end runs. V2
consolidated the `tracking` intent into `order_status`; V3 only drops the removed
`retrieve_policy_section` tool from tool expectations. `customer-operations-v1` and
`customer-operations-v2` are retained unchanged for historical reports (see
[data/evals/README.md](data/evals/README.md)).

Evaluation policy (enforced from Phase 9; see [docs/quality-gates.md](docs/quality-gates.md)):
- Feature → develop: deterministic/reference checks only (200 cases + mutations + zero safety), 0 Gemini cases.
- Develop → main: the same deterministic checks plus the manually dispatched, Environment-protected
  fixed 100-case Gemini release suite (`src/support_ops/evals/release_suite.py`, exactly 60 core and
  40 challenge); baseline comparison on the same IDs once a baseline is established.
- Initial baseline: one untouched full 200-case Gemini run, after which behavioral thresholds are calibrated.
- Phase 11: periodic full 200-case Gemini evaluation and drift monitoring.

- Unit tests (`tests/unit`) use no network, database, or LLM.
- Integration tests use only `TEST_DATABASE_URL`. They never fall back to `DATABASE_URL`
  and refuse to run if both identify the same logical database. Destructive test setup
  additionally requires `APP_ENV=test` and `ALLOW_TEST_DATABASE_RESET=true`; without both,
  destructive tests (for example the `destructive_db` migration round trip) are skipped with
  the reason shown. Each test session holds a shared advisory lock on the test database and
  destructive tests take it exclusively, so they never overlap another test session.
- Property-based tests use Hypothesis; the derandomized `ci` profile is selected
  automatically when the `CI` environment variable is set.
- Live tests need `GEMINI_API_KEY`, `AGENT_MODEL`, and `EMBEDDING_MODEL`; they are skipped
  when `GEMINI_API_KEY` is unset and are not run by PR CI.

`GET /health` returns `200` when the app is up, PostgreSQL is reachable, and the `vector`
extension is installed, and `503` otherwise.

## Synthetic data (Phase 2)

Dataset `p2-v1`: random seed `20261101` and scenario anchor `2026-11-01T12:00:00Z`. It has
625 orders (25 of them golden) and 30 golden scenarios. Generation is deterministic and uses
no LLM. The people, emails (`@example.test`), products, and transactions are all fictional.

| Task | Windows | Linux / Codespaces | Touches a database? |
|---|---|---|---|
| Generate + validate in memory; check the committed manifest and Phase 3 expectations | `.\tasks.ps1 synthetic-validate` | `make synthetic-validate` | No |
| Regenerate `data/golden/scenarios.json` | `.\tasks.ps1 synthetic-manifest` | `make synthetic-manifest` | No |
| Regenerate `data/golden/phase3_authorization.json` | `.\tasks.ps1 phase3-expectations` | `make phase3-expectations` | No |
| Seed the development database | `.\tasks.ps1 seed-dev` | `make seed-dev` | `DATABASE_URL` |
| **Destructive** reset + reseed of the development database | `.\tasks.ps1 reset-seed-dev` | `make reset-seed-dev` | `DATABASE_URL` |
| Seed the test database | `.\tasks.ps1 seed-test` | `make seed-test` | `TEST_DATABASE_URL` |
| **Destructive** reset + reseed of the test database | `.\tasks.ps1 reset-seed-test` | `make reset-seed-test` | `TEST_DATABASE_URL` |

Safety rules:

- Targets are named (`development`, `test`), never given as URLs. Logs show only a
  sanitized database identity hash.
- The database must already be at a compatible schema (`0002_create_domain_schema`,
  `0003_action_execution_controls`, or `0004_policy_retrieval`). Seeding never migrates.
- `seed-*` inserts into empty tables in one transaction. If the database already holds this
  exact dataset, it is a verified no-op. Otherwise it refuses and changes nothing; once any
  Phase 3 operational row exists (cases, actions, approvals, audit log, outbox, returns,
  replacements), plain seeding always refuses rather than erasing it.
- **`reset-seed-*` truncates every business and transactional table**: customers, orders,
  payments, refunds, cases, actions, approvals, returns, replacements, audit log, and
  outbox. The policy-corpus tables (`policy_docs`, `policy_chunks`,
  `policy_chunk_embeddings`) are kept.
  - The truncate, the reseed, and the reconciliation happen in one transaction, so a failure
    keeps the previous data.
  - `reset-seed-dev` requires `APP_ENV=development` and `ALLOW_DEV_DATABASE_RESET=true`.
  - `reset-seed-test` requires `ALLOW_TEST_DATABASE_RESET=true`.
  - Both refuse when the development and test URLs identify the same database.
  - The task runners never set these flags for you.
- Every seed is followed by an independent reconciliation. It checks the SQL money and
  ledger invariants, compares per-table fingerprints, and re-evaluates every golden scenario
  with the Phase 1 policy engine and refund calculator.
- `check`, `test`, and `migrate` never seed or reset anything. The destructive seed
  integration tests run only against an *empty* test database and leave it empty. If the
  test database holds data (for example after `seed-test`), they are skipped rather than
  deleting it.

## Authorization, approval, and execution (Phase 3)

Deterministic services; no LLM is involved in any decision.

- `ActionAuthorizationService.authorize(auth, proposal)` takes an untrusted `ProposedAction`
  and the trusted `AuthContext`, locks the order in the customer's scope, and returns
  `ALLOW`, `DENY`, or `REQUIRES_APPROVAL` (`domain/authorization.py`, policy
  `p3-auth-2026.11`). Refunds above **$150.00** need supervisor approval; exactly $150.00 is
  allowed. Ownership, case, actor, and cross-order item failures are refused without storing
  an action and without disclosing order facts.
- `ApprovalService` and the supervisor-only `/approvals` endpoints approve or reject the same
  stored action. Without a supervisor identity they **fail closed** (401 anonymous, 403 for
  Phase 10 demo customers); tests override `get_auth_context`.
- `ActionExecutionService.execute(auth, action_id)` revalidates the exact stored calculation,
  calls a provider with the action's idempotency key outside any database transaction, and
  records `succeeded`, `failed`, or `unknown`. `ReconciliationService` resolves `unknown`
  actions by provider lookup only (never a blind retry).
- Providers are deterministic in-memory fakes (`providers/fakes.py`) with explicit
  certainty for every fault mode; there are no real external APIs.
- `data/golden/phase3_authorization.json` holds generated expectations for every Phase 2
  golden scenario (by `scenario_id`, no duplicated facts).

Verification (all included in `check`):

| What | Command |
|---|---|
| Phase 3 unit and Hypothesis tests (no database) | `uv run --locked pytest tests/unit/actions` |
| Phase 3 PostgreSQL integration tests (`TEST_DATABASE_URL`) | `uv run --locked pytest tests/integration/phase3` |
| Including destructive concurrency and `0003` migration tests | set `APP_ENV=test` and `ALLOW_TEST_DATABASE_RESET=true` for that run only |
| Check the committed Phase 3 expectations | `.\tasks.ps1 synthetic-validate` / `make synthetic-validate` |

## Policy retrieval (Phase 4)

`PolicyRetrievalService.retrieve(PolicyQuery)` returns structured, cited `PolicyEvidence`
(`src/support_ops/rag/`). It is **evidence only**: no eligibility, authorization, amount,
approval, or state decision is ever made from retrieved text; the executable
`PolicyEngine` stays authoritative.

- **Corpus:** `data/policies/*.md` are parsed deterministically (front matter, one `##
  <RULE-ID> <heading>` section per executable rule) and validated against the executable
  rule catalog (every rule has prose, every section is a known rule, ruleset versions agree).
  Hashes use normalized text, so Windows (CRLF) and Linux checkouts hash identically.
- **Chunks:** one `rule` chunk per section plus one `overview` chunk per document
  introduction (no `section_id`; identified by its rule family such as `RFD-2`, which is not
  an executable rule): 19 chunks for the 6 documents. IDs are deterministic, e.g.
  `PCH-DAMAGED_ITEMS-V1-DMG-4.2-P0`.
- **Versions:** each policy key is effective on `[effective_from, effective_until)`; a later
  version takes over at its `effective_from`. Ingested versions are immutable (database
  triggers reject UPDATE/DELETE); a changed file for an ingested version fails; corrections
  are new versions.
- **Retrieval:** exact rule-ID lookup (no embedding call), PostgreSQL full-text search
  (`english`, OR-combined terms, `ts_rank`), exact cosine-distance pgvector scan (no ANN
  index for the 19-chunk corpus), and hybrid Reciprocal Rank Fusion (k = 60). Production
  natural-language retrieval defaults to vector search; lexical and hybrid remain implemented
  and directly testable. Embeddings live in `policy_chunk_embeddings`, keyed by
  (chunk, model, dimension).
- **Embeddings:** `FakeEmbeddingProvider` (deterministic hashed bag-of-words, CI) and
  `GeminiEmbeddingProvider` (`EMBEDDING_MODEL` through the OpenAI-compatible endpoint, built
  only by `agents/model_provider.py`).
- **Evaluation:** `data/golden/policy_retrieval_eval.json` (32 labelled queries; executable
  rule relevance, overview relevance, and distractors kept separate). Metrics: Recall@1/3/5,
  MRR, nDCG@5, distractor intrusions, exact lookup accuracy, and per-query failures.
- **Evaluation-driven production choice:** hybrid retrieval was implemented and benchmarked
  (equal-weight plus bounded weighted-RRF variants), but all tested hybrid variants stayed
  below Recall@5 0.95 while vector@768 passed; production now defaults to exact lookup for
  explicit rule IDs, otherwise vector retrieval at 768 dimensions.

| Task | Windows | Linux / Codespaces | Touches |
|---|---|---|---|
| Parse + validate the corpus | `.\tasks.ps1 policy-parse` | `make policy-parse` | nothing |
| Ingest (fake embeddings) into the test DB | `.\tasks.ps1 policy-ingest-test` | `make policy-ingest-test` | `TEST_DATABASE_URL` |
| Ingest (Gemini) into the development DB | `.\tasks.ps1 policy-ingest-dev` | `make policy-ingest-dev` | `DATABASE_URL`, Gemini |
| Read-only retrieval | `.\tasks.ps1 policy-retrieve "query"` | `make policy-retrieve Q="query"` | `DATABASE_URL`, Gemini |
| Offline evaluation (fake, rolled back) | `.\tasks.ps1 policy-eval` | `make policy-eval` | `TEST_DATABASE_URL` |
| Live evaluation of the selected dimension | `.\tasks.ps1 policy-eval-live` | `make policy-eval-live` | `TEST_DATABASE_URL`, Gemini |
| Live embedding-contract probe | `.\tasks.ps1 policy-probe-live` | `make policy-probe-live` | Gemini |
| Live benchmark of all candidate dimensions (artifact written only if a configuration is selected) | `.\tasks.ps1 policy-benchmark-live` | `make policy-benchmark-live` | `TEST_DATABASE_URL`, Gemini |

- Development ingestion requires `APP_ENV=development`, Gemini embeddings, and a selected
  production embedding dimension (`SELECTED_EMBEDDING_DIMENSION` in `rag/config.py`, set
  only from the approved live benchmark). Fake embeddings are never ingested into
  development. Re-running ingestion is a verified no-op.
- Evaluations and benchmarks run against the test database inside a transaction that is
  always rolled back. No command accepts a database URL.
- `check`/`test` use only fake embeddings; live targets and `live_llm` tests are never part
  of PR CI.
