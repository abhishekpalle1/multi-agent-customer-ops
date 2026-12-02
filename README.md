# multi-agent-customer-support

> A governed multi-agent customer-support system with deterministic authorization, policy RAG, safe tool execution, evaluation, and observability.

This is a **synthetic** customer-support system built to demonstrate governed multi-agent AI
engineering. It is not a generic chatbot and it is not a production service. Customers,
orders, payments, policies, and providers are all fictional.

Five specialized agents (Triage, Order, Policy, Resolution, Action) run under a
**deterministic Python orchestrator**. The agents call eight governed, LLM-facing tools through
a single `ToolRegistry`. Models are Google Gemini, reached through the OpenAI Agents SDK and
Gemini's OpenAI-compatible endpoint. State lives in PostgreSQL 17 with pgvector. Policy
questions are answered with RAG over a versioned policy corpus; retrieved policy is evidence,
never authority.

Everything consequential is deterministic: customer identity, order ownership, refund
amounts, authorization, supervisor approval, idempotent provider execution, and
reconciliation of uncertain outcomes. The system is measured with a 200-case behavioral
evaluation framework, mutation testing, zero-tolerance safety invariants, and
Phoenix/OpenTelemetry tracing.

Deeper references: [architecture](docs/architecture.md) (technical design),
[progress log](docs/progress.md) (implementation history),
[quality gates](docs/quality-gates.md) (evaluation policy),
[observability](docs/observability.md) (tracing), [API and UI](docs/api-ui.md).

## Contents

1. [The engineering problem](#the-engineering-problem)
2. [Architecture at a glance](#architecture-at-a-glance)
3. [Build journey: Phase 0 to Phase 10](#build-journey-phase-0-to-phase-10)
4. [Authority boundaries](#authority-boundaries)
5. [The eight-tool catalog](#the-eight-tool-catalog)
6. [Evaluation-driven debugging case study](#evaluation-driven-debugging-case-study)
7. [Current measured status](#current-measured-status)
8. [Safety and deterministic controls](#safety-and-deterministic-controls)
9. [Policy RAG details](#policy-rag-details)
10. [Observability](#observability)
11. [API and UI](#api-and-ui)
12. [Prerequisites and setup](#prerequisites-and-setup)
13. [Evaluation and quality-gate commands](#evaluation-and-quality-gate-commands)
14. [Repository map](#repository-map)
15. [Known limitations](#known-limitations)
16. [Project status](#project-status)

## The engineering problem

> How can an LLM-based multi-agent system reason flexibly while deterministic services retain
> authority over identity, ownership, policy evidence, monetary calculations, authorization,
> irreversible actions, idempotency, and failure containment?

The design principle:

```text
LLMs propose and reason.
Deterministic Python verifies, authorizes, mutates, and contains failure.
```

An LLM is treated as an untrusted proposer. It never supplies `customer_id`, never
authorizes an action, and never moves money. Prompt instructions are not security controls:
permissions, argument injection, budgets, and authorization are enforced in code.

## Architecture at a glance

```text
Customer / API (POST /chat, authenticated AuthContext)
        │
        ▼
Triage Agent ──▶ RoutingDecision
        │
        ▼
Python orchestrator
   ├─ Order Agent ───────┐   (concurrent when both are needed)
   ├─ Policy Agent ──────┤
   │                     ▼
   │              Resolution Agent ──▶ ProposedAction
   │                     │
   │                     ▼
   │        ActionAuthorizationService (deterministic)
   │            ALLOW / DENY / REQUIRES_APPROVAL
   │                     │
   │                     ▼
   │              Action Agent ──▶ execute_action(action_id)
   │                     │
   │                     ▼
   │        ActionExecutionService (idempotent, outside DB transactions)
   │                     ▼
   └─ provider result / terminal outcome / UNKNOWN → reconciliation
```

Simple requests stop early: order questions end after Order, policy questions end after
Policy, ambiguous requests get a clarification, and explicit human requests escalate directly.

| Agent | Responsibility | Tools |
|---|---|---|
| Triage | Classify the request into one structured `RoutingDecision` | none |
| Order | Retrieve authoritative order facts for the authenticated customer | `list_customer_orders`, `get_order` |
| Policy | Retrieve cited policy evidence | `search_policy` |
| Resolution | Combine intent, order facts, and policy evidence into a proposal | `calculate_refund_amount`, `propose_action`, `escalate_to_human` |
| Action | Coordinate fulfillment of an already-authorized action and report only verified outcomes | `execute_action`, `get_action_status`, `escalate_to_human` |

"Eight" counts **unique catalog entries**. `escalate_to_human` is one shared tool that both
Resolution and Action may call, so the per-agent allowlists sum to nine.

## Build journey: Phase 0 to Phase 10

The project was built in ordered phases, each on its own branch, each ending with a
`docs/progress.md` entry. The sequence is **build → measure → debug → enforce → demonstrate**.
Statements below describe the current repository; history is in
[docs/progress.md](docs/progress.md).

### Phase 0: Foundation

- **Goal:** a verified base before any business logic.
- **Implemented:** Python 3.12 + uv, typed `pydantic-settings` configuration, SQLAlchemy 2.0 with psycopg, Alembic (first migration enables pgvector), a FastAPI app with `GET /health` (app, PostgreSQL, pgvector), a Gemini smoke suite (generation, structured output, tool call, embedding), `tasks.ps1` and `Makefile`, and GitHub Actions CI on an ephemeral PostgreSQL 17 + pgvector service.
- **Decisions:** hosted PostgreSQL for development, no Docker; a separate test database that tests can never confuse with the development one (guards refuse equal databases and destructive resets need explicit opt-in); Supabase used only as plain PostgreSQL; provider-sensitive packages pinned exactly.
- **Why it matters:** every later claim rests on reproducible environments, secret-free CI, and test-database safety.
- **Where:** `src/support_ops/config.py`, `src/support_ops/db/`, `alembic/`, `.github/workflows/ci.yml`.

### Phase 1: Deterministic domain model

- **Goal:** put business truth in code before any model exists.
- **Implemented:** strict Pydantic contracts and enums, a `Decimal`-only `Money` type, a refund calculator with exact cent proration, an executable policy engine (rules such as `RET-3.1`, `DMG-4.2`, `CAN-5.1`), an action state machine, and the SQLAlchemy schema with an append-only refund ledger.
- **Decisions:** no LLM code at all; time is injected, never read from the clock; contradictory facts raise errors instead of being clamped.
- **Why it matters:** no LLM owns business truth. Agents can only propose against rules that deterministic code evaluates.
- **Where:** `src/support_ops/domain/`, `src/support_ops/db/schema.py`.

### Phase 2: Synthetic customer-support world

- **Goal:** realistic, safe, reproducible data.
- **Implemented:** a deterministic generator (dataset `p2-v1`, seed `20261101`) producing 625 orders and 30 golden scenarios, plus synthetic policy prose and a manifest with fingerprints.
- **Decisions:** fictional people and `@example.test` emails only; seeding refuses to overwrite operational data; destructive `reset-seed-*` commands are separately flag-guarded and transactional; every seed is followed by an independent reconciliation against the policy engine and calculator.
- **Why it matters:** golden scenarios are ground truth for authorization, evaluation, and demos.
- **Where:** `src/support_ops/synthetic/`, `data/golden/`, `data/policies/`.

### Phase 3: Authorization and execution

- **Goal:** make the money-moving path deterministic and safe under failure.
- **Implemented:** `ActionAuthorizationService` (`ALLOW`, `DENY`, `REQUIRES_APPROVAL`), `ApprovalService` with supervisor-only `/approvals` endpoints, `ActionExecutionService`, `ReconciliationService`, and deterministic in-memory fake providers with explicit fault modes.
- **Decisions:** refunds above $150.00 need supervisor approval (exactly $150.00 is allowed); semantic-fingerprint idempotency so a replay returns the existing action; the provider is called **outside** any database transaction (lock and revalidate, call the provider, then record the outcome) so a slow external call never holds database locks; a timeout after commit becomes `UNKNOWN` and is resolved only by provider lookup, never by a blind retry; ownership failures disclose no order facts.
- **Why it matters:** this is the authority layer every agent proposal must pass.
- **Where:** `src/support_ops/services/`, `src/support_ops/providers/`, `src/support_ops/domain/authorization.py`.

### Phase 4: Policy RAG

- **Goal:** ground policy answers in cited evidence.
- **Implemented:** deterministic parsing of the policy prose, rule-aware chunking (19 chunks over 6 documents), PostgreSQL full-text retrieval, pgvector retrieval, exact rule-ID lookup, hybrid reciprocal-rank fusion, Gemini embeddings, and a 32-query retrieval benchmark.
- **Decisions:** benchmark-driven selection. Hybrid retrieval was built and measured but vector at 768 dimensions passed the gate while hybrid did not, so production uses exact lookup for explicit rule IDs and vector retrieval otherwise; lexical and hybrid stay available. Each current rule section fits in one chunk.
- **Why it matters:** policy prose is evidence only. The executable policy engine stays authoritative.
- **Where:** `src/support_ops/rag/`, `data/policies/`, `data/golden/policy_retrieval_eval.json`. Details: [Policy RAG](#policy-rag-details).

### Phase 5: Governed tool layer

- **Goal:** a single, auditable boundary between models and business services.
- **Implemented:** `ToolRegistry`, one `ToolSpec` per tool (allowed agents, side-effect class, auth and approval requirements, critical arguments), strict input and output contracts, and a `ToolCallRecord` recorder.
- **Decisions:** `ToolRegistry.invoke` is the only path from a model tool call to a handler, in a fixed order: lookup, agent allowlist, authentication, strict argument validation, run guard, handler, output check, record. Trusted fields such as `customer_id` are injected from `AuthContext` and rejected if a model supplies them. LLM-supplied and injected arguments are recorded separately. Results and exceptions are normalized, so an internal fault is never presented as a business decision. `execute_action` accepts only an authorized `action_id`.
- **Fewer, purposeful tools:** the original design listed 15 tools, which was reduced to 9 and later to 8. Redundant wrappers over the same backend facts (separate payment, tracking, and return lookups) add tool-selection error without adding capability, so they were consolidated or removed while deterministic services kept every capability.
- **Where:** `src/support_ops/tools/`. Catalog: [below](#the-eight-tool-catalog).

### Phase 6: Five-agent orchestration

- **Goal:** let models reason while Python owns the workflow.
- **Implemented:** an `AgentRuntime` adapter over the OpenAI Agents SDK, a Gemini model provider (the only place provider clients are constructed), strict structured outputs for every agent, and a deterministic orchestrator that fans out Order and Policy, fans in to Resolution, calls authorization, and runs Action only after `ALLOW` or approval.
- **Decisions:** a simple Triage handoff cannot express fan-out/fan-in, so Python orchestrates; every stage has bounded turns, tool budgets, and timeouts; stage failures are contained into a typed result instead of raising; final outcomes and customer messages come from captured deterministic evidence, not model prose.
- **Order Agent hardening (found through evaluation, see the [case study](#evaluation-driven-debugging-case-study)):**
  - `list_customer_orders` returns each order's product names, so "my kettle order" can be matched from one call;
  - tool availability is state-dependent: a successful `get_order` retires both Order tools, so the next turn must return its structured answer;
  - ambiguous discovery returns a clarification instead of probing orders;
  - a `not_found` lookup (missing and not-owned look identical) ends the stage without exploring other orders;
  - the Order Agent does not own item selection; Resolution handles item-level scope.
- **Where:** `src/support_ops/agents/`.

### Phase 7: Behavioral evaluation framework

- **Goal:** measure agent behavior against ground truth.
- **Implemented:** a 200-case dataset (120 core / 80 challenge) across routing, order/tools, policy grounding, resolution/arguments, authorization/execution, and safety/adversarial categories; deterministic evaluators for routing, tool selection, arguments, grounding, and outcome; five execution levels (routing, order, policy, resolution, end to end); a scripted offline runtime; a live Gemini mode; and deterministic JSON/Markdown reports.
- **Decisions:** evaluation runs inside a rolled-back transaction on the test database only. Labels were corrected only against ground truth, not to make cases pass.
- **Dataset evolution:** the active contract is `customer-operations-v3`.

  | Version | Change |
  |---|---|
  | V1 | Original taxonomy and tool expectations |
  | V2 | `tracking` consolidated into `order_status` |
  | V3 | Redundant `retrieve_policy_section` removed from tool expectations |

  V1 and V2 are retained unchanged so that saved reports remain attributable to the contract that produced them.
- **Where:** `src/support_ops/evals/`, `data/evals/` ([dataset notes](data/evals/README.md)).

### Phase 8: Observability

- **Goal:** see what a run did, safely.
- **Implemented:** repository-owned OpenTelemetry spans (OpenInference span kinds) over OTLP/HTTP to a local Arize Phoenix: customer operations, stages and agents, model calls, tool calls, retrieval, authorization, execution, and provider calls, plus eval-case spans correlated to reports.
- **Decisions:** telemetry is derived, optional, and non-authoritative. Raw prompts, tool arguments, tool results, and customer text are not exported; attributes come from closed allowlists. Agents SDK tracing stays disabled. Tracing is off by default.
- **Why it matters:** traces exposed the Order Agent's repeated `get_order` calls that logs and reports did not explain.
- **Where:** `src/support_ops/observability/`, [docs/observability.md](docs/observability.md).

### Phase 9: Quality gates and release evaluation

- **Goal:** turn measurements into enforced gates without making CI depend on a paid model.
- **Implemented:** one validated policy file, [evals/quality_gates.toml](evals/quality_gates.toml); deterministic CI gates; a 20-mutant sensitivity suite (M1-M20) proving evaluators and safety checks actually fail when they should; safety invariants S01-S11; dataset and release-suite integrity checks (canonical hashes); separation of harness and infrastructure errors from behavioral failures; and a fixed 100-case release suite (60 core / 40 challenge) run only by a manual, environment-protected, **paid** workflow.
- **Decisions:** live behavioral thresholds are **provisional** and not blocking, and there is **no formal calibrated V3 live baseline**. Offline `200/200` is not live Gemini performance:

  ```text
  offline 200/200  !=  live Gemini performance
  ```

  The offline reference validates orchestration and evaluators. Because offline embeddings are fake, offline runs use an offline-only policy evidence oracle that supplies the required real database sections. The model-facing search query stays realistic, and expected rule IDs are never turned into search terms to guarantee retrieval. The offline reference therefore says nothing about live RAG quality.
- **Where:** `src/support_ops/evals/gates/`, `.github/workflows/`, [docs/quality-gates.md](docs/quality-gates.md).

### Phase 10: API and demo UI

- **Goal:** a thin, safe way to demonstrate the system.
- **Implemented:** `POST /chat`, `GET /cases/{case_id}` (read-only, ownership-scoped), `GET /health` (original health check), `GET /health/live` (process serving), `GET /health/ready` (database, pgvector, and runtime composed), and a same-origin static page (HTML/CSS/vanilla JS, no CDN, no build step).
- **Decisions:** the response is a safe projection of the verified `CustomerOperationResult`. Business outcomes (`denied`, `requires_approval`, `escalated`, `reconciliation_required`) are HTTP 200 with an explicit `outcome`, while contained model or dependency failures are 5xx with a closed `error_code`. There is no streaming, because streamed model text would bypass final verification. The API owns one long-lived provider client, opened with the app and closed on shutdown.
- **Identity:** development-only demo bearer tokens mapped server-side to synthetic customers, disabled by default. **This is not production authentication.**
- **Where:** `src/support_ops/api/`, [docs/api-ui.md](docs/api-ui.md).

## Authority boundaries

| Concern | LLM may do | Deterministic authority |
|---|---|---|
| Identity | Nothing; it never supplies `customer_id` | `AuthContext` built server-side; injected into tools |
| Order ownership | Name an order the customer mentions | Repository queries scoped by customer; not-owned looks identical to not-found |
| Policy evidence | Phrase a search query and interpret cited evidence | Versioned corpus, exact and vector retrieval, citations; executable `PolicyEngine` decides eligibility |
| Refund calculation | Request a calculation, propose an amount as evidence | `Decimal` calculator; authorization recomputes independently |
| Eligibility and authorization | Propose an action | `ActionAuthorizationService` (`ALLOW` / `DENY` / `REQUIRES_APPROVAL`) |
| Provider mutation | Call `execute_action` with an authorized `action_id` | `ActionExecutionService` loads amount, customer, and order from the stored action |
| Idempotency | Nothing | Semantic fingerprint and per-action provider key; duplicates return the existing action |
| Reconciliation | Report the status it is given | `UNKNOWN` resolved only by provider lookup, never a blind retry |
| Safety containment | Nothing | Turn limits, tool budgets, timeouts, run guard, stage failure containment, typed terminal outcomes |

## The eight-tool catalog

| Tool | Agent(s) | Purpose | Authority |
|---|---|---|---|
| `list_customer_orders` | Order | Find the authenticated customer's orders, with product names | READ: deterministic repository, scoped to the customer |
| `get_order` | Order | Order aggregate: items, payment, shipment, refunds, returns | READ: deterministic services |
| `search_policy` | Policy | Cited policy evidence; rule IDs in the query match exactly | READ (evidence only): `PolicyRetrievalService` |
| `calculate_refund_amount` | Resolution | Compute a proposed refund | COMPUTE: `Decimal` calculator; not authoritative |
| `propose_action` | Resolution | Submit a proposal and return the decision | PROPOSE: `ActionAuthorizationService` decides |
| `execute_action` | Action | Execute an authorized action by `action_id` only | MUTATE: `ActionExecutionService` |
| `get_action_status` | Action | Read verified action state | READ: persisted state |
| `escalate_to_human` | Resolution, Action | Create a human handoff | ESCALATE: no business mutation |

The Policy Agent has only `search_policy`. `execute_action` is the only MUTATE tool. Return
labels and case lifecycle updates happen inside deterministic services, not through tools.

## Evaluation-driven debugging case study

This section uses only recorded evidence from the saved evaluation reports and the
[progress log](docs/progress.md).

### The first live run

An experimental full live run of the V1 dataset (200 cases) produced
**31 passed, 169 failed, 0 harness errors**. It was run from a dirty working tree with an
unknown Git SHA, so it is **experimental and not a formal calibrated baseline**.

### Order Agent failure cluster

Of 22 selected Order cases, **all 22 failed with `tool_budget_exhausted`**, each with 4
admitted tool calls. Tracing showed Gemini calling a **successful** `get_order` repeatedly.

- Prompt-only stop instructions did not fix it.
- A request-level trace proved that successful results were reaching Gemini correctly, so
  this was not a data-delivery bug.
- The fix was architectural: deterministic, state-dependent tool availability (a successful
  `get_order` retires both Order tools).
- Related fixes: product names in order discovery, bounded `not_found` behavior, and a
  clarified Order `item_ids` contract.

```text
22-case V1 regression:    0/22 passed  →  12/22 passed
tool_budget_exhausted:    22           →  0
```

Of the nine remaining failures, **none were Order runtime failures**: all were
intent-label disagreements (`tracking` versus `order_status`).

### Intent taxonomy cleanup

`tracking` and `order_status` selected the same route, agents, tools, and authorization
behavior, yet labels overlapped inconsistently across cases. Dataset V2 consolidated them
into `order_status`. This was a **taxonomy correction, not a model improvement**, and should
not be read as one.

### Policy simplification

`retrieve_policy_section` returned nothing `search_policy` did not: every rule section fits
in one chunk, `search_policy` already returns full content, IDs, and citations, and a rule ID
in a query is matched exactly. Retrieval misses were query-quality gaps, not capability gaps.
Dataset V3 removed the redundant tool, leaving the eight-tool catalog. (The underlying
`PolicyRetrievalService.get_section` remains as a deterministic service capability.)

### Five-case Policy live smoke

A five-case V3 Policy smoke run recorded **0/5 passed, 0 `tool_budget_exhausted`**, with
Policy using one or two `search_policy` calls per case. The failures were of three kinds:

- Triage ambiguity (a policy question routed as a return or refund action request);
- unsupported extra citations (more rules cited than the case required). This was measured
  under the earlier semantics that treated every retrieved section as cited, so it conflated
  retrieval noise with agent selection (see "Retrieved, selected, verified and cited evidence");
- retrieval relevance and query quality, including an adversarial case.

The project deliberately did not chase these cases to 5/5. Tuning prompts or queries against
a handful of known cases overfits, a calibrated baseline needs an untouched full run, and
deeper live-model tuning is outside the completed portfolio scope. The result is reported as
it was.

## Current measured status

### Deterministic (free, required in CI)

| Item | Result |
|---|---|
| Active dataset | `customer-operations-v3` |
| Canonical SHA-256 | `bbff4aaa0f34e26f97871990f8219b8361c746ea60fe74f15ebed38b414eb8ff` |
| Cases | 200 (120 core / 80 challenge) |
| Offline reference | 200/200 (120/120 core, 80/80 challenge) |
| Safety invariants S01-S11 | 0 violations |
| Mutation sensitivity | 20/20 mutants killed |
| Harness / infrastructure errors | 0 / 0 |
| Dataset and release-suite integrity | pass |
| Release suite | `release-gemini-v1`, 100 cases (60 core / 40 challenge) |

### Live Gemini (paid, manual)

| Run | Dataset | Result |
|---|---|---|
| Full run, experimental | V1 | 31/200 passed, 169 failed, 0 harness errors (dirty tree, unknown SHA) |
| Focused Order smokes | V1 | Initial 2/4; after the `not_found` and `item_ids` fixes the targeted cases passed (ORD-07 and SAF-12 2/2, ORD-08 1/1, ORD-06 and ORD-17 2/2) |
| Order regression | V1 | 0/22 → 12/22; `tool_budget_exhausted` 22 → 0 |
| Policy smoke | V3 | 0/5; 0 `tool_budget_exhausted`; 1-2 `search_policy` calls per case |
| Formal calibrated V3 baseline | V3 | **None.** Live thresholds are provisional and non-blocking |

V1 and V3 rates are **not directly comparable**: the datasets, tool catalogs, and
intent taxonomies differ, and the runs cover different case subsets. Live results recorded
before evaluator policy `p9-v4` (report schema 3) are also **not comparable** with later ones:
grounding is now scored on verified agent-selected evidence, and earlier live runs used
deterministic fake embeddings for retrieval, so they did not measure production RAG quality
(this includes the 72/200 V3 run). Reports are written to
`evals/reports/`, which is git-ignored.

**Embeddings by mode.** Offline evaluation uses the deterministic `FakeEmbeddingProvider`
(`fake-hash-v1`, 256 dimensions): free, no secrets, no network, and a harness/evaluator check,
not a retrieval-quality measurement. Live evaluation embeds the policy corpus and every query
with the production-equivalent Gemini provider (`EMBEDDING_MODEL`, 768 dimensions, `vector`
retrieval, top-k 5, `policy-retrieval-v2`) inside the rolled-back `TEST_DATABASE_URL`
transaction, and the report records the retrieval identity. A live run therefore adds Gemini
embedding cost to its chat cost: about 19 corpus inputs (one per policy chunk) plus at most four
query embeddings per case. PR CI makes no paid calls.

## Safety and deterministic controls

- **Trusted identity.** `customer_id` comes from `AuthContext`; tool input models that declare a trusted field are rejected at construction, and a model-supplied value is rejected at call time.
- **Ownership checks.** Every lookup is scoped by customer; another customer's order is indistinguishable from a missing one.
- **Amount calculation.** `Decimal` only (never float). The proposed amount is evidence; authorization recomputes the amount from trusted facts.
- **Policy authority.** The executable policy engine decides eligibility. Retrieved prose is evidence; only verified agent-selected sections are exposed as citations.
- **Authorization.** Only `ActionAuthorizationService` authorizes; only `ActionExecutionService` executes. Mutation accepts only an authorized `action_id`.
- **Idempotency.** A semantic fingerprint makes replays return the existing action, and each action has its own provider key.
- **Transaction-safe execution.** Lock and revalidate, call the provider outside any database transaction, then record the outcome. Ledger and audit history are append-only.
- **`UNKNOWN` and reconciliation.** Any provider ambiguity becomes `UNKNOWN`; only a provider lookup resolves it. There are no blind provider retries.
- **Bounded runs.** Turn limits, per-stage tool budgets, a run budget, and timeouts, with failures contained into typed results.
- **Privacy-safe observability.** No raw prompts, tool arguments, tool results, or customer text in telemetry.
- **Secrets.** Read from environment variables only; `.env` is never committed.

## Policy RAG details

`PolicyRetrievalService.retrieve(PolicyQuery)` returns structured, cited `PolicyEvidence`.
See [docs/architecture.md](docs/architecture.md) for the full design.

- **Corpus:** `data/policies/*.md`, parsed deterministically (front matter, one section per executable rule) and validated against the executable rule catalog. Hashes use normalized text so Windows and Linux checkouts agree.
- **Chunks:** one chunk per rule section plus one overview chunk per document: 19 chunks over 6 documents. Ingested policy versions are immutable.
- **Retrieval modes:** exact rule-ID lookup (no embedding call), PostgreSQL full-text (lexical), exact cosine pgvector search (vector), and hybrid reciprocal-rank fusion.
- **Selected mode:** exact lookup for explicit rule IDs; otherwise vector retrieval with `gemini-embedding-2` at 768 dimensions (`policy-retrieval-v2`).
- **Benchmark (live, 32 queries):** vector@768 scored Recall@5 0.969 and MRR 0.902 with 100% exact lookup and no adversarial rank-1 distractors; lexical (R@5 0.750) and hybrid@768 (R@5 0.938) failed the 0.95 gate.
- **Metrics:** Recall@1/3/5, MRR, nDCG@5, distractor intrusions, exact-lookup accuracy.
- **`search_policy`:** returns full section text, rule and section IDs, and citations. Evidence only; it never authorizes.

### Retrieved, selected, verified and cited evidence

Four distinct sets are tracked per run and never conflated:

| Set | Meaning | Authority |
|---|---|---|
| Retrieved | Every rule section `search_policy` returned (the candidate set; may include noise) | Retriever |
| Agent-selected | `PolicyAgentResult.section_ids`, the sections the Policy Agent says support its answer | Policy Agent |
| Verified selected | Selected IDs deterministically proved to be a subset of the retrieved IDs | Deterministic Python |
| Customer-facing `policy_citations` | Verified selected IDs, with citation text and versions taken from the retrieved `PolicyEvidence` | Deterministic Python |

`policy_citations` are **verified agent-selected citations, not the complete retrieval candidate
set**. Raw retrieval candidates are never exposed through the API, and the model never writes
citation text. A `SUFFICIENT` Policy result that selects an ID that was not retrieved fails
closed (`unverified_agent_output`); nothing is silently dropped.

Three different things are measured, and their numbers are not interchangeable:

- **Phase 4 RAG benchmark** (Recall@k, MRR, nDCG on the dedicated 32-query retrieval dataset):
  how good the retriever is.
- **Live-run Retrieval Quality** (evaluation report): whether `search_policy` retrieved the
  required rules during customer-operation cases, and how much unsupported evidence came back.
  Diagnostic only; not a pass/fail check.
- **Policy Agent Grounding** (`grounding.*` checks): whether the agent selected the required
  and supported rules, scored from verified selected IDs only.

Motivating diagnosis: in a live `EVAL-POL-01` run the retriever returned `DMG-4.1` plus noise
(`RPL-6.1`, overview chunks) and the Policy Agent correctly selected only `DMG-4.1`, yet the old
result assembly cited every retrieved rule and `grounding.unsupported` failed the case for
retrieval noise the agent had excluded.

## Observability

Tracing is optional and off by default (`TRACING_ENABLED=false`). Phoenix runs locally
through `uvx` at a pinned version and is never a project dependency.

| Task | Windows | Linux / Codespaces |
|---|---|---|
| Start local Phoenix (foreground) | `.\tasks.ps1 observability-start` | `make observability-start` |
| Trace an offline smoke case | `.\tasks.ps1 observability-smoke` | `make observability-smoke` |
| Trace one offline eval case | `.\tasks.ps1 trace-eval-case EVAL-AUT-10` | `make trace-eval-case CASE=EVAL-AUT-10` |

**Captured:** span structure and timing for operations, agents, model calls, tools,
retrieval, authorization, execution, and provider calls; closed-vocabulary status and
counts. **Not captured:** raw prompts, tool arguments or results, customer text, business
IDs, amounts, or secrets. See [docs/observability.md](docs/observability.md).

## API and UI

| Endpoint | Purpose |
|---|---|
| `POST /chat` | Run one customer operation; returns a safe projection of the verified result |
| `GET /cases/{case_id}` | The caller's own case and action lifecycle |
| `GET /health`, `/health/live`, `/health/ready` | Health, liveness, readiness |
| `/` | Same-origin demo page |

Authentication is **development-only demo bearer tokens** (`DEMO_AUTH_ENABLED`,
`DEMO_AUTH_TOKENS`), disabled by default (401) and **not production authentication**.
`/approvals` stays closed because no supervisor identity exists. A live demo calls Gemini
on every request; tests use scripted runtimes. Details: [docs/api-ui.md](docs/api-ui.md).

| Task | Windows | Linux / Codespaces |
|---|---|---|
| Start API and UI (http://127.0.0.1:8000/) | `.\tasks.ps1 run` | `make run` |
| Smoke-check a running server (no credentials, no model calls) | `.\tasks.ps1 api-smoke` | `make api-smoke` |

## Prerequisites and setup

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if needed; the project requires Python 3.12)
- A PostgreSQL 17 database with the `vector` extension for development (`DATABASE_URL`) and a **separate** one for integration tests (`TEST_DATABASE_URL`). No Docker is needed.
- A Gemini API key for live features (`GEMINI_API_KEY`, `AGENT_MODEL`, `EMBEDDING_MODEL`). Unit tests and offline evaluation need none.

```powershell
Copy-Item .env.example .env        # then fill in .env locally; never commit it
.\tasks.ps1 install                # Linux/Codespaces: make install
.\tasks.ps1 migrate                # alembic upgrade head against DATABASE_URL
.\tasks.ps1 seed-dev               # synthetic data (verified no-op if already present)
.\tasks.ps1 policy-ingest-dev      # embeds the policy corpus with Gemini (needs credentials)
.\tasks.ps1 run                    # http://127.0.0.1:8000/ (demo UI), /health, /docs
```

On Linux or Codespaces use `make <task>` for each line. If script execution is blocked, run
`powershell -ExecutionPolicy Bypass -File .\tasks.ps1 <task>`.

Synthetic data tasks:

| Task | Windows | Linux / Codespaces | Touches |
|---|---|---|---|
| Generate and validate in memory | `.\tasks.ps1 synthetic-validate` | `make synthetic-validate` | no database |
| Seed development | `.\tasks.ps1 seed-dev` | `make seed-dev` | `DATABASE_URL` |
| **Destructive** reset and reseed, development | `.\tasks.ps1 reset-seed-dev` | `make reset-seed-dev` | `DATABASE_URL` |
| Seed test | `.\tasks.ps1 seed-test` | `make seed-test` | `TEST_DATABASE_URL` |
| **Destructive** reset and reseed, test | `.\tasks.ps1 reset-seed-test` | `make reset-seed-test` | `TEST_DATABASE_URL` |

- `reset-seed-*` truncates every business and transactional table (the policy corpus is kept). `reset-seed-dev` requires `APP_ENV=development` and `ALLOW_DEV_DATABASE_RESET=true`; `reset-seed-test` requires `ALLOW_TEST_DATABASE_RESET=true`. The task runners never set these flags for you.
- Plain `seed-*` never erases data; it refuses once operational rows exist.
- Integration tests use only `TEST_DATABASE_URL`, never fall back to `DATABASE_URL`, and refuse to run if both name the same database.

Policy corpus tasks:

| Task | Windows | Linux / Codespaces | Touches |
|---|---|---|---|
| Parse and validate the corpus | `.\tasks.ps1 policy-parse` | `make policy-parse` | nothing |
| Ingest with fake embeddings | `.\tasks.ps1 policy-ingest-test` | `make policy-ingest-test` | `TEST_DATABASE_URL` |
| Ingest with Gemini embeddings | `.\tasks.ps1 policy-ingest-dev` | `make policy-ingest-dev` | `DATABASE_URL`, **Gemini** |
| Read-only retrieval | `.\tasks.ps1 policy-retrieve "query"` | `make policy-retrieve Q="query"` | `DATABASE_URL`, **Gemini** |
| Offline retrieval evaluation (rolled back) | `.\tasks.ps1 policy-eval` | `make policy-eval` | `TEST_DATABASE_URL` |

## Evaluation and quality-gate commands

### Free and deterministic

| Task | Windows | Linux / Codespaces |
|---|---|---|
| Lint (ruff) | `.\tasks.ps1 lint` | `make lint` |
| Type-check (mypy strict) | `.\tasks.ps1 typecheck` | `make typecheck` |
| Tests, excluding `live_llm` | `.\tasks.ps1 test` | `make test` |
| Lint, types, and tests | `.\tasks.ps1 check` | `make check` |
| All deterministic CI gates | `.\tasks.ps1 quality-gate` | `make quality-gate` |
| Validate the eval dataset | `.\tasks.ps1 eval-validate` | `make eval-validate` |
| Dataset and release-suite integrity | `.\tasks.ps1 eval-integrity` | `make eval-integrity` |
| Offline 200-case reference and safety gate | `.\tasks.ps1 eval-gate-offline` | `make eval-gate-offline` |
| Mutation suite and 20/20 gate | `.\tasks.ps1 eval-gate-mutation` | `make eval-gate-mutation` |
| Offline eval run / smoke case | `.\tasks.ps1 eval-run-offline` / `eval-smoke-offline` | `make eval-run-offline` / `eval-smoke-offline` |
| Render a saved report | `.\tasks.ps1 eval-report -- ...` | `make eval-report ARGS='...'` |

Pull requests run `ci.yml` (static and types, unit tests, integration tests, offline
reference and safety, mutation sensitivity) with no secrets and no Gemini calls.

### Paid and live (Gemini calls cost money)

| Task | Windows | Linux / Codespaces |
|---|---|---|
| **PAID** live Gemini smoke tests | `.\tasks.ps1 test-live` | `make test-live` |
| **PAID** live eval (`--all`, `--release-suite`, or a selector is required) | `.\tasks.ps1 eval-run-live -- ...` | `make eval-run-live ARGS='...'` |
| **PAID** fixed 100-case release suite and live gate | `.\tasks.ps1 eval-run-release` | `make eval-run-release` |
| **PAID** live policy retrieval evaluation | `.\tasks.ps1 policy-eval-live` | `make policy-eval-live` |
| **PAID** live embedding-contract probe | `.\tasks.ps1 policy-probe-live` | `make policy-probe-live` |
| **PAID** live retrieval benchmark of all candidate dimensions | `.\tasks.ps1 policy-benchmark-live` | `make policy-benchmark-live` |

The release suite also runs through the manually dispatched, environment-protected
`release-eval.yml`. Live thresholds are provisional; see
[docs/quality-gates.md](docs/quality-gates.md).

**Live pytest tests are opt-in.** Tests marked `live_llm` make paid Gemini calls and may incur
charges. Ordinary `pytest` (including `pytest tests/integration` and `pytest -m live_llm`)
skips them even when `GEMINI_API_KEY` is configured; `GEMINI_API_KEY` alone is never enough.
They run only with `RUN_LIVE_LLM=1`, which `test-live` sets for its pytest process only
(`tests/conftest.py`).

## Repository map

| Path | Contents |
|---|---|
| `src/support_ops/agents/` | Five agent definitions, SDK runtime adapter, the model provider, and the deterministic orchestrator |
| `src/support_ops/domain/` | Enums, contracts, `Money`, refund calculator, policy engine, authorization rules, action state machine |
| `src/support_ops/tools/` | `ToolRegistry`, `ToolSpec`s, the eight-tool catalog, and the tool-call recorder |
| `src/support_ops/services/` | Authorization, approval, execution, reconciliation, and read services behind the tools |
| `src/support_ops/rag/` | Policy parsing, chunking, embeddings, retrieval modes, and retrieval evaluation |
| `src/support_ops/evals/` | Dataset and report contracts, evaluators, offline runtime, runner, mutations, and quality gates |
| `src/support_ops/observability/` | Privacy-restricted OpenTelemetry instrumentation |
| `src/support_ops/api/` | FastAPI app, routes, demo auth, safe projections, and the static demo UI |
| `src/support_ops/synthetic/` | Deterministic synthetic data generator and seeding |
| `src/support_ops/providers/`, `src/support_ops/db/` | Fake payment/return/replacement providers; schema, sessions, and repositories |
| `data/` | Golden scenarios, policy prose, and the versioned evaluation datasets |
| `docs/` | Architecture, progress log, quality gates, observability, and API/UI docs |
| `tests/` | Unit tests (no network, database, or LLM) and integration tests (`TEST_DATABASE_URL`) |
| `evals/` | `quality_gates.toml` (gate policy); saved reports are git-ignored |
| `.github/` | CI and release-evaluation workflows, and repository instructions |

## Known limitations

- A synthetic portfolio project, not a production service; providers are in-memory fakes.
- Authentication is demo bearer tokens only; there is no supervisor identity or approval UI.
- There is no formally calibrated V3 live baseline, and live thresholds are provisional.
- Live behavior depends on Gemini and varies with model and prompt.
- The Policy Agent can cite extra retrieved rules beyond what a case requires.
- RAG retrieval quality depends on the model's query formulation.
- Triage ambiguity remains possible (for example a policy question read as an action request).
- Adversarial or nonexistent rule IDs can reduce retrieval relevance.
- Live evaluations cost money, so release evaluation is manual and gated.
- Deeper live-model tuning is intentionally outside the completed portfolio scope.

## Project status

**Feature-complete for its intended portfolio scope.**

Further model tuning, drift monitoring, production authentication, real providers,
infrastructure deployment, and periodic live evaluation would be production extensions, not
missing portfolio requirements. No release or tag has been created.
