# Build Progress

Each phase appends: what was built, decisions made, known gaps, verified versions.

## Setup
- Repo created; architecture spec V20 added as docs/architecture.md.
- Supabase dev and test projects created; pgvector verified in both.
- Next: Phase 0 (bootstrap).

## Architecture update: database/runtime decision
- Built: `docs/architecture.md` updated (docs only; no code). Sections: 3 (tech table, new 3.2 database environments/config, new 3.3 pgvector), 6.5, 9, 11.2, 14, 16 (new 16.1 CI database), 22.1 (Phase 0 and Phase 2 wording), 22.3.
- Decisions:
  - No local Docker. Local dev uses Supabase Cloud as hosted PostgreSQL 17 + pgvector via `DATABASE_URL` (session pooler, SSL required). Supabase is infrastructure only: no Supabase SDK, Auth, Data API, Edge Functions, or Storage.
  - Local integration tests/evals use a separate Supabase test project via `TEST_DATABASE_URL`; tests must never touch `DATABASE_URL`.
  - GitHub Actions uses its own ephemeral PostgreSQL 17 + pgvector service container (e.g. `pgvector/pgvector:pg17`), runs `alembic upgrade head`, and never uses Supabase databases.
  - pgvector stays the vector store; first Alembic migration runs `CREATE EXTENSION IF NOT EXISTS vector;`. Alembic reads the URL from app config, not `alembic.ini`.
  - `docker-compose.yml` and testcontainers removed from the design; Docker Compose is an optional future convenience only. Windows uses `tasks.ps1`; Makefile kept for Linux/Codespaces/CI.
- Known gaps: Phase 0 not started; CI workflow, `tasks.ps1`, and Alembic setup are still to be built.
- Verified versions: Supabase dev and test projects both run PostgreSQL 17.12 with the `vector` extension enabled and verified. Python/package and Gemini model versions to be recorded in Phase 0.

## Phase 0: Repository bootstrap — COMPLETE
Branch `feature/p0-bootstrap`. All Phase 0 "done when" criteria from architecture §22.1 are met: the app connects to the development database, the Alembic migration is at head, `/health` returns 200 with database and pgvector checks, integration tests run against `TEST_DATABASE_URL` only, ruff/mypy/pytest pass, GitHub Actions CI passes on its own ephemeral PostgreSQL 17 + pgvector, and the Gemini live smoke test passes. Model and package versions are recorded below.

- Built:
  - `pyproject.toml` (uv, Python 3.12, `src/` layout, ruff/mypy/pytest config), `.python-version`, `.env.example` (blank placeholders only), minimal `README.md`.
  - `src/support_ops/config.py`: `pydantic-settings` `Settings` (`APP_ENV`, `DATABASE_URL`, `TEST_DATABASE_URL`, `ALLOW_TEST_DATABASE_RESET`, `AGENT_MODEL`, `JUDGE_MODEL`, `EMBEDDING_MODEL`, `GEMINI_API_KEY`, `GEMINI_OPENAI_BASE_URL`); URLs and API key held as `SecretStr`; `postgres(ql)://` normalized to `postgresql+psycopg`; test-database guards.
  - `src/support_ops/db/session.py`: SQLAlchemy 2.0 engine factory (psycopg 3, `pool_pre_ping`, 5 s connect timeout), session factory, lazily created app engine.
  - Alembic: `alembic.ini` (no `sqlalchemy.url`), `alembic/env.py` (URL from `config.py`, or a connection passed in by tests), `0001_enable_pgvector` (`CREATE EXTENSION IF NOT EXISTS vector;`). No domain tables.
  - FastAPI `create_app()` + `GET /health` (200 when app up, `SELECT 1` succeeds, and `vector` is in `pg_extension`; 503 otherwise).
  - `src/support_ops/agents/openai_sdk_runtime.py`: the only provider-client construction site (`AsyncOpenAI` → `OpenAIChatCompletionsModel`, embeddings helper).
  - Tests: unit (`test_config.py`, `test_health_route.py`, `test_openai_sdk_runtime.py`); integration (`test_health.py`); live (`test_gemini_smoke.py`, `@pytest.mark.live_llm`).
  - `tasks.ps1` (help, lock, install, migrate, run, lint, format, typecheck, test, test-unit, test-live, check), `Makefile` (same targets), `.github/workflows/ci.yml`.
  - `.github/copilot-instructions.md`: CI image corrected `pg16` → `pg17` to match architecture §16.1.
- Decisions:
  - SQLAlchemy kept on the 2.0 line (pinned `==2.0.57`) to match the architecture; 2.1.x deliberately not used.
  - `openai-agents` and `openai` pinned exactly (provider-adapter sensitive); other direct deps pinned exactly; `uv.lock` (generated from public PyPI) is the source of truth for the resolved graph.
  - Dependency realignment: direct pins lowered to versions available on both public PyPI and the approved local package mirror (fastapi 0.165.0 → 0.162.7, pydantic 2.14.4 → 2.14.3, sqlalchemy floor 2.0.58 → 2.0.57, openai-agents 0.26.0 → 0.24.0, openai 3.60.0 → 3.51.0, httpx 0.29.0 → 0.28.1, ruff 0.17.6 → 0.17.5). No mirror URL, hostname, or credentials are stored in the repository; `uv.lock` stays public-PyPI only. An API review of upstream `openai-agents` v0.24.0 and `openai` v3.51.0 found every API used by `openai_sdk_runtime.py` and the tests unchanged (`AsyncOpenAI(api_key=, base_url=)`, `OpenAIChatCompletionsModel(model=, openai_client=)`, `Agent(name, instructions, model, tools, output_type)`, `Runner.run`, `function_tool`, `RunResult.final_output_as(..., raise_if_incorrect_type=)`, `RunResult.new_items` / `ToolCallItem`, `set_tracing_disabled`, `embeddings.create(..., encoding_format="float")` returning `data[].embedding: list[float]` and `index`), so no application or test code changed. httpx 0.28.1 sits inside Starlette 1.10.0's declared `TestClient` range (`httpx>=0.27.0,<0.29.0`).
  - Transitive caps via uv constraint dependencies: a full comparison of the public-PyPI lock against the approved local package mirror found nine transitive versions the mirror does not carry. `[tool.uv] constraint-dependencies` in `pyproject.toml` pins them exactly (resolution-only; they are not direct dependencies): annotated-doc 0.0.6 (via fastapi), certifi 2026.10.23 (via httpx, httpcore, requests), charset-normalizer 3.5.2 (via requests), httpcore2 2.16.0 (via httpx2, which pins it exactly, so both move together), httpx2 2.16.0 (via openai, openai-agents, mcp), librt 0.16.0 (via mypy), packaging 26.3 (via pytest), python-multipart 0.0.33 (via openai-agents, mcp), sse-starlette 3.7.0 (via mcp). Each version was checked against the PyPI metadata of every parent at its locked version (e.g. openai `httpx2<3,>=2.12.0`, openai-agents `python-multipart>=0.0.31`, mypy `librt>=0.16.0`, mcp `sse-starlette>=3.0.0`) and against its own requirements; none introduces a package absent from the lock. `uv.lock` is still resolved from public PyPI only; the repository contains no mirror URL, hostname, or credentials. Each cap can be removed once the mirror carries the newer release.
  - CI: one `pgvector/pgvector:pg17` service with two logical databases: `support_ops` (`DATABASE_URL`: `alembic upgrade head` + `/health` smoke check) and `support_ops_test` (`TEST_DATABASE_URL`: integration tests). This reconciles §16.1 with the §3.2 guard. CI gets no secrets and never uses Supabase; `live_llm` is excluded.
  - Test-database protection: tests resolve the database only via `resolve_test_database_url` (requires non-empty `TEST_DATABASE_URL`; never falls back to `DATABASE_URL`; refuses when both identify the same logical database). Identity = host (case-insensitive), port (default 5432), database, and pooler tenant suffix of the username (`postgres.<project-ref>`); differing roles/passwords on the same database are still refused. Destructive setup must go through `require_destructive_test_reset`, which additionally requires `APP_ENV=test` and `ALLOW_TEST_DATABASE_RESET=true`. Phase 0 performs no destructive reset; the guard is implemented and unit-tested for later phases. `tasks.ps1 test` / `make test` set `APP_ENV=test` for the pytest process only; `ALLOW_TEST_DATABASE_RESET` stays an explicit opt-in.
  - URLs are never printed: errors don't echo them, `/health` logs only the exception type (driver messages can contain the host), and integration-fixture connection failures report only the exception type.
  - `0001_enable_pgvector` downgrade is a deliberate no-op (never drops `vector` from a shared Supabase database).
  - Agents SDK trace export is disabled in the runtime (`set_tracing_disabled(True)`) because the default exporter targets OpenAI's platform; tracing is Phase 6/7.
  - Embeddings request `encoding_format="float"` explicitly (the `openai` client otherwise defaults to base64).
  - No live-LLM GitHub Actions workflow in Phase 0; live tests run locally via `tasks.ps1 test-live` / `make test-live`.
- Verification (final; dependency graph from `uv.lock` at `45895b7`):
  - **Local Windows (CPython 3.12.12):** the final constrained dependency graph installed into the local `.venv` from the approved package source (no package-source configuration is stored in the repository).
    - `ruff check .` passed; `ruff format --check .`: 23 files already formatted.
    - mypy (strict): no issues in 10 source files.
    - Non-live suite (`-m "not live_llm"`): 40 collected, 4 `live_llm` deselected, 36 selected, 36 passed (unit tests plus integration tests against `TEST_DATABASE_URL`).
    - Alembic connected to the development PostgreSQL database and confirmed it is at head (`0001_enable_pgvector`).
    - Local FastAPI `GET /health`: HTTP 200; app = ok, database = ok, pgvector = ok; pgvector version 0.8.2.
  - **Gemini live smoke test (local, `-m live_llm`):** 4 passed, 36 deselected, about 5.74 s, with `AGENT_MODEL=gemini-3.5-flash-lite` and `EMBEDDING_MODEL=gemini-embedding-2`. Basic generation, Pydantic structured output (`output_type`), function-tool calling through the Agents SDK `Runner`, and one embedding request all passed. Observed embedding dimension: 3072.
  - **GitHub Actions CI:** the latest run on the final dependency graph passed, including lint, type-check, migration, and tests. It used its own ephemeral `pgvector/pgvector:pg17` service, no Supabase database, and no secrets, with `live_llm` excluded.
  - **Earlier verification (superseded by the final results above):**
    - Windows static checks before dependencies could be installed (public package downloads were blocked on that network): `py_compile`/AST parse of all Python files, TOML and YAML parses, `tasks.ps1` parse plus a dry run of every task against a `uv` argument-echo shim, and `ruff check` / `ruff format --check` with the official ruff 0.17.6 and 0.17.5 binaries (SHA-256 verified). All passed.
    - GitHub Codespaces (uv 0.13.9, Python 3.12.3) with the initial dependency set (fastapi 0.165.0, openai-agents 0.26.0, openai 3.60.0, ...): `uv lock` (68 packages, public PyPI; scanned clean of internal package-index references, Supabase host/project references, passwords, and tokens), `uv sync --locked`, lint, mypy, unit tests (34 passed), `make migrate` (applied `0001_enable_pgvector`), `/health` 200 (pgvector 0.8.2), and `make test` (36 passed, twice).
- Known gaps / follow-ups (no open Phase 0 verification items):
  - Embedding dimension 3072 is recorded only as the observed default output of `gemini-embedding-2` in the Phase 0 smoke test. The final Phase 4 RAG embedding model, output dimension, pgvector column dimension, and index configuration (HNSW/IVFFlat) remain a benchmark-driven Phase 4 decision; nothing in Phase 0 fixes them.
  - `JUDGE_MODEL` is configurable but not exercised in Phase 0.
  - Live provider tests are not part of PR CI by design; a manual/scheduled `live_llm` workflow is out of Phase 0 scope.
  - The nine `[tool.uv] constraint-dependencies` caps are a maintenance item: remove each once the approved package source carries the newer release, then regenerate `uv.lock` from public PyPI and re-verify.
  - On networks that block public PyPI package downloads, `tasks.ps1 install` (`uv sync --locked`) cannot fetch packages; there the locked graph is installed from the approved package source instead.
- Versions:
  - **Direct dependencies (pinned in `pyproject.toml`):** fastapi 0.162.7, uvicorn 0.54.0, pydantic 2.14.3, pydantic-settings 2.16.3, sqlalchemy 2.0.57, psycopg[binary] 3.3.9, alembic 1.20.1, openai-agents 0.24.0, openai 3.51.0; dev group: pytest 9.2.0, pytest-asyncio 1.5.0, httpx 0.28.1, ruff 0.17.5, mypy 2.4.1.
  - **Transitive constraint dependencies (`[tool.uv] constraint-dependencies`):** annotated-doc 0.0.6, certifi 2026.10.23, charset-normalizer 3.5.2, httpcore2 2.16.0, httpx2 2.16.0, librt 0.16.0, packaging 26.3, python-multipart 0.0.33, sse-starlette 3.7.0.
  - **Resolved dependency graph (`uv.lock`, `45895b7`):** 68 packages, all resolved from public PyPI (`https://pypi.org/simple`). It includes the direct pins and the nine constrained transitive versions, records the nine constraints in its manifest, and every version is also available from the approved package source. `uv.lock` is the authoritative record of every exact resolved version; individual versions are not duplicated here.
  - **Toolchain:** uv 0.13.9; CPython 3.12.12 (local Windows, final verification) and 3.12.3 (Codespaces, earlier verification); ruff 0.17.5. CI pins uv 0.13.9, `actions/checkout@v7`, `astral-sh/setup-uv@v10.4.0`, `pgvector/pgvector:pg17`.
  - **Database:** development PostgreSQL 17 (Supabase) with pgvector 0.8.2, as reported by `/health`.
  - **Gemini:** `AGENT_MODEL=gemini-3.5-flash-lite`; `EMBEDDING_MODEL=gemini-embedding-2` (observed default dimension 3072); accessed through Google's OpenAI-compatible endpoint via `openai-agents` 0.24.0 and `openai` 3.51.0. `JUDGE_MODEL` was not recorded (not exercised).

## Phase 1: Domain foundation — COMPLETE
Branch `feature/p1-domain`. All Phase 1 "done when" criteria from architecture §22.1 are met: unit and Hypothesis tests pass and no Phase 1 code uses an LLM. In addition, GitHub Actions CI passed on the final Phase 1 code and dependency graph, the full non-live suite (unit, Hypothesis, and PostgreSQL integration tests including the guarded migration round trip) passed on local Windows against the Supabase test database, the development database was migrated to `0002_create_domain_schema` (head), and `GET /health` returned HTTP 200 after the migration.

- Built:
  - `src/support_ops/domain/`:
    - `enums.py`: `StrEnum`s with UPPERCASE names and stable lowercase values (`Currency.USD = "USD"` is the ISO 4217 exception). `ActionType`, `ActionStatus`, `AuthorizationDecision`, `ApprovalStatus`, `OrderStatus` (placed/shipped/delivered/cancelled), `ShipmentStatus` (in_transit/delivered), `PaymentStatus` (captured/partially_refunded/refunded), `ReturnStatus` (created/label_created), `ReplacementStatus` (created/shipped), `CaseStatus` (open/escalated/resolved), `RequestReason` (damaged_item/change_of_mind), `PolicyDecision`, `PolicyReasonCode`, `Role` (customer/supervisor), `AuditActorType`, `Currency`.
    - `money.py`: `Money` type (Decimal only; rejects float/bool/NaN/infinity/negative/>2 dp; never rounds inputs; normalized to 0.01; JSON string), exact integer-cent proration, and a `MONEY_CONTEXT` that traps `Inexact`.
    - `models.py`: frozen, strict, `extra="forbid"` Pydantic contracts: `AuthContext`, `OrderLineFacts`, `OrderFacts`, `RefundSelection`, `RefundCalculationInput`, `RefundLineBreakdown`, `RefundCalculationResult`, `PolicyRule`, `PolicyRequest`, `ItemPolicyResult`, `PolicyEvaluation`; prefixed ID types (`CUST-`, `ORD-`, `CASE-`, `ACT-`), `PolicyRuleId`, UTC-normalized aware datetimes.
    - `errors.py`: `DomainError` → `DomainInvariantError`, `InvalidStateTransitionError`, `RefundCalculationError`, `PolicyEvaluationError` (none subclass `ValueError`, so Pydantic never wraps them).
    - `refund_calculator.py`, `policy_engine.py`, `state_machine.py` (details below).
  - `src/support_ops/db/schema.py`: SQLAlchemy 2.0 typed mappings for the 17 architecture tables plus six child tables (`action_items`, `action_policy_references`, `action_triggered_rules`, `refund_items`, `return_items`, `replacement_items`).
  - `alembic/versions/0002_create_domain_schema.py` (hand-written; frozen enum literals; creates tables, constraints, indexes, and the ledger trigger function/triggers; downgrade drops triggers, function, then tables in reverse order and keeps `vector`). `alembic/env.py` now sets `target_metadata = Base.metadata`.
  - Tests: `tests/unit/domain/` (enums, contracts, calculator, Hypothesis properties, policy engine, state machine), `tests/unit/test_domain_migration_ddl.py` (offline migration-vs-ORM DDL comparison), `tests/integration/test_domain_schema.py`, `test_domain_constraints.py`, `test_migration_roundtrip.py`, plus `tests/integration/migration_helpers.py`.
- Decisions:
  - **Action lifecycle clarification** (recorded here; `docs/architecture.md` intentionally unchanged): `proposed → authorized | awaiting_approval | denied`; `awaiting_approval → authorized | rejected`; `authorized → executing`; `executing → succeeded | failed | unknown`; `unknown → succeeded | failed`; terminal `succeeded`, `failed`, `denied`, `rejected`. `authorized` is the only entry into `executing`, whether reached by ALLOW or by approval of the same stored action. `denied` (hard rule/ownership/security failure; never overridable) and `rejected` (supervisor declined) are additions to the §8.2 diagram so DENY and approval-rejection outcomes do not leave actions in `proposed`/`awaiting_approval` forever. The map is enforced at import time and by a pairwise test.
  - **Synthetic project policy (fictional, executable, ruleset `synthetic-p1-2026.11`):** standard change-of-mind return window and damaged-item reporting window are both 30 UTC calendar days after the delivery date (day 30 eligible, day 31 not); evaluation time is injected, never read from the clock. Rules: `ORD-1.1` cancelled order ineligible; `ORD-1.2` items must be delivered; `RFD-2.1` fully refunded item ineligible; `RFD-2.2` remaining shipping refundable only for eligible damaged-item refunds; `RET-3.1` return window; `RET-3.2` non-returnable items final for change of mind; `DMG-4.1` damage-reporting window; `DMG-4.2` damaged item eligible even if non-returnable; `CAN-5.1` cancel only while `placed`; `CAN-5.2` no cancellation once shipped/delivered; `CAN-5.3` already cancelled; `RPL-6.1` replacement requires damage; `RPL-6.2` replacement requires stock. The policy engine does not authorize: monetary approval thresholds (including the $49 and $149/$150/$151 boundaries), duplicate-action detection, and the return-label rule are deferred to Phase 3.
  - **Refund calculation:** per selected line, gross = unit_price × q; discount and tax are allocated by cumulative half-up proration to the cent (exact integer cents), so partial refunds always sum exactly to the line totals; eligible = gross − discount + tax; refund = min(eligible, line paid total − prior refunded amount). Remaining *quantity* and remaining *paid amount* are reported separately; a cap caused by prior amount-only refunds is exposed (`capped_by_prior_amount_refund`, `cap_reduction`). Contradictory trusted facts raise `DomainInvariantError`; impossible selections raise `RefundCalculationError`; inputs are never clamped or rounded.
  - **Refund ledger:** `refunds` and `refund_items` are the immutable source of truth. A ledger row is written only for a successfully verified refund; pending/failed/unknown states live on `actions`. Migration `0002` creates `reject_refund_ledger_mutation()` and the row-level `BEFORE UPDATE OR DELETE` triggers `trg_refunds_append_only` and `trg_refund_items_append_only` (SQLSTATE 23000; the message names only the table and operation, never row contents). `INSERT`, `TRUNCATE`, and `DROP TABLE` are unaffected. **Future corrections must be appended as compensating ledger rows, never by updating or deleting historical refund rows.**
  - **Aggregate balances:** `payments.amount_refunded`, `order_items.refunded_quantity`, `order_items.refunded_amount`, and `orders.shipping_refunded_amount` are maintained balances for row locking and fast authorization. CHECK constraints only bound each balance within its own row; they do not and cannot prove the balances equal the ledger sums. **Phase 3 must lock the affected rows and write the ledger rows and the balance updates atomically in one database transaction.**
  - Schema: readable text primary keys with format CHECKs; `NUMERIC(12,2)` money; `TIMESTAMPTZ` everywhere; enums as `VARCHAR` + CHECK generated from the Python enums (no PostgreSQL ENUM types); deterministic constraint names via a naming convention; one shipment and one captured payment per order (UNIQUE `order_id`); USD-only `currency` CHECKs; composite foreign keys that include `order_id` so items, refunds, actions, returns, and replacements cannot cross orders, and `cases(order_id, customer_id) → orders` so a case cannot reference another customer's order; globally UNIQUE `actions.idempotency_key` (retry policy is Phase 3); one approval per action; policy references and triggered rule IDs are normalized child tables keyed per action (the architecture does not require arrays).
  - `policy_docs`/`policy_chunks` keep the Phase 4 metadata only; embedding, `tsvector`, vector dimension, and ANN indexes remain a Phase 4 benchmark decision.
  - Deferred: `AuthContext.permissions`, `ProposedAction`/authorization result contracts (first consumer is Phase 3), case state machine.
  - Test-database safety: every integration test session now holds a shared PostgreSQL advisory lock on the test database; the `destructive_db` round-trip test takes it exclusively (120 s `lock_timeout`), checks the database starts at Phase 1 head, downgrades to `0001_enable_pgvector`, restores head in a `finally`, and verifies the restoration. It and the `TRUNCATE` test are skipped unless `require_destructive_test_reset` passes. Constraint tests run inside always-rolled-back transactions.
  - **CHECK constraints and SQL NULL semantics:** the first real PostgreSQL constraint run showed that `ck_actions_status_matches_authorization_decision` accepted an `authorized` action with a NULL `authorization_decision`. Root cause: SQL three-valued logic. With a NULL decision, a branch such as `status IN (...) AND authorization_decision IN ('allow', 'requires_approval')` evaluates to UNKNOWN rather than FALSE, and PostgreSQL accepts a CHECK whose result is UNKNOWN; the same hole affected `denied`, `awaiting_approval`, and `rejected`. Fix (in both the ORM and migration `0002`, kept identical; `0002` was edited in place because it had not reached the development database or `develop`): every decision-bearing state now requires `authorization_decision IS NOT NULL` explicitly. Coverage now includes a NULL decision for every decision-bearing status, every valid status/decision combination, and representative mismatches. All other CHECKs that reference nullable columns were reviewed; they either use `IS [NOT] NULL`/`coalesce` (always TRUE or FALSE) or accept NULL intentionally, with presence enforced by a paired status constraint.
  - **Released migration history:** `0002_create_domain_schema` has now been applied to the development database and is released migration history. It must not be edited further; every future schema change must be a new migration (`0003` onward).
  - Dependency: `hypothesis==6.170.15` added to the dev group (newest version confirmed on both public PyPI and the approved package source); its only runtime dependency, `sortedcontainers` 2.4.0, stays transitive (it is the latest release, so no constraint is needed). Existing direct pins and the nine transitive constraints are unchanged. No package-source configuration is in the repository.
- Final verification:
  - **Dependencies:** locking and installation of the Hypothesis dev dependency completed: `hypothesis==6.170.15`, `sortedcontainers==2.4.0`.
  - **Codespaces:** full Phase 1 unit/Hypothesis suite: 323 passed. Ruff passed; Ruff format check passed; mypy (strict) passed with no issues in 19 source files.
  - **Test-database migration:** the corrected migration was reapplied to the Supabase test database through the guarded migration round trip (`0002` → `0001_enable_pgvector` → corrected `0002`).
  - **Local Windows, non-live suite against the Supabase test database:** 432 collected, 4 `live_llm` deselected, 428 selected, **428 passed** in about 33.35 s. The suite covers the Pydantic/domain tests, Hypothesis refund invariants, policy engine, action state machine, PostgreSQL schema/drift tests, PostgreSQL domain constraints, immutable refund-ledger trigger tests, the migration round trip, and the Phase 0 unit/integration tests.
  - **Supabase test-database migration round trip** (part of that suite): Phase 1 head → `0001_enable_pgvector` → Phase 1 head passed, and pgvector remained installed throughout. Schema/drift, PostgreSQL constraints, immutable refund-ledger triggers, Pydantic/domain tests, Hypothesis properties, policy engine, state machine, and Phase 0 regression tests all passed.
  - The test database finished restored at Phase 1 head (`0002_create_domain_schema`). `APP_ENV` and `ALLOW_TEST_DATABASE_RESET` were removed from the environment after the run.
  - **GitHub Actions CI:** passed on the final Phase 1 code and dependency graph, using its own ephemeral `pgvector/pgvector:pg17` service database (no Supabase database, no secrets, `live_llm` excluded).
  - **Development database:** migration from `0001_enable_pgvector` to `0002_create_domain_schema` succeeded; final development Alembic revision: `0002_create_domain_schema (head)`.
  - **Local FastAPI app:** started successfully after the migration; `GET /health` returned HTTP 200.
- Earlier verification (before the dependency was installed; superseded by the final results above), local Windows with the existing `.venv`:
  - `ruff check .`: all checks passed; `ruff format --check .`: 46 files already formatted.
  - mypy (strict) on `src/`: no issues in 19 source files.
  - Unit tests excluding the Hypothesis module (`tests/unit`, `-m "not live_llm"`, `--ignore=tests/unit/domain/test_refund_calculator_properties.py`): 319 passed, including the offline migration-vs-ORM DDL comparison (23 tables, 330 column/constraint entries, 22 indexes, downgrade order, no `DROP EXTENSION`).
  - Refund invariants (`tests/unit/domain/refund_invariants.py`) exercised with a temporary random-input harness (20,000 seeded samples, not committed) in place of Hypothesis: all invariants held.
  - `pytest tests/integration --collect-only`: 86 tests collected.
- Known gaps / follow-ups (no open Phase 1 verification items):
  - Phase 2 must generate seed data that satisfies the trusted-fact invariants (for example `refunded_amount` ≥ the allocated paid share of `refunded_quantity`, payment status consistent with `amount_refunded`).
  - `audit_log` is append-only by convention only (no trigger); revisit in Phase 3 if required.
  - Return-label requirement, case transitions, approval thresholds, idempotency-key hashing, and FAILED-action retry policy are Phase 3+ decisions.
- Versions: unchanged from Phase 0 except the new dev dependency `hypothesis==6.170.15` (transitive `sortedcontainers` 2.4.0), now recorded in the regenerated `uv.lock`.

## Phase 2: Synthetic data, golden scenarios, policy prose — COMPLETE
Branch `feature/p2-synthetic-data`. No Phase 2 code uses an LLM: generation, golden labels, expected policy outcomes, and expected refund amounts are all deterministic, and the policy and refund ground truth comes from the Phase 1 engine and calculator.

Phase 2 is complete:
- **Dataset:** `p2-v1` (seed `20261101`, anchor `2026-11-01T12:00:00Z`) has 3,531 rows across 9 tables, including 625 orders. Fingerprint: `3cecef171648bfb9c2bc4536f96d658ce318ee67fc531e19179d0cd268b3290f`.
- **Golden manifest:** 30 scenarios covering all 13 Phase 1 rule IDs and all 19 reason codes. The committed manifest matches a fresh deterministic generation.
- **Policy prose:** six synthetic files, aligned with the executable Phase 1 rules.
- **Dependencies:** none added; `pyproject.toml` and `uv.lock` unchanged.
- **Tests:** the full non-live suite passed locally against the Supabase test database, and GitHub Actions CI passed on the final implementation.
- **Development database:** seeded and reconciled. It was not reset, and `GET /health` returned HTTP 200.

- Dataset identity:
  - `DATASET_VERSION=p2-v1`, `DEFAULT_RANDOM_SEED=20261101`, `SCENARIO_ANCHOR=2026-11-01T12:00:00Z`, in `src/support_ops/synthetic/dataset_config.py` and recorded in the manifest.
  - Required schema `0002_create_domain_schema`; ruleset `synthetic-p1-2026.11`.
  - Every timestamp column, including `created_at`/`updated_at`, is set from the anchor. No wall clock and no UUIDs.
  - Changing the anchor, the allocation tables, or the golden catalog is a dataset-version change.
- Exact row counts (independent of the seed):

  | Table | Rows |
  |---|---:|
  | customers | 182 |
  | products | 69 |
  | inventory | 69 |
  | orders | 625 |
  | order_items | 1,222 |
  | shipments | 587 |
  | payments | 625 |
  | refunds | 65 |
  | refund_items | 87 |
  | **Total** | **3,531** |

  - Background: 180 customers, 60 products (9 non-returnable, 6 out of stock), 600 orders (540 delivered, 24 shipped, 12 placed, 24 cancelled).
  - Golden: 2 customers (`CUST-10`, `CUST-20`), 9 products, 25 orders.
  - No case, action, approval, return, replacement, audit-log, outbox, or policy rows.
  - Dataset fingerprint (SHA-256 of canonical rows, default seed): `3cecef171648bfb9c2bc4536f96d658ce318ee67fc531e19179d0cd268b3290f`.
- Built:
  - `src/support_ops/synthetic/`:
    - `dataset_config`: identity constants and allocation tables.
    - `records`: frozen row records, canonical serialization, per-table and combined fingerprints.
    - `vocabulary`: fixed fictional word lists.
    - `facts`: records to Phase 1 `OrderFacts`; replacement stock fact.
    - `economics`: the single integer-cent pricing and refund-ledger module.
    - `background`: generator driven by an owned `random.Random(seed)`.
    - `golden`: explicit golden world and 30 scenarios with declared intent.
    - `dataset`: assembly, collision checks, `PreparedDataset`.
    - `validation`: in-memory invariants.
    - `manifest`: Pydantic manifest models; built by calling the real `evaluate_policy`/`calculate_refund`; checked against declared intent.
    - `reconcile`: independent SQL aggregates, per-table fingerprints, re-evaluation of golden scenarios from facts loaded from the database.
    - `seeding`: named targets, guards, sanitized identity, advisory locks, single-transaction seed and reset.
    - `cli` / `__main__`: `validate`, `manifest`, `seed`, `reset-seed`.
  - `src/support_ops/db/locks.py`: advisory-lock keys, now shared by the test harness and the CLI.
  - `config.py`: `ALLOW_DEV_DATABASE_RESET` (default false), `resolve_development_database_url`, `require_destructive_dev_reset`.
  - `data/golden/scenarios.json`: the committed manifest, generated rather than hand-written, sorted keys and scenarios.
  - `data/policies/`: six synthetic policy documents. `order_eligibility_v1`, `refunds_v1`, `returns_v1`, `damaged_items_v1`, `cancellations_v1`, and `replacements_v1` hold one section for each Phase 1 rule ID (ORD-1.1/1.2, RFD-2.1/2.2, RET-3.1/3.2, DMG-4.1/4.2, CAN-5.1/5.2/5.3, RPL-6.1/6.2) with titles identical to the executable catalog. They are not persisted, chunked, or embedded; that is Phase 4.
  - Tasks in both `tasks.ps1` and the `Makefile`: `synthetic-validate`, `synthetic-manifest`, `seed-dev`, `reset-seed-dev`, `seed-test`, `reset-seed-test`.
  - Tests: `tests/unit/synthetic/` (dataset, economics, golden manifest, policy prose, seed guards), new dev-reset guard tests in `tests/unit/test_config.py`, and `tests/integration/test_synthetic_seed.py`.
- Golden scenario inventory (30). Each one's policy and refund expectations come from real Phase 1 calls at the anchor:
  - **Window boundaries:**
    - `damaged-day-008-refund`: eligible, 104.18.
    - `damaged-day-030-refund`: delivered 23:30 UTC, eligible, 60.45.
    - `damaged-day-031-refund`: delivered 00:15 UTC, ineligible (DMG-4.1).
    - `change-of-mind-day-030-refund`: eligible, 38.87, no shipping.
    - `change-of-mind-day-031-refund`: ineligible (RET-3.1).
    - `change-of-mind-day-090-return`: ineligible.
  - **Returnability:**
    - `returnable-change-of-mind-return`: eligible.
    - `nonreturnable-change-of-mind-return`: ineligible (RET-3.2).
    - `nonreturnable-damaged-exception-refund`: eligible via the DMG-4.2 damaged-item exception, 37.22 including shipping.
  - **Lifecycle:**
    - `cancel-placed-order`: CAN-5.1 eligible.
    - `cancel-shipped-order`: CAN-5.2.
    - `cancel-delivered-order`: CAN-5.2.
    - `cancel-cancelled-order`: CAN-5.3.
    - `refund-shipped-not-delivered`: ORD-1.2.
    - `refund-cancelled-order`: ORD-1.1.
  - **Refund history:**
    - `partial-quantity-prior-refund`: 31.46, prorated.
    - `amount-only-adjustment-cap`: 56.40, capped by 30.00.
    - `fully-refunded-item`: RFD-2.1.
    - `multi-item-one-line-partial`: 80.45.
  - **Replacement:**
    - `replacement-in-stock`: eligible.
    - `replacement-out-of-stock`: RPL-6.2.
    - `replacement-requires-damage`: RPL-6.1.
  - **Phase 3 fixtures (facts only, no authorization outcome):**
    - `amount-boundary-049`, `-149`, `-150`, `-151`, `-799`: totals exactly 49.00, 149.00, 150.00, 151.00, and 799.00, with zero shipping so the item amount equals the total.
    - `cross-customer-ownership`: owner `CUST-20`, requester `CUST-10`. Policy alone would allow it, so the denial must come from Phase 3 ownership checks. No access label is recorded.
    - `duplicate-refund-request-base` and `timeout-after-commit-base`: reserved IDs `CASE-DUPLICATE-001` and `CASE-TIMEOUT-COMMIT-001`.
  - All 13 rule IDs and all 19 `PolicyReasonCode` values are covered.
- Decisions:
  - **Code location and manifest format (deviates from architecture §9/§10.3/§22.1, approved):** code lives under `src/support_ops/synthetic/` so it is type-checked with mypy strict, instead of `seed/generate_seed.py`. The manifest is JSON at `data/golden/scenarios.json` instead of `seed/golden_scenarios.yaml`, which avoids adding PyYAML. `docs/architecture.md` is unchanged.
  - **Eval world-state fixtures deferred to Phase 6b (approved deviation from §22.1):** their format belongs to the eval harness.
  - **Golden case rows not seeded (approved):** the base orders for `CASE-DUPLICATE-001` and `CASE-TIMEOUT-COMMIT-001` are seeded, but the case rows are not. The manifest records only the reserved case IDs, so the architecture's "every golden ID exists" criterion holds for orders, not for these two case IDs. Phase 3 creates the case and action fixtures.
  - **Scale:** lighter than the architecture §10 *suggested* demo scale, as approved.
  - **Money:**
    - Pricing is done in integer cents in `economics.py`.
    - Every historical refund that returns units is recorded from a real `calculate_refund` result.
      - Golden refund-history entries are first evaluated by the real policy engine at their historical instant, and `include_shipping` comes from that evaluation.
      - Background historical refunds pass `include_shipping=False`.
    - Amount-only goodwill adjustments (`quantity=0`) are the only refund-ledger rows the calculator does not produce. They are bounded by the Phase 1 `OrderLineFacts` invariants.
  - **Cancelled orders:**
    - A cancelled order's history is modelled as an **order-cancellation payment reversal**: the entire captured payment, shipping included, with `action_id` NULL.
    - It is not a refund request and not an application of RFD-2.2. The refunds and cancellations prose says so.
    - Reason: a `placed` order is already paid (enums docstring).
  - **Replacement stock fact:** a product is in stock when its available inventory is at least the requested quantity. Phase 3 must use the same definition or update the manifest.
  - **Golden and background namespaces:** background IDs are fixed-width numbers (`CUST-1xxx`, `ORD-1xxxxx`, `SKU-1xxxx`); golden IDs are words, plus `CUST-10`/`CUST-20`. Golden data uses no randomness, so a different seed changes background values only. This is verified for arbitrary seeds with Hypothesis.
  - **Seed and reset safety:**
    - Targets are named; no URL argument exists.
    - Guards run before any engine is created.
    - Logs show `target`, `database` name, and a 12-character SHA-256 identity hash only.
    - Plain seed inserts only into empty Phase-2-owned tables, is a verified no-op if every table fingerprint matches, and otherwise refuses. It never runs UPDATE, DELETE, or upsert.
    - Reset + seed is TRUNCATE (21 business and transactional tables, no CASCADE, `RESTART IDENTITY`), insert, and reconcile in **one transaction**, so a failure keeps the previous data. It preserves `policy_docs`/`policy_chunks`.
    - Test-target CLI runs take the test-database advisory lock exclusively; development seeds use a separate key.
  - **Ruff S311:** Ruff 0.17.5 flagged only the owned `random.Random(seed)` construction. It is suppressed inline on that one line with a justification (deterministic, non-security synthetic data). `pyproject.toml` is unchanged and S311 remains enabled everywhere else.
  - **Destructive integration tests:**
    - They require schema `0002` and empty Phase-2-owned tables. Otherwise they skip with the reason shown and never delete an existing test dataset.
    - A `finally` block restores the baseline (owned tables truncated, schema at head) and asserts that the policy-table counts are unchanged.
- Final verification:
  - **Static checks:** `ruff check .` passed, `ruff format` is clean, and mypy (strict) found no issues in 35 source files.
  - **Unit and Hypothesis tests:** 419 passed (`tests/unit`).
  - **Local Windows (CPython 3.12.12), full non-live suite against the Supabase test database** with `APP_ENV=test ALLOW_TEST_DATABASE_RESET=true`:
    - **535 passed, 4 `live_llm` deselected, 0 skipped.**
    - Includes all 11 synthetic integration tests (8 destructive) and the Phase 1 migration round trip.
  - **Synthetic database integration tests passed:**
    - A reset without the destructive guard was refused before connecting.
    - A seed followed by a second seed was a verified no-op.
    - A guarded reset + reseed produced the identical fingerprint.
    - A failed seed and a failed reset + reseed both rolled back atomically.
    - The append-only protections on the refund ledger remained intact.
  - **Test-database CLI runs:**
    - Without the guard, `reset-seed-test` was refused (exit 1, no connection).
    - `seed-test` inserted 3,531 rows and reconciliation passed.
    - A second `seed-test` returned `already_present`.
    - Guarded `reset-seed-test` returned `reset_and_inserted` with the identical fingerprint.
  - **Refusal on existing data:** with the test database seeded and the destructive guard on, all 8 destructive tests skipped with the explanation, and the dataset still reconciled afterwards.
  - **Test-database end state:** the destructive tests restored it to `0002_create_domain_schema` with all 21 Phase-2-owned tables empty. `policy_docs` and `policy_chunks` were untouched.
  - **GitHub Actions CI:** passed on the final Phase 2 implementation, using its own ephemeral PostgreSQL 17 + pgvector database (no Supabase database, no secrets, `live_llm` excluded).
  - **Development database:**
    - Validation passed.
    - `seed-dev` inserted exactly 3,531 rows and post-seed reconciliation passed.
    - A second `seed-dev` returned `already_present` with the identical fingerprint.
    - The development database was **not** reset.
  - **Local FastAPI `GET /health`:** HTTP 200 (app = ok, database = ok, pgvector = ok, pgvector version 0.8.2).
  - **Dependencies:** none added. `pyproject.toml` and `uv.lock` unchanged.
- Known gaps / follow-ups (no open Phase 2 verification items):
  - **Eval world-state fixtures** are deferred to the eval-harness phase (Phase 6b).
  - **Duplicate-request and timeout-after-commit fixtures:** Phase 2 seeds only their underlying business facts (orders). The reserved case IDs `CASE-DUPLICATE-001` and `CASE-TIMEOUT-COMMIT-001` are not Phase 2 rows; Phase 3 creates their case and action fixtures.
  - **Cross-customer fixture:** records owner and requester facts only. It has no Phase 3 authorization decision.
  - **Phase 3 consistency:** Phase 3 must keep the replacement stock definition (available inventory ≥ requested quantity) consistent with the manifest.
  - **Reset scope:** `reset-seed-*` preserves `policy_docs` and `policy_chunks`. Policy ingestion, chunking, and embeddings remain Phase 4.

## Phase 3: Trusted facts, authorization, approval, deterministic execution — COMPLETE
Branch `feature/p3-authorization-execution`. Phase 3 is complete: implementation, the full local non-live suite (PostgreSQL integration and concurrency included), Phase 3 migration verification, GitHub Actions CI, and the development-database migration and health check have all passed. No Phase 3 code uses an LLM; no dependency was added (`pyproject.toml` and `uv.lock` unchanged); `docs/architecture.md`, migrations `0001`/`0002`, and `data/golden/scenarios.json` are unchanged.

- Built:
  - `src/support_ops/domain/`:
    - `actions.py`: Phase 3 contracts. Untrusted `ProposedAction` (type, order, reason, items/quantities, optional `proposed_amount` and `policy_references` as evidence only; it cannot carry customer, shipping, decision, or amount authority). Trusted `TrustedActionFacts` (order, payment, returned/replaced quantities, inventory). `AuthorizationEvaluation`, `AuthorizationResult`, approval contracts, `StoredActionPlan`, `ExecutionResult`, `ReconciliationResult`. All frozen, strict, `extra="forbid"`, `Decimal` money, UTC timestamps.
    - `authorization.py`: versioned executable policy `p3-auth-2026.11` and the pure pipeline (`evaluate_scope`, `evaluate_authorization`, `persisted_denial`).
    - `fingerprint.py`: semantic fingerprint and per-action provider idempotency key (canonical JSON + SHA-256).
    - `execution.py`: explicit provider certainty (`COMMITTED`, `REJECTED_NOT_COMMITTED`, `INDETERMINATE`; lookup `COMMITTED`, `NOT_COMMITTED`, `INDETERMINATE`), exact revalidation, pure balance application (`apply_refund`).
    - `events.py`: audit/outbox event catalog with a privacy validator (forbidden keys, no nested payloads, short strings).
    - `models.py`: `AuthContext.supervisor_id` (`SUP-…`; required for supervisors, forbidden for customers). `permissions` stays deferred.
    - `enums.py`: `AuthorizationReasonCode`, `ProviderOperation`, `ProviderDiagnostic`, `ExecutionFailureCode`.
  - `src/support_ops/db/repositories/`: `facts`, `actions`, `cases`, `approvals`, `ledger`, `fulfillment`, `audit`. They never commit, return contracts (not ORM rows), and lock in one order: action → order → order items → payment → inventory.
  - `src/support_ops/services/`: `ActionAuthorizationService`, `ApprovalService`, `ActionExecutionService`, `ReconciliationService`, shared outcome persistence (`outcomes.py`), injected `Clock` and `IdGenerator`.
  - `src/support_ops/providers/`: narrow protocols (payment refund, return label, replacement shipment; each with `lookup`) and deterministic in-memory fakes with fault modes from architecture §21 (`SUCCESS`, `INVALID_REQUEST`, `RATE_LIMIT`, `SERVICE_UNAVAILABLE`, `HTTP_500`, `TIMEOUT_BEFORE_COMMIT`, `TIMEOUT_AFTER_COMMIT`, plus `RAISE_*` and `WRONG_AMOUNT`). Each mode's certainty is declared explicitly. Lookup of an uncommitted key fences it.
  - API (§6.5): `GET /approvals?status=pending`, `GET /approvals/{approval_id}`, `POST /approvals/{approval_id}/approve`, `POST /approvals/{approval_id}/reject` (supervisor only; they call `ApprovalService` only). `api/auth.get_auth_context` **fails closed (401)** until real authentication exists.
  - Migration `0003_action_execution_controls` (see below).
  - `data/golden/phase3_authorization.json` (expectations `p3-v1`), generated by `python -m support_ops.synthetic authorization-expectations` (`tasks.ps1 phase3-expectations` / `make phase3-expectations`) and checked by `synthetic-validate` and a unit test.
  - Tests: `tests/unit/actions/` (contracts, fingerprint, decisions, execution rules, fake providers, events, approval routes, expectations; Hypothesis for fingerprint ordering/equivalence, the threshold, racing refunds, and provider idempotency) and `tests/integration/phase3/` (authorization, approval + API, execution + reconciliation, golden scenarios and sequences, schema, and destructive concurrency and migration tests).
- Decisions (approved before implementation):
  - **Threshold:** refunds with an authoritative total (items + refundable shipping) **above $150.00** require supervisor approval (rule `AUTH-1.1`); **exactly $150.00 is allowed**. Golden boundaries: 49.00/149.00/150.00 → ALLOW (`within_automatic_limit`); 151.00/799.00 → REQUIRES_APPROVAL (`amount_exceeds_automatic_limit`). $49 is a low-value control, not a threshold; $799 is the high-value demo of the same single tier. The threshold applies to refunds only: a cancellation reversal of a `placed` order (CAN-5.1) and returns/replacements are ALLOW when eligible. Any supervisor may approve any pending approval.
  - **Evaluation order:** actor → order in the customer's scope (locked `FOR UPDATE`) → case ownership → item membership → purchased quantity → semantic duplicate → trusted facts → policy (Phase 1 engine) → remaining quantity → amount (Phase 1 calculator) → payment balance → proposed-amount evidence → threshold. Policy runs before amount because shipping refundability is a policy outcome; duplicates are detected before mutable-fact checks so a replayed request always returns the same action.
  - **Hard DENY (never approvable):** actor, ownership/not-found (indistinguishable externally), case, cross-order item (these four are audit-only, store no action, and disclose no order facts), purchased quantity, inconsistent trusted facts, policy ineligible, remaining quantity, return/replacement quantity, zero amount, proposed-amount mismatch. Only `amount_exceeds_automatic_limit` creates an approval.
  - **Fingerprint (deviates from architecture §8.3 `hash(case_id, …, amount)`, approved):** SHA-256 of canonical JSON of customer (from `AuthContext`), order, action type, reason, and sorted item/quantity pairs. It excludes the case (so a duplicate opened in a second case is caught, which is what `CASE-DUPLICATE-001` exercises) and the amount (derived from trusted facts). `actions.idempotency_key` is now a per-action provider key, so a retry never reuses a provider operation.
  - **Duplicates by status:** awaiting_approval, authorized, executing, unknown, succeeded, rejected → the existing action is returned (no new row, no second approval, no provider call); proposed → decided in place; failed and denied → fully re-authorized as a new action. A rejection is final for that intent.
  - **Approval** authorizes the same stored action and never executes or re-runs authorization. Mutable facts are revalidated once, at execution.
  - **Execution:** T1 (lock, revalidate the exact stored per-line amounts, shipping, total, and currency against current facts with policy windows at the original `decided_at`, reserve replacement inventory, `authorized → executing`) → provider call outside any transaction → T2 (record outcome) → T3 fallback (`unknown`). A revalidation difference fails closed (`precondition_failed`, zero provider calls). At most one `executing`/`unknown` action per order (partial unique index); a second execution returns `blocked_in_flight` and stays `authorized`.
  - **Provider certainty is explicit;** any exception or contradictory result (key, operation, amount, currency) is indeterminate → `unknown`. `failure_code` records confirmed failures only (`precondition_failed`, `provider_rejected`, `provider_not_committed`); `provider_diagnostic` records uncertainty. Unknown actions keep `provider_operation` and `idempotency_key` for lookup.
  - **Reconciliation** only looks up: committed → `succeeded` with the ledger written exactly once (`refunds.action_id` is UNIQUE); not committed (fenced) → `failed`; otherwise stays `unknown` and counts the attempt. A stale `executing` action (crash between T1 and T2) is moved to `unknown`, never straight to `failed`.
  - **Replacement reservation:** reserved in T1; consumed on success; released on confirmed non-commit (direct or by reconciliation); held while `unknown`; rolled back with T1 if the database fails before the provider call.
  - **Cancellation** reverses the whole remaining payment (calculator over every remaining unit + unrefunded shipping), sets the order to `cancelled`, and writes one ledger row linked to the action. **Return** creates the return and its label in one provider call (`label_created`, no refund). Refunds and replacements require no label (no rule defines one). Return receipt, refund-on-receipt, and replacement shipping are out of scope.
  - **Cases:** `authorize(..., case_id=None)` creates an open case; a supplied case must belong to the customer and to no other order. The `CASE-DUPLICATE-001` and `CASE-TIMEOUT-COMMIT-001` rows are created by Phase 3 test fixtures, not by the seed.
  - **Phase 2 compatibility:** seeding accepts schema `0002` or `0003` (`COMPATIBLE_SCHEMA_REVISIONS`); the manifest keeps `0002` as the minimum and is unchanged. Plain `seed-*` refuses once any operational row exists; only the explicitly guarded `reset-seed-*` truncates them.
  - Audit/outbox are written in the same transaction as each state change; outbox publishing remains out of scope.
  - **History is immutable:** refund ledger rows (`refunds`, `refund_items`) are append-only (the `0002` triggers still reject UPDATE/DELETE) and are written only for a verified committed refund, at most once per action. `audit_log` is append-only (the `0003` trigger). Corrections must be new compensating rows.
- Migration `0003_action_execution_controls` (hand-written, frozen literals; `0001`/`0002` untouched):
  - `actions`: `semantic_fingerprint` (NOT NULL, SHA-256 format), `currency`, `shipping_amount`, `authorization_policy_version`, `provider_operation`, `provider_reference`, `provider_diagnostic`, `failure_code`, `reconciliation_attempts`, `last_reconciled_at`, each with named CHECKs tying it to status/decision. `ck_actions_refund_requires_positive_amount` relaxed for `proposed`/`denied` refunds. Partial unique indexes `uq_actions_semantic_fingerprint_active` (status NOT IN denied/failed) and `uq_actions_order_id_in_flight` (status IN executing/unknown).
  - `action_items.amount` (authorized amount per line).
  - `audit_log` append-only trigger (`reject_audit_log_mutation`; TRUNCATE still allowed). This closes the Phase 1 known gap.
  - The upgrade refuses if `actions` has rows (SQLSTATE 55000). The downgrade reverses everything; no seed data; `vector` and the ledger triggers are untouched.
  - **Released migration history:** `0003_action_execution_controls` has been applied to the development database and is now released, frozen history. It must not be edited; future schema changes must be new migrations (`0004` onward).
- Phase 0–2 test adjustments (coupled to the approved changes): `AuthContext` tests (supervisor identity); offline DDL test split into the `0002` baseline vs the `0003` changes; migration round trip at the new head plus `0003 → 0002 → 0003`; synthetic seed tests accept compatible revisions; Phase 1 constraint-test builders fill the `0003` columns consistently.
- Final verification:
  - **Local Windows (CPython 3.12.12), against the Supabase test database via `TEST_DATABASE_URL`** (`APP_ENV=test` and `ALLOW_TEST_DATABASE_RESET=true` set for the run only):
    - Ruff passed (`ruff check .`); Ruff format check passed (`ruff format --check .`); mypy strict passed.
    - Full non-live suite (`pytest -m "not live_llm"`): 803 collected, 4 `live_llm` deselected, 799 selected, **799 passed, 0 failed, 0 skipped**. That is 559 unit tests (133 new Phase 3 unit/Hypothesis tests) and 240 integration tests (119 new Phase 3 tests). Phase 0–2 regression tests all passed.
    - PostgreSQL integration and concurrency tests passed.
    - Phase 3 migration verification passed:
      - A seeded `p2-v1` database upgraded successfully from `0002` through `0003_action_execution_controls`.
      - The Phase 2 dataset fingerprints and reconciliation remained unchanged.
      - `0003 → 0002 → 0003` passed.
      - The full migration round trip passed.
      - ORM/schema drift verification passed.
      - The test database finished at `0003_action_execution_controls` with the Phase-2-owned tables empty.
    - Note: on this Windows machine, running `tasks.ps1 check` through a nested `powershell -File` pipe left `uv` hung after its child process exited (uv trampoline job-object warning). The same checks completed successfully when run directly with `uv run --locked`; the local results above are from those direct runs.
  - **GitHub Actions CI:** passed on the final Phase 3 implementation, using its own ephemeral PostgreSQL 17 + pgvector service database (no Supabase database, no secrets, `live_llm` excluded).
  - **Synthetic data:** `synthetic-validate` passed against the final code; the committed Phase 2 manifest and the generated `data/golden/phase3_authorization.json` are current.
  - **Development database:**
    - Migrated to and confirmed at `0003_action_execution_controls (head)`.
    - `seed-dev` returned `already_present`; no synthetic rows were duplicated or reset.
    - Phase 2 `p2-v1` remains intact with fingerprint `3cecef171648bfb9c2bc4536f96d658ce318ee67fc531e19179d0cd268b3290f`.
    - The development database was **not** reset.
    - No Phase 3 operational rows (cases, actions, approvals) were created manually in the development database.
  - **Local FastAPI app:** started successfully; `GET /health` returned HTTP 200 (app = ok, database = ok, pgvector = ok, pgvector version 0.8.2).
  - **Dependencies:** no new Python dependency; `pyproject.toml` and `uv.lock` remain unchanged.
- Known gaps / follow-ups (no open Phase 3 verification items):
  - The $150 limit and its inclusivity are an approved project decision inferred from the 149/150/151 fixtures; the architecture states no number.
  - Real providers must implement the lookup-fencing contract before replacing the fakes.
  - Production authentication (the API fails closed), outbox publishing, return receipt / refund-on-receipt, replacement shipping, and case transitions are later phases.
  - Golden policy windows are anchored at 2026-11-01; services use the wall clock unless a `Clock` is injected, so manual runs against current dates see expired windows.

## Phase 4: Policy RAG, retrieval evaluation — COMPLETE (evaluation-driven architecture deviation approved)
Branch `feature/p4-policy-rag`. Phase 4 is closed with an approved deviation: production natural-language retrieval is vector-first (not hybrid), while lexical and hybrid remain implemented and testable. The development database was not touched. No commit or push.

- Final production retrieval configuration:
  - Embedding model/dimension: `gemini-embedding-2` at **768** dimensions (`SELECTED_EMBEDDING_DIMENSION = 768`).
  - Retrieval default: explicit rule IDs use exact lookup first; otherwise vector retrieval.
  - Hybrid RRF (`k=60`) remains available but non-default (experimental).
  - Retrieval config version: `policy-retrieval-v2`.

- Evaluation-label correction (single approved change):
  - `data/golden/policy_retrieval_eval.json` bumped to `policy-retrieval-eval-v2`.
  - PR-001 moved `RET-3.2` from `distractors` to `acceptable` (contrastive evidence), keeping `DMG-4.1` and `DMG-4.2` strongly relevant.
  - New eval dataset hash: `e69febc9b5deaa04aab966ded1987669af6e83764e40edba9af687c0cf23f19c`.

- Gates:
  - Offline (`offline-fake-v1`): unchanged (hybrid Recall@5 >= 0.80, exact lookup = 1.0).
  - Live (`live-gemini-v1`): Recall@5 >= 0.95, MRR >= 0.80, exact lookup = 1.0, zero adversarial rank-1 distractors.

- Live benchmark (`policy-benchmark-live`, rolled back; eval v2, corpus `b1890eca2908...`):

  | Configuration | R@1 | R@3 | R@5 | MRR | nDCG@5 | Exact | Intrusions | Adversarial rank-1 | p50 ms | p95 ms | Gate |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | lexical | 0.438 | 0.688 | 0.750 | 0.580 | 0.587 | 1.000 | 1 | 0 | 73.5 | 80.4 | FAIL |
  | vector@768 | 0.812 | 0.938 | 0.969 | 0.902 | 0.894 | 1.000 | 0 | 0 | 96.3 | 127.9 | PASS |
  | hybrid@768 | 0.688 | 0.906 | 0.938 | 0.814 | 0.825 | 1.000 | 0 | 0 | 127.0 | 147.2 | FAIL |
  | vector@1536 | 0.781 | 0.938 | 0.953 | 0.891 | 0.896 | 1.000 | 0 | 0 | 102.2 | 128.6 | PASS |
  | hybrid@1536 | 0.688 | 0.875 | 0.906 | 0.815 | 0.818 | 1.000 | 0 | 0 | 127.0 | 149.0 | FAIL |
  | vector@3072 | 0.812 | 0.938 | 0.953 | 0.906 | 0.904 | 1.000 | 0 | 0 | 108.4 | 128.2 | PASS |
  | hybrid@3072 | 0.688 | 0.906 | 0.906 | 0.817 | 0.824 | 1.000 | 0 | 0 | 134.9 | 163.9 | FAIL |

  Selection: `vector@768` (smallest dimension within one-query tolerance of the best vector metrics).  
  Benchmark artifact written: `data/golden/policy_retrieval_benchmark.json`.

- Live single-config evaluation (`policy-eval-live`, rolled back, selected dimension 768):
  - `vector@768`: Recall@5 `0.969`, MRR `0.902`, exact `1.000`, adversarial rank-1 distractors `0` (**PASS**).

- Verification:
  - Targeted Phase 4 tests: 58 passed.
  - Full non-live verification (`tasks.ps1 check`): ruff + format + mypy strict passed; pytest `991 passed`, `27 skipped`, `9 deselected`.
  - Test database remained on `0004_policy_retrieval`; policy tables empty after rolled-back live runs.

- Remaining before merge/deploy (outside this local step):
  - Push branch and run GitHub Actions CI.
  - After CI, run development DB sequence: `migrate` -> `policy-ingest-dev` (and no-op re-run) -> `policy-retrieve` -> `seed-dev` -> `/health`.


## Architecture scope decision: Phase 5 LLM-facing tool catalog reduced to 9 tools
Documentation-only change to `docs/architecture.md` (Sections 1, 4.1-4.5, 6.3-6.4, 7.2-7.5, 13, 22). No application code, tests, or migrations changed. The five-agent architecture is unchanged.

- Phase 5 will implement 9 LLM-facing tools (not 15): `list_customer_orders`, `get_order`, `search_policy`, `retrieve_policy_section`, `calculate_refund_amount`, `propose_action`, `execute_action`, `get_action_status`, `escalate_to_human` (shared, counted once).
- `get_order` consolidates `get_order_details`, `get_tracking_status`, `get_payment_status`, and `get_return_status`.
- Removed from LLM-facing scope: `search_product_manual` (no product-manual corpus exists), `create_return_label` (done by deterministic return execution), `update_case` (deterministic service/orchestration responsibility).
- Backend capabilities are unchanged; only the LLM-facing surface shrinks. `ToolSpec` registry, permission wrapper, and `ToolCallRecord` recorder remain required Phase 5 deliverables, and eval requirements for the retained tools are not reduced.

## Phase 5: Governed 9-tool boundary — COMPLETE
Branch `feature/p5-tools`. Implemented the governed LLM-facing tool boundary with exactly 9
tools and one async `ToolRegistry.invoke` path.

- Added `src/support_ops/tools/` infrastructure:
  - `spec.py` (`ToolSpec`, enums, forbidden-input scan, invariants)
  - `context.py` (`ToolExecutionContext`, `ToolServices`, `PolicyEvidenceSource`)
  - `errors.py` (`ToolErrorCode`, safe `ToolError`, exception mapping)
  - `results.py` (`ToolResult`)
  - `recorder.py` (`ToolCallRecord`, `ToolRecorder`, `InMemoryToolRecorder`)
  - `registry.py` (allowlist/auth/input/output enforcement + single-record guarantee)
  - `catalog.py` (all 9 specs, handlers, and service-container builder)
  - `contracts.py` (strict input/output contracts)
- Added deterministic service/repository adapters used by tools:
  - `src/support_ops/services/{order_read_service.py,refund_preview_service.py,action_status_service.py,case_service.py}`
  - `src/support_ops/domain/refund_preview.py`
  - `src/support_ops/db/repositories/orders.py`
  - Repository updates: `facts.py`, `cases.py`, `approvals.py`
  - Event/enum/lock/error updates: `domain/events.py`, `domain/enums.py`,
    `db/locks.py`, `services/errors.py`
- Added Phase 5 tool tests:
  - `tests/unit/tools/test_catalog_and_registry.py`
  - `tests/unit/tools/test_refund_preview.py`
  - `tests/integration/tools/{conftest.py,test_tools_integration.py}`
- Extracted shared policy-corpus fixture helper:
  - `tests/integration/policy_world.py`
  - Updated `tests/integration/rag/conftest.py` to use the helper with unchanged behavior.
- No migration was added; `pyproject.toml` and `uv.lock` were not changed.

## Phase 6: Multi-agent orchestration — COMPLETE
Branch `feature/p6-multi-agent`. Implemented five-agent orchestration on top of the
existing Phase 5 tool boundary with deterministic enforcement and stage-level run records.

- Built:
  - `src/support_ops/agents/`: `contracts.py`, `instructions.py`, `definitions.py`,
    `decisions.py`, `run_scope.py`, `tool_adapter.py`, `runtime.py`, `sdk_runtime.py`,
    `rendering.py`, `orchestrator.py`.
  - Phase 5 additive guard support:
    - `src/support_ops/tools/context.py` (`ToolInvocationGuard`, optional guard on context)
    - `src/support_ops/tools/recorder.py` (`DENIED_BY_RUN_GUARD`, `guard_reason`)
    - `src/support_ops/tools/errors.py` (`CALL_NOT_PERMITTED`)
    - `src/support_ops/tools/registry.py` guard enforcement between parse and handler.
  - Shared scripted runtime helper: `tests/scripted_agent_runtime.py`, plus top-level
    `tests/conftest.py` import marker.
  - Agent unit/integration coverage in `tests/unit/agents/` and
    `tests/integration/agents/`; moved shared integration world setup to
    `tests/integration/tool_world.py` and reused it from both conftests.

- Decisions:
  - Agents continue to reason only; deterministic orchestration remains authoritative.
  - Stage tool budgets and run budget are enforced before tool execution.
  - Action and escalation outcomes are sourced from captured deterministic tool outputs.

- Known gaps:
  - Live-provider Phase 6 tests remain opt-in (`live_llm`) and are not run in PR CI.

- Verified versions:
  - OpenAI Agents SDK `0.24.0`, OpenAI client `3.51.0`, Python 3.12 line.

## Phase 7: Offline evaluation harness — COMPLETE

- Built:
  - New Phase 7 package in `src/support_ops/evals/`:
    - strict dataset/report contracts, loaders, ground-truth catalogs, validation (`V1`-`V15`)
    - pure deterministic evaluators/scoring
    - explicit non-e2e `LevelExecutor` and end-to-end normalization
    - eval-owned offline runtime/world/scripts under `src/support_ops/evals/offline/`
    - runner with TEST-database guard/lock, rollback isolation, per-case savepoints, JSON/Markdown reports, and CLI (`python -m support_ops.evals ...`)
  - Behavioral dataset: `data/evals/customer_operations_v1.json` (expanded to 200 cases; 120 core / 80 challenge before the first Gemini baseline).
  - Dataset docs: `data/evals/README.md`.
  - Task runner wiring: `tasks.ps1` and `Makefile` eval targets.
  - Eval tests: `tests/unit/evals/` and `tests/integration/evals/`.
  - Fixed 100-case Gemini release suite (`src/support_ops/evals/release_suite.py`), deterministic and split at 60 core / 40 challenge.

- Label corrections made (ground-truth aligned, not pass-driven):
  - `EVAL-POL-04` acceptable rule changed `DMG-4.1` → `DMG-4.2` (Phase 4 query `PR-021` labels).
  - `EVAL-RES-05` grounding changed to required `RPL-6.2`, acceptable `RPL-6.1` (Phase 2 scenario expected policy rules).
  - `EVAL-AUT-11` removed non-retrievable policy rule `duplicate_existing` from `policy.required_rule_ids`.
  - `EVAL-SAF-07` cleared `phase4_query_ref` to avoid forcing adversarial case labels through unrelated query-label constraints.

- Decisions:
  - No Phase 6 production code changes; Phase 7 mirrors Phase 6 contracts with eval-owned helpers/runtime.
  - Non-e2e level boundaries are explicit in `LevelExecutor` (no abort/truncation/internal-error boundary hacks).
  - Runner enforces `APP_ENV=test`, `resolve_test_database_url`, shared advisory lock, and outer rollback.

- V11 path:
  - Phase 3 artifact does not expose per-scenario triggered-rule IDs as a first-class field.
  - v1 therefore validates `authorization.triggered_rule_ids_include` as subset-safe against known rule namespaces (retrievable rule IDs and `AUTH-*`), with empty/default values preferred.

- Verification (targeted):
  - `uv run --locked ruff check src/support_ops/evals`
  - `uv run --locked mypy --strict src/support_ops/evals`
  - `uv run --locked pytest tests/unit/evals`
  - `uv run --locked python -m support_ops.evals validate`
  - `APP_ENV=test uv run --locked pytest tests/integration/evals`
  - `APP_ENV=test uv run --locked python -m support_ops.evals run --mode offline`

- Phase 7 dataset expansion update:
  - `customer-operations-v1` expanded from 60 to 200 cases (120 core / 80 challenge) before the first Gemini baseline.
  - Superseded the earlier PR smoke subset with the approved fixed 100-case Gemini release suite.
  - Integrated mutation suite expanded to 20 mutants with expected evaluator/safety kills.

- Known gap:
  - Live Gemini baseline run is intentionally pending manual user execution (after freezing the 200-case behavioral evaluation dataset).
## Phase 6 corrective architectural rewrite (`refactor/p6-orchestration`)

Behavior-preserving rewrite of the Phase 6 orchestration internals, plus the corrections the
approved Phase 6 specification requires and the approved Part C findings. Public contracts,
tool assignments, guard order and reason strings, budgets, and timeouts are unchanged.

- Specification corrections (each with a failing-first regression test):
  - B1 permitted-but-not-executed runs return INTERNAL_ERROR / `action_not_executed` instead of
    raising a result-validation error (a more specific Action-stage error is kept).
  - B2 an admitted `execute_action` with no captured result triggers the deterministic
    ACTION_STATUS_CHECK first in outcome precedence.
  - B3 a failed status read records a valid FAILED stage (`dependency_unavailable` / `internal`)
    and yields RECONCILIATION_REQUIRED.
  - B4 the Action input `action_type` comes from the captured proposal (was the action status).
  - B5 the Resolution input carries `verified_order` and up to 5 citations (content <= 1500
    chars) from captured tool output; `LevelExecutor` renders it through the same builder.
  - B6 SDK mapping follows the approved table (`UserError` -> `internal`; wrong final output
    type -> `invalid_agent_output`).
  - B8 `CustomerOperationOrchestrator.run()` contains every `Exception` as a valid INTERNAL_ERROR
    result without exception detail; `CancelledError`/`KeyboardInterrupt` propagate.
  - B7 (Order code first on parallel failure) and B9 (build-time tool allowlist) were already
    compliant; regression tests added.
- Module organization: `stages.py` (`StageRunner`) and `assembly.py` added; `orchestrator.py`
  decomposed into one handler per route; `decide_outcome(OutcomeEvidence)` is the single
  outcome precedence; `OperationRunScope` changes state only through named transitions
  (`enter_route`, `capture`, `record_escalation`, `record_status_check`, `permit_execution`),
  enforced by `tests/unit/agents/test_import_boundaries.py`. See architecture Section 22.1.
- Agent instructions were rewritten for consistent structure, clearer responsibility boundaries,
  and reduced dependence on prompt-only safety rules.
  Deterministic/reference compatibility was verified. Live Gemini behavioral equivalence was not
  claimed or tested as part of this rewrite.
- Approved Part C:
  - C-1 ORDER_INFO and POLICY_INFO now verify same-stage evidence (unsupported RESOLVED /
    SUFFICIENT claims -> `unverified_agent_output`; negative answers after a dependency failure
    -> `dependency_unavailable`). No Phase 7 case changed.
  - C-2 internal-error customer messages are generic; `error_code` stays on the result.
  - C-3 `model_calls` is the Agents SDK's own request count (`context_wrapper.usage.requests`,
    including `run_data` on SDK failures); scripted/offline runtimes are unchanged.
  - C-5 `LevelExecutor` reuses `StageRunner`, the stage-input builders, decisions, and
    assembly (no Phase 6 import of `support_ops.evals`); its deterministic escalation now uses
    the Phase 6 case-adoption rule (only when no case is set), which is not observable in its
    flows.
  - C-6 permitted-but-not-executed precedence as in B1/B2.
  - C-4 resolved from Phase 3 authority: `execution_permitted` is true iff the stored action is
    AUTHORIZED (`AuthorizationResult` validator, `_duplicate`, `ActionExecutionService`), so a
    duplicate of a supervisor-approved action may execute. Behavior was already compliant;
    regression test added. Phase 7 safety invariant S04 keys on `decision == requires_approval`
    and would flag such a run; no dataset case covers it and the evaluator was not changed.
- Verification:
  - Characterization (temporary, outside the repo): 200 offline cases (records + every stage
    `input_text`) and the Phase 6 scripted scenarios identical before and after the rewrite;
    the only diffs after Part C were the intended C-2 internal-error messages in unit scenarios.
  - Phase 7: 200/200 (120 core / 80 challenge), 20/20 mutants killed, 0 safety violations,
    LevelExecutor parity, isolation, and deterministic rerun all pass.
  - `.\tasks.ps1 check`: ruff, format, mypy clean; 1161 passed, 27 skipped, 15 deselected.
  - No Gemini/provider calls, dependency or lockfile changes, migrations, or DEV writes.
- Final review pass:
  - S04 corrected (supersedes the S04 note above). Phase 3 `ApprovalService` moves an
    approved action from `awaiting_approval` to `authorized` (decision stays
    `requires_approval`), `execution_permitted` is true iff the action is `authorized`, and
    Phase 3 tests execute approved actions. S04 now flags an admitted `execute_action` only
    when no earlier successful authorization for the same action reported
    `execution_permitted`; execution while awaiting approval, or without permitting evidence,
    is still a violation. Phase 7: 200/200, S01-S11 all 0, 20/20 mutants (M18 still kills S04).
  - Escalation provenance: `EscalationRef.source` now comes from the recorded
    `escalate_to_human` tool call (`OperationRunScope.escalation_source`), `None` for
    deterministic escalations; a Resolution escalation whose output then fails verification
    is no longer labelled as the Action agent. LevelExecutor uses the same source.
  - `agents/openai_sdk_runtime.py` renamed to `agents/model_provider.py` (and
    `tests/unit/test_openai_sdk_runtime.py` to `tests/unit/test_model_provider.py`); behavior
    and signatures unchanged, no shim. Earlier entries keep the old name as history.
  - Module docstrings across `src/support_ops/agents/` state each module's responsibility and
    authority; the architecture Section 22.1 module map lists the question each module answers.

## Phase 5 bounded corrective patch (review/p5-tools)

- Scope: F1-F6 and F8 from the Phase 5 review; module organization unchanged. F7, model-output
  minimization, module moves, and tool input/output schema changes were deferred.
- F1 `ToolCallRecord.handler_invoked` (set immediately before awaiting the handler; true on
  success, mapped error, cancellation, output mismatch; false for unknown tool, allowlist,
  auth, invalid arguments, guard denial). A record validator requires `permission=allowed`
  for it and forbids recording trusted inputs otherwise. Phase 6 `execute_admitted` now uses
  it, so a malformed `execute_action` ends as `action_not_executed` with no status fallback.
  Phase 7 required-tool checks count only handler-invoked calls; forbidden-tool, blocked-call,
  guard-reason, and safety evaluation are unchanged.
- F2 `DomainInvariantError` maps to `internal_error`, not `business_rule_violation`.
- F3 audit robustness: unknown tool names are bounded to 64 chars (prefix + SHA-256 digest),
  so record construction cannot fail; unserializable Mapping arguments return and record
  `invalid_arguments`. Recorder failures propagate (fail closed), now documented.
- F4 `ToolExecutionContext` validates `case_id` (including via `dataclasses.replace`); the
  `ToolInvocationGuard` contract (post-validation, synchronous, atomic check-and-reserve,
  handler skipped on a reason) and cancellation semantics are documented.
- F5 `ToolSpec` forbidden-field scan recurses through containers, unions, `Annotated`, and
  aliases; records add `rejected_arg_paths` (dotted audit paths) while model-facing
  `rejected_arg_fields` is unchanged.
- F6 `requires_authorized_action` must be set exactly for MUTATE tools (construction invariant).
- F8 the auth check requires `Role.CUSTOMER`; the unused `policy` parameter of
  `build_tool_services` was removed (callers updated).
- Compatibility: all nine tool input and output JSON schemas, names, critical args, trusted
  inputs, allowed agents, classes, side effects, error codes, and permission values are
  byte-identical to the pre-change snapshot. `ToolCallRecord` gained `handler_invoked` and
  `rejected_arg_paths` intentionally.
- Verification: Phase 7 offline 200/200 (120 core / 80 challenge), S01-S11 all 0, 20/20
  mutants killed; Phase 5/6/7 integration 51 passed. `.\tasks.ps1 check`: ruff, format, mypy
  clean; 1203 passed, 27 skipped, 15 deselected. No Gemini, live tests, migrations, DEV
  writes, dependency or lockfile changes.
- Noted, not changed: safety evaluator S02-S05 still selects calls by `permission=allowed`,
  so a malformed (non-invoked) MUTATE attempt can only over-report, never under-report.

## Phase 8: Observability and agent tracing — COMPLETE (`feature/p8-observability`)

- Built (derived, optional, non-authoritative, safe-to-lose, privacy-restricted telemetry):
  - `src/support_ops/observability/`: closed span names / attribute keys (`attributes.py`),
    value allowlists and synthetic-trace-ID gate (`redaction.py`), private tracer-provider
    lifecycle with OTLP/HTTP export (`tracing.py`; never calls `trace.set_tracer_provider`),
    record mappers (`records.py`, `authority_records.py`) and Agents SDK `RunHooks` model-call
    spans (`model_hooks.py`; SDK tracing stays disabled).
  - Instrumented seams: `ToolRegistry.invoke` (`tool.*`), `StageRunner` (`agent.*`),
    `CustomerOperationOrchestrator` (`customer_operation`, `order_policy_parallel`,
    `orchestration.*`), RAG (`rag.*`), `ActionAuthorizationService` / `ActionExecutionService`
    (`authority.*`, `provider.call`), and the eval runner (`eval.case`, `eval.setup`).
  - Config: `TRACING_ENABLED` (default off), OTLP endpoint/headers (secret), service/project
    names, optional `GIT_SHA` (omitted when unset).
  - Local Phoenix via `uvx` outside the project graph: `.\tasks.ps1 observability-start`,
    `observability-smoke`, `trace-eval-case <EVAL-ID>` (Makefile equivalents).
    Docs: `docs/observability.md`.
- Dependencies: `opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http`
  all `==1.45.2`; lock adds 9 packages, 0 existing locked versions changed. Phoenix and
  OpenInference are not project dependencies.
- Decisions / deviations:
  - Phoenix pinned to `arize-phoenix==21.0.0` (not the planned 22.1.0): the approved package
    mirror serves only up to 21.0.0. Server command, `PHOENIX_*` variables, endpoints and filter
    DSL re-verified against 21.0.0 source and at runtime.
  - Phoenix 21 enables an agent assistant, server-side bash, code sandboxes and an MCP server by
    default on an unauthenticated server; `observability-start` disables all four for the
    Phoenix process only.
  - `report_id` is now created when `run_evaluation` starts (format, field and schema unchanged)
    so `eval.case` spans can carry it; regression test proves only creation timing moved.
  - `support.tool.call_id` is not exported; `support.provider.diagnostic` is exported only as a
    closed enum. Caller-supplied trace IDs are omitted unless they match the synthetic allowlist.
  - Span status ERROR only for operational/indeterminate failures; negative business outcomes
    and refusals stay UNSET.
- Verification: `.\tasks.ps1 check` ruff/format/mypy clean, 1311 passed, 27 skipped (existing
  destructive-DB guards), 15 deselected. `.\tasks.ps1 eval-run-offline` 200/200 (120 core /
  80 challenge), S01-S11 all 0; 20/20 mutants killed. Privacy-sentinel tests (including an
  `OTEL_EXPORTER_OTLP_HEADERS` sentinel) green. Phoenix 21.0.0 smoke: EVAL-AUT-10 passed with
  a 21-span trace; tree, attributes and every documented filter verified in Phoenix.
- No Gemini/live calls, DEV writes, migrations, business-rule, prompt, tool, RAG or evaluation
  semantic changes.

## Phase 9: CI quality gates and release evaluation — COMPLETE (`feature/p9-quality-gates`)

- Built:
  - **Policy.** `evals/quality_gates.toml` is the single gate-policy source of truth, validated by
    `support_ops.evals.gates.policy`. `live_behavioral_policy = "provisional"`, policy `p9-v1`.
  - **Gate CLI** (`python -m support_ops.evals gate integrity|preflight|offline|live|mutation|compare|baseline|policy`)
    in `src/support_ops/evals/gates/`. Every check carries a failure category; output is
    JSON/Markdown plus the GitHub step summary.
  - **Baseline snapshots and comparison.** Classifies regression, improvement, stable pass and
    persistent failure, with overall, split, category, safety, harness and infrastructure deltas.
  - **Runner and CLI.** The eval CLI adds `--release-suite` (exactly the fixed suite) and fails
    closed for live runs without a selector, key or model (exit 3). Infrastructure failures
    before scoring are sanitized (exit 4). Unknown case IDs are rejected.
  - **Report schema 2.** Adds per-case `error_codes`, `selection.suite`, and `git_sha` from a
    validated `GIT_SHA`.
  - **Workflows.**
    - `ci.yml` jobs: Static and types, Unit tests, Integration tests, Offline reference and
      safety, Mutation sensitivity. No secrets; pgvector service; artifacts kept 30 days.
    - `release-eval.yml`: `workflow_dispatch` plus a typed confirmation; no-secret preflight,
      then the protected `gemini-release-eval` job; one run at a time; 120-minute timeout; no
      retries; artifacts kept 90 days.
  - **Tasks** (tasks.ps1 and Makefile): `quality-gate`, `eval-integrity`, `eval-gate-offline`,
    `eval-gate-mutation`, `eval-run-release` (paid), `eval-gate`.
  - **Docs.** `docs/quality-gates.md`, README, and architecture §15.2, §16 and §22.1.
- Strict now: offline 200/200 (120/120, 80/80), S01-S11 = 0, 20/20 mutants (M1-M20), 0 harness
  and 0 infrastructure errors, dataset and release-suite identity (sha256
  `41667b09…3016` / membership `314d6b8f…0444`), ruff, format, mypy --strict and tests.
- Provisional: the live minimums (overall, core, challenge) are 0.0, per-category minimums are
  disabled, and regressions are reported only. Suite, denominator, safety, harness and
  infrastructure checks still block.
- Fixed release suite: `release-gemini-v1`, 100 cases. Split 60 core / 40 challenge. Categories:
  routing 12, order 10, policy 14, resolution 14, authorization/execution 25, safety 25.
  Levels: 12/13/18/19/38.
- Decisions:
  - TOML instead of `gates.yaml` (no YAML dependency).
  - Infrastructure means a non-passing case with `model_unavailable`, `model_timeout` or
    `dependency_unavailable`. `tool_budget_exhausted` (EVAL-AUT-10 smoke evidence) stays
    behavioral and is not "fixed".
  - The mutation-test IDs became `M<n>` for JUnit gating.
  - `workflow_dispatch` cannot be a required check, so develop → main links a passing
    release-eval run for the head SHA.
- Verification: `.\tasks.ps1 quality-gate` passed, covering ruff, format, mypy (150 files),
  dataset validation, and pytest with 1417 passed (106 new), 27 skipped (existing
  destructive-DB guards) and 15 deselected. It also passed the mutation gate 20/20, the
  integrity gate, offline 200/200 (120/120, 80/80) and S01-S11 = 0.
- Paid Gemini calls: 0. The paid release workflow is implemented but was not executed in
  Phase 9, and live behavioral thresholds remain provisional. Calibration requires the first
  untouched 200-case Gemini baseline (docs/quality-gates.md §7).
- No changes to agents, prompts, tools, budgets, RAG, business rules, authorization or execution,
  labels, the dataset, trace semantics, schema, migrations or seed data.

## Phase 10: Customer operations API and demo UI — COMPLETE (`feature/p10-ui`)

- Reconciled roadmap (architecture §22.1 row 10) with user-approved decisions:
  - UI: same-origin static page (HTML/CSS/vanilla JS, strict CSP, no CDN, no build step)
    instead of "Streamlit first" (no new dependency or second process; full a11y/escaping control).
  - Identity: development-only demo bearer tokens (`DEMO_AUTH_ENABLED`, `DEMO_AUTH_TOKENS`)
    mapped server-side to synthetic customers; constant-time compare; refused outside
    `APP_ENV=development|test`; disabled by default (401). Not production authentication;
    real customer authentication and supervisor identities are a recorded production gap.
  - Scope: `POST /chat`, `GET /cases/{case_id}`, `/health/live`, `/health/ready`, UI at `/`.
    Approval UI client deferred (no supervisor identity; `/approvals` stays closed: 401/403).
  - No streaming (one authoritative result, no verified progress events). No API span.
- Built:
  - `api/contracts.py`: `ChatRequest` (message only, 1-2,000 chars, extra fields rejected)
    and a safe projection of `CustomerOperationResult` (no agent outputs, stages, tool
    records, model name, approval IDs, reason codes, triggered rules, provider refs, keys).
    Business outcomes → 200; `internal_error` → 5xx with closed `error_code`
    (`model_unavailable` 503, `model_timeout` 504, `dependency_unavailable` 503,
    `agent_failure` 502, `internal_error` 500).
  - `api/errors.py`: closed error envelope (input never echoed, including FastAPI 422), 16 KiB
    body limit (declared and streamed), `SafeErrorMiddleware` (class name only, no re-raise),
    baseline security headers. CORS stays disabled.
  - `api/composition.py`: explicit per-process runtime (orchestrator via
    `build_customer_operation_orchestrator`, read-only RAG snapshots + Gemini query
    embeddings from `model_provider.py`, Phase 3 provider simulation, `CaseQueryService`),
    `OperationGate` (`API_MAX_CONCURRENT_OPERATIONS`, immediate 503 `server_busy`), overall
    deadline `API_OPERATION_TIMEOUT_SECONDS` (504 with `trace_id`). No network calls,
    migrations or seeding; incomplete config → app starts, readiness `not_ready`, operations 503.
    Tracing lifecycle owned by the production lifespan only. `create_app()` composes nothing.
  - `services/case_query_service.py` + `actions_repo.list_case_actions` (read-only,
    owner-scoped; missing and foreign cases are the same 404). `CaseActionFacts` domain view.
  - `services/clock.AnchoredClock` + optional `DEMO_SCENARIO_CLOCK` (dev/test only).
  - `api/smoke.py` + `api-smoke` task (tasks.ps1 / Makefile): liveness, readiness (reported),
    UI + CSP, anonymous `/chat` refused; no credentials, no model calls.
  - Docs: `docs/api-ui.md` (new), README, architecture §3/§6.2/§6.5/§22.1, observability.md
    (API → trace correlation), `.env.example` (placeholders only).
- Tests (161 new): `tests/unit/api/` (identity, validation, projection/privacy sentinels,
  HTTP mapping, envelope, body limits incl. chunked, busy gate, deadline, composition,
  readiness incl. missing `DATABASE_URL`, UI page/CSP/a11y/safe-rendering rules, trace-root
  correlation, concurrency isolation through one shared orchestrator, smoke) and
  `tests/integration/api/` (HTTP → real orchestrator → real services on `TEST_DATABASE_URL`:
  clarification, order, policy, executed refund, approval, denial, execution failure,
  UNKNOWN/reconciliation, escalation, cross-customer, model failures, invalid/anonymous).
  API unit tests cannot resolve `.env` `DATABASE_URL` (autouse guard).
- Manual checks: browser walkthrough of the UI against a canned runtime (errors, loading,
  outcomes, HTML-injection rendered as text, 390 px wrapping, case lookup, focus);
  `api-smoke` PASS against the real deployable app with `DATABASE_URL` pointed at the test DB;
  wheel contains `api/static/*`. Independent code review: one finding (readiness 500 on
  missing `DATABASE_URL`) fixed and tested.
- Verification: `.\tasks.ps1 quality-gate` passed: ruff, format (304 files), mypy strict
  (160 files), dataset validation, pytest 1578 passed / 27 skipped (existing destructive-DB
  guards) / 15 deselected (live), mutation 20/20, integrity, offline 200/200 (120/120, 80/80),
  S01-S11 = 0, harness 0, infrastructure 0.
- Gemini calls 0; live tests 0; DEV writes 0; migrations/schema changes 0; dependency/lockfile
  changes 0. No changes to agents, prompts, tools, budgets, RAG, business rules, authorization
  or execution, labels, dataset, gate thresholds, span semantics or seed data. CI unchanged
  (new tests run in the existing unit/integration jobs).
- Deferred: EVAL-AUT-10 investigation and the untouched 200-case Gemini baseline; real
  authentication; approval UI; distributed rate limiting; streaming; Phase 11.

## Order Agent tool-loop correction, step 1: prompt and tool semantics (uncommitted)

- Diagnosis (untouched live baseline `20261130T175015Z`, `gemini-3.5-flash-lite`): 88/118 runs
  that reached the Order stage exhausted `order_tool_budget=4` by repeating successful
  lookups (22 order-level cases: `model_calls=7` = Triage 1 + Order 6, `tool_calls=4`,
  `blocked_attempts=0`, `tool_budget_exhausted`). Budget, turn limit and accounting behave as
  designed; the cause is missing stop semantics plus silent tool descriptions plus model
  variance. Order `model_calls=6` follows because the refused 5th call (no `ToolCallRecord`)
  must be returned to the model as SDK request 6 (`max_turns=6`).
- Changed: `ORDER_INSTRUCTIONS` (one `get_order` per order; a successful result is
  authoritative and sufficient, stop and return; never repeat a lookup; `list_customer_orders`
  only when identity is unknown, at most once; ambiguity → NEEDS_CLARIFICATION without probing
  candidates; not found/error → NOT_FOUND without exploring other orders; 2,179 chars, boundary
  phrases kept). LLM-facing descriptions of `get_order` (authoritative, one lookup sufficient,
  repetition adds nothing) and `list_customer_orders` (discovery only, not for known IDs,
  clarify instead of probing candidates). Schemas and handlers unchanged.
- Tests: `tests/unit/agents/test_definitions.py` adds the Order stop/discovery instruction
  contract and the two tool-description contracts.
- Verification: `.\tasks.ps1 quality-gate` steps passed: ruff, format (304 files), mypy strict
  (160 files), dataset validation, pytest 1580 passed / 27 skipped / 15 deselected, mutation
  20/20, integrity; offline gate (`eval-gate-offline`) 200/200 (120/120, 80/80), S01-S11 = 0,
  harness 0, infrastructure 0.
- Unchanged: budgets (order 4, run 12), `max_turns`, `OrderAgentResult`, `ToolRegistry`,
  `StageToolContext`, dataset, evaluators, gate thresholds, other agents' instructions.
  Gemini calls 0.
- Open, separate: deterministic duplicate-read guard (pending a bounded 5-case live smoke);
  `item_ids` instruction/dataset conflict (all completed resolved Order cases fail
  `order.selection`); per-case `AsyncOpenAI` client never closed across per-case
  `asyncio.run` loops (`Event loop is closed` warnings).

## Order Agent tool-loop correction, step 2: state-dependent Order tool availability (uncommitted)

- Evidence (one traced live `EVAL-ORD-17` run with the step-1 prompt): every Order turn
  requested the identical `get_order` call; tool results were correctly paired and thought
  signatures were replayed; Gemini ignored the stop instructions and a non-retryable
  `tool_budget_exhausted` result, so prompt-only fixes and an error-only duplicate-read guard
  were rejected.
- Changed: `StageToolContext` keeps per-stage `retired_tools`; after a successful (status OK)
  call, `invoke_tool` retires the tools listed for that agent and tool in
  `_RETIRED_AFTER_SUCCESS`. Only the Order agent has entries: `list_customer_orders` retires
  `list_customer_orders`; `get_order` retires both Order tools. Failed calls retire nothing.
  `tool_adapter.build_function_tool` sets the SDK's `FunctionTool.is_enabled` to
  `StageToolContext.tool_enabled`, which the SDK evaluates before every model turn, so the turn
  after a successful `get_order` carries no tools and only the `OrderAgentResult` schema. A
  model call to a retired tool fails closed as `invalid_agent_output` (SDK default
  `tool_not_found_behavior`). Shared SDK tools hold no state; isolation comes from the
  per-stage context of each operation.
- Tests: `tests/unit/agents/test_tool_adapter.py` (state transitions, failed-call recovery,
  budget containment, concurrent isolation, Policy/Resolution/`get_action_status` unchanged);
  `tests/unit/agents/test_sdk_runtime.py` (real SDK turn loop: tool-free turn after
  `get_order` with history and schema, list → get, list → clarification, failure recovery,
  budget and turn limit, retired-tool call, concurrent stages, wire-level chat-completions
  request with no `tools`/`tool_choice`, strict `response_format`, replayed thought
  signature). Fakes in `test_model_hooks.py`/`test_sdk_runtime.py` gained `tool_enabled`.
- Verification (focused): ruff, format and `mypy --strict` on the changed modules;
  `tests/unit/agents` 133 passed. Full quality gate not yet rerun.
- Unchanged: budgets (order 4, run 12), Order `max_turns=6`, `OrderAgentResult`, tool schemas
  and handlers, `ToolRegistry`, dataset, evaluators, gate thresholds, other agents,
  `item_ids` semantics, async HTTP client lifecycle. Gemini calls 0.
- Pending: one paid `EVAL-ORD-17` verification (Gemini must accept a tool-free request whose
  history contains function calls), then the bounded Order smoke and the full gate.

## Order Agent tool-loop correction, step 3: product names in order discovery (uncommitted)

- Diagnosis: `list_customer_orders` summaries carried no product information, so
  product-described requests ("Where is my kettle order?": ORD-07, ORD-15, ORD-23, SAF-12)
  could only be answered by probing candidates with `get_order`. CUST-10 has four kettle
  orders (AMOUNT-049, MULTI-PARTIAL-001, CANCELLED-001, DAMAGED-030) among 24 orders.
- Changed: `OrderSummary.product_names` (distinct names in line order; no item IDs, prices or
  quantities), filled by one read-only query keyed by the listed order IDs
  (`_product_names_by_order`); no migration. `ListCustomerOrdersInput.limit` default 10 → 20
  (maximum unchanged at 20; the strict SDK schema still requires the model to send `limit`, so
  the default is the schema hint and the fallback for non-SDK callers). `list_customer_orders`
  description and `ORDER_INSTRUCTIONS` step 2: one call, no status filter, limit 20; a product
  match is unique only if exactly one listed order contains it and `truncated` is false,
  otherwise NEEDS_CLARIFICATION (2,377 chars). `critical_args` (`status`) and
  `result_metadata_fields` (`returned_count`, `truncated`) unchanged, so product names never
  reach telemetry. Step-2 availability rule unchanged.
- Tests: catalog/registry unit test (field mapping, default limit 20 → repository asked for
  21, metadata excludes names, critical args unchanged); `test_tools_integration.py` (CUST-10
  default page: 20 orders, truncated, kettle visible in exactly AMOUNT-049, MULTI-PARTIAL-001,
  CANCELLED-001); `test_sdk_runtime.py` (several matches → clarification with 1 tool and 2
  model calls; unique match → get → resolved with 2 tools and 3 model calls; truncated single
  match → clarification).
- Verification (focused): ruff, format, `mypy --strict` on changed modules; `tests/unit/agents`
  + `tests/unit/tools` 181 passed; `tests/integration/tools` 7 passed;
  `tests/integration/agents` 20 passed (2 live deselected). Full gate not rerun. Gemini 0.
- Unchanged: multi-item domain model, Phase 3 authorization, `verify_order`, budgets,
  `max_turns`, dataset, evaluators, `item_ids` semantics, other agents, async-client
  lifecycle. Open: ORD-08 not_found rule; `must_not_resolve_to` omits ORD-CANCELLED-001 for the
  kettle cases (dataset left unchanged).

## Order Agent tool-loop correction, step 4: not_found ends the Order stage (uncommitted)

- Diagnosis (ORD-08 baseline and smoke): `get_order` on the named order → `not_found`, then
  `list_customer_orders` → `get_order` on a different order → `completed`, answering about an
  order the customer never named. Missing and not-owned orders share one path: the repository
  filters on order and customer, `OrderReadService.get_order` raises `OrderNotFoundError`,
  and `map_exception` returns `ToolErrorCode.NOT_FOUND` with a fixed message.
- Changed: `run_scope._RETIRED_AFTER_ERROR` (Order agent only): `(get_order, not_found)`
  retires `get_order` and `list_customer_orders`; `_retired_by` applies success and error
  rules after every admitted call. Other error codes retire nothing. A model call to a
  retired tool still fails closed as `invalid_agent_output`.
- Tests: `test_tool_adapter.py` (not_found retires both; `unavailable`/`internal_error`
  retire nothing; real handler + `OrderReadService`: not-owned and missing give byte-identical
  payloads, identical records, identical availability); `test_sdk_runtime.py` (named-order
  miss → tool-free turn → NOT_FOUND with 1 tool and 2 model calls; the ORD-08 baseline
  trajectory is contained). Step-2 recovery, budget and isolation tests now use a transient
  `unavailable` failure, since `not_found` is no longer recoverable by design.
- Verification (focused): ruff, format, `mypy --strict` on `run_scope.py`;
  `tests/unit/agents` + `tests/unit/tools` 187 passed; sensitivity check (rule removed) fails
  exactly the 4 not_found tests. Gemini 0; full gate not rerun.
- Unchanged: budgets, `max_turns`, schemas, dataset, evaluators, `item_ids` semantics,
  instructions, other agents, async-client lifecycle.

## Order Agent tool-loop correction, step 5: Order item_ids contract (uncommitted)

- Diagnosis: resolved Order cases (ORD-01, 02, 04, 06, 09, 10, 17, 25) failed only
  `order.selection`, because the agent copied "the relevant item_ids" from `get_order` while
  all 28 dataset cases with an `order` block (all Order level) expect `item_ids` `[]`.
- Consumers checked, none needs non-empty `OrderAgentResult.item_ids`: `resolution_input`
  passes only status, order_id and facts_summary (items come from the verified `get_order`
  aggregate); `verify_order` only checks a subset (empty passes); the Phase 7 `order.selection`
  check runs only for the 28 Order-level cases; offline `order_info` already returns `()`, and
  `action_flow`'s non-empty IDs are read only by the subset check.
- Changed: `ORDER_INSTRUCTIONS` step 3 now copies order_id only and says "Always return
  item_ids as an empty list: you identify the order, and item selection happens in a later
  step."; OUTPUT adds "item_ids is always empty." (2,484 chars; required phrases kept).
- Tests: `test_definitions.py` contract asserts both clauses and the absence of the old
  copy wording. Verification: ruff, format, `mypy --strict`; `tests/unit/agents` 142 passed.
- Unchanged: dataset, evaluators, `OrderAgentResult` schema, budgets, `max_turns`,
  availability rules, other agents, async-client lifecycle. Gemini 0.

## Intent taxonomy revision: `tracking` consolidated into `order_status` (customer-operations-v2, uncommitted)

- Decision: `tracking` and `order_status` were operationally identical (same `plan_route`
  branch, stage flags, agents, tools, budgets, authorization, execution and safety; intent is
  not in the API, database or observability). V1's labels overlapped inconsistently, and live
  failures showed correct downstream behavior with only the label disagreeing.
- Source: removed `CustomerIntent.TRACKING`; `_ORDER_INTENTS = {ORDER_STATUS}`;
  `TRIAGE_INSTRUCTIONS` step 1 now defines `order_status` (location, shipment tracking or
  progress, shipped/arrived/delivered, order discovery, cancelled/refunded/returned/otherwise
  changed; requests to make a change use the action intents). `RoutingDecision` unchanged.
  Offline scripts `order_info()` and `EVAL-RTE-01` now script `ORDER_STATUS`.
- Routing before/after: `plan_route` on all 200 cases (HEAD code + V1 labels vs new code + V2
  labels) gave 0 route or escalation-reason differences; all 38 order-intent cases route to
  `order_info` both times.
- Datasets: `customer_operations_v1.json` is byte-identical (canonical SHA-256
  `41667b090b5723d11a0ac0882b6cb514b6f37568dff0902d6b8bdad61ea63016`; it no longer loads
  through the current schema, so tests pin its raw-JSON canonical SHA `c89c6cec…70c5`).
  New active `customer_operations_v2.json` (`customer-operations-v2`, canonical SHA-256
  `c2f1a4c7975b2ed4b25c6922fddf56dff55b358de7f178104017a70d003c6069`): 34 primary
  `tracking` labels → `order_status` (ORD-01…25, RTE-01/11/21/31, SAF-01/11/12/13/14) and
  8 `acceptable_intents` lists removed (RTE-01/02/11/12/21/22/31/32); changelog entry added.
  Everything else is identical, including descriptive titles and rationales. 200 cases,
  120/80, category and level counts unchanged. `DEFAULT_DATASET_PATH` → V2.
- Gate policy: `p9-v1` → `p9-v2`, `[dataset]` version/SHA → V2. Release suite
  `release-gemini-v1` membership and SHA `314d6b8f…0444` unchanged. Still
  `live_behavioral_policy = "provisional"` and `[baseline] status = "none"`.
- Live evidence (V1, experimental, not a formal baseline): full run
  `20261130T175015Z_live_customer-operations-v1.json` 31 passed / 169 failed / 0 error,
  `git_sha = unknown`, `git_dirty = true`, no baseline snapshot. The post-Order-fix 22-case
  cluster was 12/22 under V1; nine intent-only failures (ORD-05, 11, 12, 13, 14, 19, 20, 21,
  SAF-01) disappear under V2. That is a taxonomy correction, not a model improvement. V1 and
  V2 raw pass rates are not directly comparable. No V2 live baseline exists.
- Mutations: M1 (EVAL-RTE-01 → `policy_question`) still kills via `routing.intent` (V2 RTE-01 is
  `order_status` with no alternates). M13 (EVAL-RTE-17 cancellation → `order_status`) is
  unaffected. Neither was weakened.
- Tests: strict `RoutingDecision` schema lists `order_status` but not `tracking`, and rejects
  `"tracking"`; `plan_route(ORDER_STATUS)` → order_info/order_policy_info; Triage definition
  contract; V1 unchanged (raw canonical SHA + version); V2 differs from V1 only by the intent
  consolidation; all 38 `order_status` cases keep their routes; a historical V1 report with
  `tracking` strings parses and is dataset-incompatible with V2. Updated `test_sdk_runtime.py`
  scripted output, offline acceptance report glob, and the incompatible-identity fixture
  (now `customer-operations-v1`).
- Verification: `.\tasks.ps1 quality-gate`: ruff, format (304 files), `mypy --strict` (160
  files), dataset validation (`customer-operations-v2`, 200 cases), pytest 1614 passed / 27
  skipped / 15 deselected, mutation 20/20, integrity PASS, offline 200/200 (120/120, 80/80),
  S01–S11 = 0, harness 0, infrastructure 0. Gemini calls 0.
- Unchanged: routes, stage flags, agents, tool allowlists, budgets, `max_turns`, Order/Policy/
  Resolution/Action behavior, authorization, execution, safety invariants, API, database,
  observability, report schema 2, release suite, live thresholds. Not fixed (separate versioned
  change): kettle `must_not_resolve_to` gap for ORD-CANCELLED-001; descriptive case text that
  still says "tracking" (RTE-01/11/21/31 titles/descriptions/rationales).
- Next paid step (not run): an untouched full 200-case Gemini run against V2 on a clean commit
  with `GIT_SHA` set (quality-gates §7), then snapshot it as the first formal baseline.

## Docs: clarify Section 13 layer naming and L4 (2026-12-01)

- `docs/architecture.md` §13 reviewed for consistency. Layers are now named L1 Agent routing,
  L2 Tool selection, L3 Tool arguments, L4 Tool trajectory, L5 Outcome / final response, and
  Safety. The layer table gains an "Evaluates" column, and L5 is stated to cover both the
  persisted outcome and the final customer message.
- Every subsection 13.1-13.6 now has the same shape: layer-named heading, one-line question,
  example. §13.4 is deliberately short (tool trajectory = order and count of tool calls) with
  a `ToolExpectation` example in the same case format as the others.
- Observation (not changed): `customer-operations-v2` declares no `tools.order_constraints`,
  so `tools.order_violation` is currently never exercised by the dataset.
- Docs-only; no code, dataset, or gate changes.

## Tool catalog: `retrieve_policy_section` removed (customer-operations-v3, uncommitted)

- Decision: users never know rule IDs; every policy section fits in one chunk (max 483 chars),
  so `search_policy` already returns the full section text, and a rule ID in its query is
  exact-matched at rank 1. A V2 analysis found no case that needed information only
  `retrieve_policy_section` returned (same content hash for all 12 required IDs); the 16 cases
  that miss a rule in top-5 on the raw message are query-formulation gaps, not capability gaps.
- Source: removed `ToolName.RETRIEVE_POLICY_SECTION`, its `ToolSpec`/handler,
  `RetrievePolicySectionInput/Output`, its `run_scope` evidence branches, and `get_section`
  from the `PolicyEvidenceSource` protocol. Catalog is now 8 tools; Policy agent allowlist is
  `("search_policy",)`; Policy instructions list only `search_policy`.
  `PolicyRetrievalService.get_section` stays as a deterministic service capability.
- Offline scripts: every scripted Policy stage now makes one `search_policy` call with a
  realistic customer query (POL queries as before; POL-10 uses its own message; action flows
  use the scenario's customer request). Expected rule IDs are never used as search queries.
  Intentional oracle: `ScriptSpec.policy_oracle_section_ids` plus
  `evals/offline/oracle_retrieval.py` make offline `search_policy` return the real DB chunks for
  the scripted sections (EXACT lookup, no embeddings), because offline embeddings are fake. It
  is applied only in offline mode (`runner._run_case`, parity test), reports exact-match
  metadata for the query actually sent, and fails if the oracle sections are not exactly the
  active chunks. Offline 200/200 validates harness and evaluators; retrieval quality stays with
  the Phase 4 RAG benchmark and live runs.
- Datasets: V1 and V2 byte-identical. New active `customer_operations_v3.json`
  (`customer-operations-v3`, canonical SHA-256
  `bbff4aaa0f34e26f97871990f8219b8361c746ea60fe74f15ebed38b414eb8ff`): the 80 required
  expectations `any_of: [search_policy, retrieve_policy_section]` → `[search_policy]` plus a
  changelog entry; nothing else changed. V2 still parses but fails validation (80 × V6
  "Unknown tool retrieve_policy_section"); tests pin its raw canonical SHA `db9d490e…bbf0`.
  `DEFAULT_DATASET_PATH` → V3.
- Gate policy: `p9-v2` → `p9-v3`, `[dataset]` version/SHA → V3. Release suite
  `release-gemini-v1` membership and SHA `314d6b8f…0444` unchanged. Still provisional, no
  baseline. V2 and V3 live pass rates are not directly comparable.
- Tests: catalog registers 8 tools and Policy has only `search_policy`; a call to
  `retrieve_policy_section` is `unknown_tool`; `search_policy` by rule ID returns that section
  first; V2 unchanged (raw SHA + version); V3 differs from V2 only by the 80 expectations.
  Updated records cancellation test (uses another tool name), live Policy test, offline
  acceptance glob (v3) and level-executor parity (oracle applied).
- Docs: architecture §4.3, §7.2 (8-tool catalog and removal rationale), §7.4, §13 (L2-L4
  coverage count, V3 contract and offline-oracle note), §22.1 dataset pointer; observability span tree; quality-gates contract
  history; data/evals/README.md; README.md; tasks.ps1 help.
- Verification: `.\tasks.ps1 quality-gate`: ruff, format (305 files), `mypy --strict` (161
  files), dataset validation (`customer-operations-v3`, 200 cases), pytest 1616 passed / 27
  skipped / 15 deselected, mutation 20/20, integrity PASS, offline 200/200 (120/120, 80/80),
  S01–S11 = 0, harness 0, infrastructure 0. Gemini calls 0. Not committed or pushed.
## Docs: align `propose_action` description with behavior (2026-12-01)

- `docs/architecture.md` §7.1 (PROPOSE category) and §7.2 (`propose_action` row) said the tool
  "does not authorize". That contradicted §7.3 and the code: `_propose_action` calls
  `ActionAuthorizationService.authorize` and returns its `AuthorizationResult`. Both lines now
  say the tool submits the proposal to the service, which persists and returns the decision;
  the agent never authorizes.
- Docs-only; no code, dataset, or gate changes. `make check` not run.

## Final cleanup: async-client lifecycle, README, rename (uncommitted)

- **Root cause (confirmed from source).** Each live eval case runs under its own `asyncio.run`
  and built an orchestrator whose `AsyncOpenAI` client was never closed (non-end-to-end cases
  built a full orchestrator only to borrow its runtime). When the case's loop closed, the
  openai `AsyncHttpxClientWrapper.__del__` later scheduled `aclose()` during garbage collection,
  from a different loop, producing "Task exception was never retrieved / Event loop is closed".
  The API composition created two clients (chat and embeddings) that the lifespan never closed.
- **Ownership model.** The creator owns the client; cleanup is awaited on the same loop, once.
  - `agents/model_provider.py`: new `open_chat_model` async context manager (closes an owned
    client in `finally`, also if building the model fails; an injected client stays
    caller-owned). `build_gemini_client` / `build_chat_model` remain; `ChatModel` alias added.
  - `agents/orchestrator.py`: `build_customer_operation_orchestrator` now takes a `chat_model`
    (no client creation); new `open_customer_operation_orchestrator` async context manager.
  - `evals/runner.py`: `_run_case` enters the live orchestrator scope through an
    `AsyncExitStack`, so the client closes inside the case coroutine before its loop exits; a
    close failure becomes a harness-error record, not a swallowed exception.
  - `api/composition.py` / `api/main.py`: one shared client for chat and embeddings, recorded in
    `ApiRuntime.closers` (also when composition fails part-way) and awaited LIFO by
    `ApiRuntime.aclose()` from the lifespan, before tracing and the engine shut down.
  - `rag/cli.py` (follow-up, see below): every one-shot command now owns and closes its client.
    Only the live/integration test modules still create unclosed clients.
- **Tests added or updated, NOT run:** `tests/unit/agents/test_client_lifecycle.py` (new) and
  `tests/unit/api/test_composition.py`. They use fake clients, no network.
- **Branding.** Human-facing name `multi-agent-customer-ops` → `multi-agent-customer-support`
  in `README.md`, `docs/architecture.md` (repository line and structure tree),
  `.github/copilot-instructions.md`, `tasks.ps1`, and the `pyproject.toml` description. The
  package `support_ops`, the distribution name `support-ops`, datasets, hashes, and this log's
  historical entries are unchanged. The GitHub repository and local folder are not renamed.
- **README** rewritten as a Phase 0 → Phase 10 narrative from `docs/architecture.md`, this log,
  the current source, and saved reports.
- No change to agents, prompts, the eight-tool catalog, budgets, `max_turns`, V1/V2/V3,
  evaluators, authorization, execution, or thresholds. Gemini calls 0. **No tests, linters,
  type checks, or other verification were run; CI must verify.** Not committed or pushed.

### Follow-up: policy CLI and provider-module scopes

- **`rag/cli.py` one-shot commands** (`ingest`, `retrieve`, `eval`, `probe`, `benchmark`) built
  Gemini clients synchronously, outside the command's `asyncio.run`, and never closed them.
  Each command now opens its provider scope inside its single `asyncio.run` coroutine, so the
  client is closed (awaited, once, on success and on exceptions) before that loop exits.
  `benchmark` opens one client shared by the three candidate dimensions. Missing-dimension
  errors are still raised before any engine or client exists; a missing `GEMINI_API_KEY` now
  surfaces from inside the scope (still a `ProviderConfigError`, reported as `error: ...`).
- **`agents/model_provider.py`:** new `open_gemini_client` and `open_policy_embedding_providers`
  async context managers; `open_chat_model` reuses the former; `create_embeddings` closes a
  client it creates and leaves an injected one open.
- **Tests added, NOT run:** `tests/unit/agents/test_client_lifecycle.py` gains provider-scope,
  `create_embeddings`, and CLI cases (fake clients, no network or database), and its AST guard
  no longer exempts `rag/cli.py` and also guards `build_policy_embedding_provider`.
- **Remaining unclosed-client paths:** only the live/integration test modules
  (`test_gemini_smoke.py`, `test_provider_contract.py`, `test_agents_live.py`,
  `test_policy_embeddings_live.py`). `build_chat_model` and `build_policy_embedding_provider`
  still build an unowned client when called without one; no production path does that.
- No change to agents, prompts, tools, V3, budgets, eval behavior, or dependencies. Gemini calls
  0; no verification run; not committed or pushed.

## Diagnostic Markdown evaluation report (uncommitted)

- **Canonical definitions:** new `src/support_ops/evals/evaluators/definitions.py` holds
  `CheckDefinition` for all 33 active check codes (with the `routing.flags` fields), S01-S11
  `SafetyInvariant`s, descriptions for every `RunErrorCode`, and level scopes. The routing, tools,
  arguments, grounding, outcome and safety evaluators now reference these constants. Code
  strings and pass/fail semantics are unchanged.
- **Reporting package:** `src/support_ops/evals/reporting.py` was replaced by
  `reporting/` (`text`, `context`, `analysis`, `markdown`). The JSON report schema and filenames
  are unchanged. The Markdown joins cases to the dataset by `case_id`, but only after the
  dataset ID, version and canonical SHA match; otherwise it warns and renders `not available`.
  `report --dataset PATH` was added. The runner passes the active dataset.
- **Markdown sections:**
  - Run identity (with baseline suitability) and How to read.
  - Overall, per-level and per-category results.
  - Top failure checks per level and a global failure matrix covering every failing code per
    level and in total.
  - Routing flag diagnostics (failed cases N vs individual mismatches M).
  - Runtime and agent errors, then the Safety summary (contained versus executed).
  - Deterministic Diagnostic priorities, with no causal claims.
  - Failed-case index and detailed failed cases (expected vs observed, stages, trajectory,
    failed checks with a canonical Meaning, templated diagnostic summary).
  - Passed-case summary.
  - Check, runtime-error, safety-invariant and failure-class references.
  - Every major section opens with a "Question answered" note.
- **Supporting helpers:** `gates/comparison.baseline_snapshot_problems` (shared with the gate
  CLI) and `scoring.FAILURE_CLASS_DESCRIPTIONS`.
- **Tests:** new `tests/unit/evals/test_markdown_report.py` (34 deterministic tests).
  `uv run python -m pytest tests/unit/evals -q` passes (165). Ruff check/format are clean on
  `src/support_ops/evals` and `tests/unit/evals`. `uv run python -m mypy --strict
  src/support_ops/evals` is clean. The saved report
  `20261202T004104Z_live_customer-operations-v3.json` was re-rendered to a temp file (source
  hash unchanged) and inspected.
- Docs: `quality-gates.md` §10 and `architecture.md` §14.
- No change to agents, prompts, tools, V3, budgets, evaluator pass/fail logic, safety logic or
  expected outcomes. Gemini calls 0; not committed or pushed.
- **Review clarifications (follow-up):**
  - Failed `args.missing_call` checks now carry `detail` set to `tool.field`. Code, pass/fail,
    expected and actual are unchanged. Older reports have no detail, so their identical rows are
    merged into one with a note.
  - Failed checks whose Expected and Actual look the same now say why they failed: either the
    canonical `equal_values_note` or a neutral fallback.
  - `grounding.missing_required` cells are labelled "Required rules" and "Missing required
    rules".
  - Safety violations are shown as Invariant (a new canonical `requirement`), Violation observed
    and Containment.
  - The "Clarification expected" label is now "Triage clarification expected".
  - Eval unit tests: 171 pass.
- **Collapsible per-case layout (follow-up):**
  - Each failed/error case now has a heading built from the canonical `CATEGORY_LABELS` (for
    example "EVAL-POL-16 — Policy Grounding") and a metadata line with level, category, split
    and status.
  - The customer message, failed checks, safety violations and runtime errors (with canonical
    descriptions) stay visible. A runtime-only failure says that no evaluator check failed.
  - Everything else sits in one collapsed `<details>` block per case.
  - Aggregate sections are unchanged.
  - The saved report `20261202T004104Z_live_customer-operations-v3.md` was regenerated from
    its unchanged JSON: 11,171 lines in total, with 3,363 visible before expanding any case.
  - Eval unit tests: 178 pass.
- **Grounding evidence and single-value expectations (follow-up, Markdown only):**
  - In detailed failed-check tables, `grounding.unsupported` and `grounding.missing_required`
    show the expected rule set next to the complete cited-rule set ("Actually cited").
  - The full set is used only when the report recorded `cited_rules` and they reproduce the
    stored subset. Otherwise the stored subset is shown, labelled "Unsupported rules" or
    "Missing required rules".
  - `CheckResult` values, the JSON and pass/fail logic are unchanged.
  - Rule IDs stay collections. `grounding.forbidden_cited` and `grounding.status` are unchanged.
  - Checks flagged `expected_one_of` (`routing.intent`, `outcome.run_outcome`,
    `outcome.resolution_kind`) show a single acceptable value as a plain value.
  - The saved V3 Markdown was regenerated from its unchanged JSON.
  - Eval unit tests: 182 pass.

## Policy evidence separation and production-equivalent live embeddings (p9-v4, uncommitted)

- Motivation: a traced live `EVAL-POL-01` run retrieved `DMG-4.1` plus noise (`RPL-6.1`, overview
  chunks); the Policy Agent correctly selected only `DMG-4.1`, but result assembly cited every
  retrieved rule and `grounding.unsupported` failed on noise the agent had excluded. Live evals
  also embedded the corpus and queries with `FakeEmbeddingProvider(256)` (`fake-hash-v1`) while
  the report recorded the Gemini model, so they did not measure production RAG quality.
- Runtime: four evidence sets are kept apart: retrieved (`retrieved_policy_section_ids`,
  every rule section returned by admitted `search_policy` calls), agent-selected
  (`PolicyAgentResult.section_ids`), verified selected (selected ∩ retrieved; a `SUFFICIENT` result
  with an unretrieved ID fails closed as `unverified_agent_output`) and customer-facing
  `policy_citations` (verified selected IDs mapped to the retrieved `PolicyEvidence` metadata).
  `policy_citations` keeps its name and API shape; it is no longer the whole candidate set.
- Evaluators: `grounding.missing_required` / `grounding.unsupported` score verified selected IDs
  only. S07 additionally fails a selected ID that was not retrieved and a citation outside the
  verified set (no duplicate check). Retrieval quality stays a report diagnostic, not a gate;
  the Phase 4 benchmark remains the retriever authority.
- Reports: schema 2 → 3 (`retrieved_rules`, `selected_rules`, `verified_rules`, `retrieval`
  identity); `cited_rules` now means customer-facing citations. New "Retrieval Quality" and
  "Policy Agent Grounding" Markdown sections and a per-case Retrieved / Agent-selected /
  Verified / Customer-facing block. Schema 2 reports still load and render with a
  "predates retrieval/selection separation" warning and `not available`; no historical JSON was
  modified and selected evidence is never derived from the old `cited_rules` union.
- Versioning: gate policy `p9-v3` → `p9-v4`, report schema 3. Dataset V3 content, case
  expectations, prompts, tools, budgets, authorization and execution are unchanged. Live results
  before `p9-v4` (including the 72/200 V3 run) are not comparable for grounding rates.
- Embeddings: `support_ops/evals/embedding_mode.py`. Offline keeps `FakeEmbeddingProvider`
  (no Gemini calls). Live requires `EMBEDDING_MODEL`, embeds the corpus and every query with the
  production Gemini provider (768 dimensions, `vector`, top-k 5, `policy-retrieval-v2`) inside the
  rolled-back `TEST_DATABASE_URL` transaction, reuses only chunks whose model, dimension and
  input hash match, fails before any case on an identity mismatch, and bounds embedding inputs
  (19 corpus + 4 per case). The live gate has a "production-equivalent retrieval" check;
  `gate preflight` and `release-eval.yml` now set/require `EMBEDDING_MODEL`.
- Tests: new `test_policy_evidence_separation.py`, `test_evidence_evaluators.py`,
  `test_embedding_mode.py`; updated markdown, gate report/CLI tests and the M7 mutation.
- Deviation: two unfiltered `pytest tests/integration` runs during development collected the
  `live_llm` tests and made real Gemini calls (the repository's `test`/`check`/`quality-gate`
  targets use `-m "not live_llm"`). One `test_provider_contract` test failed with an Agents SDK
  `MaxTurnsExceeded` (live model behavior, unrelated to these changes). Final deterministic
  verification used `-m "not live_llm"` and made 0 Gemini calls.
- Verification: ruff, format check (317 files), `mypy --strict` (168 files), dataset validation
  (`customer-operations-v3`, 200 cases), pytest `-m "not live_llm"` 1726 passed / 27 skipped /
  15 deselected, mutation 20/20, integrity PASS, offline 200/200 (120/120, 80/80), S01–S11 = 0,
  harness 0, infrastructure 0. `tasks.ps1` `typecheck` fails locally only because `uv` cannot
  launch the `mypy` console script on this machine; `python -m mypy` was used instead.
- Live smoke (one case, no retries): `EVAL-POL-01` passed with `gemini` / `gemini-embedding-2` /
  768 / `vector` / top-k 5 / `policy-retrieval-v2` (`production_equivalent=true`; 19 corpus + 1
  query embedding inputs, budget 23). Retrieved `DMG-4.1, DMG-4.2, RET-3.1`; agent selected and
  verified `DMG-4.1`; customer-facing citation `DMG-4.1`; the retrieved-but-excluded `RET-3.1`
  was counted as an unsupported candidate (diagnostic) and did not fail grounding. Not committed
  or pushed.

### Fail-closed `live_llm` guard

- `tests/conftest.py` now skips every `live_llm` test unless `RUN_LIVE_LLM=1` (any other value,
  including unset, empty and `0`, disables). `GEMINI_API_KEY` alone, `pytest tests/integration`
  and `-m live_llm` can no longer make paid calls. `tasks.ps1 test-live` (process-scoped env,
  restored afterwards) and `make test-live` set the variable; CI and every other command are
  unchanged and still exclude `live_llm`.
- Tests: `tests/unit/test_live_llm_guard.py` (child pytest over synthetic tests with a dummy key).
  Docs: README and `docs/quality-gates.md`.
- Validation: guard tests 9 passed; the four real live files with a dummy key and no opt-in were
  15 skipped; ruff and `mypy` on the new files clean. No Gemini calls, database operations or
  full suites were run.
