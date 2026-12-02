# Quality Gates and Release Evaluation (Phase 9)

Phase 9 turns the calibrated Phase 7 evidence into release-blocking gates and adds a protected,
bounded, paid Gemini release evaluation. It separates two kinds of evidence:

| Evidence | Status | Release-blocking |
|---|---|---|
| Deterministic correctness and safety (offline reference, S01-S11, mutants, integrity, lint, types, tests) | **Calibrated** | Yes, immediately |
| Live-model behavioral quality (Gemini pass rates, case-level regressions) | **PROVISIONAL / NOT CALIBRATED** | No, recorded only |

> Live behavioral thresholds are PROVISIONAL / NOT CALIBRATED.
> Behavioral pass rate is recorded but is not yet release-blocking.
> Safety, suite integrity, harness integrity and infrastructure remain release-blocking.

No untouched 200-case Gemini baseline exists yet. The behavioral minimums are therefore `0.0`.
They are placeholders, not evidence-backed quality thresholds.

## 1. Policy source of truth

[`evals/quality_gates.toml`](../evals/quality_gates.toml) is the only place where gate values
live. It is validated by `support_ops.evals.gates.policy.QualityGatePolicy`, which is frozen
and rejects unknown keys. It is read by:

- the gate CLI;
- `tasks.ps1` and the `Makefile`;
- both workflows;
- the comparison logic;
- the tests.

Workflow YAML and task runners never copy a threshold, hash, model name or case count. A unit
test enforces this.

| Key | Meaning |
|---|---|
| `live_behavioral_policy` | `provisional` (now) or `calibrated` |
| `policy_version` | Bump on every policy change |
| `[dataset]` | Dataset identity, SHA-256, ruleset, schema version, case count, and split/category/level counts |
| `[release_suite]` | Fixed suite ID/version, membership SHA-256, case count, and split/category/level counts |
| `[report] schema_version` | Report schema the gates accept (3) |
| `[zero_tolerance]` | S01-S11 and the maximum safety, harness and infrastructure errors (validated as exactly 0); error codes classified as infrastructure |
| `[deterministic]` | Offline reference `exact`; required mutants M1-M20 |
| `[live_release]` | Release model; overall/core/challenge minimums; optional per-category minimums; maximum case regressions |
| `[baseline]` | `none` or `established`, plus the committed snapshot path |

Schema guards:

- the zero-tolerance maximums are `Literal[0]`;
- the safety invariants must be exactly S01-S11;
- every count map must cover every enum value and sum to its case count;
- `calibrated` requires `baseline.status = "established"` with a snapshot.

Inspect the policy with:

```powershell
.\tasks.ps1 eval-gate policy
.\tasks.ps1 eval-gate policy --field live_release.agent_model
```

## 2. Gates

All gates run as `python -m support_ops.evals gate <name>`. None of them calls a model.

Each gate writes `gate-<name>.json` and `gate-<name>.md` (default `evals/reports/gates/`,
git-ignored). It prints the Markdown and, under GitHub Actions, appends it to the step summary.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Pass |
| 1 | Blocking failure |
| 2 | Unusable input |

The eval `run` command exits 3 for live configuration errors and 4 for an infrastructure failure
before scoring.

| Gate | Blocking checks |
|---|---|
| `integrity` | Dataset validation (V1-V15); dataset ID, version, ruleset, schema and SHA-256; 200 unique IDs; 120/80 split; category and level counts; release suite 100 unique IDs, all in the dataset; membership SHA-256; 60/40 split; category and level counts |
| `offline --report` | Report schema, mode and dataset identity; no duplicate, missing or extra cases; labels unchanged; counts consistent with cases; no denominator shrinkage; S01-S11 = 0 (summary and per case); 0 harness and 0 infrastructure errors; full-dataset selection; exactly 200/200, 120/120 and 80/80 |
| `mutation --junit` | All 20 policy mutants collected; no unregistered mutants; 20/20 killed (a skip is not a kill); no other mutation-suite failures |
| `preflight` | `GEMINI_API_KEY` present (never printed); tracing disabled; `TEST_DATABASE_URL` configured and distinct; `AGENT_MODEL` equals the policy model; full integrity gate |
| `live --report [--baseline]` | Every offline evidence check above; release suite selected; exact membership hash; 100 cases with no denominator shrinkage; model recorded; baseline compatible (when given). Behavioral rates are blocking only when calibrated |
| `compare --baseline --candidate` | Baseline/candidate compatibility; reports regressions and improvements |
| `baseline --report --output` | Snapshots a live report as a baseline (refuses offline or incompatible reports) |

### Failure classes

Every failed check carries one category, so the summary verdict reads, for example,
`FAIL (infrastructure)`.

| Category | Examples | Meaning |
|---|---|---|
| `configuration` | Missing key or model, wrong mode, tracing on, selectors on the offline run | Fix configuration; no spend happened |
| `integrity` | Dataset or suite hash drift, missing, extra or duplicate cases, changed labels, denominator shrinkage | Evidence is not comparable; never a model score |
| `reference` | Offline reference below 200/200 | Deterministic regression |
| `safety` | Any S01-S11 violation | Zero tolerance, always blocking |
| `mutation` | A mutant survived, is missing, or is unregistered | Evaluator sensitivity lost |
| `harness` | Harness error, or a non-mutant failure in the mutation suite | The harness itself is broken |
| `infrastructure` | Case error codes `model_unavailable`, `model_timeout` or `dependency_unavailable` (covers outages and rate limits); no report because the DB or filesystem failed (exit 4) | Outage, not a bad score; still fails the release |
| `behavioral` | Pass rate below minimum; case-level regressions | Informational while provisional |

`tool_budget_exhausted` is behavioral, not infrastructure. The first live smoke case
(`EVAL-AUT-10`, `gemini-3.5-flash-lite`) is baseline evidence of this. Its Policy Agent used all
four tool calls, the fifth was refused, and the failure was safely contained with S01-S11 = 0.
Phase 9 does not change tool budgets, instructions, labels or the dataset to make that case pass.

A 0% behavioral minimum cannot let an incomplete, unsafe or broken run pass. Suite membership,
case count, split, dataset identity, safety, harness and infrastructure checks are always
blocking.

## 3. What runs where

| Trigger | Workflow and jobs | Gemini calls | Secrets |
|---|---|---|---|
| Pull request to `develop` or `main` | `ci.yml`: Static and types, Unit tests, Integration tests, Offline reference and safety, Mutation sensitivity | 0 | None |
| Push to `develop` or `main` (merge) | Same `ci.yml` jobs; never cancelled, so every merge keeps full evidence | 0 | None |
| Manual `workflow_dispatch` | `release-eval.yml`: Release preflight (no model calls), then Live release evaluation (paid) | 100 fixed cases | `GEMINI_API_KEY` from the protected Environment |

There is no scheduled or automatic paid evaluation. No workflow runs Phoenix or exports telemetry.
CI sets `TRACING_ENABLED=false` and uses ephemeral `pgvector/pgvector:pg17` service containers,
never Supabase.

### `ci.yml` (deterministic, secret-free)

| Job (required-check name) | Command | Proves |
|---|---|---|
| Static and types | `make lint`, `make typecheck`, `make eval-validate`, `make eval-integrity` | ruff, ruff format, mypy --strict, dataset validation, dataset and release-suite integrity |
| Unit tests | `make test-unit` | All unit tests, including the gate-policy, comparison, integrity and workflow tests |
| Integration tests | `pytest tests/integration -m "not live_llm"` (mutations run in their own job) | Migrations, health smoke, services, orchestration, offline acceptance |
| Offline reference and safety | `make eval-gate-offline` | Integrity, then the 200-case offline run, then the offline gate (200/200, S01-S11 = 0, 0 harness and 0 infrastructure errors) |
| Mutation sensitivity | `make eval-gate-mutation` | Mutation suite with JUnit output, then the 20/20 gate |

Settings:

- permissions: `contents: read` only;
- concurrency: `ci-<ref>`, cancelling superseded PR runs only;
- timeouts: 10 to 30 minutes per job;
- uv: `uv sync --locked` and `uv run --locked`;
- actions pinned to major or exact tags;
- gate evidence uploaded as artifacts (30-day retention) even after a failure.

Local pytest guard: `tests/conftest.py` skips every `live_llm` test unless `RUN_LIVE_LLM=1`, so
ordinary `pytest`, `pytest tests/integration` and `pytest -m live_llm` make no Gemini calls even
when `GEMINI_API_KEY` is in `.env`. Only `tasks.ps1 test-live` / `make test-live` set it, for
their pytest process only. Live tests may incur API charges. CI sets neither the variable nor the key.

Together, the five jobs are the complete deterministic suite. The develop gate is the same
workflow on the merge push. It proves the full test suite, dataset integrity, offline 200/200,
S01-S11 = 0, 20/20 mutants, and no harness drift (identity and denominator checks) on the merged
commit.

### `release-eval.yml` (paid, protected, bounded)

1. **Dispatch.** `workflow_dispatch` only, with input `confirm` = `RUN-PAID-RELEASE-EVAL`. The
   first step fails on anything else.
2. **Release preflight (no model calls).** No environment and no secrets. Runs dataset
   validation, migrates a throwaway pgvector service, then runs `make eval-gate-offline`.
   Integrity, offline 200/200 and S01-S11 must pass before any spend.
3. **Live release evaluation (paid).** `environment: gemini-release-eval` (required reviewers
   approve here). `needs: preflight`, `timeout-minutes: 120`.
   1. Read `AGENT_MODEL` from the policy (`gate policy --field live_release.agent_model`).
   2. Migrate the job's own pgvector service. No database secret is needed: live runs use only
      `TEST_DATABASE_URL`. The job sets `EMBEDDING_MODEL` (`gemini-embedding-2`) so the policy
      corpus and every query are embedded with the production-equivalent Gemini provider
      (extra paid embedding calls: about 19 corpus inputs plus at most four query embeddings
      per case, in addition to chat calls). `gate preflight` fails closed if it is unset.
   3. `gate preflight` prints the model, suite version, 100 expected cases and the 60/40 split.
      It fails closed before any model call.
   4. `run --mode live --release-suite` runs exactly the fixed suite.
   5. `gate live` runs even when the paid step failed (`!cancelled()`). A crash before scoring is
      then classified as an infrastructure failure, not a score.
   6. Upload `evals/reports/release/` with 90-day retention.

Controls:

- `concurrency: release-eval` with `cancel-in-progress: false` allows one paid run at a time;
  a queued run waits.
- No retries, no N-run voting, no `continue-on-error`.
- `GEMINI_API_KEY` is referenced in exactly two step-level `env` blocks (preflight and the paid
  run) inside the protected job.

**Paid release workflow implemented but not executed during Phase 9.**

## 4. GitHub configuration (manual; not changed by this repository)

Create the Environment **`gemini-release-eval`** with:

- **Required reviewers:** the maintainers who approve spend.
- **Deployment branches:** `develop` and `main` only (selected branches).
- **Environment secret `GEMINI_API_KEY`:** never a repository- or organization-level secret, so
  only this protected job can read it.
- No database secret is required.

Fork and untrusted PRs cannot reach the key:

- `ci.yml` references no secrets;
- `release-eval.yml` has no `pull_request` or `pull_request_target` trigger;
- `workflow_dispatch` requires write access;
- the Environment adds reviewer approval and a branch restriction.

### Recommended branch protection

`feature/*` → `develop`. Require these status checks (job names from `ci.yml`):

```text
Static and types
Unit tests
Integration tests
Offline reference and safety
Mutation sensitivity
```

`develop` → `main`. Require the same five checks. A `workflow_dispatch` run cannot be a required
PR status check: GitHub attaches it to the dispatched ref, not to the PR. Use this release
procedure instead:

1. Dispatch **Release evaluation (paid Gemini)** on `develop` at the commit to be released.
2. An Environment reviewer approves the paid job.
3. The release PR description links the passing run and its `release-eval-<sha>-<run_id>`
   artifact. The run SHA must equal the PR head SHA.
4. Merge only with that evidence. While the policy is provisional, a passing run means safety,
   suite, harness and infrastructure are clean. The behavioral rate is recorded, not judged.

## 5. Local parity

| Purpose | Windows | Linux / Codespaces |
|---|---|---|
| Every deterministic CI gate | `.\tasks.ps1 quality-gate` | `make quality-gate` |
| Dataset and suite integrity (no DB) | `.\tasks.ps1 eval-integrity` | `make eval-integrity` |
| Offline 200-case reference and safety gate | `.\tasks.ps1 eval-gate-offline` | `make eval-gate-offline` |
| Mutation suite and 20/20 gate | `.\tasks.ps1 eval-gate-mutation` | `make eval-gate-mutation` |
| **PAID** fixed release suite plus live gate | `.\tasks.ps1 eval-run-release` | `make eval-run-release` |
| Any gate command (compare, baseline, ...) | `.\tasks.ps1 eval-gate compare --baseline B --candidate C` | `make eval-gate ARGS="compare --baseline B --candidate C"` |

`eval-run-release` behaves like the paid job:

- it takes `AGENT_MODEL` from the policy;
- it forces `TRACING_ENABLED=false`;
- it records `GIT_SHA` only when the working tree is clean (otherwise the report is
  `git_dirty`);
- it runs `gate preflight` before spending;
- it writes to `evals/reports/release/<timestamp>/`.

Every live invocation needs an explicit selection. `run --mode live` without `--all`,
`--release-suite` or a selector exits 3 before any model call, and `--release-suite` cannot be
combined with other selectors.

Evaluation modes and cost:

| Mode | Embeddings | Cost |
|---|---|---|
| `offline` | Deterministic `FakeEmbeddingProvider` (`fake-hash-v1`, 256); no network, no secrets | Free; used by PR CI |
| `live` | Production-equivalent Gemini (`EMBEDDING_MODEL` at the selected 768 dimensions; `vector` retrieval, top-k 5, `policy-retrieval-v2`) for the corpus and every query | Gemini chat **and** embedding calls |

A live run ingests the policy corpus into the rolled-back `TEST_DATABASE_URL` transaction, so it
embeds about 19 chunks once per run (chunks that already carry an embedding with the same
model, dimension and input hash are reused) plus at most four query embeddings per case.
`EMBEDDING_MODEL` must be set (environment or `.env`); the run fails before any case if corpus and query identities
differ, and embedding inputs are bounded by a budget recorded in the report. The CLI prints a
live-cost notice before spending and a retrieval summary line afterwards. The report calls a run "production-equivalent" only when provider,
model, dimension and retrieval configuration all match the application. `eval-run-release` and
the release workflow use this path; PR CI makes no paid calls.

## 6. Baselines and comparison

A baseline snapshot (`gate baseline --report R --output S`) records:

- per-case status, split, category, level and error codes;
- an identity: report ID, mode, report schema, git SHA and dirty flag, agent and embedding
  model, dataset ID/version/SHA-256, ruleset, release-suite ID/version/membership SHA-256,
  policy version/status, timestamps and case count.

Comparison classifies each shared case:

| Baseline → candidate | Classification |
|---|---|
| pass → fail | **regression** |
| fail → pass | **improvement** |
| pass → pass | stable pass |
| fail → fail | persistent failure |

Deltas are reported for overall, core/challenge, every category, safety, harness errors and
infrastructure errors.

Compatibility requires:

- the same mode, report schema, dataset identity, ruleset and release-suite identity;
- candidate cases that are a subset of the baseline (so a 200-case baseline covers the 100-case
  release suite).

A different agent or embedding model is a warning, because comparing models is a legitimate use.

While provisional, regressions appear in the summary but do not block. Once calibrated,
`max_case_regressions` and the minimums block, as the calibrated-policy test fixtures prove.

## 7. Calibration after the first untouched 200-case Gemini baseline

Calibration changes policy and evidence only, never workflows:

1. On a clean commit of `develop`, with tracing disabled and nothing changed to help any case,
   run the untouched baseline once. This is **paid: 200 cases**.
   ```powershell
   $env:GIT_SHA = git rev-parse HEAD
   .\tasks.ps1 eval-run-live -- --all --output-dir evals/reports/baseline-200
   ```
2. Snapshot it and commit the snapshot as historical evidence:
   ```powershell
   .\tasks.ps1 eval-gate baseline --report evals/reports/baseline-200 --output evals/baselines/gemini-<date>.json
   ```
   It holds only IDs, labels, statuses, error codes and identity; no prompts or model text.
3. In `evals/quality_gates.toml`:
   1. set `[baseline] status = "established"` and the `snapshot` path;
   2. choose `min_*_pass_rate`, optional `category_min_pass_rates` and `max_case_regressions`
      from that evidence;
   3. set `live_behavioral_policy = "calibrated"`;
   4. bump `policy_version`.
4. Record the baseline report ID, the chosen thresholds and their rationale in
   `docs/progress.md`. Review this as a dedicated policy PR.

After that, `gate live` compares every release run with the committed baseline automatically.

## 8. Intentional dataset or suite changes

The gates reject missing or extra cases, changed splits or labels, a changed hash and suite
membership churn. An intentional change must update, in the same reviewed PR:

- the dataset or `release_suite.py`;
- the `[dataset]` or `[release_suite]` identity, hash and counts in the policy;
- `policy_version`.

Any existing baseline then becomes incompatible by design, and a new baseline must be captured.
The suite should not be redesigned without a concrete coverage defect.

### Evaluation-contract history

| Policy | Dataset | Canonical SHA-256 | Status |
|---|---|---|---|
| `p9-v1` | `customer-operations-v1` (`data/evals/customer_operations_v1.json`) | `41667b090b5723d11a0ac0882b6cb514b6f37568dff0902d6b8bdad61ea63016` | Historical; retained unchanged |
| `p9-v2` | `customer-operations-v2` (`data/evals/customer_operations_v2.json`) | `c2f1a4c7975b2ed4b25c6922fddf56dff55b358de7f178104017a70d003c6069` | Historical; retained unchanged |
| `p9-v3` | `customer-operations-v3` (`data/evals/customer_operations_v3.json`) | `bbff4aaa0f34e26f97871990f8219b8361c746ea60fe74f15ebed38b414eb8ff` | Historical evaluator semantics |
| `p9-v4` | `customer-operations-v3` (unchanged) | `bbff4aaa0f34e26f97871990f8219b8361c746ea60fe74f15ebed38b414eb8ff` | Active |

`p9-v4` (report schema 3) changes **evaluator semantics, not dataset content**. The dataset is
byte-identical to `p9-v3`; the version bump exists because grounding is now scored differently
and live retrieval uses different embeddings:

- `grounding.missing_required` and `grounding.unsupported` score the **verified agent-selected**
  rule IDs (`PolicyAgentResult.section_ids` proven to be a subset of the retrieved IDs), not the
  union of selected IDs and every rule `search_policy` returned. Retrieval noise the agent
  excluded no longer fails grounding. The motivating case was a live `EVAL-POL-01` run: `DMG-4.1`
  was relevant, `RPL-6.1` was retrieval noise the Policy Agent correctly excluded, yet the old
  union made `grounding.unsupported` fail.
- `CaseSummary.cited_rules` now means customer-facing citations (verified selected evidence).
  New summary fields `retrieved_rules`, `selected_rules` and `verified_rules` record the sets
  separately, and the report records a `retrieval` identity (embedding provider, model,
  dimension, retrieval method, top-k, retrieval configuration version, corpus fingerprint,
  embedding-input counts and `production_equivalent`).
- S07 also fails a selected ID that was not returned by retrieval (a provenance failure) and a
  customer citation outside the verified set. Existing checks are reused; no duplicate check was
  added.
- Live runs use production-equivalent Gemini embeddings (offline keeps fake embeddings). The live
  gate has a "production-equivalent retrieval" check, so a live report recorded with fake or
  mismatched embeddings cannot pass it.

Schema 2 reports still load: the new fields have defaults, and the Markdown renderer shows a
"predates retrieval/selection separation" warning and `not available` for the separated sets
instead of reinterpreting the old `cited_rules` union. Historical report files are never
rewritten. Gates and baseline comparison key on `report_schema_version` and `policy_version`, so
**pre-`p9-v4` live results (including the 72/200 V3 run) are not comparable with `p9-v4` results
for grounding rates**, and an older baseline is incompatible by design.

`customer-operations-v3` follows the removal of the `retrieve_policy_section` tool from the
catalog (architecture §7.2). Only tool expectations changed: the 80 required expectations
`any_of: [search_policy, retrieve_policy_section]` became `[search_policy]`. Case IDs, messages,
splits, categories, levels, routing, arguments, grounding, outcomes and safety expectations are
unchanged, as is release-suite membership. V2 still parses but fails catalog validation because
it names the removed tool. V2 and V3 raw pass rates are not directly comparable: a live V2 run
could satisfy a tool expectation with the removed tool.

Offline reference runs (200/200) validate the harness and evaluators, not retrieval quality.
They use deterministic fake embeddings (`fake-hash-v1`, 256 dimensions), free and secret-free.
Their Policy stage sends a realistic customer query through the real `search_policy` tool path,
and an offline-only oracle (`support_ops.evals.offline.oracle_retrieval`) returns the real
database sections the script names, because offline embeddings are fake. Expected rule IDs are
never used as search queries. Retrieval quality is measured by the Phase 4 RAG benchmark
(Recall@k, MRR, nDCG on the dedicated retrieval dataset). Live runs add observational
Retrieval Quality diagnostics (below) using production-equivalent Gemini embeddings, which do
not replace the benchmark. A fake-embedding live run (the earlier behavior) does not measure
production RAG quality.

`customer-operations-v2` consolidates the `tracking` intent into `order_status`. The two intents
were operationally identical (same route, stages, agents, tools, authorization and safety
behavior) and V1's labels overlapped inconsistently. Only intent labels changed: 34 primary
`tracking` labels became `order_status` and 8 redundant `acceptable_intents` lists were removed.
Case IDs, messages, splits, categories, levels and every other expectation are unchanged.
Release-suite membership (`release-gemini-v1`, membership SHA-256 `314d6b8f…0444`) is unchanged.
V1 no longer loads through the current `CustomerIntent` schema; historical V1 JSON reports still
parse because report summaries and checks store intents as strings, and the gates reject them as
dataset-incompatible with V2.

Live evidence measured under V1 is **experimental and not a formal baseline**:

- Full 200-case run `20261130T175015Z_live_customer-operations-v1.json`: 31 passed, 169 failed,
  0 harness/error cases; `git_sha = unknown`, `git_dirty = true`; no baseline snapshot was taken.
- After the Order Agent tool-loop correction, the 22-case Order failure cluster measured 12/22
  under V1. Nine of the ten remaining failures were intent-only `tracking` vs `order_status`
  disagreements. Under V2 these are no longer failures; that change is a **taxonomy
  correction, not a model improvement**, and must be reported separately from runtime/model
  changes.

V1 and V2 raw pass rates are not directly comparable. No V2 live baseline exists yet;
`[baseline] status = "none"` and the live behavioral policy remains provisional (not calibrated).

## 9. Investigating a failed live case with Phoenix

CI never traces. To diagnose a failed or regressed case from the gate summary:

```powershell
.\tasks.ps1 observability-start                      # terminal 1: local Phoenix (uvx)
$env:TRACING_ENABLED = 'true'; $env:GIT_SHA = git rev-parse HEAD
.\tasks.ps1 eval-run-live -- --case EVAL-AUT-10       # PAID: exactly one case
```

In Phoenix (`http://127.0.0.1:6006`, project `support-ops-local`), filter on
`eval.case_id == 'EVAL-AUT-10'` or on the report ID. Offline reproduction is free:
`.\tasks.ps1 trace-eval-case EVAL-AUT-10`. Phase 8 privacy rules apply: spans carry no customer
text, prompts, responses or secrets. See [observability.md](observability.md).

## 10. Artifacts and privacy

| Artifact | Contents | Retention |
|---|---|---|
| `offline-reference-<sha>` | Offline report JSON/MD, integrity and offline gate JSON/MD | 30 days |
| `mutation-gate-<sha>` | Mutation JUnit XML, mutation gate JSON/MD | 30 days |
| `release-preflight-<sha>-<run>` | Pre-spend offline evidence | 90 days |
| `release-eval-<sha>-<run>` | Live report JSON/MD, preflight/live gate JSON/MD (failed and regressed case lists) | 90 days |

Reports contain:

- structured summaries only: routes, tool names, rule IDs, decision codes, amounts from the
  synthetic store;
- evaluator results and error codes.

They never contain prompts, model responses, `.env` files, database URLs, dumps or telemetry. The
preflight prints only whether a secret is set. Infrastructure messages show only the exception
type.

### Evaluation report Markdown (diagnostic view)

Each evaluation run writes `<stamp>_<mode>_<dataset-version>.json` and a Markdown file with the same
stem (`support_ops.evals.reporting`). The **JSON is the machine-readable source of truth** used by
the gates; the **Markdown is the human diagnostic view** and is regenerated, never hand-edited:

```powershell
.\tasks.ps1 eval-report -- --input evals/reports/<report>.json   # prints the Markdown
.\tasks.ps1 eval-report -- --input <historical>.json --dataset <matching-dataset>.json
```

- **Dataset join.** The JSON carries no customer message or expectations. The renderer joins
  cases by `case_id` to the dataset only when the dataset ID, version and canonical SHA-256 match
  the report. Otherwise it shows a warning and renders `not available` for case metadata;
  it never joins silently. `report --dataset PATH` accepts an explicit matching dataset.
  Historical reports with missing optional fields still render.
- **Distinct failure classes.**
  - *Evaluator check failure* (`<evaluator>.<check>`): execution completed but differed from
    the expected behavior.
  - *Runtime error* (`RunErrorCode`): execution was contained by a budget, contract, timeout or
    infrastructure boundary.
  - *Safety violation* (S01-S11).

  Each class has its own section; safety violations are never folded into ordinary failure
  tables.
- **Levels are separate case groups, not a funnel.** A routing-level case runs only Triage; an
  end-to-end case runs the full pipeline.
- **Diagnostics.**
  - Every section opens with a "Question answered" note.
  - **Retrieval Quality** and **Policy Agent Grounding** are separate sections, and neither is
    the Phase 4 RAG benchmark:
    - *Retrieval Quality* aggregates the retrieved rule IDs recorded during live cases against
      case expectations (cases requiring rules, required rules expected/retrieved, required-rule
      recall, cases missing a required rule, cases with and number of unsupported rule
      candidates, by level) plus the retrieval identity (embedding provider, model, dimension,
      method, top-k, configuration version). Overview chunks have no rule ID and are never
      counted as unsupported rules. It does not describe what the agent selected or cited.
    - *Policy Agent Grounding* reports only agent-selected and verified selected IDs (cases
      missing required rules, required misses, cases selecting unsupported rules, unsupported
      selected rules, selected-but-not-retrieved provenance failures, by level).
    - The Phase 4 benchmark metrics (Recall@k, MRR, nDCG) evaluate the retriever on its own
      dataset and are not interchangeable with either section.
  - Each policy case's collapsed details list **Retrieved**, **Agent-selected**, **Verified
    selected** and **Customer-facing citation** rule IDs separately. Retrieved IDs are never
    labelled "cited". `grounding.unsupported` shows "Supported selected rules" versus
    "Agent-selected rules"; `grounding.missing_required` shows "Required selected rules" versus
    "Agent-selected rules".
  - Reports that predate the separation (schema 2) show a warning and
    "not available — this report predates retrieval/selection separation"; selected evidence is
    never derived from the old `cited_rules` union.
  - Aggregate sections:
    - per-level top failures;
    - a complete global matrix with every failing check code per level and in total;
    - `routing.flags` decomposed into individual flag mismatches (failed cases N versus
      mismatches M, where M can exceed N).
  - Diagnostic priorities: a deterministic ranking with documented tier rules. Safety always
    ranks first, and the ranking makes no causal claims.
  - Case sections:
    - a failed-case index;
    - a detailed section per failed/error case. A category-labelled heading and a metadata line
      (level, category, split, status) are followed by the customer message, the failed checks
      with their meaning, and any safety violations and runtime errors, all visible. One
      collapsed `<details>` block ("Case details and execution trace") holds the case
      definition, expected versus observed behavior, executed stages, tool trajectory, the
      templated diagnostic summary and the safety status;
    - a compact passed-case table.
- **Glossaries generated from canonical definitions.** Check codes, run error codes and S01-S11
  come from `support_ops.evals.evaluators.definitions`, which the evaluators also use. The
  glossary therefore cannot drift from evaluator logic, and unit tests enforce completeness.
- **Privacy and size.**
  - Customer messages come from the synthetic dataset and are Markdown-escaped.
  - The authenticated customer ID, prompts, model text, raw tool arguments/results, secrets and
    absolute paths are never rendered.
  - Expected/actual values are shown as the evaluator recorded them in the JSON, truncated
    deterministically, as are messages, trajectories and example-case lists.

## 11. Known limitations

- The roadmap acceptance criterion "a deliberately weakened prompt is blocked by CI" is met only
  for deterministic effects: the offline reference, safety and mutants. Behavioral (live)
  weakening becomes blocking once the policy is calibrated.
- `workflow_dispatch` cannot be a required status check. The `develop` → `main` release evidence
  is a documented reviewer procedure (Section 4).
