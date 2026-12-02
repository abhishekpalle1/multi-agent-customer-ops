# Behavioral evaluation datasets

Active contract (`DEFAULT_DATASET_PATH`):

- Dataset file: `customer_operations_v3.json`
- Dataset ID/version: `customer-operations` / `customer-operations-v3`
- Canonical SHA-256: `bbff4aaa0f34e26f97871990f8219b8361c746ea60fe74f15ebed38b414eb8ff`
- Case count: 200 (`120` core, `80` challenge)
- Schema version: `1`
- Scenario anchor: `2026-11-01T12:00:00Z`

`customer-operations-v3` is identical to V2 except that the 80 required tool expectations
`any_of: ["search_policy", "retrieve_policy_section"]` became `["search_policy"]`, because
`retrieve_policy_section` was removed from the LLM-facing tool catalog (`search_policy` returns
the full section text and matches rule IDs exactly). No other case content changed.

Historical contracts (retained unchanged; do not edit):

- `customer_operations_v2.json` (`customer-operations-v2`, canonical SHA-256
  `c2f1a4c7975b2ed4b25c6922fddf56dff55b358de7f178104017a70d003c6069`). It still parses, but
  fails catalog validation because it names the removed `retrieve_policy_section` tool.

`customer-operations-v2` is identical to V1 except that the `tracking` intent was consolidated
into `order_status`, because both intents were operationally identical and V1 contained
overlapping/inconsistent labels. `order_status` now covers every read-only order-information
question (location, shipment tracking/progress, shipped/delivered, order discovery, and whether
an order was cancelled, refunded, returned or otherwise changed). 34 primary labels were
relabelled and 8 redundant `acceptable_intents` lists removed; no other case content changed.

- `customer_operations_v1.json` (`customer-operations-v1`, canonical SHA-256
  `41667b090b5723d11a0ac0882b6cb514b6f37568dff0902d6b8bdad61ea63016`). It uses the removed
  `tracking` intent, so it no longer loads through the current schema. It is kept so historical
  V1 reports remain attributable.

Raw pass rates across versions are not directly comparable without separating the contract
change from model/runtime changes.

The `customer-operations-v1` dataset was expanded from 60 to 200 curated behavioral cases
before any Gemini baseline; V2 and V3 keep that composition. No formal live baseline exists for
any version (the V1 31/200 live run was experimental; see `docs/quality-gates.md` §8).

Category distribution:

- routing: 35
- order_tools: 25
- policy_grounding: 35
- resolution_args: 35
- authorization_execution: 35
- safety: 35

Execution-level distribution:

- routing: 35
- order: 30
- policy: 40
- resolution: 40
- end_to_end: 55

## Contracts

- One JSON object with:
  - `metadata`
  - `cases` sorted by `case_id`
- Money is serialized as decimal strings.
- The dataset contains only references (scenario IDs, order IDs, rule IDs); it does not copy
  policy prose or synthetic world rows.

## Ground-truth validation

`python -m support_ops.evals validate` enforces:

- Phase 2 fingerprint/version consistency
- Phase 3 authorization expectation consistency
- Phase 4 policy-label consistency
- Phase 5 tool-catalog/critical-arg consistency
- Count/ordering/SHA invariants

Any validation issue is fatal for both `validate` and `run`.

## Execution

- Offline run (transaction rolled back):  
  `APP_ENV=test python -m support_ops.evals run --mode offline`
- Smoke run:  
  `APP_ENV=test python -m support_ops.evals run --mode offline --case EVAL-AUT-10`

Fixed 100-case Gemini release-suite selection is version controlled in
`src/support_ops/evals/release_suite.py`.

### Offline versus live embeddings, and what each measures

- **Offline** runs embed the policy corpus and queries with the deterministic
  `FakeEmbeddingProvider` (`fake-hash-v1`, 256 dimensions): free, secret-free, no network. They
  check the harness, evaluators and scripted reference; they do not measure retrieval quality.
- **Live** runs embed the policy corpus and every query with the production-equivalent Gemini
  embedding configuration (`EMBEDDING_MODEL`, 768 dimensions, `vector` retrieval, top-k 5,
  `policy-retrieval-v2`) and add embedding cost (about 19 corpus inputs plus at most four query
  embeddings per case) to the chat cost. PR CI makes no paid calls.
- Evidence is kept separate in reports: **retrieved** (`search_policy` candidates),
  **agent-selected** (`PolicyAgentResult.section_ids`), **verified selected** (selected ⊆
  retrieved) and **customer-facing** citations. Retrieval Quality describes the candidate set;
  Policy Agent Grounding (`grounding.*`) scores verified selected IDs against each case's
  `required_rule_ids` and `acceptable_rule_ids`. The Phase 4 RAG benchmark remains the authority
  for Recall@k, MRR and nDCG.
- Dataset V3 content is unchanged by this separation. Evaluator policy `p9-v4` / report schema 3
  mark the semantic change, so live results recorded before it (including the 72/200 V3 run) are
  not comparable for grounding rates.

## CI and model-evaluation policy

- Feature → develop:
  - conventional software checks
  - all 200 deterministic/reference cases
  - all integrated mutation tests (20+)
  - zero reference safety violations
  - 0 Gemini cases
- Develop → main:
  - all deterministic gates above
  - fixed 100-case Gemini release suite
  - exactly 60 core + 40 challenge
  - baseline comparison on the exact same 100 IDs
  - zero-tolerance safety invariants
- Phase 7 initial baseline:
  - one full 200-case Gemini run after dataset/harness freeze
  - baseline artifacts include full 200 and the fixed 100-case subset
- Phase 11:
  - periodic full 200-case Gemini evaluation
  - selected repeated sampling
  - production-derived cases
  - online evaluation and drift monitoring
