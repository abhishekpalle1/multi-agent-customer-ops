# Phase 7 offline evaluation dataset

- Dataset file: `customer_operations_v1.json`
- Dataset ID/version: `customer-operations` / `customer-operations-v1`
- Case count: 200 (`120` core, `80` challenge)
- Schema version: `1`
- Scenario anchor: `2026-11-01T12:00:00Z`

This `customer-operations-v1` dataset was expanded from 60 to 200 curated behavioral cases
before the first Gemini baseline was established.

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
