# Linux/Codespaces/CI task runner. Windows developers use tasks.ps1 (GNU Make not required).

UV_RUN := uv run --locked

# Local Phoenix runs isolated through uvx; it is never a project dependency (keep in sync
# with $PhoenixVersion in tasks.ps1).
PHOENIX_VERSION := 21.0.0
PHOENIX_PYTHON := 3.12
PHOENIX_URL := http://127.0.0.1:6006
PHOENIX_WORKING_DIR ?= $(HOME)/.local/share/support-ops/phoenix

.PHONY: help lock install migrate run lint format typecheck test test-unit test-live check \
	synthetic-validate synthetic-manifest phase3-expectations seed-dev reset-seed-dev seed-test \
	reset-seed-test policy-parse policy-ingest-test policy-ingest-dev policy-retrieve policy-eval \
	policy-eval-live policy-probe-live policy-benchmark-live eval-validate eval-run-offline \
	eval-smoke-offline eval-run-live eval-report observability-start observability-smoke \
	trace-eval-case

help:
	@echo "Targets: lock install migrate run lint format typecheck test test-unit test-live check"
	@echo "Synthetic data: synthetic-validate synthetic-manifest phase3-expectations seed-dev reset-seed-dev seed-test reset-seed-test"
	@echo "  reset-seed-* are destructive and need ALLOW_DEV_DATABASE_RESET / ALLOW_TEST_DATABASE_RESET=true"
	@echo "Policy retrieval: policy-parse policy-ingest-test policy-ingest-dev policy-retrieve Q=\"...\" policy-eval"
	@echo "  live (Gemini): policy-eval-live policy-probe-live policy-benchmark-live"
	@echo "Eval harness: eval-validate eval-run-offline eval-smoke-offline eval-run-live eval-report"
	@echo "Observability (local Phoenix via uvx): observability-start observability-smoke trace-eval-case CASE=EVAL-XXX-NN"

lock:
	uv lock

install:
	uv sync --locked

migrate:
	$(UV_RUN) alembic upgrade head

run:
	$(UV_RUN) uvicorn support_ops.api.main:app --reload --host 127.0.0.1 --port 8000

lint:
	$(UV_RUN) ruff check .
	$(UV_RUN) ruff format --check .

format:
	$(UV_RUN) ruff format .
	$(UV_RUN) ruff check --fix .

typecheck:
	$(UV_RUN) mypy

test:
	APP_ENV=test $(UV_RUN) pytest -m "not live_llm"

test-unit:
	$(UV_RUN) pytest tests/unit -m "not live_llm"

test-live:
	$(UV_RUN) pytest -m live_llm -rA

check: lint typecheck test

# Synthetic data (dataset p2-v1). Never run by check/test/migrate. reset-seed-* are
# destructive and additionally require ALLOW_DEV_DATABASE_RESET / ALLOW_TEST_DATABASE_RESET.
synthetic-validate:
	$(UV_RUN) python -m support_ops.synthetic validate

synthetic-manifest:
	$(UV_RUN) python -m support_ops.synthetic manifest

phase3-expectations:
	$(UV_RUN) python -m support_ops.synthetic authorization-expectations

seed-dev:
	$(UV_RUN) python -m support_ops.synthetic seed --target development

reset-seed-dev:
	$(UV_RUN) python -m support_ops.synthetic reset-seed --target development

seed-test:
	APP_ENV=test $(UV_RUN) python -m support_ops.synthetic seed --target test

reset-seed-test:
	APP_ENV=test $(UV_RUN) python -m support_ops.synthetic reset-seed --target test

# Policy retrieval (Phase 4). Never run by check/test/migrate. Live targets call Gemini.
policy-parse:
	$(UV_RUN) python -m support_ops.rag parse

policy-ingest-test:
	APP_ENV=test $(UV_RUN) python -m support_ops.rag ingest --target test --embeddings fake

policy-ingest-dev:
	$(UV_RUN) python -m support_ops.rag ingest --target development

policy-retrieve:
	@test -n "$(Q)" || (echo 'Usage: make policy-retrieve Q="<query text>"' && exit 1)
	$(UV_RUN) python -m support_ops.rag retrieve --target development --query "$(Q)"

policy-eval:
	APP_ENV=test $(UV_RUN) python -m support_ops.rag eval --embeddings fake

policy-eval-live:
	APP_ENV=test $(UV_RUN) python -m support_ops.rag eval --embeddings gemini

policy-probe-live:
	$(UV_RUN) python -m support_ops.rag probe

policy-benchmark-live:
	APP_ENV=test $(UV_RUN) python -m support_ops.rag benchmark --write

eval-validate:
	$(UV_RUN) python -m support_ops.evals validate

eval-run-offline:
	APP_ENV=test $(UV_RUN) python -m support_ops.evals run --mode offline --all

eval-smoke-offline:
	APP_ENV=test $(UV_RUN) python -m support_ops.evals run --mode offline --case EVAL-AUT-10

eval-run-live:
	APP_ENV=test $(UV_RUN) python -m support_ops.evals run --mode live $(ARGS)

eval-report:
	$(UV_RUN) python -m support_ops.evals report $(ARGS)

# Phase 8 observability. Never run by check/test. Tracing variables apply to the child only.
observability-start:
	mkdir -p "$(PHOENIX_WORKING_DIR)"
	PHOENIX_WORKING_DIR="$(PHOENIX_WORKING_DIR)" \
	PHOENIX_SQL_DATABASE_URL="sqlite:///$(PHOENIX_WORKING_DIR)/phoenix.db" \
	PHOENIX_HOST=127.0.0.1 PHOENIX_PORT=6006 \
	PHOENIX_ALLOW_EXTERNAL_RESOURCES=false PHOENIX_TELEMETRY_ENABLED=false \
	PHOENIX_DISABLE_AGENT_ASSISTANT=true PHOENIX_AGENTS_DISABLE_BASH=true \
	PHOENIX_ALLOWED_SANDBOX_PROVIDERS=NONE PHOENIX_ENABLE_MCP_SERVER=false \
	uvx --python $(PHOENIX_PYTHON) --from "arize-phoenix==$(PHOENIX_VERSION)" phoenix serve

observability-smoke:
	@test "$$(curl -fsS --max-time 5 $(PHOENIX_URL)/arize_phoenix_version)" = "$(PHOENIX_VERSION)" \
		|| (echo "Phoenix $(PHOENIX_VERSION) is not reachable at $(PHOENIX_URL); run make observability-start" && exit 1)
	$(MAKE) trace-eval-case CASE=EVAL-AUT-10
	@echo "Open $(PHOENIX_URL), project support-ops-local, span filter: eval.case_id == 'EVAL-AUT-10'"

trace-eval-case:
	@echo "$(CASE)" | grep -Eq '^EVAL-[A-Z]{3}-[0-9]{2}$$' \
		|| (echo 'Usage: make trace-eval-case CASE=EVAL-XXX-NN' && exit 1)
	APP_ENV=test TRACING_ENABLED=true GIT_SHA="$$(git rev-parse HEAD 2>/dev/null)" \
		$(UV_RUN) python -m support_ops.evals run --mode offline --case $(CASE)