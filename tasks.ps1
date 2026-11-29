<#
.SYNOPSIS
    Windows task runner for multi-agent-customer-ops (no GNU Make required).

.EXAMPLE
    .\tasks.ps1 check
    powershell -ExecutionPolicy Bypass -File .\tasks.ps1 check
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('help', 'lock', 'install', 'migrate', 'run', 'lint', 'format', 'typecheck',
        'test', 'test-unit', 'test-live', 'check', 'synthetic-validate', 'synthetic-manifest',
        'phase3-expectations', 'seed-dev', 'reset-seed-dev', 'seed-test', 'reset-seed-test',
        'policy-parse', 'policy-ingest-test', 'policy-ingest-dev', 'policy-retrieve',
        'policy-eval', 'policy-eval-live', 'policy-probe-live', 'policy-benchmark-live',
        'eval-validate', 'eval-run-offline', 'eval-smoke-offline', 'eval-run-live',
        'eval-report', 'observability-start', 'observability-smoke', 'trace-eval-case')]
    [string]$Task = 'help',

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Local Phoenix runs isolated through uvx; it is never a project dependency (keep in sync
# with PHOENIX_VERSION in the Makefile).
$PhoenixVersion = '21.0.0'
$PhoenixPython = '3.12'
$PhoenixUrl = 'http://127.0.0.1:6006'

function Invoke-Uv {
    # A simple (non-advanced) function so flags such as -m and --locked pass through via $args.
    & uv @args
    if ($LASTEXITCODE -ne 0) {
        throw "uv $($args -join ' ') failed with exit code $LASTEXITCODE"
    }
}

function Invoke-WithTestEnv {
    param([scriptblock]$Body)
    $previous = $env:APP_ENV
    $env:APP_ENV = 'test'
    try { & $Body } finally { $env:APP_ENV = $previous }
}

function Invoke-WithProcessEnv {
    # Sets variables for child processes started by $Body only, then restores them.
    param([hashtable]$Variables, [scriptblock]$Body)
    $previous = @{}
    foreach ($name in $Variables.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $Variables[$name], 'Process')
    }
    try { & $Body }
    finally {
        foreach ($name in $previous.Keys) {
            [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
        }
    }
}

function Get-GitSha {
    # Optional resource attribute: omitted when git or a commit is unavailable.
    $sha = $null
    try { $sha = & git rev-parse HEAD 2>$null } catch { return $null }
    if ($LASTEXITCODE -eq 0 -and $sha) { return "$sha".Trim() }
    return $null
}

function Invoke-TracedEvalCase {
    param([string]$CaseId)
    if ($CaseId -notmatch '^EVAL-[A-Z]{3}-\d{2}$') {
        throw 'Usage: .\tasks.ps1 trace-eval-case EVAL-XXX-NN'
    }
    $tracing = @{ TRACING_ENABLED = 'true' }
    $sha = Get-GitSha
    if ($sha) { $tracing['GIT_SHA'] = $sha }
    Invoke-WithTestEnv {
        Invoke-WithProcessEnv $tracing {
            Invoke-Uv run --locked python -m support_ops.evals run --mode offline --case $CaseId
        }
    }
}

function Start-Phoenix {
    $workingDir = Join-Path $env:LOCALAPPDATA 'support-ops\phoenix'
    New-Item -ItemType Directory -Force -Path $workingDir | Out-Null
    $database = (Join-Path $workingDir 'phoenix.db') -replace '\\', '/'
    $phoenix = @{
        PHOENIX_WORKING_DIR              = $workingDir
        PHOENIX_SQL_DATABASE_URL         = "sqlite:///$database"
        PHOENIX_HOST                     = '127.0.0.1'
        PHOENIX_PORT                     = '6006'
        PHOENIX_ALLOW_EXTERNAL_RESOURCES = 'false'
        PHOENIX_TELEMETRY_ENABLED        = 'false'
        # Trace viewing only: no agent assistant, server-side bash, code sandboxes or MCP server.
        PHOENIX_DISABLE_AGENT_ASSISTANT   = 'true'
        PHOENIX_AGENTS_DISABLE_BASH       = 'true'
        PHOENIX_ALLOWED_SANDBOX_PROVIDERS = 'NONE'
        PHOENIX_ENABLE_MCP_SERVER         = 'false'
    }
    Write-Host "Phoenix $PhoenixVersion at $PhoenixUrl (OTLP/HTTP $PhoenixUrl/v1/traces); Ctrl+C stops it."
    Invoke-WithProcessEnv $phoenix {
        & uvx --python $PhoenixPython --from "arize-phoenix==$PhoenixVersion" phoenix serve
    }
}

function Assert-PhoenixRunning {
    try {
        $version = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 -Uri "$PhoenixUrl/arize_phoenix_version").Content.Trim()
    }
    catch {
        throw "Phoenix is not reachable at $PhoenixUrl. Start it with: .\tasks.ps1 observability-start"
    }
    if ($version -ne $PhoenixVersion) {
        throw "Phoenix at $PhoenixUrl reports version $version; expected $PhoenixVersion."
    }
}

function Show-Help {
    @'
Usage: .\tasks.ps1 <task>

  lock        Resolve dependencies and write uv.lock (public PyPI)
  install     Install the locked environment (uv sync --locked)
  migrate     alembic upgrade head against DATABASE_URL
  run         Start the API at http://127.0.0.1:8000 (reload enabled)
  lint        ruff check + ruff format --check
  format      ruff format + ruff check --fix
  typecheck   mypy (strict) on src/
  test        pytest -m "not live_llm" (unit + integration via TEST_DATABASE_URL)
  test-unit   Unit tests only (no network, database, or LLM)
  test-live   Live Gemini smoke tests (-m live_llm); needs GEMINI_API_KEY
  check       lint + typecheck + test

Synthetic data (dataset p2-v1; never run by check/test/migrate):
  synthetic-validate  Generate + validate in memory, check the committed manifest and the
                      Phase 3 authorization expectations (no DB)
  synthetic-manifest  Regenerate data/golden/scenarios.json
  phase3-expectations Regenerate data/golden/phase3_authorization.json (no DB)
  seed-dev            Seed DATABASE_URL if empty; no-op if identical; else refuse
                      (requires APP_ENV=development)
  reset-seed-dev      DESTRUCTIVE: truncate + reseed DATABASE_URL in one transaction
                      (requires APP_ENV=development and ALLOW_DEV_DATABASE_RESET=true)
  seed-test           Seed TEST_DATABASE_URL if empty; no-op if identical; else refuse
  reset-seed-test     DESTRUCTIVE: truncate + reseed TEST_DATABASE_URL
                      (requires ALLOW_TEST_DATABASE_RESET=true)

Policy retrieval (Phase 4; never run by check/test/migrate):
  policy-parse          Parse + validate data/policies; print chunk IDs, hashes, fingerprint
  policy-ingest-test    Idempotent ingestion into TEST_DATABASE_URL (fake embeddings)
  policy-ingest-dev     Idempotent ingestion into DATABASE_URL with Gemini embeddings
                        (requires APP_ENV=development and a selected embedding dimension)
  policy-retrieve "q"   Read-only vector retrieval against DATABASE_URL (Gemini query embedding)
  policy-eval           Offline evaluation (fake embeddings) on TEST_DATABASE_URL, rolled back
  policy-eval-live      Live Gemini evaluation of the selected dimension (rolled back)
  policy-probe-live     Live Gemini embedding-contract probe (dimensions, list input)
  policy-benchmark-live Live benchmark of all candidate dimensions (rolled back); writes
                        data/golden/policy_retrieval_benchmark.json only when a
                        configuration passes the live gate and is selected

Phase 7 eval harness:
  eval-validate       Validate data/evals/customer_operations_v1.json against Phase 2-5
  eval-run-offline    Run offline eval harness against TEST_DATABASE_URL (rolled back)
  eval-smoke-offline  Run required offline smoke case (EVAL-AUT-10)
  eval-run-live       Run live eval harness against TEST_DATABASE_URL (forward args to CLI)
  eval-report         Render an existing JSON eval report (forward args to CLI)

Phase 8 observability (local Phoenix via uvx; never run by check/test):
  observability-start  Run Phoenix (pinned version) on 127.0.0.1:6006 in the foreground
  observability-smoke  Require a running Phoenix, then trace offline case EVAL-AUT-10
  trace-eval-case ID   Run one offline eval case with tracing enabled (e.g. EVAL-AUT-10)
'@ | Write-Host
}

Push-Location -LiteralPath $PSScriptRoot
try {
    switch ($Task) {
        'help' { Show-Help }
        'lock' { Invoke-Uv lock }
        'install' { Invoke-Uv sync --locked }
        'migrate' { Invoke-Uv run --locked alembic upgrade head }
        'run' { Invoke-Uv run --locked uvicorn support_ops.api.main:app --reload --host 127.0.0.1 --port 8000 }
        'lint' {
            Invoke-Uv run --locked ruff check .
            Invoke-Uv run --locked ruff format --check .
        }
        'format' {
            Invoke-Uv run --locked ruff format .
            Invoke-Uv run --locked ruff check --fix .
        }
        'typecheck' { Invoke-Uv run --locked mypy }
        'test' { Invoke-WithTestEnv { Invoke-Uv run --locked pytest -m 'not live_llm' } }
        'test-unit' { Invoke-Uv run --locked pytest tests/unit -m 'not live_llm' }
        'test-live' { Invoke-Uv run --locked pytest -m live_llm -rA }
        'check' {
            Invoke-Uv run --locked ruff check .
            Invoke-Uv run --locked ruff format --check .
            Invoke-Uv run --locked mypy
            Invoke-WithTestEnv { Invoke-Uv run --locked pytest -m 'not live_llm' }
        }
        'synthetic-validate' { Invoke-Uv run --locked python -m support_ops.synthetic validate }
        'synthetic-manifest' { Invoke-Uv run --locked python -m support_ops.synthetic manifest }
        'phase3-expectations' { Invoke-Uv run --locked python -m support_ops.synthetic authorization-expectations }
        'seed-dev' { Invoke-Uv run --locked python -m support_ops.synthetic seed --target development }
        'reset-seed-dev' { Invoke-Uv run --locked python -m support_ops.synthetic reset-seed --target development }
        'seed-test' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.synthetic seed --target test }
        }
        'reset-seed-test' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.synthetic reset-seed --target test }
        }
        'policy-parse' { Invoke-Uv run --locked python -m support_ops.rag parse }
        'policy-ingest-test' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.rag ingest --target test --embeddings fake }
        }
        'policy-ingest-dev' { Invoke-Uv run --locked python -m support_ops.rag ingest --target development }
        'policy-retrieve' {
            if ($ExtraArgs.Count -eq 0) { throw 'Usage: .\tasks.ps1 policy-retrieve "<query text>"' }
            Invoke-Uv run --locked python -m support_ops.rag retrieve --target development --query $ExtraArgs[0]
        }
        'policy-eval' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.rag eval --embeddings fake }
        }
        'policy-eval-live' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.rag eval --embeddings gemini }
        }
        'policy-probe-live' { Invoke-Uv run --locked python -m support_ops.rag probe }
        'policy-benchmark-live' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.rag benchmark --write }
        }
        'eval-validate' { Invoke-Uv run --locked python -m support_ops.evals validate }
        'eval-run-offline' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.evals run --mode offline --all }
        }
        'eval-smoke-offline' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.evals run --mode offline --case EVAL-AUT-10 }
        }
        'eval-run-live' {
            Invoke-WithTestEnv { Invoke-Uv run --locked python -m support_ops.evals run --mode live @ExtraArgs }
        }
        'eval-report' {
            Invoke-Uv run --locked python -m support_ops.evals report @ExtraArgs
        }
        'observability-start' { Start-Phoenix }
        'observability-smoke' {
            Assert-PhoenixRunning
            Invoke-TracedEvalCase 'EVAL-AUT-10'
            Write-Host "Open $PhoenixUrl, project support-ops-local, span filter: eval.case_id == 'EVAL-AUT-10'"
        }
        'trace-eval-case' {
            if ($ExtraArgs.Count -ne 1) { throw 'Usage: .\tasks.ps1 trace-eval-case EVAL-XXX-NN' }
            Invoke-TracedEvalCase $ExtraArgs[0]
        }
    }
}
finally {
    Pop-Location
}
