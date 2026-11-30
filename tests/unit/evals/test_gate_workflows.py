"""Static checks of the Phase 9 workflows and task runners (no YAML dependency)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from support_ops.evals.gates.policy import load_policy

ROOT = Path(__file__).resolve().parents[3]


def _code(text: str) -> str:
    # Content assertions apply to YAML, not to the explanatory comments.
    return "".join(
        line for line in text.splitlines(keepends=True) if not line.lstrip().startswith("#")
    )


CI = _code((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
RELEASE = _code((ROOT / ".github" / "workflows" / "release-eval.yml").read_text(encoding="utf-8"))
TASKS = (ROOT / "tasks.ps1").read_text(encoding="utf-8")
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")

REQUIRED_CI_JOBS = {
    "static": "Static and types",
    "unit": "Unit tests",
    "integration": "Integration tests",
    "offline-reference": "Offline reference and safety",
    "mutation": "Mutation sensitivity",
}
GATE_TASKS = (
    "quality-gate",
    "eval-integrity",
    "eval-gate-offline",
    "eval-gate-mutation",
    "eval-run-release",
    "eval-gate",
)


def _top_level(text: str, key: str) -> str:
    match = re.search(rf"^{key}:\n((?:  .*\n|\n)*)", text, flags=re.MULTILINE)
    assert match, f"missing top-level {key}"
    return match.group(1)


def _jobs(text: str) -> dict[str, str]:
    body = _top_level(text, "jobs")
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _triggers(text: str) -> set[str]:
    return set(re.findall(r"^  ([a-z_]+):", _top_level(text, "on"), flags=re.MULTILINE))


def _make_targets() -> set[str]:
    return set(re.findall(r"^([a-z0-9-]+):", MAKEFILE, flags=re.MULTILINE))


@pytest.mark.parametrize("workflow", [CI, RELEASE], ids=["ci", "release"])
def test_workflows_use_minimum_permissions_timeouts_and_pinned_actions(workflow: str) -> None:
    assert _top_level(workflow, "permissions").strip() == "contents: read"
    assert not re.search(r"^[ \t]+permissions:", workflow, flags=re.MULTILINE)
    for job_id, block in _jobs(workflow).items():
        assert re.search(r"^    timeout-minutes: \d+$", block, flags=re.MULTILINE), job_id
    for action in re.findall(r"uses: (\S+)", workflow):
        assert re.fullmatch(r"[\w-]+/[\w-]+@v\d+(\.\d+){0,2}", action), action
    assert "pull_request_target" not in workflow
    assert "schedule:" not in workflow
    assert re.findall(r"uv sync(.*)", workflow) == [" --locked"] * workflow.count("uv sync")
    for command in re.findall(r"uv run(.*)", workflow):
        assert command.startswith(" --locked"), command
    assert 'TRACING_ENABLED: "false"' in workflow
    assert "phoenix" not in workflow.lower()


def test_ci_jobs_match_the_recommended_required_checks() -> None:
    jobs = _jobs(CI)
    names = {job: re.search(r"^    name: (.+)$", jobs[job], re.MULTILINE) for job in jobs}

    assert {job: match.group(1) for job, match in names.items() if match} == REQUIRED_CI_JOBS
    assert _triggers(CI) == {"pull_request", "push"}


def test_ci_never_receives_secrets_or_calls_gemini() -> None:
    assert not re.search(r"\$\{\{\s*secrets\.", CI)
    assert "GEMINI_API_KEY" not in CI
    assert "environment:" not in CI
    assert "--mode live" not in CI
    assert "supabase" not in CI.lower()
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in CI


def test_ci_database_jobs_use_the_pgvector_service_with_readiness_checks() -> None:
    for job_id in ("integration", "offline-reference", "mutation"):
        block = _jobs(CI)[job_id]
        assert "image: pgvector/pgvector:pg17" in block, job_id
        assert '--health-cmd "pg_isready' in block, job_id
        assert "TEST_DATABASE_URL: postgresql+psycopg://postgres:postgres@localhost" in block


def test_ci_runs_every_deterministic_gate_through_existing_task_targets() -> None:
    jobs = _jobs(CI)
    targets = set(re.findall(r"run: make ([a-z0-9-]+)", CI))

    assert targets <= _make_targets()
    assert {"lint", "typecheck", "eval-validate", "eval-integrity"} <= set(
        re.findall(r"run: make ([a-z0-9-]+)", jobs["static"])
    )
    assert "make test-unit" in jobs["unit"]
    assert "--ignore=tests/integration/evals/test_mutations.py" in jobs["integration"]
    assert "make eval-gate-offline" in jobs["offline-reference"]
    assert "make eval-gate-mutation" in jobs["mutation"]


def test_artifact_paths_match_the_task_runner_output_roots() -> None:
    make_dirs = dict(re.findall(r"^([A-Z_]+_GATE_DIR) := (\S+)$", MAKEFILE, flags=re.MULTILINE))
    ci_paths = set(re.findall(r"path: (\S+)/$", CI, flags=re.MULTILINE))
    release_paths = set(re.findall(r"path: (\S+)/$", RELEASE, flags=re.MULTILINE))

    assert ci_paths == {make_dirs["OFFLINE_GATE_DIR"], make_dirs["MUTATION_GATE_DIR"]}
    assert release_paths == {make_dirs["OFFLINE_GATE_DIR"], "evals/reports/release"}
    assert make_dirs["OFFLINE_GATE_DIR"] in TASKS
    assert make_dirs["MUTATION_GATE_DIR"] in TASKS
    for workflow in (CI, RELEASE):
        uploads = workflow.count("uses: actions/upload-artifact@")
        assert workflow.count("retention-days:") == uploads
        assert workflow.count("if: ${{ !cancelled() }}\n        uses: actions/upload") == uploads
    for forbidden in (".env", "phoenix.db", ".sql", "pg_dump"):
        assert forbidden not in "".join(ci_paths | release_paths)


def test_release_workflow_is_manual_protected_and_single_flight() -> None:
    jobs = _jobs(RELEASE)

    assert _triggers(RELEASE) == {"workflow_dispatch"}
    assert re.search(
        r"^concurrency:\n  group: release-eval\n  cancel-in-progress: false$",
        RELEASE,
        flags=re.MULTILINE,
    )
    assert "environment: gemini-release-eval" in jobs["live"]
    assert "environment:" not in jobs["preflight"]
    assert "needs: preflight" in jobs["live"]
    assert 'if [ "$CONFIRM" != "RUN-PAID-RELEASE-EVAL" ]' in jobs["preflight"]
    assert "CONFIRM: ${{ inputs.confirm }}" in jobs["preflight"]


def test_release_secret_is_scoped_to_the_protected_job_steps_that_need_it() -> None:
    jobs = _jobs(RELEASE)
    secret_lines = [line for line in RELEASE.splitlines() if "${{ secrets." in line]

    assert secret_lines == ["          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}"] * 2
    assert not re.search(r"toJSON\(\s*secrets|secrets\[|inherit", RELEASE)
    assert "${{ secrets." not in jobs["preflight"]
    steps = re.split(r"^      - ", jobs["live"], flags=re.MULTILINE)
    with_secret = [step.splitlines()[0] for step in steps if "${{ secrets." in step]
    assert with_secret == [
        "name: Release preflight (configuration, no model calls)",
        "name: Run fixed release suite (PAID)",
    ]
    # No database secret: the release run uses the job's throwaway pgvector service.
    assert "image: pgvector/pgvector:pg17" in jobs["live"]


def test_release_workflow_runs_exactly_the_fixed_suite_after_preflight() -> None:
    live = _jobs(RELEASE)["live"]
    order = [
        live.index("gate preflight"),
        live.index("run --mode live --release-suite"),
        live.index("gate live"),
    ]

    assert order == sorted(order)
    assert "--all" not in live
    assert not re.search(r"--(case|split|category|level)\b", live)
    assert "if: ${{ !cancelled() && steps.preflight.outcome == 'success' }}" in live
    assert "gate policy --field live_release.agent_model" in live
    assert "continue-on-error" not in RELEASE
    assert "retry" not in RELEASE.lower()


@pytest.mark.parametrize(
    ("name", "text"),
    [("ci", CI), ("release", RELEASE), ("tasks", TASKS), ("make", MAKEFILE)],
)
def test_policy_values_are_never_duplicated_outside_the_policy_file(name: str, text: str) -> None:
    policy = load_policy()
    for value in (
        policy.live_release.agent_model,
        policy.release_suite.membership_sha256,
        policy.dataset.sha256,
        "min_overall_pass_rate",
        "pass_rate",
    ):
        assert value not in text, (name, value)


@pytest.mark.parametrize(("name", "text"), [("tasks", TASKS), ("make", MAKEFILE)])
def test_every_live_invocation_has_an_explicit_selection(name: str, text: str) -> None:
    live_lines = [line for line in text.splitlines() if "--mode live" in line]

    assert live_lines, name
    for line in live_lines:
        # Forwarded args are checked by the CLI, which refuses a live run without a selector.
        assert re.search(r"--release-suite|@ExtraArgs|\$\(ARGS\)", line), (name, line)
    assert sum("--mode live --release-suite" in line for line in live_lines) == 1


def test_gate_tasks_exist_in_both_runners() -> None:
    validate_set = re.search(r"\[ValidateSet\(([^)]*)\)\]", TASKS)
    assert validate_set
    phony = re.search(r"^\.PHONY:((?:.*\\\n)*.*)$", MAKEFILE, flags=re.MULTILINE)
    assert phony
    for task in GATE_TASKS:
        assert f"'{task}'" in validate_set.group(1), task
        assert re.search(rf"^\s+'{task}' \{{", TASKS, flags=re.MULTILINE), task
        assert re.search(rf"^  {task}\s", TASKS, flags=re.MULTILINE), f"help: {task}"
        assert task in phony.group(1).split(), task
        assert task in _make_targets(), task
