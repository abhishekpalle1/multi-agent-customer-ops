"""``api-smoke`` checks a served app without credentials or model calls."""

from api_fixtures import FakeOperations, app_for, result, runtime
from fastapi.testclient import TestClient

from support_ops.agents.contracts import RunOutcome
from support_ops.api.routes.health import readiness_engine
from support_ops.api.smoke import Reply, run_smoke


def test_smoke_passes_against_the_app_and_never_runs_an_operation() -> None:
    operations = FakeOperations(lambda _request: result(RunOutcome.COMPLETED))
    app = app_for(runtime(operations))
    # Unit tests never resolve DATABASE_URL; readiness then reports not_ready (report only).
    app.dependency_overrides[readiness_engine] = lambda: None
    with TestClient(app) as client:

        def fetch(method: str, path: str, body: bytes | None) -> Reply:
            response = client.request(
                method, path, content=body, headers={"Content-Type": "application/json"}
            )
            headers = {key.lower(): value for key, value in response.headers.items()}
            return Reply(response.status_code, headers, response.content)

        checks = run_smoke(fetch)

    assert all(passed for _, passed, _ in checks), checks
    assert operations.requests == []
