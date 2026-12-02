"""Top-level pytest hooks.

Fail-closed guard for paid Gemini tests: ``live_llm`` tests run only when ``RUN_LIVE_LLM=1``.
Having ``GEMINI_API_KEY`` configured (for example in ``.env``) is never enough, and selecting
``-m live_llm`` does not bypass the guard. ``tasks.ps1 test-live`` and ``make test-live`` set
the variable for their pytest process only.
"""

import os

import pytest

LIVE_OPT_IN_ENV = "RUN_LIVE_LLM"
LIVE_SKIP_REASON = (
    f"live_llm tests make paid Gemini calls; set {LIVE_OPT_IN_ENV}=1 "
    "(or use `tasks.ps1 test-live` / `make test-live`) to run them"
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get(LIVE_OPT_IN_ENV) == "1":
        return
    skip_live = pytest.mark.skip(reason=LIVE_SKIP_REASON)
    for item in items:
        if item.get_closest_marker("live_llm") is not None:
            item.add_marker(skip_live)
