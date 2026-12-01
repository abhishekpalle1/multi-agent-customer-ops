"""Smoke-check a running API + UI without any model call.

``python -m support_ops.api.smoke [--base-url http://127.0.0.1:8000]`` verifies liveness,
reports readiness, checks that the UI page is served with its Content-Security-Policy, and
that ``POST /chat`` without credentials is refused (401) before any agent runs. It sends no
token and no customer message, so it can never reach Gemini or write data.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from email.message import Message
from typing import Final
from urllib.parse import urlsplit

DEFAULT_BASE_URL: Final = "http://127.0.0.1:8000"
_TIMEOUT_SECONDS: Final = 10


@dataclass(frozen=True, slots=True)
class Reply:
    status: int
    headers: dict[str, str]
    body: bytes


Fetch = Callable[[str, str, bytes | None], Reply]


def http_fetch(base_url: str) -> Fetch:
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("--base-url must be an http(s) URL.")

    def fetch(method: str, path: str, body: bytes | None) -> Reply:
        request = urllib.request.Request(  # noqa: S310 - scheme validated above
            base_url.rstrip("/") + path,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:  # noqa: S310
                return Reply(response.status, _lower(response.headers), response.read())
        except urllib.error.HTTPError as error:
            return Reply(error.code, _lower(error.headers), error.read())

    return fetch


def _lower(headers: Message) -> dict[str, str]:
    return {key.lower(): value for key, value in headers.items()}


def run_smoke(fetch: Fetch) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []

    live = fetch("GET", "/health/live", None)
    checks.append(("liveness", live.status == 200, str(live.status)))

    ready = fetch("GET", "/health/ready", None)
    try:
        state = json.loads(ready.body).get("status", "unknown")
    except ValueError:
        state = "unreadable"
    # Readiness is reported, not required: a demo without Gemini config is still smokeable.
    checks.append(("readiness (report only)", True, f"{ready.status} {state}"))

    page = fetch("GET", "/", None)
    csp = page.headers.get("content-security-policy", "")
    checks.append(
        ("ui page + csp", page.status == 200 and "default-src 'none'" in csp, str(page.status))
    )

    script = fetch("GET", "/static/app.js", None)
    checks.append(("ui assets", script.status == 200, str(script.status)))

    refused = fetch("POST", "/chat", b'{"message": "smoke"}')
    checks.append(("chat refuses anonymous", refused.status == 401, str(refused.status)))
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m support_ops.api.smoke")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args(argv)
    try:
        checks = run_smoke(http_fetch(args.base_url))
    except (ValueError, OSError) as exc:
        print(f"api-smoke: cannot reach the API ({type(exc).__name__}).", file=sys.stderr)
        return 2
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}  [{detail}]")
    return 0 if all(passed for _, passed, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
