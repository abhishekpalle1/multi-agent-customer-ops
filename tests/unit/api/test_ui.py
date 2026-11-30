"""Demo UI: same-origin static page, accessible structure, safe rendering rules.

Behavior in a real browser is verified manually (docs/api-ui.md); these checks pin the
properties that keep the page safe and accessible without a browser test framework.
"""

import re
from html.parser import HTMLParser

import pytest
from api_fixtures import TOKEN_10, client_for, runtime

from support_ops.agents.contracts import RunOutcome
from support_ops.api.contracts import OperationErrorCode
from support_ops.api.errors import ApiErrorCode
from support_ops.api.routes.ui import STATIC_DIR

ASSETS = ("index.html", "app.js", "app.css", "favicon.svg")


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))


def _page() -> _Page:
    page = _Page()
    page.feed((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
    return page


def _js() -> str:
    return (STATIC_DIR / "app.js").read_text(encoding="utf-8")


def test_index_is_served_same_origin_with_strict_csp() -> None:
    with client_for(runtime()) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    csp = response.headers["content-security-policy"]
    assert "default-src 'none'" in csp
    assert "script-src 'self'" in csp
    assert "connect-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp
    assert "unsafe-eval" not in csp
    assert response.headers["x-content-type-options"] == "nosniff"
    assert TOKEN_10 not in response.text


@pytest.mark.parametrize(
    ("path", "media"),
    [
        ("/static/app.js", "javascript"),
        ("/static/app.css", "text/css"),
        ("/static/favicon.svg", "image/svg+xml"),
    ],
)
def test_assets_are_served_locally(path: str, media: str) -> None:
    with client_for(runtime()) as client:
        response = client.get(path)

    assert response.status_code == 200
    assert media in response.headers["content-type"]


@pytest.mark.parametrize("asset", ASSETS)
def test_no_external_or_cdn_references(asset: str) -> None:
    text = (STATIC_DIR / asset).read_text(encoding="utf-8")
    assert not re.search(r"https?://(?!www\.w3\.org/2000/svg)", text)
    assert not re.search(r"""(src|href)=["']//""", text)
    assert "@import" not in text


def test_every_form_control_has_a_label() -> None:
    tags = _page().tags
    labelled = {attrs.get("for") for tag, attrs in tags if tag == "label"}
    controls = [attrs for tag, attrs in tags if tag in {"input", "textarea", "select"}]

    assert controls
    assert all(control.get("id") in labelled for control in controls)


def test_page_structure_is_accessible() -> None:
    tags = _page().tags
    html = next(attrs for tag, attrs in tags if tag == "html")
    buttons = [attrs for tag, attrs in tags if tag == "button"]
    result = next(attrs for tag, attrs in tags if attrs.get("id") == "result")

    assert html.get("lang") == "en"
    assert any(tag == "meta" and attrs.get("name") == "viewport" for tag, attrs in tags)
    assert any(tag == "main" for tag, _ in tags)
    assert any(tag == "a" and attrs.get("href") == "#main" for tag, attrs in tags)
    assert buttons
    assert all(button.get("type") in {"button", "submit"} for button in buttons)
    assert result.get("aria-live") == "polite"
    assert not any(tag == "script" and "src" not in attrs for tag, attrs in tags)
    assert not any(name.startswith("on") for _, attrs in tags for name in attrs)


def test_styles_keep_focus_visible_and_respect_reduced_motion() -> None:
    css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert ":focus-visible" in css
    assert "outline: none" not in css
    assert "prefers-reduced-motion" in css
    assert "overflow-wrap: anywhere" in css


@pytest.mark.parametrize(
    "sink",
    [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
        "DOMParser",
    ],
)
def test_client_never_renders_server_data_as_html(sink: str) -> None:
    assert sink not in _js()


@pytest.mark.parametrize("storage", ["localStorage", "sessionStorage", "document.cookie"])
def test_demo_token_is_never_persisted(storage: str) -> None:
    assert storage not in _js()


@pytest.mark.parametrize("conversion", ["parseFloat", "Number(", "toFixed", "parseInt"])
def test_money_is_never_converted_to_floating_point(conversion: str) -> None:
    assert conversion not in _js()


def test_client_handles_every_outcome_and_error_code() -> None:
    js = _js()
    outcomes = js[js.index("const OUTCOMES") : js.index("const ERRORS")]
    errors = js[js.index("const ERRORS") : js.index("const LABELS")]
    user_facing = set(ApiErrorCode) - {
        ApiErrorCode.NOT_FOUND,
        ApiErrorCode.METHOD_NOT_ALLOWED,
        ApiErrorCode.CONFLICT,
        ApiErrorCode.HTTP_ERROR,
    }

    assert all(f"{outcome.value}:" in outcomes for outcome in RunOutcome)
    assert all(f"{code.value}:" in errors for code in user_facing)
    assert OperationErrorCode.INTERNAL_ERROR.value in errors
