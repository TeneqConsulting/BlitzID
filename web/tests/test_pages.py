"""Public page tests: templates render, routes resolve, schema is served."""

from __future__ import annotations

from html import unescape
from pathlib import Path
from typing import Any, cast
from urllib.robotparser import RobotFileParser

import fakeredis
import pytest
import redis
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from app.cache import KeyCache
from app.config import Settings
from app.main import create_app


def _assert_landing_hero(text: str) -> None:
    hero = text.split('<section class="hero">', 1)[1].split("</section>", 1)[0]
    assert "<h1>ID documents <span>as structured JSON.</span></h1>" in hero
    assert "/static/passport-specimen.webp" in hero
    assert (
        'class="demo__doc-link" href="/static/passport-specimen.webp" target="_blank"'
        in hero
    )
    assert 'href="/docs">View API reference</a>' in hero
    assert 'href="/login">Create a free API key</a>' in hero
    assert "Deploy the open-source API" in hero
    assert 'id="pricing"' in text
    assert "100 free requests/month, no card required" in " ".join(text.split())
    assert 'href="/privacy">Privacy</a>' in text


def _assert_plan_card(
    text: str,
    price: str,
    requests: str,
    rate: str | None = None,
    keys: str | None = None,
) -> None:
    assert f"{price} <span>/ month</span>" in text
    assert f"{requests} requests / month" in text
    if rate is not None:
        assert f"{rate} requests / minute" in text
    if keys is not None:
        assert f"{keys} active API key" in text


def _assert_landing_prices(text: str) -> None:
    _assert_plan_card(text, "$0", "100", keys="1")
    _assert_plan_card(text, "$20", "2,500", rate="60")
    _assert_plan_card(text, "$80", "12,500", rate="300")
    _assert_plan_card(text, "$300", "50,000", rate="600", keys="10")


def _assert_landing_pricing_copy(text: str) -> None:
    assert "All API analyses included" not in text
    assert text.count("All API analyses</li>") == 4
    assert "Hosted dashboard and API docs" not in text
    assert "No direct support" in text
    assert "Email support" in text
    assert "Scheduled calls support" in text
    assert "Private Discord support" in text


def _assert_landing_pricing_positioning(text: str) -> None:
    flat = " ".join(text.split())
    assert "Start with 100 free requests a month" in text
    assert "All plans include every analysis" in flat
    assert "Need a custom Enterprise plan?" in text
    assert "free requests/month, no card required" in flat


def _assert_landing_pricing_links(text: str) -> None:
    assert (
        'class="button button--primary button--lg" '
        'href="mailto:sales@teneq.co?subject=BlitzID%20Enterprise">Contact sales</a>'
        in text
    )
    assert "price-card--enterprise" not in text
    assert "Enterprise: contact sales" not in text
    assert "Unlimited volume" not in text
    assert "SSO/SAML" not in text
    assert "Priority email support" not in text
    assert "/login?plan=starter" in text
    assert "/login?plan=pro" in text
    assert "/login?plan=scale" in text


def _assert_landing_pricing(text: str) -> None:
    _assert_landing_prices(text)
    _assert_landing_pricing_copy(text)
    _assert_landing_pricing_positioning(text)
    _assert_landing_pricing_links(text)


def _assert_landing_data_claims(flat: str, text: str) -> None:
    assert "MRZ check digits" in flat
    assert "not whether the document is genuine" in flat
    assert "warm CPU benchmark" in flat
    assert "warm laptop" not in flat
    assert (
        "Structured extraction and consistency checks send extracted OCR "
        "text—not document images—to a model provider."
    ) in flat
    assert "POST /v1/verify" in text
    assert '"check_digits"' not in text
    assert '"quality"' not in text.split('"face"', 1)[1].split("</pre>", 1)[0]


def _assert_landing_tamper_claims(flat: str, text: str) -> None:
    assert "<h3>Tamper signals</h3>" in text
    assert "not proof of forgery" in flat
    assert "tamper-signal analyses run on BlitzID's hosted stack" in flat
    assert "Does BlitzID detect forged or altered IDs?" in flat


def _assert_landing_copy(text: str) -> None:
    assert 'id="developers-title">From document to structured result</h2>' in text
    lead = text.split('<p class="lead">', 1)[1].split("</p>", 1)[0]
    assert " ".join(lead.split()) == (
        "Choose OCR, MRZ, barcode, face, antispoof, or tamper-signal analyses "
        "and get structured results for passports, driver's licenses, and ID cards."
    )
    flat = " ".join(text.split())
    _assert_landing_data_claims(flat, text)
    _assert_landing_tamper_claims(flat, text)


def _assert_landing_retention(text: str) -> None:
    assert '<section class="retention-panel" aria-labelledby="retention-title">' in (
        text
    )
    assert "Default retention" in text
    assert "results stay readable for 60 seconds" in text
    assert "2012-04-15" in text
    assert "120415" not in text
    assert 'id="faq"' in text
    assert '<ol class="retention">' in text
    assert 'href="mailto:sales@teneq.co?subject=BlitzID%20Enterprise"' in text


def _assert_footer_navigation(footer: str) -> None:
    assert footer.lstrip().startswith('<div class="container footer-grid">')
    assert "mailto:" not in footer
    assert 'href="/docs">Docs</a>' in footer
    assert 'href="/#pricing">Pricing</a>' in footer
    assert 'href="https://github.com/TeneqConsulting/BlitzID"' in footer
    assert 'href="/llms.txt">llms.txt</a>' in footer
    assert '<svg viewBox="0 0 16 16"' in footer


def _assert_footer_legal(footer: str) -> None:
    assert "Changelog" not in footer
    assert "© <span data-year>2026</span> Teneq Consulting LLC" in footer
    assert "All rights reserved" not in footer
    assert "trademark" not in footer


def _assert_landing_footer(text: str) -> None:
    footer = text.split('<footer class="site-footer">', 1)[1]
    _assert_footer_navigation(footer)
    _assert_footer_legal(footer)


def test_landing_renders(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    text = response.text
    _assert_landing_hero(text)
    _assert_landing_pricing(text)
    _assert_landing_copy(text)
    _assert_landing_retention(text)
    _assert_landing_footer(text)
    assert (
        'href="https://github.com/TeneqConsulting/BlitzID#http-api"'
        not in response.text
    )
    assert "{{" not in response.text


def _assert_docs_nav(text: str) -> None:
    assert '<header class="site-header">' not in text
    assert 'class="skip-link"' not in text
    assert 'href="/login">Sign in</a>' not in text
    assert "{{" not in text


def _assert_docs_reference(text: str) -> None:
    assert 'id="api-reference-root"' in text
    assert "docs-quickstart-code" not in text
    assert 'id="docs-fallback"' in text
    assert 'href="/openapi.json">OpenAPI schema</a>' in text


def _assert_docs_page(text: str) -> None:
    _assert_docs_nav(text)
    _assert_docs_reference(text)


def _assert_docs_script(text: str) -> None:
    assert 'url: "/openapi.json"' in text
    assert 'showDeveloperTools: "never"' in text
    assert "hideTestRequestButton: true" in text
    assert "showFallback" in text
    assert 'fetch("/openapi.json"' in text
    assert "--scalar-font: var(--font-body);" in text
    assert "--scalar-font-code: var(--font-code);" in text
    assert ".darklight-reference" in text
    assert "--font-mono" not in text


def test_docs_render_the_interactive_reference(client: TestClient) -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    assert "/static/scalar.js" in response.text
    assert 'src="/static/docs.js"' in response.text
    docs_js = client.get("/static/docs.js")
    assert docs_js.status_code == 200
    _assert_docs_script(docs_js.text)
    _assert_docs_page(response.text)


def _assert_share_head_fields(
    head: str, path: str, title: str, description: str
) -> None:
    assert f"<title>{title}</title>" in head
    assert f'<meta name="description" content="{description}"' in head
    assert f'<link rel="canonical" href="http://testserver{path}"' in head
    assert f'<meta property="og:url" content="http://testserver{path}"' in head
    assert 'name="robots"' not in head
    assert '<meta name="twitter:card" content="summary_large_image"' in head


def _assert_share_images(head: str, title: str, description: str) -> None:
    fields = {
        "title": title,
        "description": description,
        "image": "http://testserver/static/og.png?v=5",
        "image:alt": (
            "BlitzID extracts a document number from a sample passport "
            "and returns it as JSON."
        ),
    }
    for field, value in fields.items():
        assert head.count(f'property="og:{field}" content="{value}"') == 1
        assert head.count(f'name="twitter:{field}" content="{value}"') == 1
    for field, value in (("type", "image/png"), ("width", "1200"), ("height", "630")):
        assert f'property="og:image:{field}" content="{value}"' in head


@pytest.mark.parametrize(
    ("path", "title", "description"),
    [
        (
            "/",
            "ID Document Extraction API | BlitzID",
            "Turn passports, licenses, and ID cards into JSON: OCR, MRZ, "
            "barcodes, face signals, and tamper checks. Hosted API or self-hosted. "
            "100 free requests/month.",
        ),
        (
            "/docs",
            "API Documentation | BlitzID",
            "BlitzID API reference: authentication, request examples, "
            "error responses, and the interactive OpenAPI schema.",
        ),
        (
            "/privacy",
            "Privacy Notice | BlitzID",
            "Privacy notice for the BlitzID hosted service, "
            "operated by Teneq Consulting LLC.",
        ),
        (
            "/terms",
            "Terms of Service | BlitzID",
            "Terms of service for the BlitzID hosted service, "
            "operated by Teneq Consulting LLC.",
        ),
    ],
)
def test_public_share_metadata(
    client: TestClient, path: str, title: str, description: str
) -> None:
    response = client.get(path, params={"ref": "share"}, headers={"host": "internal"})
    assert response.status_code == 200
    head = unescape(" ".join(response.text.split("</head>", 1)[0].split()))
    _assert_share_head_fields(head, path, title, description)
    _assert_share_images(head, title, description)


def test_share_image_is_a_large_png(client: TestClient) -> None:
    response = client.get("/static/og.png?v=5")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(response.content) < 5_000_000
    assert int.from_bytes(response.content[16:20], "big") == 1200
    assert int.from_bytes(response.content[20:24], "big") == 630


def test_reference_endpoint_is_removed(client: TestClient) -> None:
    assert client.get("/reference").status_code == 404


def _assert_login_header(header: str) -> None:
    assert '<header class="site-header">' in header
    assert 'href="/" aria-label="BlitzID home"' in header
    assert '<nav class="nav-menu"' in header
    assert 'href="/docs">API docs</a>' in header
    assert 'href="/#pricing"' not in header
    assert 'href="/#faq"' not in header
    assert 'href="https://github.com/TeneqConsulting/BlitzID"' not in header
    assert 'href="/login"' not in header


def _assert_login_body(text: str) -> None:
    assert 'id="login-title"' in text
    assert "Sign-in isn't available on this deployment" in text
    assert "/auth/login/" not in text
    assert "{{" not in text


def test_login_preview(client: TestClient) -> None:
    response = client.get("/login")
    assert response.status_code == 200
    text = response.text
    _assert_login_header(text.split("</header>", 1)[0])
    footer = text.split('<footer class="app-footer">', 1)[1]
    assert 'href="https://github.com/TeneqConsulting/BlitzID"' in footer
    assert ">GitHub repository</a>" in footer
    assert "Teneq Consulting LLC" in footer
    assert "BlitzID™" in footer
    _assert_login_body(text)


@pytest.mark.parametrize("path", ["/login", "/account-deleted", "/missing"])
def test_unindexed_pages_omit_share_metadata(client: TestClient, path: str) -> None:
    head = client.get(path).text.split("</head>", 1)[0]
    assert '<meta name="robots" content="noindex" />' in head
    assert 'rel="canonical"' not in head
    assert 'property="og:' not in head
    assert 'name="twitter:' not in head


def test_crawlers_can_read_the_login_noindex(client: TestClient) -> None:
    response = client.get("/robots.txt")
    assert response.status_code == 200
    robots = RobotFileParser()
    robots.parse(response.text.splitlines())
    assert robots.can_fetch("Googlebot", "https://blitzid.io/login")
    assert not robots.can_fetch("Googlebot", "https://blitzid.io/dashboard")
    assert not robots.can_fetch("Googlebot", "https://blitzid.io/billing")


def test_llms_txt_describes_capabilities_and_integration(
    client: TestClient,
) -> None:
    response = client.get("/llms.txt")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers["cache-control"] == "public, max-age=300"
    text = response.text
    assert text.startswith("# BlitzID\n")
    assert "## Analysis types" in text
    assert "structured" in text and "LLM" in text
    for analysis_type in (
        "face",
        "attributes",
        "antispoof",
        "ocr",
        "mrz",
        "barcode",
        "structured",
        "consistency",
        "forensics",
    ):
        assert f"### `{analysis_type}`" in text
    for route in (
        "/v1/analyze",
        "/v1/jobs/{job_id}",
        "/v1/crop",
        "/v1/verify",
        "/v1/liveness/challenge",
        "/v1/liveness/session",
        "/v1/health",
    ):
        assert route in text
    assert "Authorization: Bearer" in text
    assert "GET <status_path>" in text
    assert "60 seconds" in text
    assert "result_expired" in text
    assert "engine_unavailable" in text
    assert "http://testserver/docs" in text
    assert "https://api.blitzid.io/v1" in text


def test_llm_txt_aliases_to_llms_txt(client: TestClient) -> None:
    response = client.get("/llm.txt", follow_redirects=False)
    assert response.status_code == 308
    assert response.headers["location"] == "/llms.txt"


def test_pricing_redirects_to_the_landing_section(client: TestClient) -> None:
    response = client.get("/pricing", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/#pricing"


def test_legal_pages_render(client: TestClient) -> None:
    for path, title in (
        ("/privacy", "Privacy Notice"),
        ("/terms", "Terms of Service"),
    ):
        response = client.get(path)
        assert response.status_code == 200
        assert f"<h1>{title}</h1>" in response.text


def test_account_deleted_page_renders(client: TestClient) -> None:
    response = client.get("/account-deleted")
    assert response.status_code == 200
    assert "<h1>Account deleted</h1>" in response.text
    assert 'href="/login">Create a new account</a>' in response.text


def test_openapi_schema_is_served(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["info"]["title"] == "BlitzID API"


def test_openapi_missing_is_a_clear_503(tmp_path: Path) -> None:
    client = TestClient(create_app(Settings(openapi_path=tmp_path / "missing.json")))
    response = client.get("/openapi.json")
    assert response.status_code == 503
    assert "export_openapi.py" in response.json()["detail"]


def test_healthz_reports_build_info(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "web",
        "version": "9.9.9",
        "environment": "test",
    }


class _DownRedis(fakeredis.FakeRedis):
    def ping(self, *args: Any, **kwargs: Any) -> bool:
        raise redis.RedisError("redis unavailable")


class _DownDatabase:
    def session_factory(self) -> Any:
        raise SQLAlchemyError("database unavailable")


def _ready_client(client: TestClient) -> TestClient:
    app = cast(FastAPI, client.app)
    app.state.key_cache = KeyCache(fakeredis.FakeRedis(decode_responses=True))
    return client


def test_readyz_reports_ok_when_database_and_redis_respond(
    client: TestClient,
) -> None:
    response = _ready_client(client).get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_reports_unavailable_when_database_fails(client: TestClient) -> None:
    ready = _ready_client(client)
    app = cast(FastAPI, ready.app)
    app.state.db = _DownDatabase()
    response = ready.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}


def test_readyz_reports_unavailable_when_redis_fails(client: TestClient) -> None:
    ready = _ready_client(client)
    app = cast(FastAPI, ready.app)
    app.state.key_cache = KeyCache(_DownRedis(decode_responses=True))
    response = ready.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}


def test_unknown_path_gets_the_branded_404(client: TestClient) -> None:
    response = client.get("/missing")
    assert response.status_code == 404
    assert "Page not found" in response.text
    assert 'href="/docs"' in response.text


def test_server_errors_get_the_branded_500(client: TestClient) -> None:
    app = cast(FastAPI, client.app)

    @app.get("/boom", include_in_schema=False)
    def boom() -> None:
        raise RuntimeError("boom")

    response = TestClient(app, raise_server_exceptions=False).get("/boom")
    assert response.status_code == 500
    assert "Something went wrong" in response.text
    assert "Try again in a moment" in response.text
    assert 'href="/docs"' in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["cache-control"] == "no-store"


def test_security_headers(client: TestClient) -> None:
    response = client.get("/")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    csp = response.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "https://avatars.githubusercontent.com" in csp
    assert "https://*.googleusercontent.com" in csp


def _assert_signed_out_header(header: str) -> None:
    assert 'href="/docs"' not in header
    assert 'href="/#pricing">Pricing</a>' in header
    assert 'href="/#faq">FAQs</a>' in header
    assert 'href="https://github.com/TeneqConsulting/BlitzID"' not in header
    assert 'href="/login">Sign in</a>' in header
    assert 'href="/dashboard"' not in header
    assert "csrf_token" not in header


@pytest.mark.parametrize("path", ["/", "/privacy", "/missing"])
def test_public_pages_share_the_signed_out_header(
    client: TestClient, path: str
) -> None:
    response = client.get(path)
    assert response.text.count('<header class="site-header">') == 1
    header = response.text.split("</header>", 1)[0]
    _assert_signed_out_header(header)
    assert "set-cookie" not in response.headers
    assert response.headers["cache-control"] == "no-store"


def test_favicon_redirects_to_svg(client: TestClient) -> None:
    response = client.get("/favicon.ico", follow_redirects=False)
    assert response.status_code == 308
    assert response.headers["location"] == "/static/favicon.svg"
