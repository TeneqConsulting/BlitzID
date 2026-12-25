"""The published privacy notice and terms of service."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _flat(text: str) -> str:
    return " ".join(text.split())


def _assert_operator_identity(text: str) -> None:
    assert "Teneq Consulting LLC" in text
    assert "Mailing address" in text
    assert "30 N Gould St Ste N" in text
    assert "Sheridan, WY 82801" in text
    assert "legal@teneq.co" in text
    assert "hello@blitzid.io" not in text
    assert "sales@blitzid.io" not in text
    assert "legal@blitzid.io" not in text


def _assert_published(text: str, updated: str = "24 December 2026") -> None:
    """No draft scaffolding survives publication."""
    assert "Draft note" not in text
    assert "Draft for operator" not in text
    assert "Not published" not in text
    assert "(Draft)" not in text
    assert "to be confirmed" not in text.lower()
    assert "publication blocker" not in text.lower()
    assert f"Last updated: {updated}" in text


def _assert_privacy_claims(text: str) -> None:
    _assert_privacy_identity(text)
    _assert_privacy_processing(text)


def _assert_privacy_identity(text: str) -> None:
    assert "<title>Privacy Notice | BlitzID</title>" in text
    assert "740 ILCS 14" in text
    assert "self-hosted" in text.lower()
    assert "Download account data" in text
    assert "Delete account" in text


def _assert_privacy_processing_copy(text: str) -> None:
    assert "Requesty" not in text
    assert "EU-based model providers" in text
    assert "about 14 days" in text
    assert "racial" not in text.lower()
    assert "up to 15 minutes" in text


def _assert_privacy_retention(text: str) -> None:
    assert "Retention and destruction schedule" in text
    assert "deleted after 7 days" in text
    assert "Tamper signals" in text
    assert "private Discord" in text
    assert "do not send document images" in text


def _assert_privacy_processing(text: str) -> None:
    _assert_privacy_processing_copy(text)
    _assert_privacy_retention(text)


def _assert_terms_plan(
    text: str, name: str, price: str, requests: str, rate: str
) -> None:
    assert f"{name} — ${price}/month" in text
    assert f"{requests} requests per month" in text
    assert f"{rate} requests per minute" in text


def _assert_terms_plan_prices(text: str) -> None:
    assert "Free — $0/month" in text
    assert "100 requests per month" in text
    _assert_terms_plan(text, "Starter", "20", "2,500", "60")
    _assert_terms_plan(text, "Pro", "80", "12,500", "300")
    _assert_terms_plan(text, "Scale", "300", "50,000", "600")


def _assert_terms_pricing(text: str) -> None:
    _assert_terms_plan_prices(text)
    assert "no free tier" not in text.lower()
    assert "Every hosted plan includes all API analyses" in text
    assert "Scale includes" in text
    assert "private Discord support channel" in text
    assert "no service-level commitment" in text


def _assert_terms_claims(text: str) -> None:
    assert "<title>Terms of Service | BlitzID</title>" in text
    assert "MIT License" in text
    _assert_terms_pricing(text)
    assert "automatically renew each month" in text
    assert "Wyoming" in text
    assert "genuine" in text
    assert "EU-based model providers" in text
    assert "no service level agreement applies" in text.lower()
    assert "advisory tamper signals" in text


def test_privacy_notice_renders_at_privacy(client: TestClient) -> None:
    response = client.get("/privacy")
    assert response.status_code == 200
    text = _flat(response.text)
    _assert_operator_identity(text)
    _assert_published(text)
    _assert_privacy_claims(text)


def test_terms_of_service_renders_at_terms(client: TestClient) -> None:
    response = client.get("/terms")
    assert response.status_code == 200
    text = _flat(response.text)
    _assert_operator_identity(text)
    _assert_published(text, "24 December 2026")
    _assert_terms_claims(text)


def test_draft_routes_removed(client: TestClient) -> None:
    for path in ("/drafts/privacy", "/drafts/terms"):
        assert client.get(path).status_code == 404


def test_production_serves_the_published_notices(schema_file: Path) -> None:
    client = TestClient(
        create_app(
            Settings(
                openapi_path=schema_file,
                environment="production",
                version="9.9.9",
                database_url="sqlite+pysqlite:///:memory:",
                # Production startup rejects weak session secrets (S4);
                # use a generated-strength value here.
                session_secret="t" * 64,
                app_base_url="https://blitzid.io",
                secure_cookies=True,
            )
        )
    )
    for path, title, updated in (
        ("/privacy", "Privacy Notice", "24 December 2026"),
        ("/terms", "Terms of Service", "24 December 2026"),
    ):
        response = client.get(path)
        assert response.status_code == 200
        assert f"<h1>{title}</h1>" in response.text
        assert "This page is being finalized" not in response.text
        assert "Teneq Consulting LLC" in response.text
        _assert_published(_flat(response.text), updated)
