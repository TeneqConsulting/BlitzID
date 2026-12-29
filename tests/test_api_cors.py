"""Tests for the narrow browser CORS surface on the API."""

from __future__ import annotations

import fakeredis
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from blitzid.api._analyze import Engines
from blitzid.api._app import create_app
from blitzid.api._cors import parse_cors_origins
from blitzid.api._jobs import RedisJobStore
from blitzid.api._liveness import ChallengeStore

_DEV_ONE = "http://127.0.0.1:8001"
_DEV_TWO = "http://localhost:8001"
_FOREIGN = "https://evil.example"
_CHALLENGE = "/v1/liveness/challenge"


def _client(monkeypatch: pytest.MonkeyPatch, origins: str | None) -> TestClient:
    if origins is None:
        monkeypatch.delenv("BLITZID_API_CORS_ORIGINS", raising=False)
    else:
        monkeypatch.setenv("BLITZID_API_CORS_ORIGINS", origins)
    monkeypatch.delenv("BLITZID_API_AUTH_REQUIRED", raising=False)
    monkeypatch.delenv("BLITZID_SAAS_DATABASE_URL", raising=False)
    store = RedisJobStore(fakeredis.FakeRedis())
    challenges = ChallengeStore(fakeredis.FakeRedis(decode_responses=True))
    engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
    return TestClient(create_app(store=store, engines=engines, challenges=challenges))


def test_parse_cors_origins_trims_and_drops_blanks() -> None:
    assert parse_cors_origins(" http://a.example/ , ,https://b.example ,") == {
        "http://a.example",
        "https://b.example",
    }
    assert parse_cors_origins("") == frozenset()


def test_parse_cors_origins_normalizes_case() -> None:
    assert parse_cors_origins("HTTPS://A.Example/") == {"https://a.example"}


def test_parse_cors_origins_strips_default_ports() -> None:
    assert parse_cors_origins("https://A.Example:443/, http://b.example:80") == {
        "https://a.example",
        "http://b.example",
    }
    assert parse_cors_origins("https://b.example:8443") == {"https://b.example:8443"}


def test_wildcard_origin_allows_any_browser_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch, "*") as client:
        preflight = client.options(
            "/v1/analyze",
            headers={
                "Origin": _FOREIGN,
                "Access-Control-Request-Method": "POST",
            },
        )
        actual = client.post(_CHALLENGE, headers={"Origin": _FOREIGN})
    assert preflight.status_code == 204
    assert preflight.headers["access-control-allow-origin"] == "*"
    assert actual.headers["access-control-allow-origin"] == "*"


def test_configured_default_port_matches_browser_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch, "https://a.example:443") as client:
        response = client.post(_CHALLENGE, headers={"Origin": "https://a.example"})
    assert response.headers["access-control-allow-origin"] == "https://a.example"


def test_preflight_allows_configured_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch, f"{_DEV_ONE}, {_DEV_TWO}") as client:
        response = client.options(
            "/v1/analyze",
            headers={
                "Origin": _DEV_ONE,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization, content-type",
            },
        )
    assert response.status_code == 204
    assert response.headers["access-control-allow-origin"] == _DEV_ONE
    methods = {
        part.strip()
        for part in response.headers["access-control-allow-methods"].split(",")
    }
    assert methods == {"GET", "POST", "OPTIONS"}
    allowed_headers = {
        part.strip().lower()
        for part in response.headers["access-control-allow-headers"].split(",")
    }
    assert {"authorization", "content-type"} <= allowed_headers
    assert "origin" in response.headers["vary"].lower()
    assert response.headers["cache-control"] == "no-store"


def test_actual_response_includes_allowed_origin_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch, f"{_DEV_ONE},{_DEV_TWO}") as client:
        response = client.post(_CHALLENGE, headers={"Origin": _DEV_TWO})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == _DEV_TWO
    assert "origin" in response.headers["vary"].lower()
    assert set(response.json()) == {"challenge_id", "action", "expires_in_seconds"}


def test_foreign_origin_gets_no_cors_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch, _DEV_ONE) as client:
        preflight = client.options(
            "/v1/analyze",
            headers={
                "Origin": _FOREIGN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        actual = client.post(_CHALLENGE, headers={"Origin": _FOREIGN})
    assert preflight.status_code != 204
    assert "access-control-allow-origin" not in preflight.headers
    assert actual.status_code == 200
    assert "access-control-allow-origin" not in actual.headers
    assert "vary" not in actual.headers


def test_server_to_server_requests_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch, _DEV_ONE) as client:
        response = client.post(_CHALLENGE)
        options = client.options(_CHALLENGE)
    assert response.status_code == 200
    assert set(response.json()) == {"challenge_id", "action", "expires_in_seconds"}
    assert "access-control-allow-origin" not in response.headers
    assert "vary" not in response.headers
    assert options.status_code == 405


def test_cors_is_disabled_when_env_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch, None) as client:
        preflight = client.options(
            "/v1/analyze",
            headers={
                "Origin": _DEV_ONE,
                "Access-Control-Request-Method": "POST",
            },
        )
        actual = client.post(_CHALLENGE, headers={"Origin": _DEV_ONE})
    assert preflight.status_code != 204
    assert "access-control-allow-origin" not in preflight.headers
    assert actual.status_code == 200
    assert "access-control-allow-origin" not in actual.headers


def test_unhandled_500_keeps_cors_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unhandled exception bypasses the middleware stack, so the
    error handler itself must grant the configured origin — otherwise
    browser clients see an opaque network error instead of the 500."""

    class _ExplodingStore(RedisJobStore):
        def get(self, job_id: str, org: str | None = None):
            raise RuntimeError("boom")

    monkeypatch.setenv("BLITZID_API_CORS_ORIGINS", f"{_DEV_ONE},{_DEV_TWO}")
    monkeypatch.delenv("BLITZID_API_AUTH_REQUIRED", raising=False)
    monkeypatch.delenv("BLITZID_SAAS_DATABASE_URL", raising=False)
    engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
    app = create_app(
        store=_ExplodingStore(fakeredis.FakeRedis()),
        engines=engines,
        challenges=ChallengeStore(fakeredis.FakeRedis(decode_responses=True)),
    )
    client = TestClient(app, raise_server_exceptions=False)
    with client:
        allowed = client.get(f"/v1/jobs/{'a' * 32}", headers={"Origin": _DEV_ONE})
        foreign = client.get(f"/v1/jobs/{'a' * 32}", headers={"Origin": _FOREIGN})
    assert allowed.status_code == 500
    assert allowed.headers["access-control-allow-origin"] == _DEV_ONE
    assert "origin" in allowed.headers["vary"].lower()
    assert allowed.headers["cache-control"] == "no-store"
    assert allowed.json()["error"]["code"] == "internal_error"
    assert foreign.status_code == 500
    assert "access-control-allow-origin" not in foreign.headers
