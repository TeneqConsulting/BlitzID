"""Shared fixtures for the web test suite."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.testclient import TestClient

from app import auth
from app.config import Settings
from app.main import create_app

_CSRF_RE = re.compile(r'name="csrf_token" value="([^"]+)"')


class FakeProvider:
    name = "google"

    def __init__(self, profile: auth.OAuthProfile) -> None:
        self.profile = profile

    async def authorize_redirect(self, request: Request) -> RedirectResponse:
        return RedirectResponse("/fake-oauth", status_code=303)

    async def fetch_profile(self, request: Request) -> auth.OAuthProfile:
        return self.profile


@pytest.fixture
def oauth_profile() -> auth.OAuthProfile:
    return auth.OAuthProfile(
        provider="google",
        subject="sub-123",
        email="dev@example.com",
        email_verified=True,
        name="Dev Example",
        avatar_url=None,
    )


@pytest.fixture
def fake_provider(oauth_profile: auth.OAuthProfile) -> FakeProvider:
    return FakeProvider(oauth_profile)


@pytest.fixture
def schema_file(tmp_path: Path) -> Path:
    path = tmp_path / "openapi.json"
    path.write_text(
        json.dumps(
            {
                "openapi": "3.1.0",
                "info": {"title": "BlitzID API", "version": "9.9.9"},
                "paths": {},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def settings(schema_file: Path) -> Settings:
    return Settings(
        openapi_path=schema_file,
        environment="test",
        version="9.9.9",
        database_url="sqlite+pysqlite:///:memory:",
        session_secret="test-session-secret",
        app_base_url="http://testserver",
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


@pytest.fixture
def sign_in() -> Callable[[TestClient], None]:
    def _sign_in(client: TestClient) -> None:
        response = client.get("/auth/login/google", follow_redirects=False)
        assert response.status_code == 303
        response = client.get(
            "/auth/callback/google?code=x&state=y", follow_redirects=False
        )
        assert response.status_code == 303
        assert response.headers["location"] == "/dashboard"

    return _sign_in


@pytest.fixture
def csrf_token() -> Callable[[TestClient], str]:
    def _csrf_token(client: TestClient) -> str:
        response = client.get("/dashboard")
        assert response.status_code == 200
        match = _CSRF_RE.search(response.text)
        assert match is not None
        return match.group(1)

    return _csrf_token
