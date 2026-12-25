"""Dashboard regressions: key-cache failures, deletion, and export."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import auth
from app.cache import KeyCache
from app.config import Settings
from app.main import create_app
from app.models import ApiKey, AuditLog, Organization, User


class _ToggleRedis(fakeredis.FakeRedis):
    def __init__(self) -> None:
        super().__init__(decode_responses=True)
        self.fail_sadd = False

    def sadd(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_sadd:
            raise redis.RedisError("sadd failed")
        return super().sadd(*args, **kwargs)


@pytest.fixture
def redis_client() -> _ToggleRedis:
    return _ToggleRedis()


@pytest.fixture
def oauth_profile() -> auth.OAuthProfile:
    return auth.OAuthProfile(
        provider="google",
        subject="sub-dashboard",
        email="dashboard@example.com",
        email_verified=True,
        name="Dashboard Tester",
        avatar_url=None,
    )


@pytest.fixture
def app(
    settings: Settings,
    fake_provider: auth.OAuthProvider,
    redis_client: _ToggleRedis,
) -> Any:
    created = create_app(settings)
    created.state.oauth_providers = {"google": fake_provider}
    created.state.key_cache = KeyCache(redis_client)
    return created


def _key_id(app: Any) -> Any:
    with app.state.db.session_factory() as db:
        return db.scalars(select(ApiKey.id)).one()


def test_create_key_rolls_back_when_prefix_registration_fails(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
    redis_client: _ToggleRedis,
) -> None:
    sign_in(client)
    token = csrf_token(client)
    redis_client.fail_sadd = True

    response = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard?error=keycache&at=keys#keys"
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 0
        assert db.scalar(select(func.count()).select_from(AuditLog)) == 0
    assert redis_client.keys("keyreveal:*") == []
    flash = client.get(response.headers["location"])
    assert "Could not register the new API key" in flash.text


def test_rotate_key_rolls_back_when_prefix_registration_fails(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
    redis_client: _ToggleRedis,
) -> None:
    sign_in(client)
    token = csrf_token(client)
    created = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    assert created.headers["location"].startswith("/dashboard/keys/revealed")
    old_id = _key_id(app)
    redis_client.fail_sadd = True

    response = client.post(
        f"/dashboard/keys/{old_id}/rotate",
        data={"csrf_token": token},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard?error=keycache&at=keys#keys"
    with app.state.db.session_factory() as db:
        keys = list(db.scalars(select(ApiKey)))
        assert len(keys) == 1
        assert keys[0].id == old_id
        assert keys[0].expires_at is None
        assert db.scalar(select(func.count()).select_from(AuditLog)) == 1


def test_delete_account_keeps_prefixes_registered_when_commit_fails(
    app: Any,
    monkeypatch: pytest.MonkeyPatch,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
    redis_client: _ToggleRedis,
) -> None:
    client = TestClient(app, raise_server_exceptions=False)
    sign_in(client)
    token = csrf_token(client)
    client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    with app.state.db.session_factory() as db:
        prefix = db.scalars(select(ApiKey.prefix)).one()
    assert redis_client.sismember("keyprefixes", prefix)

    def _fail_commit(self: Session) -> None:
        raise RuntimeError("commit failed")

    monkeypatch.setattr(Session, "commit", _fail_commit)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )

    assert response.status_code == 500
    assert redis_client.sismember("keyprefixes", prefix)
    with app.state.db.session_factory() as db:
        assert db.scalar(select(Organization)) is not None
        assert db.scalar(select(User)) is not None
        assert db.scalar(select(ApiKey)) is not None


def test_delete_account_clears_pending_key_reveals(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
    redis_client: _ToggleRedis,
) -> None:
    sign_in(client)
    token = csrf_token(client)
    created = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    assert created.headers["location"].startswith("/dashboard/keys/revealed")
    assert redis_client.keys("keyreveal:*") != []

    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/account-deleted"
    assert redis_client.keys("keyreveal:*") == []


def test_account_export_includes_identity_provider_subject(
    client: TestClient,
    sign_in: Callable[[TestClient], None],
) -> None:
    sign_in(client)
    response = client.get("/dashboard/export")
    assert response.status_code == 200
    identities = response.json()["identities"]
    assert len(identities) == 1
    assert identities[0]["provider"] == "google"
    assert identities[0]["provider_subject"] == "sub-dashboard"
    assert identities[0]["created_at"] is not None
