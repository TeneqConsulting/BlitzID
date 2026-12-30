"""Playground route tests: gating, minting, limits, and CSRF."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import InvalidRequestError
from sqlalchemy.orm import Session

from app import auth
from app.cache import KeyCache
from app.config import Settings
from app.entitlement import entitled
from app.keys import hash_secret
from app.main import create_app
from app.models import ApiKey, AuditLog, Membership, Organization, User, utcnow
from app.routes.playground import (
    PLAYGROUND_DAILY_RUN_LIMIT,
    PLAYGROUND_KEY_NAME,
    PLAYGROUND_ORG_NAME,
    _get_or_create_playground_org,
)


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
        subject="sub-playground",
        email="playground@example.com",
        email_verified=True,
        name="Playground Tester",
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


def _mint(
    client: TestClient,
    csrf_token: Callable[[TestClient], str],
) -> Any:
    return client.post(
        "/dashboard/playground/key",
        data={"csrf_token": csrf_token(client)},
    )


def _playground_payload(response: Any) -> dict[str, Any]:
    assert response.status_code == 200
    payload: dict[str, Any] = response.json()
    assert payload["api_key"].startswith("blz_live_")
    return payload


def _assert_playground_shell(text: str) -> None:
    assert "Playground" in text
    assert "free key that expires after an hour" in text
    assert 'data-api-base="https://api.blitzid.io"' in text
    assert 'data-csrf-token="' in text
    assert "capture=" not in text
    assert 'accept="image/*,application/pdf"' in text
    assert 'type="password"' not in text
    assert "Enter API key" not in text


def _assert_playground_samples_and_analyses(text: str) -> None:
    for image in (
        "passport-specimen.webp",
        "nl_td1_id_specimen.jpg",
        "nys_driver_license_sample.webp",
    ):
        assert image in text
    for label in (
        "Passport sample",
        "ID card sample",
        "Driver license sample",
        "Use my camera",
    ):
        assert label in text
    assert "Sample passport, TD3" in text
    for analysis in (
        "ocr",
        "mrz",
        "barcode",
        "face",
        "attributes",
        "antispoof",
        "structured",
        "consistency",
        "forensics",
        "verify",
        "liveness",
    ):
        assert f'value="{analysis}"' in text


def _assert_playground_default_types(text: str) -> None:
    assert 'id="pg-type-ocr" type="checkbox" name="pg-type" value="ocr" checked' in text
    assert 'id="pg-type-mrz" type="checkbox" name="pg-type" value="mrz" checked' in text
    assert (
        'id="pg-type-verify" type="checkbox" name="pg-type" value="verify" />' in text
    )


def test_playground_analyses_collapse_by_default(
    client: TestClient,
    sign_in: Callable[[TestClient], None],
) -> None:
    sign_in(client)
    response = client.get("/dashboard/playground")
    assert response.status_code == 200
    assert '<details id="pg-analyses" class="pg-analyses">' in response.text
    assert 'id="pg-analyses-summary"' in response.text
    assert 'id="pg-analyses-count">2 selected</span>' in response.text


def test_playground_requires_login(client: TestClient) -> None:
    page = client.get("/dashboard/playground", follow_redirects=False)
    assert page.status_code == 303
    assert page.headers["location"] == "/login"
    mint = client.post("/dashboard/playground/key", follow_redirects=False)
    assert mint.status_code == 303
    assert mint.headers["location"] == "/login"


def test_playground_page_renders_controls_for_free_user(
    client: TestClient,
    sign_in: Callable[[TestClient], None],
) -> None:
    sign_in(client)
    response = client.get("/dashboard/playground")
    assert response.status_code == 200
    _assert_playground_shell(response.text)
    _assert_playground_samples_and_analyses(response.text)
    _assert_playground_default_types(response.text)
    assert response.headers["cache-control"] == "no-store"
    assert "https://api.blitzid.io" in response.headers["content-security-policy"]


def test_playground_public_url_and_csp_come_from_settings(
    schema_file: Any,
    fake_provider: auth.OAuthProvider,
    redis_client: _ToggleRedis,
    sign_in: Callable[[TestClient], None],
) -> None:
    app = create_app(
        Settings(
            openapi_path=schema_file,
            environment="test",
            version="9.9.9",
            database_url="sqlite+pysqlite:///:memory:",
            session_secret="test-session-secret",
            app_base_url="http://testserver",
            api_public_url="https://api.example.test/",
        )
    )
    app.state.oauth_providers = {"google": fake_provider}
    app.state.key_cache = KeyCache(redis_client)
    client = TestClient(app)
    sign_in(client)
    response = client.get("/dashboard/playground")
    assert response.status_code == 200
    assert 'data-api-base="https://api.example.test"' in response.text
    assert (
        "connect-src 'self' https://api.example.test;"
        in response.headers["content-security-policy"]
    )


def _assert_mint_payload(
    payload: dict[str, Any],
    response: Any,
    before: datetime,
    after: datetime,
) -> None:
    expires_at = datetime.fromisoformat(payload["expires_at"])
    ttl = (expires_at - before).total_seconds()
    assert 3590 <= ttl <= 3610
    assert payload["api_base_url"] == "https://api.blitzid.io"
    assert payload["daily_limit"] == PLAYGROUND_DAILY_RUN_LIMIT
    assert payload["runs_remaining"] == PLAYGROUND_DAILY_RUN_LIMIT - 1
    assert response.headers["cache-control"] == "no-store"
    assert before <= expires_at <= after + timedelta(hours=1, seconds=10)
    assert payload["api_key"].startswith("blz_live_")


def _assert_playground_key(
    key: ApiKey,
    org: Organization,
    user: User,
    prefix: str,
    secret: str,
) -> None:
    assert org.plan == "playground"
    assert org.subscription_status == "free"
    assert key.org_id == org.id
    assert key.name == PLAYGROUND_KEY_NAME
    assert key.created_by == user.id
    assert key.prefix == prefix
    assert key.secret_hash == hash_secret(secret)
    assert key.expires_at is not None


def _assert_playground_audit(
    audit_row: AuditLog,
    org: Organization,
    user: User,
    key: ApiKey,
) -> None:
    assert audit_row.org_id == org.id
    assert audit_row.actor_user_id == user.id
    assert audit_row.action == "key.created"
    assert audit_row.target_id == key.id
    assert audit_row.event_metadata == {
        "name": PLAYGROUND_KEY_NAME,
        "playground": True,
    }


def _assert_playground_isolation(
    db: Any, playground_org: Organization, user: User
) -> None:
    personal_orgs = list(
        db.scalars(
            select(Organization)
            .join(Membership, Membership.org_id == Organization.id)
            .where(Organization.id != playground_org.id)
        )
    )
    assert len(personal_orgs) == 1
    assert personal_orgs[0].id != playground_org.id
    personal_key_count = db.scalar(
        select(func.count())
        .select_from(ApiKey)
        .where(ApiKey.org_id == personal_orgs[0].id)
    )
    assert personal_key_count == 0
    assert (
        db.scalar(
            select(func.count())
            .select_from(Membership)
            .where(Membership.user_id == user.id)
        )
        == 1
    )


def test_mint_creates_short_lived_key_in_playground_org(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
    redis_client: _ToggleRedis,
) -> None:
    sign_in(client)
    before = utcnow()
    response = _mint(client, csrf_token)
    after = utcnow()
    payload = _playground_payload(response)
    _assert_mint_payload(payload, response, before, after)
    prefix, secret = payload["api_key"].removeprefix("blz_live_").split(".", 1)

    with app.state.db.session_factory() as db:
        org = db.scalars(
            select(Organization).where(Organization.name == PLAYGROUND_ORG_NAME)
        ).one()
        user = db.scalars(select(User)).one()
        key = db.scalars(select(ApiKey)).one()
        audit_row = db.scalars(select(AuditLog)).one()
        _assert_playground_key(key, org, user, prefix, secret)
        _assert_playground_audit(audit_row, org, user, key)
        _assert_playground_isolation(db, org, user)
    assert redis_client.smembers("keyprefixes") == {prefix}

    second = _playground_payload(_mint(client, csrf_token))
    assert second["runs_remaining"] == PLAYGROUND_DAILY_RUN_LIMIT - 2
    with app.state.db.session_factory() as db:
        orgs = list(
            db.scalars(
                select(Organization).where(Organization.name == PLAYGROUND_ORG_NAME)
            )
        )
        keys = list(db.scalars(select(ApiKey)))
        assert len(orgs) == 1
        assert len(keys) == 2
        assert {key.org_id for key in keys} == {orgs[0].id}


def test_mint_ignores_personal_org_named_playground(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    with app.state.db.session_factory() as db:
        personal = db.scalars(
            select(Organization).join(Membership, Membership.org_id == Organization.id)
        ).one()
        personal.name = PLAYGROUND_ORG_NAME
        personal_id = personal.id
        db.commit()
    _playground_payload(_mint(client, csrf_token))
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        playground_org = db.get(Organization, key.org_id)
        assert playground_org is not None
        assert playground_org.id != personal_id
        assert playground_org.name == PLAYGROUND_ORG_NAME
        assert (
            db.scalar(
                select(func.count())
                .select_from(Membership)
                .where(Membership.org_id == playground_org.id)
            )
            == 0
        )


def _assert_minted_rows(app: Any, expected: int) -> None:
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ApiKey)) == expected
        assert db.scalar(select(func.count()).select_from(AuditLog)) == expected


def _move_audit_rows_to_yesterday(app: Any) -> None:
    with app.state.db.session_factory() as db:
        yesterday = utcnow() - timedelta(days=1)
        for row in db.scalars(select(AuditLog)):
            row.created_at = yesterday
        db.commit()


def test_mint_enforces_daily_run_limit(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    token = csrf_token(client)
    for _ in range(PLAYGROUND_DAILY_RUN_LIMIT):
        response = client.post("/dashboard/playground/key", data={"csrf_token": token})
        assert response.status_code == 200
    blocked = client.post("/dashboard/playground/key", data={"csrf_token": token})
    assert blocked.status_code == 429
    assert blocked.json()["error"] == "run_limit"
    assert "20 playground runs" in blocked.json()["message"]
    _assert_minted_rows(app, PLAYGROUND_DAILY_RUN_LIMIT)
    _move_audit_rows_to_yesterday(app)
    allowed = client.post("/dashboard/playground/key", data={"csrf_token": token})
    assert allowed.status_code == 200
    assert allowed.json()["runs_remaining"] == PLAYGROUND_DAILY_RUN_LIMIT - 1


def test_mint_requires_csrf(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
) -> None:
    sign_in(client)
    missing = client.post("/dashboard/playground/key", data={})
    assert missing.status_code == 403
    wrong = client.post(
        "/dashboard/playground/key", data={"csrf_token": "not-the-token"}
    )
    assert wrong.status_code == 403
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 0
        assert db.scalar(select(func.count()).select_from(AuditLog)) == 0
        assert (
            db.scalar(
                select(func.count())
                .select_from(Organization)
                .where(Organization.name == PLAYGROUND_ORG_NAME)
            )
            == 0
        )


def test_mint_rolls_back_when_prefix_registration_fails(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
    redis_client: _ToggleRedis,
) -> None:
    sign_in(client)
    redis_client.fail_sadd = True
    response = _mint(client, csrf_token)
    assert response.status_code == 503
    assert response.json()["error"] == "keycache"
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 0
        assert db.scalar(select(func.count()).select_from(AuditLog)) == 0
        assert (
            db.scalar(
                select(func.count())
                .select_from(Organization)
                .where(Organization.name == PLAYGROUND_ORG_NAME)
            )
            == 0
        )


def test_mint_returns_503_when_the_account_was_deleted(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sign_in(client)
    original_refresh = Session.refresh

    def refresh(
        session: Session,
        instance: Any,
        attribute_names: Any = None,
        with_for_update: Any = None,
    ) -> Any:
        if isinstance(instance, User):
            raise InvalidRequestError("user row deleted concurrently")
        return original_refresh(session, instance, attribute_names, with_for_update)

    monkeypatch.setattr(Session, "refresh", refresh)
    response = _mint(client, csrf_token)
    assert response.status_code == 503
    assert response.json()["error"] == "account_deleted"
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 0
        assert (
            db.scalar(
                select(func.count())
                .select_from(Organization)
                .where(Organization.name == PLAYGROUND_ORG_NAME)
            )
            == 0
        )


def test_delete_account_redirects_when_the_user_row_vanishes(
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sign_in(client)
    original_refresh = Session.refresh

    def refresh(
        session: Session,
        instance: Any,
        attribute_names: Any = None,
        with_for_update: Any = None,
    ) -> Any:
        if isinstance(instance, User):
            raise InvalidRequestError("user row deleted concurrently")
        return original_refresh(session, instance, attribute_names, with_for_update)

    monkeypatch.setattr(Session, "refresh", refresh)
    response = client.post(
        "/dashboard/delete",
        data={"csrf_token": csrf_token(client)},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/account-deleted"


def test_playground_settings_read_public_url_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BLITZID_API_PUBLIC_URL", "http://127.0.0.1:17800/")
    settings = Settings.from_env()
    assert settings.api_public_url == "http://127.0.0.1:17800"


def test_playground_static_assets_and_phone_css(client: TestClient) -> None:
    for asset in (
        "/static/playground.js",
        "/static/passport-specimen.webp",
        "/static/nl_td1_id_specimen.jpg",
        "/static/nys_driver_license_sample.webp",
        "/static/fonts/ibm-plex-sans-latin.woff2",
        "/static/fonts/ibm-plex-mono-latin.woff2",
    ):
        assert client.get(asset).status_code == 200
    css = client.get("/static/app.css").text
    assert "env(safe-area-inset-bottom)" in css
    assert "--font-mono" not in css
    assert "font-family: var(--font-code);" in css
    assert "scroll-snap-type: x mandatory" not in css
    coarse_start = css.index("@media (pointer: coarse)")
    coarse_block = css[coarse_start : css.index("}", coarse_start)]
    assert "min-height: 44px" in coarse_block


def test_playground_plan_is_entitled_without_a_subscription() -> None:
    assert entitled("playground", "free", None, None, None, utcnow()) is True


def test_playground_key_is_exported_and_removed_with_the_account(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _playground_payload(_mint(client, csrf_token))
    exported = client.get("/dashboard/export")
    assert exported.status_code == 200
    payload = exported.json()
    assert len(payload["api_keys"]) == 1
    assert payload["api_keys"][0]["prefix"] in exported.text
    assert any(org["plan"] == "playground" for org in payload["organizations"])

    deleted = client.post(
        "/dashboard/delete",
        data={"csrf_token": csrf_token(client)},
        follow_redirects=False,
    )
    assert deleted.status_code == 303
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 0
        assert db.scalar(select(func.count()).select_from(AuditLog)) == 0
        assert (
            db.scalar(
                select(func.count())
                .select_from(Organization)
                .where(Organization.name == PLAYGROUND_ORG_NAME)
            )
            == 0
        )


def test_playground_orgs_are_per_user_and_bounded_plan(app: Any) -> None:
    with app.state.db.session_factory() as db:
        first = _get_or_create_playground_org(db, uuid4())
        second = _get_or_create_playground_org(db, uuid4())
        db.commit()
        assert first.id != second.id
        assert first.plan == second.plan == "playground"
        assert first.subscription_status == second.subscription_status == "free"
