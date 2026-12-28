"""API-key lifecycle and account export/delete tests."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi.testclient import TestClient
from saas_support import (
    _activate,
    _assert_account_deleted,
    _assert_delete_members_block,
    _assert_empty_usage_dashboard,
    _assert_export_payload,
    _assert_key_controls,
    _assert_key_revoked,
    _assert_key_rotating,
    _assert_revoked_inactive,
    _assert_rotation_blocked_copy,
    _assert_rotation_created_a_second_key,
    _assert_rotation_roles,
    _other_key_id,
    _revoke_via_confirmation,
    app,
)
from sqlalchemy import select

from app.keys import expiry_label, generate_api_key
from app.models import (
    ApiKey,
    Membership,
    Organization,
    UsageDaily,
    User,
    utcnow,
)

__all__ = ["app"]


def test_dashboard_usage_hides_the_chart_without_requests(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app)
    _assert_empty_usage_dashboard(client.get("/dashboard").text)


def test_dashboard_usage_warns_when_the_quota_is_reached(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app)
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"csrf_token": token})
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        db.add(
            UsageDaily(
                org_id=key.org_id, api_key_id=key.id, day=utcnow().date(), requests=42
            )
        )
        db.commit()
    dashboard = client.get("/dashboard").text
    assert 'title="42 metered requests"' in dashboard
    assert "2,458 left" in dashboard
    assert 'class="usage-progress"' in dashboard

    with app.state.db.session_factory() as db:
        db.scalars(select(UsageDaily)).one().requests = 2_500
        db.commit()
    dashboard = client.get("/dashboard").text
    assert 'class="usage-progress usage-progress--warning"' in dashboard
    assert "Quota reached" in dashboard


def test_enterprise_dashboard_shows_unlimited_plan_limits(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="enterprise")
    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    assert dashboard.text.count("<dd>Unlimited</dd>") == 3
    assert "Quota resets" not in dashboard.text


def test_expiry_label_shows_the_year_only_across_years() -> None:
    now = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)
    dec = now.strftime("%b")
    jan = datetime(2027, 1, 1, 12, 0, tzinfo=UTC).strftime("%b")
    evening = datetime(2026, 12, 31, 22, 0, tzinfo=UTC)
    next_year = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    assert expiry_label(evening, now) == f"{dec} 31, 22:00 UTC"
    assert expiry_label(evening.replace(tzinfo=None), now) == f"{dec} 31, 22:00 UTC"
    assert expiry_label(next_year, now) == f"{jan} 1, 2027, 12:00 UTC"


def test_rotate_and_revoke(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    _assert_key_controls(client.get("/dashboard").text)
    with app.state.db.session_factory() as db:
        old_id = db.scalars(select(ApiKey.id)).one()
    reveal_url = client.post(
        f"/dashboard/keys/{old_id}/rotate",
        data={"csrf_token": token},
        follow_redirects=False,
    ).headers["location"]
    assert reveal_url.startswith("/dashboard/keys/revealed?token=")
    rotated_page = client.get(reveal_url)
    dashboard = client.get("/dashboard").text
    _assert_key_rotating(rotated_page, dashboard)
    _assert_rotation_created_a_second_key(app, old_id)
    with app.state.db.session_factory() as db:
        old_key = db.get(ApiKey, old_id)
        assert old_key is not None and old_key.expires_at is not None
        expiry_stamp = expiry_label(old_key.expires_at, utcnow())
    _assert_rotation_roles(dashboard, expiry_stamp)
    new_id = _other_key_id(app, old_id)
    location = _revoke_via_confirmation(client, new_id, token)
    _assert_key_revoked(app, new_id)
    _assert_revoked_inactive(client.get(location).text)


def test_rotating_key_overlap_copy_and_controls(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    with app.state.db.session_factory() as db:
        old_id = db.scalars(select(ApiKey.id)).one()
    rotated = client.post(
        f"/dashboard/keys/{old_id}/rotate",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert rotated.status_code == 303
    reveal_url = rotated.headers["location"]
    assert "Key rotated" in client.get(reveal_url).text
    dashboard = client.get("/dashboard").text
    with app.state.db.session_factory() as db:
        old_key = db.get(ApiKey, old_id)
        assert old_key is not None and old_key.expires_at is not None
        expiry_stamp = expiry_label(old_key.expires_at, utcnow())
    _assert_rotation_blocked_copy(dashboard, expiry_stamp)
    assert dashboard.count("/rotate") == 0
    assert 'action="/dashboard/keys"' not in dashboard
    second = client.get(reveal_url, follow_redirects=False)
    assert second.headers["location"] == "/dashboard?error=reveal&at=keys#keys"


def test_rotating_an_inactive_key_is_rejected(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    keys = client.get("/dashboard").text
    key_id = re.search(r'href="/dashboard\?revoke=([0-9a-f-]+)#keys"', keys)
    assert key_id is not None
    revoked = client.post(
        f"/dashboard/keys/{key_id.group(1)}/revoke",
        data={"csrf_token": token, "confirm": "revoke"},
        follow_redirects=False,
    )
    assert revoked.status_code == 303
    response = client.post(
        f"/dashboard/keys/{key_id.group(1)}/rotate",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard?error=inactive&at=keys#keys"
    with app.state.db.session_factory() as db:
        active = [key for key in db.scalars(select(ApiKey)) if key.revoked_at is None]
        assert active == []


def test_account_export_downloads_everything_but_secrets(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    response = client.get("/dashboard/export")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert (
        'attachment; filename="blitzid-account-export.json"'
        in (response.headers["content-disposition"])
    )
    _assert_export_payload(response.json(), response.text)


def test_delete_account_flow(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    token = csrf_token(client)
    confirm = client.get("/dashboard", params={"delete": "1"})
    assert 'id="delete-account"' in confirm.text
    assert 'action="/dashboard/delete"' in confirm.text
    assert "This cannot be undone." in confirm.text
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/account-deleted"
    done = client.get("/account-deleted")
    assert done.status_code == 200
    assert "<h1>Account deleted</h1>" in done.text
    _assert_account_deleted(app)
    redirect = client.get("/dashboard", follow_redirects=False)
    assert redirect.status_code == 303
    assert redirect.headers["location"] == "/login"


def test_delete_account_is_blocked_by_an_active_plan(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert (
        response.headers["location"]
        == "/dashboard?error=delete-billing&at=account#account"
    )
    warning = client.get("/dashboard", params={"error": "delete-billing"})
    assert "Cancel your plan before deleting your account" in warning.text
    assert client.get("/dashboard").status_code == 200


def test_delete_account_is_blocked_by_an_enterprise_plan(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="enterprise")
    token = csrf_token(client)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert (
        response.headers["location"]
        == "/dashboard?error=delete-enterprise&at=account#account"
    )
    warning = client.get("/dashboard", params={"error": "delete-enterprise"})
    assert "Contact support to close your Enterprise plan" in warning.text
    assert "mailto:support@teneq.co" in warning.text
    assert client.get("/dashboard").status_code == 200


def test_delete_account_is_allowed_when_the_plan_is_already_ending(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).first()
        assert org is not None
        org.cancel_at = utcnow() + timedelta(days=10)
        db.commit()
    token = csrf_token(client)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/account-deleted"


def test_delete_account_is_blocked_by_other_members(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).first()
        assert org is not None
        teammate = User(email="teammate@example.com")
        db.add(teammate)
        db.flush()
        db.add(Membership(org_id=org.id, user_id=teammate.id, role="member"))
        db.commit()
    token = csrf_token(client)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert (
        response.headers["location"]
        == "/dashboard?error=delete-members&at=account#account"
    )
    _assert_delete_members_block(client)


def test_delete_account_leaves_shared_organizations(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).first()
        assert org is not None
        org_id = org.id
        teammate = User(email="teammate@example.com")
        db.add(teammate)
        db.flush()
        teammate_id = teammate.id
        db.add(Membership(org_id=org.id, user_id=teammate.id, role="owner"))
        db.commit()
    token = csrf_token(client)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    with app.state.db.session_factory() as db:
        assert db.scalar(select(User).where(User.email == "dev@example.com")) is None
        assert db.get(Organization, org_id) is not None
        remaining = list(db.scalars(select(Membership)))
        assert len(remaining) == 1
        assert remaining[0].user_id == teammate_id


def test_delete_account_keeps_shared_organization_keys(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    with app.state.db.session_factory() as db:
        dev = db.scalar(select(User).where(User.email == "dev@example.com"))
        assert dev is not None
        shared = Organization(name="Shared Co")
        teammate = User(email="teammate@example.com")
        db.add_all([shared, teammate])
        db.flush()
        db.add(Membership(org_id=shared.id, user_id=dev.id, role="owner"))
        db.add(Membership(org_id=shared.id, user_id=teammate.id, role="owner"))
        generated = generate_api_key()
        db.add(
            ApiKey(
                org_id=shared.id,
                name="Shared key",
                prefix=generated.prefix,
                secret_hash=generated.secret_hash,
                created_by=dev.id,
            )
        )
        db.commit()
        shared_id = shared.id
        teammate_id = teammate.id
    token = csrf_token(client)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    with app.state.db.session_factory() as db:
        key = db.scalar(select(ApiKey).where(ApiKey.org_id == shared_id))
        assert key is not None
        assert key.created_by == teammate_id
