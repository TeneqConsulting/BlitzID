"""OAuth session, login, and dashboard tests."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from saas_fakes import (
    BrokenProvider,
)
from saas_support import (
    _activate,
    _app_counts,
    _assert_dashboard_header,
    _assert_dashboard_plan,
    _assert_free_plan_compare,
    _assert_noindex_head,
    _assert_oauth_dashboard,
    _assert_paid_compare,
    _assert_revealed_key_page,
    _assert_signed_in_header,
    _create_key_and_get_reveal_url,
    _user_terms,
    app,
)
from sqlalchemy import func, select

from app import auth
from app.billing import (
    NullBilling,
)
from app.models import (
    ApiKey,
    Membership,
    Organization,
    UsageDaily,
    UsageEndpointDaily,
    utcnow,
)

__all__ = ["app"]


def test_protected_route_redirects_to_login(client: TestClient) -> None:
    response = client.get("/dashboard", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


@pytest.mark.parametrize("providers", [("google",), ("github",), ("github", "google")])
def test_login_page_links_providers(
    app: Any,
    client: TestClient,
    providers: tuple[str, ...],
    fake_provider: auth.OAuthProvider,
) -> None:
    app.state.oauth_providers = {provider: fake_provider for provider in providers}
    response = client.get("/login")
    assert response.status_code == 200
    assert tuple(re.findall(r'href="/auth/login/(\w+)"', response.text)) == providers
    assert 'href="/terms"' in response.text
    assert 'href="/privacy"' in response.text
    assert "mailto:" not in response.text
    assert "mrz-plate" not in response.text


def test_signed_in_header_tracks_the_current_page(
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    token = csrf_token(client)
    github_link = 'href="https://github.com/TeneqConsulting/BlitzID"'
    for path in ("/", "/dashboard", "/privacy", "/missing"):
        response = client.get(path)
        assert response.text.count('<header class="site-header">') == 1
        header = response.text.split("</header>", 1)[0]
        _assert_signed_in_header(header, token)
        assert 'href="/login"' not in response.text
        assert response.headers["cache-control"] == "no-store"
        if path == "/dashboard":
            _assert_dashboard_header(header, response.text)
        else:
            assert github_link not in header


def test_docs_page_omits_site_navigation_when_signed_in(
    client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "/static/scalar.js" in docs.text
    assert '<header class="site-header">' not in docs.text
    assert 'href="/dashboard">Dashboard</a>' not in docs.text
    assert 'id="docs-fallback"' in docs.text
    assert "hideTestRequestButton: true" in client.get("/static/docs.js").text


def test_signed_in_entry_points_logout(
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    token = csrf_token(client)
    assert 'href="/dashboard">Open dashboard</a>' in client.get("/").text
    login = client.get("/login", follow_redirects=False)
    assert login.headers["location"] == "/dashboard"
    home = client.post("/auth/logout", data={"csrf_token": token})
    assert 'href="/login">' in home.text
    assert 'action="/auth/logout"' not in home.text


def test_stale_session_does_not_redirect_to_dashboard(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    with app.state.db.session_factory() as db:
        db.delete(db.scalars(select(Membership)).one())
        db.commit()

    login = client.get("/login", follow_redirects=False)
    assert login.status_code == 200
    assert '<h1 id="login-title">Sign in</h1>' in login.text
    assert 'action="/auth/logout"' not in login.text


def test_oauth_callback_creates_one_user_and_org(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    _assert_oauth_dashboard(dashboard.text)
    assert _app_counts(app) == (1, 1, 1)
    accepted_at, version = _user_terms(app)
    assert accepted_at is not None and version == auth.TERMS_VERSION
    client.get("/auth/login/google", follow_redirects=False)
    client.get("/auth/callback/google?code=x&state=y", follow_redirects=False)
    assert _app_counts(app) == (1, 1, 1)
    assert _user_terms(app) == (accepted_at, auth.TERMS_VERSION)


def test_new_accounts_start_on_the_free_plan(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    _assert_free_plan_compare(dashboard.text)
    _assert_paid_compare(client.get("/dashboard?plans=1").text)
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.subscription_status) == ("free", "free")
    token = csrf_token(client)
    created = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    assert created.status_code == 303
    reveal_url = created.headers["location"]
    assert reveal_url.startswith("/dashboard/keys/revealed?token=")
    _assert_revealed_key_page(app, client, reveal_url)
    second = client.post(
        "/dashboard/keys",
        data={"name": "Second", "csrf_token": token},
        follow_redirects=False,
    )
    assert second.headers["location"] == "/dashboard?error=keylimit&at=keys#keys"


@pytest.mark.parametrize("plan", [None, "pro"])
def test_oauth_failure_redirects_with_error(
    app: Any, client: TestClient, plan: str | None
) -> None:
    if plan is not None:
        client.get(f"/auth/login/google?plan={plan}", follow_redirects=False)
    app.state.oauth_providers = {"google": BrokenProvider()}
    response = client.get(
        "/auth/callback/google?code=x&state=y", follow_redirects=False
    )
    assert response.status_code == 303
    expected = "/login?error=oauth" + (f"&plan={plan}" if plan else "")
    assert response.headers["location"] == expected


def test_logout_requires_csrf_and_clears_session(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    missing = client.post("/auth/logout", follow_redirects=False)
    assert missing.status_code == 403
    token = csrf_token(client)
    response = client.post(
        "/auth/logout", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert client.get("/dashboard", follow_redirects=False).status_code == 303


def test_no_plan_blocks_key_creation(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.plan = "none"
        org.subscription_status = "inactive"
        db.commit()
    token = csrf_token(client)
    response = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard?error=plan&at=keys#keys"
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 0


def test_canceled_plan_returns_to_free_and_keeps_keys(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="pro")
    app.state.billing = NullBilling()
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).first()
        assert org is not None
        org.stripe_customer_id = None
        db.commit()
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})

    response = client.post(
        "/billing/cancel",
        data={"csrf_token": token, "confirm_preview": "true"},
        follow_redirects=False,
    )
    assert response.status_code == 303

    dashboard = client.get("/dashboard").text
    _assert_dashboard_plan(dashboard, "Free", "1 of 1 active")
    assert "Create key" not in dashboard
    assert 'href="/dashboard?plans=1#plan-options">Upgrade plan</a>' in dashboard

    client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    dashboard = client.get("/dashboard").text
    _assert_dashboard_plan(dashboard, "Pro", "1 of 5 active")
    assert "Create key" in dashboard


def test_ended_paid_plan_enforces_free_key_limits(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="pro")
    token = csrf_token(client)
    for name in ("First", "Second"):
        created = client.post(
            "/dashboard/keys",
            data={"name": name, "csrf_token": token},
            follow_redirects=False,
        )
        assert created.headers["location"].startswith("/dashboard/keys/revealed")
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.cancel_at = utcnow() - timedelta(minutes=1)
        db.commit()
        key_id = db.scalars(select(ApiKey.id)).first()
        assert key_id is not None

    created = client.post(
        "/dashboard/keys",
        data={"name": "Third", "csrf_token": token},
        follow_redirects=False,
    )
    assert created.headers["location"] == "/dashboard?error=keylimit&at=keys#keys"
    rotated = client.post(
        f"/dashboard/keys/{key_id}/rotate",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert rotated.headers["location"] == "/dashboard?error=keylimit&at=keys#keys"


def test_lapsed_billing_period_suspends_access_until_renewal(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="pro")
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).first()
        assert org is not None
        org.current_period_end = utcnow() - timedelta(days=2)
        db.commit()

    token = csrf_token(client)
    response = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard?error=plan&at=keys#keys"
    dashboard = client.get("/dashboard")
    assert "Create key" not in dashboard.text
    assert "Activate a plan to create keys." in dashboard.text

    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).first()
        assert org is not None
        org.current_period_end = utcnow() + timedelta(minutes=30)
        db.commit()
    assert "Create your first API key" in client.get("/dashboard").text


def test_create_key_shows_plaintext_once(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    reveal_url = _create_key_and_get_reveal_url(client, token)
    plaintext = _assert_revealed_key_page(app, client, reveal_url)
    refreshed = client.get(reveal_url, follow_redirects=False)
    assert refreshed.status_code == 303
    assert refreshed.headers["location"] == "/dashboard?error=reveal&at=keys#keys"
    dashboard = client.get("/dashboard")
    assert plaintext not in dashboard.text
    _assert_noindex_head(dashboard.text)
    assert "blz_live_" in dashboard.text


def test_create_key_enforces_active_key_limit(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    first = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
    )
    assert first.status_code == 200
    second = client.post(
        "/dashboard/keys",
        data={"name": "Second", "csrf_token": token},
        follow_redirects=False,
    )
    assert second.status_code == 303
    assert second.headers["location"] == "/dashboard?error=keylimit&at=keys#keys"
    dashboard = client.get("/dashboard").text
    assert "1 of 1 active" in dashboard
    assert "Key limit reached. Rotate to replace or revoke to free a slot." in dashboard
    assert 'action="/dashboard/keys"' not in dashboard


def test_reveal_token_is_required_and_single_use(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    missing = client.get(
        "/dashboard/keys/revealed?token=unknown", follow_redirects=False
    )
    assert missing.status_code == 303
    assert missing.headers["location"] == "/dashboard?error=reveal&at=keys#keys"
    token = csrf_token(client)
    created = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    reveal_url = created.headers["location"]
    assert client.get(reveal_url).status_code == 200
    used = client.get(reveal_url, follow_redirects=False)
    assert used.status_code == 303
    assert used.headers["location"] == "/dashboard?error=reveal&at=keys#keys"
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 1


def test_dashboard_key_table_usage_accessibility_and_hints(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    initial = client.get("/dashboard").text
    assert "(optional)</span></label>" in initial
    assert 'placeholder="e.g. Production server"' in initial
    assert 'for="key-name"' in initial
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    dashboard = client.get("/dashboard").text
    assert "Created (UTC)" in dashboard
    assert "Last used (UTC)" in dashboard
    assert 'class="app-table__mobile-meta"' in dashboard
    assert "Daily requests (UTC)" not in dashboard

    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        db.add(
            UsageDaily(
                org_id=key.org_id,
                api_key_id=key.id,
                day=utcnow().date(),
                requests=2,
            )
        )
        db.commit()
    dashboard = client.get("/dashboard").text
    assert 'aria-label="Daily requests, quota usage, and job outcomes' in dashboard
    assert 'title="2 metered requests"' in dashboard


def test_dashboard_shows_endpoint_usage(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    assert "No metered endpoint usage for" in client.get("/dashboard").text
    usage_day = utcnow().date()
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        for endpoint, requests in (("/v1/analyze", 12), ("/v1/barcode", 3)):
            db.add(
                UsageEndpointDaily(
                    org_id=key.org_id,
                    api_key_id=key.id,
                    day=usage_day,
                    endpoint=endpoint,
                    requests=requests,
                )
            )
        db.commit()
    dashboard = client.get("/dashboard").text
    assert usage_day.strftime("%B %Y (UTC)") in dashboard
    assert 'id="endpoints-title">Requests by endpoint</h2>' in dashboard
    assert "/v1/analyze" in dashboard
    assert "/v1/barcode" in dashboard
    assert ">12<" in dashboard
