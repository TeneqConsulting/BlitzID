"""Tests for OAuth sessions, API keys, billing, and the dashboard."""

from __future__ import annotations

import html
import json
import re
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import fakeredis
import pytest
import stripe
from fastapi.responses import RedirectResponse
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app import auth
from app.billing import (
    BillingError,
    BillingEvent,
    NullBilling,
    StripeBilling,
    SubscriptionSnapshot,
)
from app.cache import KeyCache
from app.config import Settings
from app.keys import expiry_label, generate_api_key
from app.main import create_app
from app.models import (
    AnalysisOutcomeDaily,
    ApiKey,
    ApiRequestDaily,
    Identity,
    Membership,
    Organization,
    StripeEvent,
    UsageDaily,
    UsageEndpointDaily,
    User,
    utcnow,
)
from app.plans import limits_for

KEY_RE = re.compile(r"blz_live_[A-Za-z0-9_-]{8}\.[A-Za-z0-9_-]+")


def _handoff_destination(client: TestClient, response: Any) -> str:
    """Follow the same-origin handoff page and return its Stripe destination."""
    assert response.status_code == 303
    location = response.headers["location"]
    assert location.startswith("/billing/handoff?token=")
    page = client.get(location, follow_redirects=False)
    assert page.status_code == 200
    assert 'http-equiv="refresh"' in page.text
    match = re.search(
        r'href="(https://[^"]+)" rel="noreferrer">Continue to Stripe</a>', page.text
    )
    assert match is not None
    return html.unescape(match.group(1))


class BrokenProvider:
    name = "google"

    async def authorize_redirect(self, request: Any) -> RedirectResponse:
        return RedirectResponse("/fake-oauth", status_code=303)

    async def fetch_profile(self, request: Any) -> auth.OAuthProfile:
        raise auth.AuthError("provider failed")


class FakeBilling:
    def __init__(self) -> None:
        self.customer_id = "cus_test"
        self.subscription = SubscriptionSnapshot(
            status="active",
            price_id="price_starter",
            current_period_end=datetime(2027, 1, 1, tzinfo=UTC),
            customer_id="cus_test",
        )
        #: Optional per-subscription snapshots; the shared default is
        #: returned for ids not registered here.
        self.subscriptions: dict[str, SubscriptionSnapshot] = {}
        self.checkout_args: dict[str, Any] | None = None
        self.plan_change_args: tuple[str, str, str, str] | None = None
        self.cancel_args: tuple[str, str] | None = None
        self.open_checkout_url: str | None = None
        self.has_live_subscription_value = False
        self.find_checkout_args: tuple[str, str, str] | None = None
        self.has_live_subscription_args: str | None = None
        self.canceled_subscriptions: list[str] = []
        self.canceled_customers: list[str] = []
        self.cleanup_error: Exception | None = None
        self.cancel_subscription_error: Exception | None = None

    def ensure_customer(self, org_id: str, email: str, name: str | None) -> str:
        return self.customer_id

    def create_checkout(
        self,
        customer_id: str,
        plan: str,
        org_id: str,
        success_url: str,
        cancel_url: str,
    ) -> str:
        self.checkout_args = {
            "customer": customer_id,
            "plan": plan,
            "org_id": org_id,
            "success": success_url,
            "cancel": cancel_url,
        }
        return "https://checkout.stripe.com/session"

    def create_portal(self, customer_id: str, return_url: str) -> str:
        return "https://billing.stripe.com/session"

    def create_plan_change(
        self, customer_id: str, current_plan: str, plan: str, return_url: str
    ) -> str:
        self.plan_change_args = customer_id, current_plan, plan, return_url
        return "https://billing.stripe.com/confirm-plan"

    def create_cancellation(self, customer_id: str, return_url: str) -> str:
        self.cancel_args = customer_id, return_url
        return "https://billing.stripe.com/confirm-cancellation"

    def parse_event(self, payload: bytes, signature: str) -> BillingEvent:
        if signature != "test-signature":
            raise ValueError("bad signature")
        data = json.loads(payload)
        return BillingEvent(
            id=data["id"], type=data["type"], object=data["data"]["object"]
        )

    def fetch_subscription(self, subscription_id: str) -> SubscriptionSnapshot:
        return self.subscriptions.get(subscription_id, self.subscription)

    def cancel_subscription(self, subscription_id: str) -> None:
        if self.cancel_subscription_error is not None:
            raise self.cancel_subscription_error
        self.canceled_subscriptions.append(subscription_id)

    def cancel_customer_billing(self, customer_id: str) -> None:
        if self.cleanup_error is not None:
            raise self.cleanup_error
        self.canceled_customers.append(customer_id)

    def find_open_checkout(
        self, customer_id: str, org_id: str, plan: str
    ) -> str | None:
        self.find_checkout_args = (customer_id, org_id, plan)
        return self.open_checkout_url

    def has_live_subscription(self, customer_id: str) -> bool:
        self.has_live_subscription_args = customer_id
        return self.has_live_subscription_value


@pytest.fixture
def app(settings: Settings, fake_provider: auth.OAuthProvider) -> Any:
    created = create_app(
        replace(
            settings,
            stripe_price_starter="price_starter",
            stripe_price_pro="price_pro",
            stripe_price_scale="price_scale",
            stripe_webhook_secret="whsec_test",
            local_billing=True,
        )
    )
    created.state.oauth_providers = {"google": fake_provider}
    created.state.billing = FakeBilling()
    created.state.key_cache = KeyCache(fakeredis.FakeRedis(decode_responses=True))
    return created


def _activate(app: Any, plan: str = "starter", status: str = "active") -> None:
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).first()
        assert org is not None
        org.plan = plan
        org.subscription_status = status
        org.stripe_customer_id = "cus_test"
        db.commit()


def _org_id(app: Any) -> Any:
    with app.state.db.session_factory() as db:
        return db.scalars(select(Organization.id)).first()


def _event(
    event_id: str,
    event_type: str,
    obj: dict[str, Any],
) -> bytes:
    return json.dumps(
        {"id": event_id, "type": event_type, "data": {"object": obj}}
    ).encode()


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


def _assert_signed_in_header(header: str, token: str) -> None:
    assert 'href="/dashboard"' in header
    assert 'href="/docs"' not in header
    assert 'href="/#pricing"' not in header
    assert 'href="/#faq"' not in header
    assert 'action="/auth/logout"' in header
    assert f'name="csrf_token" value="{token}"' in header


def _assert_dashboard_header(header: str, page: str) -> None:
    github_link = 'href="https://github.com/TeneqConsulting/BlitzID"'
    assert 'href="/dashboard" aria-current="page"' in header
    assert github_link not in header
    assert '<footer class="site-footer">' not in page
    footer = page.split('<footer class="app-footer">', 1)[1]
    assert github_link in footer
    assert "Teneq Consulting LLC" in footer
    assert "BlitzID™" in footer
    assert 'href="/docs">API docs</a>' in footer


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


def _app_counts(app: Any) -> tuple[int, int, int]:
    with app.state.db.session_factory() as db:
        return (
            db.scalar(select(func.count()).select_from(User)) or 0,
            db.scalar(select(func.count()).select_from(Organization)) or 0,
            db.scalar(select(func.count()).select_from(Identity)) or 0,
        )


def _user_terms(app: Any) -> tuple[Any, str | None]:
    with app.state.db.session_factory() as db:
        user = db.scalars(select(User)).one()
        return user.terms_accepted_at, user.terms_version


def _assert_oauth_dashboard(text: str) -> None:
    assert "Create your first API key" in text
    assert 'href="/dashboard?plans=1#plan-options">Upgrade plan</a>' in text
    assert "Upgrade to Starter" not in text
    assert "<strong>Free</strong>" in text
    assert "$0 / month" in text
    assert "100 left" in text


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


def _assert_free_plan_compare(text: str) -> None:
    assert "<strong>Free</strong>" in text
    assert "Upgrade plan" in text
    assert "Change plan" not in text
    assert "Upgrade to Starter" not in text


def _assert_paid_compare(text: str) -> None:
    assert "Upgrade to Starter" in text
    assert "Upgrade to Pro" in text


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


def _assert_dashboard_plan(dashboard: str, plan: str, keys: str) -> None:
    assert "blz_live_" in dashboard
    assert "Suspended" not in dashboard
    assert f"<strong>{plan}</strong>" in dashboard
    assert keys in dashboard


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


def _assert_noindex_head(text: str) -> None:
    head = text.split("</head>", 1)[0]
    assert '<meta name="robots" content="noindex" />' in head
    assert 'rel="canonical"' not in head
    assert 'property="og:' not in head


def _assert_key_stored_as_hash(app: Any, plaintext: str) -> None:
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        assert key.secret_hash not in plaintext
        assert key.name == "Prod"


def _create_key_and_get_reveal_url(client: TestClient, token: str) -> str:
    response = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    reveal_url: str = response.headers["location"]
    assert reveal_url.startswith("/dashboard/keys/revealed?token=")
    return reveal_url


def _assert_revealed_key_page(app: Any, client: TestClient, reveal_url: str) -> str:
    shown = client.get(reveal_url)
    assert shown.status_code == 200
    assert "shown once" in shown.text
    assert 'href="/dashboard#keys">I saved the key — back to API keys</a>' in shown.text
    assert shown.headers["cache-control"] == "no-store"
    _assert_noindex_head(shown.text)
    match = KEY_RE.search(shown.text)
    assert match is not None
    plaintext = match.group(0)
    _assert_key_stored_as_hash(app, plaintext)
    return plaintext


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
    assert 'placeholder="Default"' in initial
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
    assert "No endpoint requests this month." in client.get("/dashboard").text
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


def _assert_empty_usage_labels(dashboard: str) -> None:
    assert "Current plan" in dashboard
    assert 'href="/docs">API docs</a>' in dashboard
    assert "$20 / month" in dashboard
    assert "Current plan quota" in dashboard
    assert 'class="usage-split__month"' not in dashboard


def _assert_empty_usage_chart(dashboard: str) -> None:
    assert "Budget window starts" in dashboard
    reset = (utcnow().date().replace(day=28) + timedelta(days=4)).replace(day=1)
    reset_tag = f'<time datetime="{reset.isoformat()}">{reset:%b %d, %Y}</time>'
    assert f"Resets {reset_tag} at 00:00 UTC or when your plan changes." in dashboard
    assert "2,500 left" in dashboard
    assert "Quickstart" not in dashboard
    assert 'class="activity-days"' not in dashboard


def _assert_empty_usage_dashboard(dashboard: str) -> None:
    _assert_empty_usage_labels(dashboard)
    _assert_empty_usage_chart(dashboard)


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


def _assert_key_rotating(rotated: Any, dashboard: str) -> None:
    assert rotated.status_code == 200
    assert "Key rotated" in rotated.text
    assert 'class="status status--warning">Rotating</span>' in dashboard


def _assert_rotation_created_a_second_key(app: Any, old_id: Any) -> None:
    with app.state.db.session_factory() as db:
        keys = list(db.scalars(select(ApiKey)))
        assert len(keys) == 2
        old = db.get(ApiKey, old_id)
        assert old is not None and old.expires_at is not None


def _assert_key_revoked(app: Any, key_id: Any) -> None:
    with app.state.db.session_factory() as db:
        key = db.get(ApiKey, key_id)
        assert key is not None and key.revoked_at is not None


def _assert_key_controls(dashboard: str) -> None:
    assert 'href="/dashboard?revoke=' in dashboard
    assert ">Revoke</a>" in dashboard
    assert 'data-confirm="Rotate this API key?' in dashboard
    assert "The old key keeps working for 24 hours, then expires." in dashboard


def _revoke_via_confirmation(client: TestClient, key_id: Any, token: str) -> str:
    confirm = client.get("/dashboard", params={"revoke": str(key_id)})
    assert "Revoke “Prod”?" in confirm.text
    assert 'name="confirm" value="revoke"' in confirm.text
    missing = client.post(
        f"/dashboard/keys/{key_id}/revoke",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert missing.status_code == 303
    assert missing.headers["location"] == "/dashboard?error=revoke&at=keys#keys"
    revoked = client.post(
        f"/dashboard/keys/{key_id}/revoke",
        data={"csrf_token": token, "confirm": "revoke"},
        follow_redirects=False,
    )
    assert revoked.status_code == 303
    assert revoked.headers["location"] == "/dashboard?notice=key-revoked&at=keys#keys"
    return str(revoked.headers["location"])


def _assert_rotation_roles(dashboard: str, expiry_label: str) -> None:
    assert f"Expires {expiry_label}" in dashboard
    assert ">Old key</span>" in dashboard
    assert ">Replacement</span>" in dashboard
    assert "Replaces <code>blz_live_" in dashboard
    assert "Replaced by <code>blz_live_" in dashboard


def _assert_revoked_inactive(page: str) -> None:
    assert "API key revoked." in page
    assert "Inactive keys (1)" in page
    assert "Revoked" in page
    assert "Old key" in page


def _assert_rotation_blocked_copy(dashboard: str, expiry_label: str) -> None:
    assert "1 of 1 active · 1 rotating" in dashboard
    assert "Revoke a key or wait for an old key to expire." in dashboard
    assert expiry_label in dashboard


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


def _other_key_id(app: Any, old_id: Any) -> Any:
    with app.state.db.session_factory() as db:
        keys = list(db.scalars(select(ApiKey)))
    return next(k.id for k in keys if k.id != old_id)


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


def _assert_export_org_fields(org: Any) -> None:
    assert org["plan"] == "starter"
    # Every billing field the Privacy Notice §4.4 says we store is present.
    assert {
        "subscription_status",
        "stripe_customer_id",
        "stripe_subscription_id",
        "current_period_end",
        "cancel_at",
        "grace_until",
        "plan_changed_at",
        "usage_base",
        "created_at",
    } <= org.keys()


def _assert_export_payload(payload: Any, text: str) -> None:
    assert payload["format"] == "blitzid-account-export"
    assert payload["user"]["email"] == "dev@example.com"
    assert payload["user"]["terms_version"] == auth.TERMS_VERSION
    assert payload["user"]["terms_accepted_at"] is not None
    assert payload["identities"][0]["provider"] == "google"
    _assert_export_org_fields(payload["organizations"][0])
    assert any(key["name"] == "Prod" for key in payload["api_keys"])
    assert "secret_hash" not in text
    assert KEY_RE.search(text) is None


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


def _assert_account_deleted(app: Any) -> None:
    with app.state.db.session_factory() as db:
        models = (User, Identity, Membership, Organization)
        assert all(db.scalars(select(model)).first() is None for model in models)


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


def _assert_delete_members_block(client: TestClient) -> None:
    warnings = client.get("/dashboard", params={"error": "delete-members"})
    assert "only owner of an organization with other members" in warnings.text
    assert "Contact support" in warnings.text
    assert "mailto:support@teneq.co" in warnings.text
    assert "Shared organizations keep their keys and data." not in warnings.text
    confirm = client.get("/dashboard?delete=1").text
    assert "Shared organizations keep their keys and data." in confirm
    assert 'Stripe keeps its <a href="/privacy">billing records</a>.' in confirm
    assert client.get("/dashboard").status_code == 200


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


def test_missing_csrf_is_rejected(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app)
    response = client.post("/dashboard/keys", data={"name": "Prod"})
    assert response.status_code == 403


def test_checkout_and_portal(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    token = csrf_token(client)
    checkout = client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert checkout.status_code == 303
    assert _handoff_destination(client, checkout) == (
        "https://checkout.stripe.com/session"
    )
    assert app.state.billing.checkout_args["plan"] == "pro"
    assert app.state.billing.checkout_args["success"] == (
        "http://testserver/dashboard?checkout=success"
    )
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org.stripe_customer_id == "cus_test"

    portal = client.post(
        "/billing/portal", data={"csrf_token": token}, follow_redirects=False
    )
    assert portal.status_code == 303
    assert _handoff_destination(client, portal) == (
        "https://billing.stripe.com/session"
    )


def test_legacy_billing_return_waits_for_checkout_sync(
    client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    redirect = client.get("/billing?checkout=success", follow_redirects=False)
    assert redirect.status_code == 303
    assert redirect.headers["location"] == "/dashboard?checkout=success"
    dashboard = client.get(redirect.headers["location"]).text
    assert "Stripe is confirming your subscription" in dashboard
    assert 'class="app-alert app-alert--warning" role="status"' in dashboard
    assert 'action="/billing/checkout"' not in dashboard


def test_lapsed_plan_waiting_for_new_checkout_stays_in_confirmation(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.cancel_at = utcnow() - timedelta(minutes=1)
        db.commit()
    dashboard = client.get("/dashboard?checkout=success").text
    assert "Stripe is confirming your subscription" in dashboard
    assert "Your plan is active." not in dashboard
    assert 'action="/billing/checkout"' not in dashboard


def test_compare_plans_lists_only_upgrade_targets(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app)
    dashboard = client.get("/dashboard")
    compare_link = 'href="/dashboard?plans=1#plan-options">Change plan</a>'
    assert compare_link in dashboard.text
    assert "Manage billing" in dashboard.text
    compare = client.get("/dashboard?plans=1")
    assert "Change plan" in compare.text
    assert "Hide plans" in compare.text
    assert compare_link not in compare.text
    assert "Switch to Pro" in compare.text
    assert "Switch to Starter" not in compare.text


def test_plan_switch_uses_stripe_instead_of_checkout(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app)
    token = csrf_token(client)
    assert client.post("/billing/change-plan", data={"plan": "pro"}).status_code == 403
    checkout = client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert checkout.headers["location"] == "/dashboard?error=already"
    assert "See Current plan for your options." in (
        client.get(checkout.headers["location"]).text
    )
    change = client.post(
        "/billing/change-plan",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert change.status_code == 303
    assert _handoff_destination(client, change) == (
        "https://billing.stripe.com/confirm-plan"
    )
    assert app.state.billing.plan_change_args == (
        "cus_test",
        "starter",
        "pro",
        "http://testserver/dashboard",
    )
    assert app.state.billing.checkout_args is None
    with app.state.db.session_factory() as db:
        assert db.scalars(select(Organization.plan)).one() == "starter"


def test_cancel_requires_an_active_subscription(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    anonymous = client.post("/billing/cancel", follow_redirects=False)
    assert anonymous.headers["location"] == "/login"
    sign_in(client)
    token = csrf_token(client)
    unplanned = client.post(
        "/billing/cancel", data={"csrf_token": token}, follow_redirects=False
    )
    assert unplanned.headers["location"] == "/dashboard?error=cancel-unavailable"


def test_cancel_plan_opens_stripe_confirmation_without_disabling_access(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    token = csrf_token(client)
    _activate(app)
    dashboard = client.get("/dashboard").text
    assert (
        'action="/billing/cancel"' in dashboard and ">Cancel plan</button>" in dashboard
    )
    assert client.post("/billing/cancel").status_code == 403
    assert app.state.billing.cancel_args is None
    response = client.post(
        "/billing/cancel", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert _handoff_destination(client, response) == (
        "https://billing.stripe.com/confirm-cancellation"
    )
    assert app.state.billing.cancel_args == ("cus_test", "http://testserver/dashboard")

    pending = client.get("/dashboard?billing=cancellation").text
    assert "Stripe is syncing your cancellation" in pending
    assert 'id="usage-title"' in pending
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.subscription_status, org.cancel_at) == (
            "starter",
            "active",
            None,
        )


def test_cancel_plan_handles_stripe_portal_unavailability(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app)
    exc = stripe.InvalidRequestError(  # type: ignore[no-untyped-call]  # untyped SDK
        "Cancellation disabled",
        None,
    )
    app.state.billing.create_cancellation = Mock(side_effect=exc)
    response = client.post("/billing/cancel", data={"csrf_token": csrf_token(client)})
    assert "Could not open Stripe cancellation. Try Manage billing" in response.text
    assert 'id="usage-title"' in response.text


def test_stripe_checkout_collects_company_invoice_details(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    create = Mock(
        return_value=stripe.checkout.Session.construct_from(
            {
                "id": "cs_test",
                "object": "checkout.session",
                "url": "https://checkout.stripe.com/session",
            },
            "sk_test_fake",
        )
    )
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe.checkout.Session, "create", create)
    billing = StripeBilling(
        replace(app.state.settings, stripe_secret_key="sk_test_fake")
    )

    assert (
        billing.create_checkout(
            "cus_test",
            "pro",
            "org_test",
            "https://blitzid.io/dashboard?checkout=success",
            "https://blitzid.io/dashboard?checkout=cancelled",
        )
        == "https://checkout.stripe.com/session"
    )
    create.assert_called_once()
    params = create.call_args.kwargs
    assert params["mode"] == "subscription"
    assert params["customer"] == "cus_test"
    assert params["billing_address_collection"] == "required"
    assert params["name_collection"] == {
        "business": {"enabled": True, "optional": True}
    }
    assert params["tax_id_collection"] == {"enabled": True}
    assert params["customer_update"] == {"address": "auto", "name": "auto"}
    assert params["automatic_tax"] == {"enabled": True}


def test_stripe_find_open_checkout_reuses_same_plan_and_replaces_other(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions: stripe.ListObject[stripe.checkout.Session] = (
        stripe.ListObject.construct_from(
            {
                "object": "list",
                "data": [
                    {
                        "id": "cs_open",
                        "object": "checkout.session",
                        "client_reference_id": "org_test",
                        "metadata": {"plan": "pro"},
                        "url": "https://checkout.test/open",
                    }
                ],
                "has_more": False,
            },
            "sk_test_fake",
        )
    )
    list_sessions = Mock(return_value=sessions)
    expired: list[str] = []
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe.checkout.Session, "list", list_sessions)
    monkeypatch.setattr(
        StripeBilling,
        "_expire_checkout",
        lambda _self, session_id: expired.append(session_id),
    )
    billing = StripeBilling(
        replace(app.state.settings, stripe_secret_key="sk_test_fake")
    )
    assert (
        billing.find_open_checkout("cus_test", "org_test", "pro")
        == "https://checkout.test/open"
    )
    assert expired == []
    assert billing.find_open_checkout("cus_test", "org_test", "starter") is None
    assert expired == ["cs_open"]


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("active", True),
        ("past_due", True),
        ("incomplete", True),
        ("canceled", False),
        ("incomplete_expired", False),
    ],
)
def test_stripe_has_live_subscription(
    app: Any,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    expected: bool,
) -> None:
    subscriptions = SimpleNamespace(
        data=[{"id": "sub_1", "status": status}], has_more=False
    )
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe.Subscription, "list", Mock(return_value=subscriptions))
    billing = StripeBilling(
        replace(app.state.settings, stripe_secret_key="sk_test_fake")
    )
    assert billing.has_live_subscription("cus_test") is expected


def test_stripe_cancellation_targets_one_existing_subscription(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    subscription = {"id": "sub_test", "status": "past_due"}
    subscriptions = SimpleNamespace(data=[subscription], has_more=False)
    list_subscriptions = Mock(return_value=subscriptions)
    portal = Mock(
        return_value={"url": "https://billing.stripe.com/confirm-cancellation"}
    )
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe.Subscription, "list", list_subscriptions)
    monkeypatch.setattr(stripe.billing_portal.Session, "create", portal)
    billing = StripeBilling(
        replace(app.state.settings, stripe_secret_key="sk_test_fake")
    )

    return_url = "https://blitzid.io/dashboard"
    assert (
        billing.create_cancellation("cus_test", return_url)
        == portal.return_value["url"]
    )
    list_subscriptions.assert_called_once_with(customer="cus_test", limit=100)
    portal.assert_called_once_with(
        customer="cus_test",
        return_url=return_url,
        flow_data={
            "type": "subscription_cancel",
            "subscription_cancel": {"subscription": "sub_test"},
            "after_completion": {
                "type": "redirect",
                "redirect": {"return_url": f"{return_url}?billing=cancellation"},
            },
        },
    )
    subscriptions.data.append({"id": "sub_other", "status": "active"})
    with pytest.raises(BillingError, match="Expected one open Stripe subscription"):
        billing.create_cancellation("cus_test", return_url)
    assert portal.call_count == 1


def test_stripe_cancellation_ignores_closed_subscription_leftovers(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_subscription = {"id": "sub_live", "status": "active"}
    leftover = {"id": "sub_old", "status": "incomplete_expired"}
    subscriptions = SimpleNamespace(data=[open_subscription, leftover], has_more=False)
    list_subscriptions = Mock(return_value=subscriptions)
    portal = Mock(
        return_value={"url": "https://billing.stripe.com/confirm-cancellation"}
    )
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe.Subscription, "list", list_subscriptions)
    monkeypatch.setattr(stripe.billing_portal.Session, "create", portal)
    billing = StripeBilling(
        replace(app.state.settings, stripe_secret_key="sk_test_fake")
    )

    assert (
        billing.create_cancellation("cus_test", "https://blitzid.io/dashboard")
        == portal.return_value["url"]
    )
    flow = portal.call_args.kwargs["flow_data"]["subscription_cancel"]
    assert flow["subscription"] == "sub_live"


def test_stripe_cancellation_targets_incomplete_subscription(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    subscription = {"id": "sub_incomplete", "status": "incomplete"}
    subscriptions = SimpleNamespace(data=[subscription], has_more=False)
    portal = Mock(
        return_value={"url": "https://billing.stripe.com/confirm-cancellation"}
    )
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe.Subscription, "list", Mock(return_value=subscriptions))
    monkeypatch.setattr(stripe.billing_portal.Session, "create", portal)
    billing = StripeBilling(
        replace(app.state.settings, stripe_secret_key="sk_test_fake")
    )

    assert (
        billing.create_cancellation("cus_test", "https://blitzid.io/dashboard")
        == portal.return_value["url"]
    )
    flow = portal.call_args.kwargs["flow_data"]["subscription_cancel"]
    assert flow["subscription"] == "sub_incomplete"


def test_stripe_cancel_customer_billing_cancels_incomplete_subscription(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    deleted: list[str] = []

    class FakeSubscription:
        @staticmethod
        def list(**_: Any) -> SimpleNamespace:
            return SimpleNamespace(
                auto_paging_iter=lambda: iter(
                    [
                        {"id": "sub_incomplete", "status": "incomplete"},
                        {"id": "sub_canceled", "status": "canceled"},
                        {"id": "sub_expired", "status": "incomplete_expired"},
                    ]
                )
            )

        def __init__(self, subscription_id: str) -> None:
            self.subscription_id = subscription_id

        def delete(self) -> None:
            deleted.append(self.subscription_id)

    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe, "Subscription", FakeSubscription)
    monkeypatch.setattr(
        stripe.checkout.Session,
        "list",
        Mock(return_value=SimpleNamespace(auto_paging_iter=lambda: iter([]))),
    )
    billing = StripeBilling(
        replace(app.state.settings, stripe_secret_key="sk_test_fake")
    )

    billing.cancel_customer_billing("cus_test")

    assert deleted == ["sub_incomplete"]


def test_stripe_plan_change_confirms_a_matching_subscription_item(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    item: dict[str, Any] = {"id": "si_test", "price": {"id": "price_starter"}}
    subscription = {
        "id": "sub_test",
        "status": "active",
        "cancel_at": None,
        "cancel_at_period_end": False,
        "items": {"has_more": False, "data": [item]},
    }
    list_subscriptions = Mock(
        return_value=SimpleNamespace(data=[subscription], has_more=False)
    )
    portal = Mock(return_value={"url": "https://billing.stripe.com/confirm-plan"})
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe.Subscription, "list", list_subscriptions)
    monkeypatch.setattr(stripe.billing_portal.Session, "create", portal)
    billing = StripeBilling(
        replace(app.state.settings, stripe_secret_key="sk_test_fake")
    )

    assert billing.create_plan_change(
        "cus_test", "starter", "pro", "https://app.test"
    ) == ("https://billing.stripe.com/confirm-plan")
    list_subscriptions.assert_called_once_with(customer="cus_test", limit=100)
    portal.assert_called_once_with(
        customer="cus_test",
        return_url="https://app.test",
        flow_data={
            "type": "subscription_update_confirm",
            "subscription_update_confirm": {
                "subscription": "sub_test",
                "items": [{"id": "si_test", "price": "price_pro"}],
            },
            "after_completion": {
                "type": "redirect",
                "redirect": {
                    "return_url": "https://app.test?billing=plan-syncing&target=pro"
                },
            },
        },
    )

    item["price"]["id"] = "price_pro"
    with pytest.raises(BillingError, match="doesn't match the current plan"):
        billing.create_plan_change("cus_test", "starter", "pro", "https://app.test")
    assert portal.call_count == 1


def test_stripe_plan_change_accepts_a_legacy_price_for_current_plan(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = {"id": "si_test", "price": {"id": "price_old_starter"}}
    subscription = {
        "id": "sub_test",
        "status": "active",
        "cancel_at": None,
        "cancel_at_period_end": False,
        "items": {"has_more": False, "data": [item]},
    }
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(
        stripe.Subscription,
        "list",
        Mock(return_value=SimpleNamespace(data=[subscription], has_more=False)),
    )
    portal = Mock(return_value={"url": "https://billing.stripe.com/confirm-plan"})
    monkeypatch.setattr(stripe.billing_portal.Session, "create", portal)
    settings = replace(
        app.state.settings,
        stripe_secret_key="sk_test_fake",
        stripe_legacy_price_map=(("price_old_starter", "starter"),),
    )

    assert (
        StripeBilling(settings).create_plan_change(
            "cus_test", "starter", "pro", "https://app.test"
        )
        == "https://billing.stripe.com/confirm-plan"
    )


def test_past_due_account_shows_payment_recovery(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, status="past_due")
    response = client.get("/dashboard?plans=1")
    assert 'class="status status--warning">past due</span>' in response.text
    assert "Update payment to restore access" in response.text
    assert "Manage billing" in response.text
    assert 'action="/billing/cancel"' in response.text
    assert "Change plan" not in response.text
    assert "Upgrade plan" not in response.text
    assert "Choose a plan" not in response.text
    assert 'id="usage-title"' not in response.text


def test_plan_selection_activates_locally_without_stripe(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    app.state.billing = NullBilling()
    sign_in(client)
    token = csrf_token(client)
    checkout = client.post(
        "/billing/checkout",
        data={"plan": "starter", "csrf_token": token},
        follow_redirects=False,
    )
    assert checkout.status_code == 303
    assert checkout.headers["location"] == "/dashboard?checkout=local"
    dashboard = client.get("/dashboard?checkout=local")
    assert "Plan activated locally" in dashboard.text
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.subscription_status) == ("starter", "active")
        assert org.stripe_customer_id is None


def test_local_billing_requires_explicit_opt_in(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    app.state.billing = NullBilling()
    app.state.settings = replace(app.state.settings, local_billing=False)
    sign_in(client)
    token = csrf_token(client)
    checkout = client.post(
        "/billing/checkout",
        data={"plan": "starter", "csrf_token": token},
        follow_redirects=False,
    )
    assert checkout.headers["location"] == "/dashboard?error=checkout"


def _assert_switched_plan(
    switched: Any, target: str, expected_limits: tuple[str, ...]
) -> None:
    assert "Plan changed locally" in switched.text
    assert f"<strong>{target.capitalize()}</strong>" in switched.text
    summary = switched.text.split('aria-labelledby="current-plan">', 1)[1].split(
        "</section>", 1
    )[0]
    assert "Local preview. No payment is taken." not in summary
    for label, value in zip(
        ("Requests / month", "Requests / minute", "Active API keys"),
        expected_limits,
        strict=True,
    ):
        assert re.search(rf"<dt>{label}</dt>\s*<dd>{value}</dd>", summary)


def _assert_keys_over_limit(switched: Any) -> None:
    assert "2 of 1 active" in switched.text
    assert "Revoke extra keys to free up a slot." in switched.text
    assert 'action="/dashboard/keys"' not in switched.text


def _assert_plan_switched_in_db(app: Any, target: str, period_end: Any) -> None:
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.current_period_end) == (target, period_end)
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 2


def test_local_plan_switch_keeps_billing_period_and_existing_keys(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    app.state.billing = NullBilling()
    sign_in(client)
    token = csrf_token(client)
    client.post("/billing/checkout", data={"plan": "pro", "csrf_token": token})
    for name in ("Production", "Staging"):
        created = client.post(
            "/dashboard/keys", data={"name": name, "csrf_token": token}
        )
        assert created.status_code == 200
    with app.state.db.session_factory() as db:
        period_end = db.scalars(select(Organization.current_period_end)).one()

    comparison = client.get("/dashboard?plans=1").text
    assert 'id="plan-enterprise"' in comparison
    assert (
        'href="mailto:sales@teneq.co?subject=BlitzID%20Enterprise">Contact sales</a>'
        in comparison
    )
    assert "Predictable monthly allowances" not in comparison
    for target, expected_limits in (
        ("starter", ("2,500", "60", "1")),
        ("pro", ("12,500", "300", "5")),
        ("scale", ("50,000", "600", "10")),
    ):
        switched = client.post(
            "/billing/change-plan", data={"plan": target, "csrf_token": token}
        )
        _assert_switched_plan(switched, target, expected_limits)
        if target == "starter":
            _assert_keys_over_limit(switched)
        _assert_plan_switched_in_db(app, target, period_end)

    app.state.settings = replace(app.state.settings, environment="production")
    disabled = client.post(
        "/billing/change-plan",
        data={"plan": "starter", "csrf_token": token},
        follow_redirects=False,
    )
    assert disabled.headers["location"] == "/dashboard?error=change-unavailable"


def _assert_cancellation_confirmation(confirmation: Any) -> None:
    assert "Switch to the Free plan?" in confirmation.text
    assert "Free limits apply immediately. Your keys stay active." in confirmation.text
    assert "Keep plan" in confirmation.text
    assert 'id="usage-title"' in confirmation.text


def _assert_preview_canceled(app: Any, canceled: Any) -> None:
    assert "Preview plan canceled." in canceled.text
    assert "You&#39;re on the Free plan." in canceled.text
    assert 'href="/dashboard?plans=1#plan-options">Upgrade plan</a>' in canceled.text
    assert "<strong>Free</strong>" in canceled.text
    assert "100 left" in canceled.text
    assert 'id="usage-title"' in canceled.text
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.subscription_status, org.current_period_end) == (
            "free",
            "free",
            None,
        )
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 1
        assert db.scalar(select(func.count()).select_from(User)) == 1


def test_preview_cancel_requires_confirmation_and_keeps_account_and_keys(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    app.state.billing = NullBilling()
    sign_in(client)
    data = {"csrf_token": csrf_token(client)}
    dashboard = client.post("/billing/checkout", data={**data, "plan": "pro"})
    assert 'href="/dashboard?cancel=1#cancel-plan">Cancel plan</a>' in dashboard.text
    assert "Manage billing" not in dashboard.text
    assert client.post("/dashboard/keys", data=data).status_code == 200

    confirmation = client.post("/billing/cancel", data=data)
    _assert_cancellation_confirmation(confirmation)

    development_settings = app.state.settings
    app.state.settings = replace(development_settings, environment="production")
    data["confirm_preview"] = "true"
    unavailable = client.post("/billing/cancel", data=data, follow_redirects=False)
    assert unavailable.headers["location"] == "/dashboard?error=cancel-unavailable"
    app.state.settings = development_settings

    canceled = client.post("/billing/cancel", data=data)
    _assert_preview_canceled(app, canceled)


def test_plan_selection_still_fails_without_stripe_in_production(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    app.state.settings = replace(app.state.settings, environment="production")
    app.state.billing = NullBilling()
    sign_in(client)
    token = csrf_token(client)
    checkout = client.post(
        "/billing/checkout",
        data={"plan": "starter", "csrf_token": token},
        follow_redirects=False,
    )
    assert checkout.status_code == 303
    assert checkout.headers["location"] == "/dashboard?error=checkout"


def test_webhook_activates_and_is_idempotent(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    org_id = _org_id(app)
    payload = _event(
        "evt_1",
        "checkout.session.completed",
        {
            "client_reference_id": str(org_id),
            "customer": "cus_test",
            "subscription": "sub_1",
        },
    )
    response = client.post(
        "/webhooks/stripe",
        content=payload,
        headers={"stripe-signature": "test-signature"},
    )
    assert response.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("starter", "active")
        assert db.scalar(select(func.count()).select_from(StripeEvent)) == 1

    duplicate = client.post(
        "/webhooks/stripe",
        content=payload,
        headers={"stripe-signature": "test-signature"},
    )
    assert duplicate.status_code == 200
    with app.state.db.session_factory() as db:
        assert db.scalar(select(func.count()).select_from(StripeEvent)) == 1


def _assert_scheduled_ending(dashboard: str, end: Any) -> None:
    assert 'class="status status--warning">Ending</span>' in dashboard
    assert f'datetime="{end.isoformat()}"' in dashboard
    assert "Your keys will continue at Free limits." in dashboard
    assert "Stripe is syncing" not in dashboard
    assert 'id="usage-title"' in dashboard
    assert "Manage billing" in dashboard
    assert (
        "Cancel plan" not in dashboard
        and "Change plan" not in dashboard
        and "Upgrade plan" not in dashboard
    )


def _assert_expired_plan(expired: str) -> None:
    """The paid period ended; access continues at the Free floor."""
    assert "Existing keys keep working at Free limits." in expired
    assert "<strong>Free</strong>" in expired
    assert "$0 / month" in expired
    assert 'id="usage-title"' in expired
    assert "suspended" not in expired


def _assert_ended_org_state(app: Any) -> None:
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.subscription_status, org.cancel_at) == (
            "free",
            "free",
            None,
        )
        assert org.grace_until is None
        assert org.stripe_customer_id == "cus_test"
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 1


def _notify_subscription(
    client: TestClient,
    subscription: dict[str, Any],
    event_id: str,
    kind: str = "updated",
    **fields: Any,
) -> None:
    response = client.post(
        "/webhooks/stripe",
        content=_event(
            event_id, f"customer.subscription.{kind}", {**subscription, **fields}
        ),
        headers={"stripe-signature": "test-signature"},
    )
    assert response.status_code == 200


def _assert_deleted_subscription_dashboard(app: Any, client: TestClient) -> None:
    failed_invoice = client.post(
        "/webhooks/stripe",
        content=_event(
            "evt_final_invoice", "invoice.payment_failed", {"customer": "cus_test"}
        ),
        headers={"stripe-signature": "test-signature"},
    )
    assert failed_invoice.status_code == 200
    ended = client.get("/dashboard").text
    assert "100 left" in ended
    assert "<strong>Free</strong>" in ended
    assert "Manage billing" in ended and "Upgrade plan" in ended
    assert 'id="usage-title"' in ended
    _assert_ended_org_state(app)


@pytest.mark.parametrize("flexible", [False, True])
def test_webhook_syncs_scheduled_cancellation_and_plan_end(
    app: Any,
    client: TestClient,
    flexible: bool,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app)
    token = csrf_token(client)
    assert client.post("/dashboard/keys", data={"csrf_token": token}).status_code == 200
    end = (utcnow() + timedelta(days=7)).replace(microsecond=0)
    subscription = {
        "customer": "cus_test",
        "status": "active",
        "items": {
            "data": [
                {
                    "price": {"id": "price_starter"},
                    "current_period_end": end.timestamp(),
                }
            ]
        },
    }
    scheduled = (
        {"cancel_at": end.timestamp()} if flexible else {"cancel_at_period_end": True}
    )
    _notify_subscription(client, subscription, "evt_scheduled", **scheduled)
    _assert_scheduled_ending(client.get("/dashboard?billing=cancellation").text, end)

    _notify_subscription(
        client, subscription, "evt_resumed", cancel_at=None, cancel_at_period_end=False
    )
    assert ">Cancel plan</button>" in client.get("/dashboard").text

    _notify_subscription(
        client,
        subscription,
        "evt_expired",
        cancel_at=(utcnow() - timedelta(minutes=1)).timestamp(),
    )
    _assert_expired_plan(client.get("/dashboard").text)
    compare = client.get("/dashboard?plans=1&plan=starter").text
    assert "Starter selected." in compare
    assert "Continue to Stripe Checkout for Starter" in compare

    _notify_subscription(
        client, subscription, "evt_deleted", "deleted", status="canceled"
    )
    _assert_deleted_subscription_dashboard(app, client)


def test_webhook_subscription_and_invoice_updates(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    org_id = _org_id(app)
    _activate(app)
    subscription = _event(
        "evt_2",
        "customer.subscription.updated",
        {
            "customer": "cus_test",
            "status": "active",
            "items": {
                "data": [
                    {"price": {"id": "price_pro"}, "current_period_end": 1798761600}
                ]
            },
        },
    )
    assert (
        client.post(
            "/webhooks/stripe",
            content=subscription,
            headers={"stripe-signature": "test-signature"},
        ).status_code
        == 200
    )
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None and org.plan == "pro"
    dashboard = client.get("/dashboard").text
    assert "$80 / month" in dashboard and "12,500 left" in dashboard
    assert 'datetime="2027-01-01"' in dashboard

    app.state.billing.subscriptions["sub_test"] = SubscriptionSnapshot(
        status="past_due",
        price_id="price_pro",
        current_period_end=datetime(2027, 1, 1, tzinfo=UTC),
        customer_id="cus_test",
    )
    failed = _event(
        "evt_3",
        "invoice.payment_failed",
        {"customer": "cus_test", "subscription": "sub_test"},
    )
    client.post(
        "/webhooks/stripe",
        content=failed,
        headers={"stripe-signature": "test-signature"},
    )
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None and org.grace_until is not None

    app.state.billing.subscriptions["sub_test"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime(2027, 1, 1, tzinfo=UTC),
        customer_id="cus_test",
    )
    paid = _event(
        "evt_4",
        "invoice.paid",
        {"customer": "cus_test", "subscription": "sub_test"},
    )
    client.post(
        "/webhooks/stripe",
        content=paid,
        headers={"stripe-signature": "test-signature"},
    )
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None and org.grace_until is None
        assert org.plan == "pro"


def test_checkout_blocks_when_stripe_has_open_checkout_or_subscription(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        org.stripe_customer_id = "cus_test"
        org.plan = "none"
        db.commit()
    token = csrf_token(client)
    app.state.billing.open_checkout_url = "https://checkout.stripe.com/existing"
    reused = client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert reused.status_code == 303
    assert _handoff_destination(client, reused) == (
        "https://checkout.stripe.com/existing"
    )
    assert app.state.billing.checkout_args is None
    assert app.state.billing.find_checkout_args == (
        "cus_test",
        str(_org_id(app)),
        "pro",
    )

    app.state.billing.open_checkout_url = None
    app.state.billing.has_live_subscription_value = True
    blocked = client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert blocked.status_code == 303
    assert blocked.headers["location"] == "/dashboard?error=already"
    assert app.state.billing.checkout_args is None


def test_webhook_subscription_uses_fetched_current_state(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    app.state.billing.subscription = SubscriptionSnapshot(
        status="canceled",
        price_id="price_starter",
        current_period_end=datetime(2027, 1, 1, tzinfo=UTC),
        customer_id="cus_test",
    )
    stale_updated = _event(
        "evt_stale_updated",
        "customer.subscription.updated",
        {
            "id": "sub_live",
            "customer": "cus_test",
            "status": "active",
            "items": {
                "data": [
                    {"price": {"id": "price_pro"}, "current_period_end": 1798761600}
                ]
            },
        },
    )
    response = client.post(
        "/webhooks/stripe",
        content=stale_updated,
        headers={"stripe-signature": "test-signature"},
    )
    assert response.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org.plan == "free"
        assert org.subscription_status == "free"


def test_repeated_payment_failures_do_not_extend_grace(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    app.state.billing.subscriptions["sub_test"] = SubscriptionSnapshot(
        status="past_due",
        price_id="price_starter",
        current_period_end=datetime(2027, 1, 1, tzinfo=UTC),
        customer_id="cus_test",
    )

    def post_failure(event_id: str) -> None:
        response = client.post(
            "/webhooks/stripe",
            content=_event(
                event_id,
                "invoice.payment_failed",
                {"customer": "cus_test", "subscription": "sub_test"},
            ),
            headers={"stripe-signature": "test-signature"},
        )
        assert response.status_code == 200

    post_failure("evt_fail_1")
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org.grace_until is not None
        deadline = org.grace_until
    post_failure("evt_fail_2")
    post_failure("evt_fail_3")
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org.grace_until == deadline


def test_unknown_price_fails_closed(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    app.state.billing.subscription = SubscriptionSnapshot(
        status="active",
        price_id="price_unknown",
        current_period_end=datetime(2027, 1, 1, tzinfo=UTC),
        customer_id="cus_test",
    )
    response = client.post(
        "/webhooks/stripe",
        content=_event(
            "evt_unknown_price",
            "customer.subscription.updated",
            {"id": "sub_live", "customer": "cus_test", "status": "active"},
        ),
        headers={"stripe-signature": "test-signature"},
    )
    assert response.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org.plan == "none"


def test_invoice_event_reads_nested_parent_subscription(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """Newer Stripe API invoice payloads nest the subscription under parent."""
    sign_in(client)
    _activate(app, plan="pro")
    org_id = _org_id(app)
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        org.stripe_subscription_id = "sub_parent"
        org.grace_until = utcnow() + timedelta(days=2)
        db.commit()
    app.state.billing.subscriptions["sub_parent"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime(2027, 1, 1, tzinfo=UTC),
        customer_id="cus_test",
    )
    response = _post_event(
        client,
        _event(
            "evt_parent_paid",
            "invoice.paid",
            {
                "customer": "cus_test",
                "parent": {
                    "type": "subscription_details",
                    "subscription_details": {"subscription": "sub_parent"},
                },
            },
        ),
    )
    assert response.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert org.grace_until is None


def test_webhook_rejects_bad_signature(client: TestClient) -> None:
    response = client.post(
        "/webhooks/stripe",
        content=_event("evt_x", "invoice.paid", {"customer": "cus_test"}),
        headers={"stripe-signature": "wrong"},
    )
    assert response.status_code == 400


def _seed_request_day(
    app: Any,
    org_id: Any,
    day: Any,
    route: str = "/v1/analyze",
    success_2xx: int = 0,
    accepted_202: int = 0,
    invalid_input: int = 0,
    rate_limited: int = 0,
    quota_limited: int = 0,
    service_error_5xx: int = 0,
    other: int = 0,
) -> None:
    with app.state.db.session_factory() as db:
        db.add(
            ApiRequestDaily(
                org_id=org_id,
                day=day,
                route_template=route,
                success_2xx=success_2xx,
                accepted_202=accepted_202,
                invalid_input=invalid_input,
                rate_limited=rate_limited,
                quota_limited=quota_limited,
                service_error_5xx=service_error_5xx,
                other=other,
            )
        )
        db.commit()


def _seed_analysis_day(
    app: Any,
    org_id: Any,
    day: Any,
    completed: int = 0,
    partial: int = 0,
    failed: int = 0,
) -> None:
    with app.state.db.session_factory() as db:
        db.add(
            AnalysisOutcomeDaily(
                org_id=org_id,
                day=day,
                route_template="/v1/analyze",
                completed=completed,
                partial=partial,
                failed=failed,
            )
        )
        db.commit()


def test_dashboard_activity_shows_no_data_without_aggregates(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    dashboard = client.get("/dashboard").text
    assert 'id="activity-title">API activity</h2>' in dashboard
    assert "Last 7 days (UTC)" in dashboard
    assert "No data yet" in dashboard
    assert 'href="/docs">Read the API docs</a>' in dashboard
    assert 'class="activity-days"' not in dashboard
    assert "Accepted submissions" not in dashboard


def _assert_activity_health(dashboard: str) -> None:
    assert "Recorded requests" in dashboard
    assert "Successful responses (2xx)" in dashboard
    assert "<dt>Successful responses</dt>" in dashboard
    assert "<strong>61.1%</strong> 11 of 18" in dashboard
    assert "Service errors (5xx)" in dashboard
    assert "11.1%" in dashboard


def _assert_activity_outcomes(dashboard: str) -> None:
    assert 'class="activity-details activity-outcomes-details"' in dashboard
    assert re.search(r"Jobs finished</dt>\s*<dd [^>]+><strong>7</strong>", dashboard)
    assert dashboard.count('class="activity-days"') == 1
    assert 'aria-label="Job outcomes by day"' in dashboard
    for label, count in (("Completed", 5), ("Partial", 1), ("Failed", 1)):
        assert re.search(rf"<dt>{label}</dt>\s*<dd>{count}</dd>", dashboard)


def _assert_activity_breakdown(dashboard: str) -> None:
    breakdown = dashboard.split('<details class="activity-details">', 1)[1].split(
        "</details>", 1
    )[0]
    assert "<summary>Request breakdown</summary>" in breakdown
    for label, count in (
        ("Successful responses (2xx)", 11),
        ("Invalid input", 2),
        ("Rate-limit hits", 1),
        ("Quota-limit hits", 1),
        ("Service errors (5xx)", 2),
        ("Other responses", 1),
    ):
        assert re.search(
            rf"<dt>{re.escape(label)}</dt>\s*<dd><strong>{count}</strong>",
            breakdown,
        )
    assert "Successful responses include 3 accepted submissions (202)." in breakdown


def _assert_activity_footnote(dashboard: str, today: Any) -> None:
    assert "Earliest data:" in dashboard
    assert f'<time datetime="{today.isoformat()}">{today:%b %d, %Y}</time>' in dashboard
    assert "Activity counts failed and limited requests too" in dashboard
    assert "but not job polls or health checks." in dashboard


def test_dashboard_activity_shows_counts_percentages_and_labels(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(
        app,
        org_id,
        today,
        success_2xx=11,
        accepted_202=3,
        invalid_input=2,
        rate_limited=1,
        quota_limited=1,
        service_error_5xx=2,
        other=1,
    )
    _seed_analysis_day(app, org_id, today, completed=5, partial=1, failed=1)
    dashboard = client.get("/dashboard").text
    assert "No data yet" not in dashboard
    _assert_activity_health(dashboard)
    _assert_activity_outcomes(dashboard)
    _assert_activity_breakdown(dashboard)
    _assert_activity_footnote(dashboard, today)


def test_dashboard_activity_aggregates_days_and_routes_in_the_window(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(
        app, org_id, today - timedelta(days=6), route="/v1/analyze", success_2xx=4
    )
    _seed_request_day(
        app,
        org_id,
        today - timedelta(days=1),
        route="/v1/verify",
        success_2xx=6,
        service_error_5xx=2,
    )
    _seed_request_day(app, org_id, today - timedelta(days=8), success_2xx=100, other=7)
    _seed_analysis_day(app, org_id, today - timedelta(days=6), completed=1)
    _seed_analysis_day(app, org_id, today - timedelta(days=30), completed=99)
    dashboard = client.get("/dashboard").text
    assert "<strong>83.3%</strong> 10 of 12" in dashboard
    assert re.search(r"Jobs finished</dt>\s*<dd [^>]+><strong>1</strong>", dashboard)
    start = today - timedelta(days=30)
    assert f'<time datetime="{start.isoformat()}">{start:%b %d, %Y}</time>' in dashboard
    assert "Other responses" not in dashboard


def test_dashboard_activity_is_scoped_to_the_organization(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(app, org_id, today, success_2xx=5, accepted_202=2)
    _seed_analysis_day(app, org_id, today, completed=2)
    with app.state.db.session_factory() as db:
        other = Organization(name="Other Co")
        db.add(other)
        db.commit()
        other_id = other.id
    _seed_request_day(app, other_id, today, success_2xx=999999, accepted_202=999999)
    _seed_analysis_day(app, other_id, today, completed=999999)
    dashboard = client.get("/dashboard").text
    assert "<strong>100.0%</strong> 5 of 5" in dashboard
    assert re.search(r"Jobs finished</dt>\s*<dd [^>]+><strong>2</strong>", dashboard)
    assert "999,999" not in dashboard


def test_dashboard_activity_does_not_backfill_days_before_collection(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(app, org_id, today - timedelta(days=1), success_2xx=3)
    dashboard = client.get("/dashboard").text
    start = today - timedelta(days=1)
    assert f'<time datetime="{start.isoformat()}">{start:%b %d, %Y}</time>' in dashboard
    assert dashboard.count("activity-day--gap") == 5
    assert 'class="activity-day activity-day--today"' in dashboard
    assert "Dashes mark days before collection." in dashboard
    assert "No analyses finished in this period." in dashboard
    assert "No data yet" not in dashboard


@pytest.mark.parametrize("analysis_only", [False, True])
def test_dashboard_activity_omits_request_rates_without_requests_in_window(
    app: Any,
    client: TestClient,
    analysis_only: bool,
    sign_in: Callable[[TestClient], None],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(app, org_id, today - timedelta(days=8), success_2xx=42)
    if analysis_only:
        _seed_analysis_day(app, org_id, today, completed=1)
    dashboard = client.get("/dashboard").text
    assert "Successful responses (2xx)" not in dashboard
    assert "Request breakdown" not in dashboard
    if analysis_only:
        assert 'class="activity-days"' in dashboard
        assert 'title="1 completed"' in dashboard
    else:
        assert 'class="activity-days"' not in dashboard
        assert "No activity in the last 7 days" in dashboard


def test_dashboard_activity_shows_deltas_against_the_previous_window(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(app, org_id, today - timedelta(days=11), success_2xx=20)
    _seed_analysis_day(app, org_id, today - timedelta(days=11), completed=4)
    _seed_request_day(app, org_id, today, success_2xx=30, service_error_5xx=2)
    _seed_analysis_day(app, org_id, today, completed=8)
    dashboard = client.get("/dashboard").text
    assert "vs previous 7 days" in dashboard
    assert "Requests <b>+60.0%</b>" in dashboard
    assert "Jobs finished <b>+100.0%</b>" in dashboard
    assert 'class="delta-chip delta-chip--bad"' in dashboard
    assert "+6.2 pp" in dashboard


def test_dashboard_activity_hides_deltas_without_a_baseline(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    _seed_request_day(app, org_id, utcnow().date(), success_2xx=5)
    dashboard = client.get("/dashboard").text
    assert "vs previous 7 days" not in dashboard
    assert "delta-chip" not in dashboard


def test_dashboard_activity_shows_accepted_and_in_flight_separately(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(
        app, org_id, today - timedelta(days=30), success_2xx=5, accepted_202=5
    )
    _seed_request_day(app, org_id, today, success_2xx=10, accepted_202=10)
    _seed_analysis_day(app, org_id, today, completed=6, partial=1)
    dashboard = client.get("/dashboard").text
    assert "10 accepted submissions (202)" in dashboard
    assert "submissions accepted &rarr;" not in dashboard
    assert "8 in flight" in dashboard


def test_dashboard_activity_callouts_flag_limits_and_service_errors(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    _seed_request_day(
        app,
        org_id,
        utcnow().date(),
        success_2xx=10,
        service_error_5xx=3,
        rate_limited=2,
        quota_limited=1,
    )
    dashboard = client.get("/dashboard").text
    assert "Service errors elevated (18.8% of requests)" in dashboard
    assert "Rate-limit hits: 2. Space out requests." in dashboard
    assert 'Quota-limit hits: 1. See <a href="#usage-title">' in dashboard


def test_dashboard_activity_callouts_flag_doubled_error_rate(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(
        app, org_id, today - timedelta(days=11), success_2xx=200, service_error_5xx=1
    )
    _seed_request_day(app, org_id, today, success_2xx=99, service_error_5xx=1)
    dashboard = client.get("/dashboard").text
    assert "Service errors elevated" in dashboard


def test_dashboard_shows_actual_usage_without_projection(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    org_id = _org_id(app)
    today = utcnow().date()
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        for offset in range(3):
            db.add(
                UsageDaily(
                    org_id=key.org_id,
                    api_key_id=key.id,
                    day=today - timedelta(days=offset),
                    requests=100,
                )
            )
        db.commit()
    _seed_request_day(app, org_id, today, success_2xx=3)
    dashboard = client.get("/dashboard").text
    starter = limits_for("starter")
    assert starter is not None
    quota = starter.request_quota
    assert quota is not None
    assert (
        "Metered requests are the successful calls that count toward your quota"
        in dashboard
    )
    assert "On pace for" not in dashboard
    assert f"/ {quota:,} requests" in dashboard
    assert "Activity counts failed and limited requests too" in dashboard


def test_activity_schema_collects_no_request_detail() -> None:
    assert {column.name for column in ApiRequestDaily.__table__.columns} == {
        "org_id",
        "day",
        "route_template",
        "success_2xx",
        "accepted_202",
        "invalid_input",
        "rate_limited",
        "quota_limited",
        "service_error_5xx",
        "other",
    }
    assert {column.name for column in AnalysisOutcomeDaily.__table__.columns} == {
        "org_id",
        "day",
        "route_template",
        "completed",
        "partial",
        "failed",
    }


def _api_key_groups(app: Any) -> tuple[list[Any], list[Any]]:
    with app.state.db.session_factory() as db:
        keys = list(db.scalars(select(ApiKey)))
    permanent = [key for key in keys if key.expires_at is None]
    rotating = [key for key in keys if key.expires_at is not None]
    return permanent, rotating


def test_rotating_multiple_keys_allowed_at_plan_limit(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="pro")
    token = csrf_token(client)
    for index in range(5):
        created = client.post(
            "/dashboard/keys",
            data={"name": f"Key {index}", "csrf_token": token},
        )
        assert created.status_code == 200
    permanent, rotating = _api_key_groups(app)
    assert len(permanent) == 5 and len(rotating) == 0
    for key in permanent:
        rotated = client.post(
            f"/dashboard/keys/{key.id}/rotate", data={"csrf_token": token}
        )
        assert rotated.status_code == 200 and "Key rotated" in rotated.text
    permanent, rotating = _api_key_groups(app)
    assert len(permanent) == 5 and len(rotating) == 5
    for key, error in ((permanent[0], "keylimit"), (rotating[0], "inactive")):
        rejected = client.post(
            f"/dashboard/keys/{key.id}/rotate",
            data={"csrf_token": token},
            follow_redirects=False,
        )
        assert rejected.status_code == 303
        assert rejected.headers["location"] == (
            f"/dashboard?error={error}&at=keys#keys"
        )


@pytest.mark.parametrize(
    "secret",
    ["", "change-me", "changeme", "short-secret", " " * 40, "a" * 31 + " "],
)
def test_production_startup_rejects_weak_session_secrets(
    schema_file: Any, secret: str
) -> None:
    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        create_app(
            Settings(
                openapi_path=schema_file,
                environment="production",
                database_url="sqlite+pysqlite:///:memory:",
                session_secret=secret,
            )
        )


def test_production_startup_accepts_a_generated_session_secret(
    schema_file: Any,
) -> None:
    assert (
        create_app(
            Settings(
                openapi_path=schema_file,
                environment="production",
                database_url="sqlite+pysqlite:///:memory:",
                session_secret="a" * 64,
            )
        )
        is not None
    )


def _subscription_event(
    event_id: str,
    event_type: str,
    subscription_id: str,
    status: str,
    price_id: str = "price_starter",
) -> bytes:
    return _event(
        event_id,
        event_type,
        {
            "id": subscription_id,
            "customer": "cus_test",
            "status": status,
            "items": {
                "data": [{"price": {"id": price_id}, "current_period_end": 1798761600}]
            },
        },
    )


def _post_event(client: TestClient, payload: bytes) -> Any:
    return client.post(
        "/webhooks/stripe",
        content=payload,
        headers={"stripe-signature": "test-signature"},
    )


def _complete_checkout(
    client: TestClient, org_id: Any, subscription_id: str, event_id: str
) -> Any:
    return _post_event(
        client,
        _event(
            event_id,
            "checkout.session.completed",
            {
                "client_reference_id": str(org_id),
                "customer": "cus_test",
                "subscription": subscription_id,
            },
        ),
    )


def test_late_deleted_event_for_a_replaced_subscription_is_ignored(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """B1: a stale `deleted` must not downgrade a reactivated org."""
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    app.state.billing.subscriptions["sub_new"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )
    assert _complete_checkout(client, org_id, "sub_new", "evt_new").status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("pro", "active")
        assert org.stripe_subscription_id == "sub_new"

    stale = _post_event(
        client,
        _subscription_event(
            "evt_stale_deleted", "customer.subscription.deleted", "sub_old", "canceled"
        ),
    )
    assert stale.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("pro", "active")


def test_late_updated_event_for_a_replaced_subscription_is_ignored(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """B1: a stale `updated` must not overwrite the current plan."""
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    app.state.billing.subscriptions["sub_new"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )
    assert _complete_checkout(client, org_id, "sub_new", "evt_new").status_code == 200

    stale = _post_event(
        client,
        _subscription_event(
            "evt_stale_updated",
            "customer.subscription.updated",
            "sub_old",
            "active",
            price_id="price_starter",
        ),
    )
    assert stale.status_code == 200
    malformed = _post_event(
        client,
        _event(
            "evt_malformed_updated",
            "customer.subscription.updated",
            {"customer": "cus_test", "status": "canceled"},
        ),
    )
    assert malformed.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("pro", "active")
        assert org.stripe_subscription_id == "sub_new"


def test_deleted_event_for_the_current_subscription_still_downgrades(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """B1: the guard must not block events for the live subscription."""
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    assert _complete_checkout(client, org_id, "sub_live", "evt_live").status_code == 200
    deleted = _post_event(
        client,
        _subscription_event(
            "evt_deleted", "customer.subscription.deleted", "sub_live", "canceled"
        ),
    )
    assert deleted.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("free", "free")


def test_invoice_events_for_a_replaced_subscription_are_ignored(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """B1: grace state only follows invoices of the current subscription."""
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    assert _complete_checkout(client, org_id, "sub_new", "evt_new").status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        org.grace_until = utcnow() + timedelta(days=2)
        db.commit()

    stale_paid = _post_event(
        client,
        _event(
            "evt_stale_invoice",
            "invoice.paid",
            {"customer": "cus_test", "subscription": "sub_old"},
        ),
    )
    assert stale_paid.status_code == 200
    unrelated_paid = _post_event(
        client,
        _event("evt_unrelated_invoice", "invoice.paid", {"customer": "cus_test"}),
    )
    assert unrelated_paid.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert org.grace_until is not None

    current_paid = _post_event(
        client,
        _event(
            "evt_current_invoice",
            "invoice.paid",
            {"customer": "cus_test", "subscription": "sub_new"},
        ),
    )
    assert current_paid.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert org.grace_until is None


def test_stale_checkout_completion_cannot_replace_a_live_subscription(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """An old completed checkout must not overwrite a newer live subscription."""
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    app.state.billing.subscriptions["sub_new"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )
    assert _complete_checkout(client, org_id, "sub_new", "evt_new").status_code == 200
    app.state.billing.subscriptions["sub_old"] = SubscriptionSnapshot(
        status="canceled",
        price_id="price_starter",
        current_period_end=datetime.now(UTC) - timedelta(days=1),
        customer_id="cus_test",
    )

    stale = _complete_checkout(client, org_id, "sub_old", "evt_old_checkout")
    assert stale.status_code == 200
    assert app.state.billing.canceled_subscriptions == []
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("pro", "active")
        assert org.stripe_subscription_id == "sub_new"


@pytest.mark.parametrize("stale_status", ("active", "incomplete"))
def test_stale_checkout_completion_cancels_open_stale_subscription(
    app: Any,
    client: TestClient,
    stale_status: str,
    sign_in: Callable[[TestClient], None],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    app.state.billing.subscriptions["sub_new"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )
    assert _complete_checkout(client, org_id, "sub_new", "evt_new").status_code == 200
    app.state.billing.subscriptions["sub_old"] = SubscriptionSnapshot(
        status=stale_status,
        price_id="price_starter",
        current_period_end=datetime.now(UTC) - timedelta(days=1),
        customer_id="cus_other",
    )

    stale = _post_event(
        client,
        _event(
            "evt_stale_checkout",
            "checkout.session.completed",
            {
                "client_reference_id": str(org_id),
                "customer": "cus_other",
                "subscription": "sub_old",
            },
        ),
    )
    assert stale.status_code == 200
    assert app.state.billing.canceled_subscriptions == ["sub_old"]
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("pro", "active")
        assert org.stripe_subscription_id == "sub_new"
        assert org.stripe_customer_id == "cus_test"


def test_incomplete_stored_subscription_blocks_checkout_replacement(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        org.stripe_subscription_id = "sub_incomplete"
        db.commit()
    app.state.billing.subscriptions["sub_incomplete"] = SubscriptionSnapshot(
        status="incomplete",
        price_id="price_starter",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )
    app.state.billing.subscriptions["sub_new"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )

    assert (
        _complete_checkout(client, org_id, "sub_new", "evt_replace").status_code == 200
    )
    assert app.state.billing.canceled_subscriptions == ["sub_new"]
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("starter", "active")
        assert org.stripe_subscription_id == "sub_incomplete"


def test_incomplete_subscription_blocks_new_checkout(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="pro", status="incomplete")
    token = csrf_token(client)
    response = client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard?error=already"
    assert app.state.billing.checkout_args is None


def test_checkout_replaces_a_closed_stored_subscription(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """Re-purchasing after the stored subscription ended still adopts the new one."""
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        org.stripe_subscription_id = "sub_old"
        db.commit()
    app.state.billing.subscriptions["sub_old"] = SubscriptionSnapshot(
        status="canceled",
        price_id="price_starter",
        current_period_end=datetime.now(UTC) - timedelta(days=1),
        customer_id="cus_test",
    )
    app.state.billing.subscriptions["sub_new"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )

    assert _complete_checkout(client, org_id, "sub_new", "evt_new").status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("pro", "active")
        assert org.stripe_subscription_id == "sub_new"


def test_checkout_completion_without_usable_org_cancels_orphaned_subscription(
    app: Any, client: TestClient
) -> None:
    response = _post_event(
        client,
        _event(
            "evt_bad_org",
            "checkout.session.completed",
            {
                "customer": "cus_orphan",
                "subscription": "sub_orphan",
                "client_reference_id": "not-a-uuid",
            },
        ),
    )
    assert response.status_code == 200
    assert app.state.billing.canceled_subscriptions == ["sub_orphan"]


def test_paused_subscription_serves_free_floor_on_dashboard(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="pro")
    app.state.billing.subscriptions["sub_paused"] = SubscriptionSnapshot(
        status="paused",
        price_id="price_pro",
        current_period_end=datetime(2027, 1, 1, tzinfo=UTC),
        customer_id="cus_test",
    )
    assert (
        _post_event(
            client,
            _subscription_event(
                "evt_paused",
                "customer.subscription.updated",
                "sub_paused",
                "paused",
            ),
        ).status_code
        == 200
    )
    dashboard = client.get("/dashboard").text
    assert 'status status--warning">paused</span>' in dashboard
    assert "Your subscription is paused in Stripe" in dashboard
    assert "100 left" in dashboard
    assert "Manage billing" in dashboard
    assert "Cancel plan" in dashboard


def test_out_of_order_payment_failure_does_not_resurrect_unpaid_access(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """A delayed invoice failure must not re-grant paid access after unpaid."""
    sign_in(client)
    _activate(app, plan="pro")
    org_id = _org_id(app)
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        org.subscription_status = "unpaid"
        org.stripe_subscription_id = "sub_unpaid"
        org.grace_until = None
        db.commit()
    app.state.billing.subscriptions["sub_unpaid"] = SubscriptionSnapshot(
        status="unpaid",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )

    response = _post_event(
        client,
        _event(
            "evt_late_failure",
            "invoice.payment_failed",
            {"customer": "cus_test", "subscription": "sub_unpaid"},
        ),
    )
    assert response.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert org.plan == "pro"
        assert org.subscription_status == "unpaid"
        assert org.grace_until is None


def test_late_payment_failure_after_recovery_keeps_active_state(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """A stale invoice failure must not re-arm grace on a recovered subscription."""
    sign_in(client)
    _activate(app, plan="pro")
    org_id = _org_id(app)
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        org.stripe_subscription_id = "sub_live"
        org.grace_until = None
        db.commit()
    app.state.billing.subscriptions["sub_live"] = SubscriptionSnapshot(
        status="active",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )

    response = _post_event(
        client,
        _event(
            "evt_late_failure",
            "invoice.payment_failed",
            {"customer": "cus_test", "subscription": "sub_live"},
        ),
    )
    assert response.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("pro", "active")
        assert org.grace_until is None


def test_webhook_reactivation_of_the_same_plan_resets_the_budget(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    """B2: re-purchasing the same plan must open a fresh quota budget."""
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        org.cancel_at = utcnow() - timedelta(days=1)
        db.commit()
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        db.add(
            UsageDaily(
                org_id=key.org_id, api_key_id=key.id, day=utcnow().date(), requests=900
            )
        )
        db.commit()

    app.state.billing.subscriptions["sub_re"] = SubscriptionSnapshot(
        status="active",
        price_id="price_starter",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )
    assert (
        _complete_checkout(client, org_id, "sub_re", "evt_reactivate").status_code
        == 200
    )
    with app.state.db.session_factory() as db:
        org = db.get(Organization, org_id)
        assert org is not None
        assert (org.plan, org.subscription_status) == ("starter", "active")
        assert org.cancel_at is None
        # The usage metered at the Free floor is the new budget's base,
        # so it does not consume the reactivated Starter cycle.
        assert org.usage_base == 900


def test_local_reactivation_of_the_same_plan_resets_the_budget(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    """B2: the local checkout path must also reopen the budget."""
    app.state.billing = NullBilling()
    sign_in(client)
    token = csrf_token(client)
    client.post("/billing/checkout", data={"plan": "starter", "csrf_token": token})
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        old_change = org.plan_changed_at
        org.cancel_at = utcnow() - timedelta(days=1)
        db.commit()
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        db.add(
            UsageDaily(
                org_id=key.org_id, api_key_id=key.id, day=utcnow().date(), requests=120
            )
        )
        db.commit()

    checkout = client.post(
        "/billing/checkout",
        data={"plan": "starter", "csrf_token": token},
        follow_redirects=False,
    )
    assert checkout.headers["location"] == "/dashboard?checkout=local"
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.subscription_status) == ("starter", "active")
        assert org.cancel_at is None
        assert org.plan_changed_at != old_change
        assert org.usage_base == 120


def test_unpaid_subscription_shows_payment_recovery(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    """B4: unpaid keeps the paid plan, blocks checkout, offers recovery."""
    sign_in(client)
    _activate(app, plan="pro")
    app.state.billing.subscription = SubscriptionSnapshot(
        status="unpaid",
        price_id="price_pro",
        current_period_end=datetime.now(UTC) + timedelta(days=30),
        customer_id="cus_test",
    )
    updated = _post_event(
        client,
        _subscription_event(
            "evt_unpaid",
            "customer.subscription.updated",
            "sub_unpaid",
            "unpaid",
            price_id="price_pro",
        ),
    )
    assert updated.status_code == 200
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.subscription_status) == ("pro", "unpaid")

    dashboard = client.get("/dashboard").text
    assert 'status--warning">unpaid' in dashboard
    assert "update your payment method" in dashboard
    assert "Your keys use Free limits" in dashboard
    assert "Choose a plan" not in dashboard
    assert ">Manage billing</button>" in dashboard
    assert 'action="/billing/cancel"' in dashboard

    token = csrf_token(client)
    checkout = client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert checkout.headers["location"] == "/dashboard?error=already"


def test_delete_account_cancels_stripe_billing_first(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    """B3: deletion cancels live Stripe billing for the deleted org."""
    sign_in(client)
    _activate(app)
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        org.subscription_status = "free"
        db.commit()
    token = csrf_token(client)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/account-deleted"
    assert app.state.billing.canceled_customers == ["cus_test"]
    _assert_account_deleted(app)


def test_delete_account_unregisters_key_prefixes(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app)
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        prefix = key.prefix
        org = db.scalars(select(Organization)).one()
        org.subscription_status = "free"
        db.commit()
    redis_client = app.state.key_cache._client
    assert redis_client is not None
    assert redis_client.sismember("keyprefixes", prefix)

    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert not redis_client.sismember("keyprefixes", prefix)


def test_delete_account_is_blocked_when_stripe_cleanup_fails(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    """B3: a Stripe failure must not orphan a live subscription."""
    sign_in(client)
    _activate(app)
    app.state.billing.cleanup_error = BillingError("Stripe is unreachable")
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        org.subscription_status = "free"
        db.commit()
    token = csrf_token(client)
    response = client.post(
        "/dashboard/delete", data={"csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == (
        "/dashboard?error=delete-stripe&at=account#account"
    )
    with app.state.db.session_factory() as db:
        assert db.scalars(select(Organization)).first() is not None
    warning = client.get("/dashboard", params={"error": "delete-stripe"})
    assert "Stripe billing could not be canceled" in warning.text


def test_webhook_cancels_orphaned_checkout_subscription(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """B3: a completed checkout for a deleted org cancels the subscription."""
    sign_in(client)
    orphan_org = str(uuid.uuid4())
    response = _post_event(
        client,
        _event(
            "evt_orphan",
            "checkout.session.completed",
            {
                "client_reference_id": orphan_org,
                "customer": "cus_test",
                "subscription": "sub_orphan",
            },
        ),
    )
    assert response.status_code == 200
    assert app.state.billing.canceled_subscriptions == ["sub_orphan"]
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert (org.plan, org.subscription_status) == ("free", "free")


def test_orphan_cancellation_failure_is_retried_by_stripe(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    """B3: a failed orphan cancel must not be marked processed."""
    sign_in(client)
    payload = _event(
        "evt_orphan_retry",
        "checkout.session.completed",
        {
            "client_reference_id": str(uuid.uuid4()),
            "customer": "cus_test",
            "subscription": "sub_orphan_retry",
        },
    )
    app.state.billing.cancel_subscription_error = BillingError("Stripe is unreachable")
    failed = _post_event(client, payload)
    assert failed.status_code == 500
    assert app.state.billing.canceled_subscriptions == []
    with app.state.db.session_factory() as db:
        assert db.get(StripeEvent, "evt_orphan_retry") is None

    app.state.billing.cancel_subscription_error = None
    retried = _post_event(client, payload)
    assert retried.status_code == 200
    assert app.state.billing.canceled_subscriptions == ["sub_orphan_retry"]


def test_key_lifecycle_updates_the_known_prefix_set(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    redis_client = app.state.key_cache._client
    assert redis_client is not None
    created = client.post(
        "/dashboard/keys",
        data={"name": "Prod", "csrf_token": token},
        follow_redirects=False,
    )
    assert created.status_code == 303
    with app.state.db.session_factory() as db:
        old = db.scalars(select(ApiKey)).one()
        old_id, old_prefix = old.id, old.prefix
    assert redis_client.sismember("keyprefixes", old_prefix)

    rotated = client.post(
        f"/dashboard/keys/{old_id}/rotate",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert rotated.status_code == 303
    with app.state.db.session_factory() as db:
        new = db.scalars(select(ApiKey).where(ApiKey.id != old_id)).one()
        new_id, new_prefix = new.id, new.prefix
    assert redis_client.sismember("keyprefixes", old_prefix)
    assert redis_client.sismember("keyprefixes", new_prefix)

    revoked = client.post(
        f"/dashboard/keys/{new_id}/revoke",
        data={"csrf_token": token, "confirm": "revoke"},
        follow_redirects=False,
    )
    assert revoked.status_code == 303
    assert not redis_client.sismember("keyprefixes", new_prefix)
    assert redis_client.sismember("keyprefixes", old_prefix)


def test_webhook_rejects_oversized_unauthenticated_bodies(
    app: Any, client: TestClient
) -> None:
    """S1: no signature or account is needed to hit the body cap (413)."""
    from app.body_limit import MAX_REQUEST_BODY_BYTES

    response = client.post(
        "/webhooks/stripe",
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
        headers={"stripe-signature": "anything"},
    )
    assert response.status_code == 413


def test_webhook_normal_sized_events_still_reach_signature_checking(
    app: Any, client: TestClient
) -> None:
    """S1: the cap must not reject normal Stripe event bodies."""
    response = client.post(
        "/webhooks/stripe",
        content=b'{"id": "evt_1"}',
        headers={"stripe-signature": "not-the-test-signature"},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid Stripe event"}


def _assert_first_use_dashboard(dashboard: str) -> None:
    first = dashboard.index("Create your first API key")
    usage = dashboard.index('id="usage-title"')
    assert first < usage
    assert dashboard.count('action="/dashboard/keys"') == 1
    assert dashboard.count('id="keys"') == 1
    assert 'class="app-panel first-key-panel" id="keys"' in dashboard
    assert 'class="dashboard-nav"' in dashboard
    for anchor in (
        "#keys",
        "#usage-title",
        "#api-activity",
        "#current-plan",
        "#account",
    ):
        assert f'href="{anchor}"' in dashboard


def _assert_reveal_quickstart_text(page: str) -> None:
    assert "Save this key before leaving this page." in page
    assert "cannot be recovered" in page
    assert "Copy button not working?" in page
    assert "Try the public specimen" in page
    assert "REPLACE_WITH_YOUR_KEY" in page
    base = "${BLITZID_API_BASE:-https://api.blitzid.io}"
    assert f'export BLITZID_API_BASE="{base}"' in page
    assert 'target="_blank"' in page
    match = KEY_RE.search(page)
    assert match is not None
    assert page.count(match.group(0)) == 1


def _assert_actions_absent(page: str, actions: tuple[str, ...]) -> None:
    for action in actions:
        assert f'action="{action}"' not in page
    assert "Refresh status" in page


def _assert_quota_metrics(dashboard: str) -> None:
    assert "Current plan quota" in dashboard
    assert 'class="usage-split__month"' in dashboard
    assert "<strong>0</strong>" in dashboard
    assert "/ 12,500 requests" in dashboard


def _assert_quota_history(dashboard: str) -> None:
    assert "<strong>50</strong> requests" in dashboard
    assert 'title="50 metered requests"' in dashboard
    assert "On pace" not in dashboard


def _assert_quota_dates(dashboard: str, today: Any) -> None:
    assert "Budget window starts" in dashboard
    assert f'<time datetime="{today.isoformat()}">{today:%b %d, %Y}</time>' in dashboard
    reset = (today.replace(day=28) + timedelta(days=4)).replace(day=1)
    assert f'<time datetime="{reset.isoformat()}">{reset:%b %d, %Y}</time>' in dashboard


def _assert_quota_after_plan_change(dashboard: str, today: Any) -> None:
    _assert_quota_metrics(dashboard)
    _assert_quota_history(dashboard)
    _assert_quota_dates(dashboard, today)


def _assert_handoff_page(page: Any) -> None:
    assert page.status_code == 200
    assert "form-action 'self'" in page.headers["content-security-policy"]
    assert 'http-equiv="refresh"' in page.text
    assert "https://checkout.stripe.com/session" in page.text
    assert "https://evil.example" not in page.text


def test_first_key_flow_is_primary_and_reveal_keeps_quickstart(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _assert_first_use_dashboard(client.get("/dashboard").text)
    token = csrf_token(client)
    response = client.post(
        "/dashboard/keys",
        data={"name": "First key", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    shown = client.get(response.headers["location"])
    assert shown.status_code == 200
    _assert_reveal_quickstart_text(shown.text)


def _assert_paid_login_intent(page: str) -> None:
    assert "You selected <strong>Pro</strong>" in page
    assert 'href="/auth/login/google?plan=pro"' in page


def _assert_paid_confirmation(dashboard: str, app: Any) -> None:
    assert "Pro selected." in dashboard
    assert "No charge is made until you complete Stripe Checkout." in dashboard
    assert "Continue to Stripe Checkout for Pro" in dashboard
    assert app.state.billing.checkout_args is None


def test_paid_plan_intent_survives_oauth_and_waits_for_confirmation(
    app: Any, client: TestClient
) -> None:
    login_page = client.get("/login?plan=pro")
    assert login_page.status_code == 200
    _assert_paid_login_intent(login_page.text)
    start = client.get("/auth/login/google?plan=pro", follow_redirects=False)
    assert start.status_code == 303
    callback = client.get(
        "/auth/callback/google?code=x&state=y", follow_redirects=False
    )
    assert callback.status_code == 303
    assert callback.headers["location"] == "/dashboard?plans=1&plan=pro#plan-options"
    _assert_paid_confirmation(client.get(callback.headers["location"]).text, app)
    signed_in = client.get("/login?plan=scale", follow_redirects=False)
    assert signed_in.headers["location"] == "/dashboard?plans=1&plan=scale#plan-options"


def test_current_paid_plan_does_not_prompt_another_purchase(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="pro")
    page = client.get("/dashboard?plans=1&plan=pro").text
    assert "Pro selected." not in page
    assert "Switch to Pro" not in page
    assert "Switch to Starter" in page


def test_quota_display_after_plan_change_keeps_month_history(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="pro")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    today = utcnow().date()
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        key = db.scalars(select(ApiKey)).one()
        org.plan_changed_at = utcnow()
        org.usage_base = 50
        db.add(
            UsageDaily(
                org_id=org.id,
                api_key_id=key.id,
                day=today,
                requests=50,
            )
        )
        db.commit()
    _assert_quota_after_plan_change(client.get("/dashboard").text, today)


def test_expired_plan_counts_usage_on_the_cancellation_day(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    """Free-floor usage on the expiry date must count toward the Free quota."""
    sign_in(client)
    _activate(app, plan="pro")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    today = utcnow().date()
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        key = db.scalars(select(ApiKey)).one()
        org.cancel_at = utcnow() - timedelta(minutes=1)
        org.plan_changed_at = utcnow() - timedelta(days=10)
        org.usage_base = 0
        db.add(
            UsageDaily(
                org_id=org.id,
                api_key_id=key.id,
                day=today,
                requests=40,
            )
        )
        db.commit()
    dashboard = client.get("/dashboard").text
    assert "60 left" in dashboard


def test_grace_deadline_and_free_fallback_copy(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, status="past_due")
    deadline = (utcnow() + timedelta(hours=36)).replace(microsecond=0)
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.grace_until = deadline
        db.commit()
    dashboard = client.get("/dashboard").text
    assert "Update your payment method by" in dashboard
    assert deadline.strftime("%b %d at %H:%M UTC") in dashboard
    assert "Manage billing" in dashboard

    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.grace_until = utcnow() - timedelta(minutes=1)
        db.commit()
    expired = client.get("/dashboard").text
    assert "API keys are suspended." in expired
    assert "Update payment to restore access" in expired


def test_terms_version_is_presented_and_prior_acceptance_not_overwritten(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    login_page = client.get("/login")
    assert (
        'By continuing, you agree to the <a href="/terms">Terms</a> and '
        '<a href="/privacy">Privacy Notice</a>.'
    ) in login_page.text
    assert "last updated" not in login_page.text
    terms_page = client.get("/terms")
    assert f"Version {auth.TERMS_VERSION}" in terms_page.text
    assert auth.TERMS_UPDATED in terms_page.text

    sign_in(client)
    accepted_at, version = _user_terms(app)
    assert accepted_at is not None and version == auth.TERMS_VERSION

    with app.state.db.session_factory() as db:
        user = db.scalars(select(User)).one()
        user.terms_version = "2025-01-01"
        db.commit()
    client.get("/auth/login/google", follow_redirects=False)
    client.get("/auth/callback/google?code=x&state=y", follow_redirects=False)
    assert _user_terms(app) == (accepted_at, "2025-01-01")


def test_billing_handoff_rejects_external_urls_and_is_single_use(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.stripe_customer_id = "cus_test"
        org.plan = "none"
        db.commit()
    token = csrf_token(client)
    app.state.billing.open_checkout_url = "https://evil.example/steal"
    rejected = client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert rejected.status_code == 303
    assert rejected.headers["location"] == "/dashboard?error=redirect"

    app.state.billing.open_checkout_url = None
    started = client.post(
        "/billing/checkout",
        data={"plan": "pro", "csrf_token": token},
        follow_redirects=False,
    )
    assert started.status_code == 303
    handoff_path = started.headers["location"]
    _assert_handoff_page(client.get(handoff_path))
    replay = client.get(handoff_path, follow_redirects=False)
    assert replay.status_code == 303
    assert replay.headers["location"] == "/dashboard?error=redirect"


_BILLING_ACTIONS = ("/billing/change-plan", "/billing/checkout", "/billing/cancel")


def test_billing_return_pending_states_hide_duplicate_actions(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    pending = client.get(
        "/dashboard", params={"billing": "plan-syncing", "target": "pro"}
    ).text
    assert "Stripe has not reported Pro as active yet." in pending
    assert "Change plan" not in pending
    assert "Upgrade plan" not in pending
    _assert_actions_absent(pending, _BILLING_ACTIONS)

    cancellation = client.get("/dashboard", params={"billing": "cancellation"}).text
    assert "Stripe is syncing your cancellation." in cancellation
    _assert_actions_absent(cancellation, ("/billing/cancel",))

    portal = client.get("/dashboard", params={"billing": "portal"}).text
    assert "Returned from Stripe." in portal
    assert 'action="/billing/cancel"' in portal


def test_billing_return_confirmed_and_scheduled_states(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.plan = "pro"
        org.plan_changed_at = utcnow()
        db.commit()
    confirmed = client.get(
        "/dashboard", params={"billing": "plan-syncing", "target": "pro"}
    ).text
    assert "Stripe confirmed your plan is now Pro." in confirmed

    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.cancel_at = utcnow() + timedelta(days=5)
        db.commit()
    scheduled = client.get("/dashboard", params={"billing": "cancellation"}).text
    assert "Stripe confirmed your cancellation." in scheduled
    assert ">Ending</span>" in scheduled
    assert "Your keys will continue at Free limits." in scheduled
    assert 'action="/billing/cancel"' not in scheduled
    assert "Change plan" not in scheduled
    assert "Upgrade plan" not in scheduled
