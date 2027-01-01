"""First-key, quota, terms, and billing-handoff flow tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from typing import Any

from fastapi.testclient import TestClient
from saas_support import (
    _activate,
    _assert_actions_absent,
    _assert_first_use_dashboard,
    _assert_handoff_page,
    _assert_paid_confirmation,
    _assert_paid_login_intent,
    _assert_quota_after_plan_change,
    _assert_reveal_quickstart_text,
    _user_terms,
    app,
)
from sqlalchemy import select

from app import auth
from app.main import create_app
from app.models import (
    ApiKey,
    Organization,
    UsageDaily,
    User,
    utcnow,
)

__all__ = ["app"]


_BILLING_ACTIONS = ("/billing/change-plan", "/billing/checkout", "/billing/cancel")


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


_LOCAL_API_URL = "http://127.0.0.1:17800"


def _local_api_app(app: Any) -> Any:
    local = create_app(replace(app.state.settings, api_public_url=_LOCAL_API_URL))
    local.state.oauth_providers = app.state.oauth_providers
    local.state.billing = app.state.billing
    local.state.key_cache = app.state.key_cache
    return local


def test_reveal_quickstart_uses_the_configured_api_url(
    app: Any,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    client = TestClient(_local_api_app(app))
    sign_in(client)
    created = client.post(
        "/dashboard/keys",
        data={"name": "Local", "csrf_token": csrf_token(client)},
        follow_redirects=False,
    )
    shown = client.get(created.headers["location"])
    assert shown.status_code == 200
    _assert_reveal_quickstart_text(shown.text, api_base_url=_LOCAL_API_URL)
    assert "api.blitzid.io" not in shown.text


def test_landing_quickstart_uses_the_configured_api_url(app: Any) -> None:
    landing = TestClient(_local_api_app(app)).get("/")
    assert landing.status_code == 200
    for snippet in (
        f"BLITZID_API_BASE:-{_LOCAL_API_URL}}}",
        f'os.environ.get("BLITZID_API_BASE", "{_LOCAL_API_URL}")',
        f'process.env.BLITZID_API_BASE ?? "{_LOCAL_API_URL}"',
    ):
        assert snippet in landing.text
    assert "api.blitzid.io" not in landing.text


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
