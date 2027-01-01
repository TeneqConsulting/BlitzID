"""Shared app, session, and seeding helpers for hosted web tests."""

from __future__ import annotations

import html
import json
import re
from dataclasses import replace
from datetime import timedelta
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient
from saas_fakes import FakeBilling
from sqlalchemy import func, select

from app import auth
from app.cache import KeyCache
from app.config import Settings
from app.main import create_app
from app.models import (
    AnalysisOutcomeDaily,
    ApiKey,
    ApiRequestDaily,
    Identity,
    Membership,
    Organization,
    User,
    utcnow,
)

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


def _assert_free_plan_compare(text: str) -> None:
    assert "<strong>Free</strong>" in text
    assert "Upgrade plan" in text
    assert "Change plan" not in text
    assert "Upgrade to Starter" not in text


def _assert_paid_compare(text: str) -> None:
    assert "Upgrade to Starter" in text
    assert "Upgrade to Pro" in text


def _assert_dashboard_plan(dashboard: str, plan: str, keys: str) -> None:
    assert "blz_live_" in dashboard
    assert "Suspended" not in dashboard
    assert f"<strong>{plan}</strong>" in dashboard
    assert keys in dashboard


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


def _other_key_id(app: Any, old_id: Any) -> Any:
    with app.state.db.session_factory() as db:
        keys = list(db.scalars(select(ApiKey)))
    return next(k.id for k in keys if k.id != old_id)


def _assert_export_org_fields(org: Any) -> None:
    assert org["plan"] == "starter"
    # Every stored billing field is exported.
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


def _assert_account_deleted(app: Any) -> None:
    with app.state.db.session_factory() as db:
        models = (User, Identity, Membership, Organization)
        assert all(db.scalars(select(model)).first() is None for model in models)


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


def _api_key_groups(app: Any) -> tuple[list[Any], list[Any]]:
    with app.state.db.session_factory() as db:
        keys = list(db.scalars(select(ApiKey)))
    permanent = [key for key in keys if key.expires_at is None]
    rotating = [key for key in keys if key.expires_at is not None]
    return permanent, rotating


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


def _assert_reveal_quickstart_text(
    page: str, api_base_url: str = "https://api.blitzid.io"
) -> None:
    assert "Save this key before leaving this page." in page
    assert "cannot be recovered" in page
    assert "Copy button not working?" in page
    assert "Try the sample ID" in page
    assert "REPLACE_WITH_YOUR_KEY" in page
    base = f"${{BLITZID_API_BASE:-{api_base_url}}}"
    assert f'export BLITZID_API_BASE="{base}"' in page
    assert 'target="_blank"' in page
    assert "opens in a new tab" not in page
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


def _assert_paid_login_intent(page: str) -> None:
    assert "You selected <strong>Pro</strong>" in page
    assert 'href="/auth/login/google?plan=pro"' in page


def _assert_paid_confirmation(dashboard: str, app: Any) -> None:
    assert "Pro selected." in dashboard
    assert "No charge is made until you complete Stripe Checkout." in dashboard
    assert "Continue to Stripe Checkout for Pro" in dashboard
    assert app.state.billing.checkout_args is None
