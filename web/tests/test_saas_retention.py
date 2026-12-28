"""Recovery, cancellation, and deletion-retention tests."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi.testclient import TestClient
from saas_support import (
    _activate,
    _assert_account_deleted,
    _event,
    _post_event,
    _subscription_event,
    app,
)
from sqlalchemy import select

from app.billing import (
    BillingError,
    NullBilling,
    SubscriptionSnapshot,
)
from app.models import (
    ApiKey,
    Organization,
    StripeEvent,
    UsageDaily,
    utcnow,
)

__all__ = ["app"]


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
