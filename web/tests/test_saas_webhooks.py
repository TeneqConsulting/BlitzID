"""Stripe webhook and activity-seeding tests."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from saas_support import (
    _activate,
    _assert_deleted_subscription_dashboard,
    _assert_expired_plan,
    _assert_scheduled_ending,
    _event,
    _handoff_destination,
    _notify_subscription,
    _org_id,
    _post_event,
    app,
)
from sqlalchemy import func, select

from app.billing import (
    SubscriptionSnapshot,
)
from app.models import (
    Organization,
    StripeEvent,
    utcnow,
)

__all__ = ["app"]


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
    end = (utcnow() + timedelta(days=7)).replace(microsecond=0)
    subscription = _event(
        "evt_2",
        "customer.subscription.updated",
        {
            "customer": "cus_test",
            "status": "active",
            "items": {
                "data": [
                    {
                        "price": {"id": "price_pro"},
                        "current_period_end": end.timestamp(),
                    }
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
    assert f'datetime="{end.date().isoformat()}"' in dashboard

    app.state.billing.subscriptions["sub_test"] = SubscriptionSnapshot(
        status="past_due",
        price_id="price_pro",
        current_period_end=end,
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
        current_period_end=end,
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
