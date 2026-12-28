"""Subscription event and idempotency tests."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from saas_support import (
    _activate,
    _complete_checkout,
    _event,
    _org_id,
    _post_event,
    _subscription_event,
    app,
)
from sqlalchemy import select

from app.billing import (
    SubscriptionSnapshot,
)
from app.models import (
    ApiKey,
    Organization,
    UsageDaily,
    utcnow,
)

__all__ = ["app"]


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
