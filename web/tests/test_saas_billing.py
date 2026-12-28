"""Billing, checkout, and plan-switch tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import stripe
from fastapi.testclient import TestClient
from saas_support import (
    _activate,
    _assert_cancellation_confirmation,
    _assert_keys_over_limit,
    _assert_plan_switched_in_db,
    _assert_preview_canceled,
    _assert_switched_plan,
    _handoff_destination,
    app,
)
from sqlalchemy import select

from app.billing import (
    BillingError,
    NullBilling,
)
from app.billing_stripe import StripeBilling
from app.models import (
    Organization,
    utcnow,
)

__all__ = ["app"]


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
