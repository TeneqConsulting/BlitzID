"""Stripe SDK adapter for checkout, portal, and subscription operations."""

from __future__ import annotations

import json
from typing import Any, cast

import stripe

from app.billing import (
    ACTIVE_SUBSCRIPTION_STATUSES,
    CHECKOUT_BLOCKING_STATUSES,
    CLOSED_SUBSCRIPTION_STATUSES,
    BillingError,
    BillingEvent,
    BillingUnavailable,
    SubscriptionSnapshot,
    plan_for_price,
    price_for_plan,
    snapshot_from_object,
    stripe_configuration_problems,
)
from app.config import Settings


class StripeBilling:
    """Thin Stripe SDK adapter."""

    def __init__(self, settings: Settings) -> None:
        if not settings.stripe_secret_key.strip():
            raise BillingUnavailable("STRIPE_SECRET_KEY is not set")
        problems = stripe_configuration_problems(settings)
        if problems:
            raise BillingUnavailable(
                "Stripe billing configuration is incomplete: " + ", ".join(problems)
            )
        stripe.api_key = settings.stripe_secret_key
        self._settings = settings

    def ensure_customer(self, org_id: str, email: str, name: str | None) -> str:
        params: dict[str, Any] = {
            "email": email,
            "metadata": {"org_id": org_id},
        }
        if name:
            params["name"] = name
        customer = stripe.Customer.create(**params)
        return str(customer["id"])

    def create_checkout(
        self,
        customer_id: str,
        plan: str,
        org_id: str,
        success_url: str,
        cancel_url: str,
    ) -> str:
        session = stripe.checkout.Session.create(
            mode="subscription",
            customer=customer_id,
            client_reference_id=org_id,
            line_items=[{"price": price_for_plan(plan, self._settings), "quantity": 1}],
            success_url=success_url,
            cancel_url=cancel_url,
            allow_promotion_codes=False,
            automatic_tax={"enabled": True},
            billing_address_collection="required",
            name_collection={"business": {"enabled": True, "optional": True}},
            tax_id_collection={"enabled": True},
            customer_update={"address": "auto", "name": "auto"},
            metadata={"org_id": org_id, "plan": plan},
            subscription_data={"metadata": {"org_id": org_id, "plan": plan}},
        )
        url = session.to_dict().get("url")
        if not url:
            raise BillingError("Stripe returned no checkout URL")
        return str(url)

    def create_portal(self, customer_id: str, return_url: str) -> str:
        session = stripe.billing_portal.Session.create(
            customer=customer_id, return_url=return_url
        )
        return str(session["url"])

    @staticmethod
    def _open_subscription(customer_id: str) -> stripe.Subscription:
        # Never guess which subscription to change if the customer has more
        # than one open subscription. Closed leftovers (abandoned checkouts,
        # finished subscriptions) do not count: Stripe's default list omits
        # only canceled ones.
        subscriptions = stripe.Subscription.list(customer=customer_id, limit=100)
        open_subscriptions = [
            item
            for item in subscriptions.data
            if item["status"] not in CLOSED_SUBSCRIPTION_STATUSES
        ]
        if subscriptions.has_more or len(open_subscriptions) != 1:
            raise BillingError("Expected one open Stripe subscription")
        return open_subscriptions[0]

    def create_cancellation(self, customer_id: str, return_url: str) -> str:
        subscription = self._open_subscription(customer_id)
        if subscription["status"] not in CHECKOUT_BLOCKING_STATUSES:
            raise BillingError("No cancellable Stripe subscription")
        session = stripe.billing_portal.Session.create(
            customer=customer_id,
            return_url=return_url,
            flow_data={
                "type": "subscription_cancel",
                "subscription_cancel": {"subscription": subscription["id"]},
                "after_completion": {
                    "type": "redirect",
                    "redirect": {"return_url": f"{return_url}?billing=cancellation"},
                },
            },
        )
        return str(session["url"])

    def create_plan_change(
        self, customer_id: str, current_plan: str, plan: str, return_url: str
    ) -> str:
        """Send the customer to Stripe to confirm an update, not a new checkout."""
        current_price = price_for_plan(current_plan, self._settings)
        target_price = price_for_plan(plan, self._settings)
        if current_price == target_price:
            raise BillingError("The current and target Stripe prices match")

        subscription = self._open_subscription(customer_id)
        if (
            subscription["cancel_at"] is not None
            or subscription["cancel_at_period_end"]
        ):
            raise BillingError("Subscription is scheduled to end")
        items = subscription["items"]
        if (
            subscription["status"] not in ACTIVE_SUBSCRIPTION_STATUSES
            or items["has_more"]
            or len(items["data"]) != 1
        ):
            raise BillingError("The Stripe subscription doesn't match the current plan")
        current_subscription_price = str(items["data"][0]["price"]["id"])
        if plan_for_price(current_subscription_price, self._settings) != current_plan:
            raise BillingError("The Stripe subscription doesn't match the current plan")

        session = stripe.billing_portal.Session.create(
            customer=customer_id,
            return_url=return_url,
            flow_data={
                "type": "subscription_update_confirm",
                "subscription_update_confirm": {
                    "subscription": subscription["id"],
                    "items": [{"id": items["data"][0]["id"], "price": target_price}],
                },
                "after_completion": {
                    "type": "redirect",
                    "redirect": {
                        "return_url": f"{return_url}?billing=plan-syncing&target={plan}"
                    },
                },
            },
        )
        return str(session["url"])

    def parse_event(self, payload: bytes, signature: str) -> BillingEvent:
        if not self._settings.stripe_webhook_secret:
            raise BillingUnavailable("STRIPE_WEBHOOK_SECRET is not set")
        stripe.Webhook.construct_event(
            payload, signature, self._settings.stripe_webhook_secret
        )
        data = json.loads(payload.decode("utf-8"))
        return BillingEvent(
            id=str(data["id"]),
            type=str(data["type"]),
            object=dict(data["data"]["object"]),
        )

    def fetch_subscription(self, subscription_id: str) -> SubscriptionSnapshot | None:
        subscription = stripe.Subscription.retrieve(subscription_id)
        return snapshot_from_object(subscription.to_dict())

    def cancel_subscription(self, subscription_id: str) -> None:
        """Cancel one subscription immediately (orphaned checkouts)."""
        stripe.Subscription(subscription_id).delete()

    def cancel_customer_billing(self, customer_id: str) -> None:
        """Cancel live subscriptions and open checkouts before deletion.

        Account deletion removes every local row that identifies the
        Stripe customer, so nothing may remain billable there: live
        subscriptions (including ``past_due``/``unpaid``) are canceled
        immediately, not at period end, and open Checkout sessions are
        expired.
        """
        for subscription in stripe.Subscription.list(
            customer=customer_id, limit=100
        ).auto_paging_iter():
            if cast(Any, subscription)["status"] not in CLOSED_SUBSCRIPTION_STATUSES:
                stripe.Subscription(str(cast(Any, subscription)["id"])).delete()
        for session in stripe.checkout.Session.list(
            customer=customer_id, status="open", limit=100
        ).auto_paging_iter():
            stripe.checkout.Session(str(cast(Any, session)["id"])).expire()

    def _expire_checkout(self, session_id: str) -> None:
        """Expire an abandoned open Checkout session."""
        stripe.checkout.Session(session_id).expire()

    def find_open_checkout(
        self, customer_id: str, org_id: str, plan: str
    ) -> str | None:
        sessions = stripe.checkout.Session.list(
            customer=customer_id, status="open", limit=10
        )
        for session in sessions.data:
            data = session.to_dict()
            if data.get("client_reference_id") != org_id:
                continue
            if (data.get("metadata") or {}).get("plan") == plan:
                url = data.get("url")
                if url:
                    return str(url)
            session_id = data.get("id")
            if session_id:
                self._expire_checkout(str(session_id))
        if sessions.has_more:
            raise BillingError("Another checkout is already open")
        return None

    def has_live_subscription(self, customer_id: str) -> bool:
        subscriptions = stripe.Subscription.list(customer=customer_id, limit=100)
        if subscriptions.has_more:
            return True
        return any(
            item["status"] not in CLOSED_SUBSCRIPTION_STATUSES
            for item in subscriptions.data
        )
