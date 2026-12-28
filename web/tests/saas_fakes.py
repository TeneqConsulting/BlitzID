"""Shared OAuth, billing, and key-cache fakes for hosted web tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from fastapi.responses import RedirectResponse

from app import auth
from app.billing import (
    BillingEvent,
    SubscriptionSnapshot,
)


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
        return self.has_live_subscription_value
