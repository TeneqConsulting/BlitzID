"""Free-plan fallback for unusable Stripe subscription snapshots."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.billing import SubscriptionSnapshot, apply_subscription
from app.config import Settings
from app.models import Organization

_UNUSABLE = ("canceled", "incomplete", "incomplete_expired", "unpaid")

_SETTINGS = Settings(stripe_price_starter="price_starter", stripe_price_pro="price_pro")


def _snapshot(status: str, price_id: str | None) -> SubscriptionSnapshot:
    return SubscriptionSnapshot(
        status=status,
        price_id=price_id,
        current_period_end=datetime(2027, 2, 1, tzinfo=UTC),
        customer_id="cus_test",
    )


@pytest.mark.parametrize("status", _UNUSABLE)
def test_unusable_subscription_returns_self_serve_orgs_to_free(status: str) -> None:
    org = Organization(name="Acme", plan="pro", subscription_status="active")
    apply_subscription(org, _snapshot(status, "price_pro"), _SETTINGS)
    assert (org.plan, org.subscription_status) == ("free", "free")
    assert org.cancel_at is None
    assert org.grace_until is None
    assert org.current_period_end is None


@pytest.mark.parametrize("status", _UNUSABLE)
def test_unusable_subscription_keeps_enterprise_plans(status: str) -> None:
    org = Organization(name="Acme", plan="enterprise", subscription_status="active")
    apply_subscription(org, _snapshot(status, "price_custom"), _SETTINGS)
    assert org.plan == "enterprise"
    assert org.subscription_status == status


@pytest.mark.parametrize("status", ("active", "trialing", "past_due"))
def test_usable_subscription_still_maps_the_price_to_a_plan(status: str) -> None:
    org = Organization(name="Acme", plan="free", subscription_status="free")
    apply_subscription(org, _snapshot(status, "price_starter"), _SETTINGS)
    assert (org.plan, org.subscription_status) == ("starter", status)
