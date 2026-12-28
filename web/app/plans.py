"""Hosted plan catalog and dashboard-side limits.

The API enforces quotas and rate limits from its entitlement module;
both limits are mirrored here for the dashboard, and contract tests fail
when the two drift. ``max_keys`` is dashboard-only.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Plan granted to every new organization; it is not sold through Stripe.
FREE_PLAN = "free"


@dataclass(frozen=True)
class Plan:
    """Published pricing and limits for a hosted plan.

    ``None`` means custom pricing or unlimited usage for Enterprise.
    """

    monthly_price_usd: int | None
    request_quota: int | None
    max_keys: int | None
    requests_per_minute: int | None


PLANS: dict[str, Plan] = {
    FREE_PLAN: Plan(
        monthly_price_usd=0, request_quota=100, max_keys=1, requests_per_minute=10
    ),
    "playground": Plan(
        monthly_price_usd=None,
        request_quota=2_000,
        max_keys=None,
        requests_per_minute=300,
    ),
    "starter": Plan(
        monthly_price_usd=20, request_quota=2_500, max_keys=1, requests_per_minute=60
    ),
    "pro": Plan(
        monthly_price_usd=80, request_quota=12_500, max_keys=5, requests_per_minute=300
    ),
    "scale": Plan(
        monthly_price_usd=300,
        request_quota=50_000,
        max_keys=10,
        requests_per_minute=600,
    ),
    "enterprise": Plan(
        monthly_price_usd=None,
        request_quota=None,
        max_keys=None,
        requests_per_minute=None,
    ),
}

#: Plans sold through Stripe Checkout and the Customer Portal.
SELF_SERVE_PLANS = {
    name: plan
    for name, plan in PLANS.items()
    if name != FREE_PLAN and plan.monthly_price_usd is not None
}

#: Plans shown on the public pricing section, free tier included.
PUBLIC_PLANS = {
    name: plan for name, plan in PLANS.items() if plan.monthly_price_usd is not None
}


def limits_for(plan: str | None) -> Plan | None:
    """Return the limits for a plan name, or None when not subscribed."""
    return PLANS.get(plan or "")
