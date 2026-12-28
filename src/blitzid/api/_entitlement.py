"""Pure entitlement rules for plans, subscriptions, and quota budgets.

The dashboard mirrors these rules and shows the same limits the API
enforces; contract tests fail when the two implementations drift (the
web app stays dependency-light, so it keeps its own copy of these
dependency-free predicates instead of importing this package).

The functions are pure: they take a key/organization record mapping and
a reference instant and never touch Postgres, Redis, or the clock.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

#: Monthly request quota and per-minute rate limit per plan (``None`` =
#: unlimited).
PLAN_LIMITS: dict[str, tuple[int | None, int | None]] = {
    "free": (100, 10),
    "playground": (2_000, 300),
    "starter": (2_500, 60),
    "pro": (12_500, 300),
    "scale": (50_000, 600),
    "enterprise": (None, None),
}

#: Slack for renewal events still in flight: Stripe delivers the updated
#: subscription around the period boundary, so access must not drop
#: while that event is on its way.
RENEWAL_BUFFER = timedelta(hours=1)

#: Statuses where the subscription grants no paid access: ended, unpaid,
#: paused, or still waiting for a first payment to settle.
UNUSABLE_STATUSES = frozenset(
    {"canceled", "incomplete", "incomplete_expired", "unpaid", "paused"}
)


def as_utc(value: Any) -> datetime | None:
    """Coerce a record value into an aware UTC datetime, or None."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def subscription_over(status: Any, cancel_at: datetime | None, now: datetime) -> bool:
    """Whether no usable paid subscription remains."""
    return (cancel_at is not None and cancel_at <= now) or status in UNUSABLE_STATUSES


def effective_plan(record: dict[str, Any], now: datetime) -> str:
    """Plan to serve right now; Free once a self-serve subscription is over."""
    plan = record.get("plan")
    if plan not in PLAN_LIMITS:
        return "none"
    if plan in {"free", "playground", "enterprise"}:
        return str(plan)
    cancel_at = as_utc(record.get("cancel_at"))
    if subscription_over(record.get("subscription_status"), cancel_at, now):
        return "free"
    return str(plan)


def paid_entitled(record: dict[str, Any], now: datetime) -> bool:
    """Whether a live paid subscription grants access at ``now``."""
    cancel_at = as_utc(record.get("cancel_at"))
    if cancel_at is not None and cancel_at <= now:
        return False
    status = record.get("subscription_status")
    if status not in {"active", "trialing"}:
        grace = as_utc(record.get("grace_until"))
        return status == "past_due" and grace is not None and grace > now
    period_end = as_utc(record.get("current_period_end"))
    if period_end is None:
        return True
    return now <= period_end + RENEWAL_BUFFER


def entitled(record: dict[str, Any], now: datetime) -> bool:
    """Whether the key's organization may use the API at ``now``."""
    plan = effective_plan(record, now)
    if plan == "none":
        return False
    if plan in {"free", "playground"}:
        return True
    return paid_entitled(record, now)


def budget_anchor(record: dict[str, Any], now: datetime) -> datetime | None:
    """Instant the current quota budget began, if one is recorded."""
    changed = as_utc(record.get("plan_changed_at"))
    cancel_at = as_utc(record.get("cancel_at"))
    if (
        cancel_at is not None
        and cancel_at <= now
        and (changed is None or cancel_at > changed)
    ):
        return cancel_at
    return changed


def budget_since(record: dict[str, Any], now: datetime) -> date:
    """First day counted against the current plan's monthly quota.

    Metered usage before the plan change (or before the paid period's
    end, at the free floor) belonged to the previous plan.
    """
    anchor = budget_anchor(record, now)
    return anchor.date() if anchor is not None else date.min


def budget_used(
    month_total: int,
    after_window: int,
    usage_base: int,
    plan_changed_at: datetime | None,
    window_start: date,
    now: datetime,
) -> int:
    """Requests counted against the current plan's quota.

    Args:
        month_total: Month-to-date requests for the organization.
        after_window: Requests since the current plan window started.
        usage_base: Metered usage carried over from the previous plan.
        plan_changed_at: When the current plan took effect, if recorded.
        window_start: First day of the current quota window.
        now: Reference instant for the current month.
    """
    if plan_changed_at is not None and window_start == plan_changed_at.date():
        if (plan_changed_at.year, plan_changed_at.month) == (now.year, now.month):
            return max(month_total - usage_base, 0)
        return month_total
    return after_window
