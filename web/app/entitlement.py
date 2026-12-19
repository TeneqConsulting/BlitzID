"""Pure entitlement rules mirrored by the API's cached-key check.

The web dashboard and the API enforce the same plan/status/cancellation
rules from separate packages. Keep these predicates dependency-free so
the API contract test can compare both implementations.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Final

ACTIVE_STATUSES: Final = frozenset({"active", "trialing"})

#: Statuses where the subscription grants no paid access: ended, unpaid,
#: or still waiting for a first payment to settle. Self-serve
#: organizations fall back to the Free plan instead of losing access.
UNUSABLE_STATUSES: Final = frozenset(
    {"canceled", "incomplete", "incomplete_expired", "unpaid"}
)

#: Plans a subscription can govern; anything else is an unknown billing
#: state and blocks access until support resolves it.
PLAN_NAMES: Final = frozenset({"free", "starter", "pro", "enterprise"})

#: Slack for renewal events still in flight: Stripe delivers the
#: updated subscription around the period boundary, so access must not
#: drop while that event is on its way. Past the buffer a subscription
#: that never renewed fails closed instead of staying open forever on a
#: lost or unprocessed event.
RENEWAL_BUFFER: Final = timedelta(hours=1)


def subscription_over(
    status: str | None, cancel_at: datetime | None, now: datetime
) -> bool:
    """Return whether no usable paid subscription remains at ``now``.

    Args:
        status: Stripe subscription status snapshot.
        cancel_at: Scheduled cancellation instant, if any.
        now: Current UTC instant.

    Returns:
        True once the paid period closed or the subscription carries no
        paid access (:data:`UNUSABLE_STATUSES`).
    """
    return (cancel_at is not None and cancel_at <= now) or status in UNUSABLE_STATUSES


def effective_plan(
    plan: str | None,
    status: str | None,
    cancel_at: datetime | None,
    now: datetime,
) -> str:
    """Return the plan to serve right now.

    A self-serve paid plan whose subscription is over serves at the
    Free floor until the subscription events arrive, so keys never go
    dark inside the promised Free limits. Enterprise plans are
    contract-managed and never fall back.

    Args:
        plan: Stored organization plan.
        status: Stripe subscription status snapshot.
        cancel_at: Scheduled cancellation instant, if any.
        now: Current UTC instant.

    Returns:
        The plan name to enforce, or ``"none"`` for an unknown billing
        state that blocks access.
    """
    if plan not in PLAN_NAMES:
        return "none"
    if plan == "free" or plan == "enterprise":
        return plan
    return "free" if subscription_over(status, cancel_at, now) else plan


def entitled(
    plan: str | None,
    status: str | None,
    cancel_at: datetime | None,
    grace_until: datetime | None,
    current_period_end: datetime | None,
    now: datetime,
) -> bool:
    """Return whether the organization may use its API keys at ``now``.

    Args:
        plan: Stored organization plan.
        status: Stripe subscription status snapshot.
        cancel_at: Scheduled cancellation instant, if any; a live
            subscription stays usable until then.
        grace_until: Instant until which a ``past_due`` subscription is
            still granted access.
        current_period_end: Last billing period end Stripe reported.
            ``active``/``trialing`` keep access until one
            :data:`RENEWAL_BUFFER` past it; ``None`` means unknown and
            the status rules alone decide.
        now: Current UTC instant.

    Returns:
        Whether the record grants access at ``now``.
    """
    effective = effective_plan(plan, status, cancel_at, now)
    if effective == "none":
        return False
    if effective == "free":
        return True
    return paid_entitled(status, cancel_at, grace_until, current_period_end, now)


def paid_entitled(
    status: str | None,
    cancel_at: datetime | None,
    grace_until: datetime | None,
    current_period_end: datetime | None,
    now: datetime,
) -> bool:
    """Return whether a live paid subscription grants access at ``now``."""
    if cancel_at is not None and cancel_at <= now:
        return False
    if status not in ACTIVE_STATUSES:
        return status == "past_due" and grace_until is not None and grace_until > now
    if current_period_end is None:
        return True
    return now <= current_period_end + RENEWAL_BUFFER


def budget_since(
    plan_changed_at: datetime | None,
    cancel_at: datetime | None,
    now: datetime,
) -> date:
    """Return the first day counted against the current plan's quota.

    Metered usage before the plan change (or before the paid period's
    end, at the free floor) belonged to the previous plan and does not
    consume the new plan's monthly budget.

    Args:
        plan_changed_at: Instant the stored plan took effect, if known.
        cancel_at: Scheduled cancellation instant, if any.
        now: Current UTC instant.

    Returns:
        First day of the plan's monthly budget; usage on days after it
        counts against the plan's quota.
    """
    since = plan_changed_at
    if (
        cancel_at is not None
        and cancel_at <= now
        and (since is None or cancel_at > since)
    ):
        since = cancel_at
    return since.date() if since is not None else date.min
