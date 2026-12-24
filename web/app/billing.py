"""Stripe gateway, entitlement rules, and plan/price mapping."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, cast

import stripe
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.entitlement import ACTIVE_STATUSES, entitled, subscription_over
from app.models import Organization, UsageDaily, aware_utc
from app.plans import FREE_PLAN, PLANS, SELF_SERVE_PLANS

_LOG = logging.getLogger(__name__)

GRACE_PERIOD = timedelta(days=3)
ACTIVE_SUBSCRIPTION_STATUSES = ACTIVE_STATUSES
#: Statuses that must be recovered or canceled in Stripe before a new
#: checkout may start; ``unpaid`` is included because the subscription is
#: still open there even though the org is served at the Free floor.
CHECKOUT_BLOCKING_STATUSES = ACTIVE_STATUSES | {"past_due", "unpaid"}
_CLOSED_SUBSCRIPTION_STATUSES = frozenset(
    {"canceled", "incomplete", "incomplete_expired"}
)
#: Statuses where the subscription grants no paid access: ended, unpaid,
#: or still waiting for a first payment to settle. They return
#: self-serve organizations to the free plan instead of locking them out.
_UNUSABLE_SUBSCRIPTION_STATUSES = _CLOSED_SUBSCRIPTION_STATUSES | {"unpaid"}


class BillingUnavailable(RuntimeError):
    """Billing is not configured or Stripe is unreachable."""


class BillingError(RuntimeError):
    """A checkout/portal request cannot be fulfilled."""


@dataclass(frozen=True)
class SubscriptionSnapshot:
    status: str
    price_id: str | None
    current_period_end: datetime | None
    customer_id: str
    cancel_at: datetime | None = None


@dataclass(frozen=True)
class BillingEvent:
    id: str
    type: str
    object: dict[str, Any]


def is_entitled(org: Organization, now: datetime | None = None) -> bool:
    """Whether the organization may create/use API keys right now.

    Mirrors the API's cached-key check (``src/blitzid/api/_auth.py``);
    ``tests/test_api_auth.py`` keeps the two implementations in sync.
    """
    now = now or datetime.now(UTC)
    return entitled(
        org.plan,
        org.subscription_status,
        aware_utc(org.cancel_at),
        aware_utc(org.grace_until),
        aware_utc(org.current_period_end),
        now,
    )


def month_requests(db: Session, org_id: uuid.UUID, now: datetime) -> int:
    """Metered requests this calendar month, across all of the org's plans."""
    month_start = now.date().replace(day=1)
    total = db.scalar(
        select(func.coalesce(func.sum(UsageDaily.requests), 0)).where(
            UsageDaily.org_id == org_id,
            UsageDaily.day >= month_start,
            UsageDaily.day <= now.date(),
        )
    )
    return int(total or 0)


def _reopen_budget(db: Session, org: Organization, at: datetime | None = None) -> None:
    """Start a fresh quota window from the usage metered at *at*."""
    anchor = at or datetime.now(UTC)
    org.plan_changed_at = anchor
    org.usage_base = month_requests(db, org.id, anchor)


def assign_plan(
    db: Session,
    org: Organization,
    plan: str,
    *,
    force: bool = False,
    at: datetime | None = None,
) -> None:
    """Set the plan and open a fresh quota budget when the plan changes.

    ``force`` reopens the budget even when the plan name is unchanged: a
    customer who re-purchases the same plan after their paid period ended
    must not inherit the usage metered at the Free floor. ``at`` anchors
    the budget at the instant the new plan actually took effect (for
    example, a scheduled cancellation's ``cancel_at``) instead of the
    webhook processing time.
    """
    if org.plan == plan and not force:
        return
    org.plan = plan
    _reopen_budget(db, org, at)


def can_checkout(org: Organization, now: datetime | None = None) -> bool:
    """Whether a new Stripe checkout may start for this organization."""
    if org.subscription_status == "unpaid":
        # The subscription is still open in Stripe; a new checkout would
        # collide with it. Recovery happens through the customer portal
        # (payment update or cancellation), never a second subscription.
        return False
    if org.subscription_status not in CHECKOUT_BLOCKING_STATUSES:
        return True
    now = now or datetime.now(UTC)
    return subscription_over(org.subscription_status, aware_utc(org.cancel_at), now)


def plan_for_price(price_id: str | None, settings: Settings) -> str | None:
    """Map a Stripe price back to a plan name."""
    if price_id and price_id == settings.stripe_price_starter:
        return "starter"
    if price_id and price_id == settings.stripe_price_pro:
        return "pro"
    if price_id and price_id == settings.stripe_price_scale:
        return "scale"
    return None


def price_for_plan(plan: str, settings: Settings) -> str:
    """Map a self-serve plan to its configured Stripe price."""
    prices = {
        "starter": settings.stripe_price_starter,
        "pro": settings.stripe_price_pro,
        "scale": settings.stripe_price_scale,
    }
    price = prices.get(plan)
    if not price:
        raise BillingError(f"Stripe price is not configured for {plan}")
    return price


class BillingGateway(Protocol):
    """The operations the web app needs from Stripe."""

    def ensure_customer(self, org_id: str, email: str, name: str | None) -> str: ...

    def create_checkout(
        self,
        customer_id: str,
        plan: str,
        org_id: str,
        success_url: str,
        cancel_url: str,
    ) -> str: ...

    def create_portal(self, customer_id: str, return_url: str) -> str: ...

    def create_plan_change(
        self, customer_id: str, current_plan: str, plan: str, return_url: str
    ) -> str: ...

    def create_cancellation(self, customer_id: str, return_url: str) -> str: ...

    def parse_event(self, payload: bytes, signature: str) -> BillingEvent: ...

    def fetch_subscription(
        self, subscription_id: str
    ) -> SubscriptionSnapshot | None: ...

    def cancel_subscription(self, subscription_id: str) -> None: ...

    def cancel_customer_billing(self, customer_id: str) -> None: ...

    def find_open_checkout(
        self, customer_id: str, org_id: str, plan: str
    ) -> str | None: ...

    def has_live_subscription(self, customer_id: str) -> bool: ...


class NullBilling:
    """Used when Stripe is not configured (local dev, self-hosted web)."""

    def ensure_customer(self, org_id: str, email: str, name: str | None) -> str:
        raise BillingUnavailable("Stripe is not configured")

    def create_checkout(
        self,
        customer_id: str,
        plan: str,
        org_id: str,
        success_url: str,
        cancel_url: str,
    ) -> str:
        raise BillingUnavailable("Stripe is not configured")

    def create_portal(self, customer_id: str, return_url: str) -> str:
        raise BillingUnavailable("Stripe is not configured")

    def create_plan_change(
        self, customer_id: str, current_plan: str, plan: str, return_url: str
    ) -> str:
        raise BillingUnavailable("Stripe is not configured")

    def create_cancellation(self, customer_id: str, return_url: str) -> str:
        raise BillingUnavailable("Stripe is not configured")

    def parse_event(self, payload: bytes, signature: str) -> BillingEvent:
        raise BillingUnavailable("Stripe is not configured")

    def fetch_subscription(self, subscription_id: str) -> SubscriptionSnapshot | None:
        raise BillingUnavailable("Stripe is not configured")

    def cancel_subscription(self, subscription_id: str) -> None:
        raise BillingUnavailable("Stripe is not configured")

    def cancel_customer_billing(self, customer_id: str) -> None:
        raise BillingUnavailable("Stripe is not configured")

    def find_open_checkout(
        self, customer_id: str, org_id: str, plan: str
    ) -> str | None:
        raise BillingUnavailable("Stripe is not configured")

    def has_live_subscription(self, customer_id: str) -> bool:
        raise BillingUnavailable("Stripe is not configured")


def local_billing_enabled(
    org: Organization, gateway: BillingGateway, settings: Settings
) -> bool:
    return (
        settings.local_billing
        and settings.environment != "production"
        and isinstance(gateway, NullBilling)
        and not org.stripe_customer_id
    )


def can_manage_billing(org: Organization, gateway: BillingGateway) -> bool:
    return bool(org.stripe_customer_id) and not isinstance(gateway, NullBilling)


def can_cancel_plan(
    org: Organization, gateway: BillingGateway, settings: Settings
) -> bool:
    return (
        org.plan in SELF_SERVE_PLANS
        and org.subscription_status in CHECKOUT_BLOCKING_STATUSES
        and org.cancel_at is None
        and (
            can_manage_billing(org, gateway)
            or local_billing_enabled(org, gateway, settings)
        )
    )


def can_switch_plan(
    org: Organization, gateway: BillingGateway, settings: Settings
) -> bool:
    if (
        org.plan not in SELF_SERVE_PLANS
        or org.subscription_status not in ACTIVE_SUBSCRIPTION_STATUSES
        or org.cancel_at is not None
    ):
        return False
    if org.stripe_customer_id:
        return can_manage_billing(org, gateway)
    return local_billing_enabled(org, gateway, settings)


class StripeBilling:
    """Thin Stripe SDK adapter."""

    def __init__(self, settings: Settings) -> None:
        if not settings.stripe_secret_key:
            raise BillingUnavailable("STRIPE_SECRET_KEY is not set")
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
        url = cast(Any, session).get("url")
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
            if item["status"] not in _CLOSED_SUBSCRIPTION_STATUSES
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
            or items["data"][0]["price"]["id"] != current_price
        ):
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
            if cast(Any, subscription)["status"] not in _CLOSED_SUBSCRIPTION_STATUSES:
                stripe.Subscription(str(cast(Any, subscription)["id"])).delete()
        for session in stripe.checkout.Session.list(
            customer=customer_id, status="open", limit=100
        ).auto_paging_iter():
            stripe.checkout.Session(str(cast(Any, session)["id"])).expire()

    def find_open_checkout(
        self, customer_id: str, org_id: str, plan: str
    ) -> str | None:
        sessions = cast(
            Any,
            stripe.checkout.Session.list(customer=customer_id, status="open", limit=10),
        )
        for session in sessions.data:
            if cast(Any, session).get("client_reference_id") != org_id:
                continue
            if (cast(Any, session).get("metadata") or {}).get("plan") == plan:
                url = cast(Any, session).get("url")
                if url:
                    return str(url)
            raise BillingError("Another checkout is already open")
        if getattr(sessions, "has_more", False):
            raise BillingError("Another checkout is already open")
        return None

    def has_live_subscription(self, customer_id: str) -> bool:
        subscriptions = stripe.Subscription.list(customer=customer_id, limit=100)
        if subscriptions.has_more:
            return True
        return any(
            item["status"] not in _CLOSED_SUBSCRIPTION_STATUSES
            for item in subscriptions.data
        )


def downgrade_to_free(
    db: Session, org: Organization, *, at: datetime | None = None
) -> None:
    """Return an organization to the free plan after a subscription ends."""
    assign_plan(db, org, FREE_PLAN, at=at)
    org.subscription_status = "free"
    org.current_period_end = None
    org.cancel_at = None
    org.grace_until = None


def apply_subscription(
    db: Session, org: Organization, snapshot: SubscriptionSnapshot, settings: Settings
) -> None:
    """Copy a Stripe subscription snapshot onto the local organization."""
    now = datetime.now(UTC)
    if snapshot.status in _UNUSABLE_SUBSCRIPTION_STATUSES and org.plan != "enterprise":
        if snapshot.status == "unpaid":
            # Payment failed past grace: keep the stored paid plan so the
            # customer can still cancel or recover the subscription in
            # Stripe. The entitlement layer serves the Free floor for
            # unusable statuses either way, and `can_checkout` blocks a
            # second subscription. Entering unpaid starts a fresh budget
            # so usage from the paid cycle does not consume the Free
            # floor's quota; repeated unpaid events keep that anchor.
            reopening = org.subscription_status != snapshot.status
            org.subscription_status = snapshot.status
            org.current_period_end = snapshot.current_period_end
            org.cancel_at = snapshot.cancel_at
            org.grace_until = None
            if reopening:
                _reopen_budget(db, org, now)
            return
        cancel_at = aware_utc(org.cancel_at) or aware_utc(snapshot.cancel_at)
        anchor = cancel_at if cancel_at is not None and cancel_at <= now else now
        downgrade_to_free(db, org, at=anchor)
        return
    # A usable snapshot that arrives while the org is being served at the
    # Free floor reopens a budget even for the same plan name: the usage
    # metered since the paid period ended belonged to the Free floor.
    reactivating = subscription_over(
        org.subscription_status, aware_utc(org.cancel_at), now
    )
    plan = plan_for_price(snapshot.price_id, settings)
    org.subscription_status = snapshot.status
    org.current_period_end = snapshot.current_period_end
    org.cancel_at = snapshot.cancel_at
    if plan is not None:
        assign_plan(db, org, plan, force=reactivating)
    elif org.plan != "enterprise":
        _LOG.error(
            "Unknown Stripe price %s for organization %s; clearing plan",
            snapshot.price_id,
            org.id,
        )
        assign_plan(db, org, "none")
        org.grace_until = None
    if snapshot.status == "past_due" and org.grace_until is None:
        org.grace_until = now + GRACE_PERIOD
    elif snapshot.status in ACTIVE_SUBSCRIPTION_STATUSES:
        org.grace_until = None


def _first_item(obj: dict[str, Any]) -> dict[str, Any]:
    items = (obj.get("items") or {}).get("data") or []
    return items[0] if items else {}


def _timestamp(value: Any) -> datetime | None:
    return datetime.fromtimestamp(int(value), UTC) if value else None


def snapshot_from_object(obj: dict[str, Any]) -> SubscriptionSnapshot:
    """Build a snapshot from a Stripe subscription event object."""
    item = _first_item(obj)
    price_id = (item.get("price") or {}).get("id")
    period = item.get("current_period_end") or obj.get("current_period_end")
    # Flexible billing sets cancel_at; classic billing may use the period-end flag.
    cancel_at = obj.get("cancel_at")
    if cancel_at is None and obj.get("cancel_at_period_end"):
        cancel_at = period
    return SubscriptionSnapshot(
        status=str(obj.get("status", "inactive")),
        price_id=str(price_id) if price_id else None,
        current_period_end=_timestamp(period),
        customer_id=str(obj.get("customer", "")),
        cancel_at=_timestamp(cancel_at),
    )


def apply_event(
    db: Session,
    event: BillingEvent,
    gateway: BillingGateway,
    settings: Settings,
) -> Organization | None:
    """Apply one Stripe event to the local organization snapshot."""
    if event.type == "checkout.session.completed":
        return _apply_checkout_completed(db, event.object, gateway, settings)
    org = _org_for_customer(db, event.object.get("customer"))
    if org is None:
        return None
    return _apply_lifecycle_event(db, org, event, gateway, settings)


def _cancel_orphaned_subscription(
    gateway: BillingGateway, obj: dict[str, Any], org_id: uuid.UUID
) -> None:
    subscription_id = obj.get("subscription")
    if not subscription_id:
        return
    try:
        gateway.cancel_subscription(str(subscription_id))
    except (BillingUnavailable, BillingError, stripe.StripeError) as exc:
        _LOG.error(
            "Could not cancel Stripe subscription %s for deleted organization %s",
            subscription_id,
            org_id,
        )
        raise BillingError(
            "Could not cancel the subscription for a deleted organization"
        ) from exc


def _stored_subscription_is_current(
    snapshot: SubscriptionSnapshot, now: datetime
) -> bool:
    """Whether an existing stored subscription still blocks replacement."""
    if snapshot.status in _CLOSED_SUBSCRIPTION_STATUSES:
        return False
    if snapshot.status == "unpaid":
        return True
    cancel_at = aware_utc(snapshot.cancel_at)
    return not subscription_over(snapshot.status, cancel_at, now)


def _apply_checkout_completed(
    db: Session,
    obj: dict[str, Any],
    gateway: BillingGateway,
    settings: Settings,
) -> Organization | None:
    """Attach the customer and subscription created by a completed checkout."""
    raw_org = obj.get("client_reference_id") or (obj.get("metadata") or {}).get(
        "org_id"
    )
    try:
        org_id = uuid.UUID(str(raw_org))
    except (TypeError, ValueError):
        return None
    org = db.get(Organization, org_id)
    if org is None:
        # The organization was deleted (for example mid- or post-checkout).
        # Cancellation failures propagate so Stripe retries instead of
        # leaving an orphaned subscription billable.
        _cancel_orphaned_subscription(gateway, obj, org_id)
        return None
    customer = obj.get("customer")
    if customer:
        org.stripe_customer_id = str(customer)
    subscription_id = obj.get("subscription")
    if subscription_id:
        new_id = str(subscription_id)
        stored = org.stripe_subscription_id
        if stored and stored != new_id:
            existing = gateway.fetch_subscription(stored)
            if existing is not None and _stored_subscription_is_current(
                existing, datetime.now(UTC)
            ):
                _LOG.info(
                    "Ignoring stale checkout completion for subscription %s; "
                    "organization %s is still on subscription %s",
                    new_id,
                    org.id,
                    stored,
                )
                return org
        # A completed checkout is authoritative for which subscription
        # drives the plan when it replaces a closed subscription. A stale
        # event for an older subscription must not supersede a live one.
        org.stripe_subscription_id = new_id
        snapshot = gateway.fetch_subscription(new_id)
        if snapshot is not None:
            apply_subscription(db, org, snapshot, settings)
            if snapshot.customer_id:
                org.stripe_customer_id = snapshot.customer_id
    return org


def _org_for_customer(db: Session, customer: object) -> Organization | None:
    """Look up the organization that owns a Stripe customer id."""
    if not customer:
        return None
    return db.scalar(
        select(Organization).where(Organization.stripe_customer_id == str(customer))
    )


def _subscription_event_applies(
    org: Organization, event_object: dict[str, Any]
) -> bool:
    """Whether a subscription event is for the org's current subscription.

    Stripe delivers events at least once and unordered. Once the org has
    adopted a subscription id (via checkout or the first event), events for
    any other subscription — or missing one — are stale or malformed and
    must not touch the org's plan.
    """
    stored = org.stripe_subscription_id
    if not stored:
        return True
    event_sub = str(event_object.get("id") or "")
    return event_sub == stored


def _apply_subscription_event(
    db: Session,
    org: Organization,
    event: BillingEvent,
    gateway: BillingGateway,
    settings: Settings,
) -> None:
    """Apply a subscription create, update, or delete event."""
    if not _subscription_event_applies(org, event.object):
        _LOG.info(
            "Ignoring Stripe %s for subscription %s; organization %s is on "
            "subscription %s",
            event.type,
            event.object.get("id"),
            org.id,
            org.stripe_subscription_id,
        )
        return
    if event.type == "customer.subscription.deleted":
        apply_subscription(db, org, snapshot_from_object(event.object), settings)
        return
    subscription_id = event.object.get("id")
    if subscription_id and not org.stripe_subscription_id:
        # First event for a subscription this organization had not adopted
        # yet (legacy rows predating the stored id).
        org.stripe_subscription_id = str(subscription_id)
    snapshot = (
        gateway.fetch_subscription(str(subscription_id)) if subscription_id else None
    )
    if snapshot is None:
        snapshot = snapshot_from_object(event.object)
    apply_subscription(db, org, snapshot, settings)


def _apply_payment_failed(org: Organization) -> None:
    """Start the grace period for a failed paid-plan invoice."""
    if org.plan == FREE_PLAN or org.plan not in PLANS:
        return
    if (
        org.subscription_status not in ACTIVE_SUBSCRIPTION_STATUSES
        and org.subscription_status != "past_due"
    ):
        return
    if org.subscription_status == "past_due" and org.grace_until is None:
        return
    if org.grace_until is None:
        org.grace_until = datetime.now(UTC) + GRACE_PERIOD
    if org.subscription_status not in ACTIVE_SUBSCRIPTION_STATUSES:
        org.subscription_status = "past_due"


def _invoice_subscription_id(invoice: dict[str, Any]) -> str | None:
    """Return the subscription id an invoice event belongs to, if any."""
    subscription = invoice.get("subscription")
    if isinstance(subscription, dict):
        subscription = subscription.get("id")
    return str(subscription) if subscription else None


def _invoice_event_applies(org: Organization, invoice: dict[str, Any]) -> bool:
    """Whether an invoice event belongs to the org's current subscription."""
    stored = org.stripe_subscription_id
    if not stored:
        return True
    return _invoice_subscription_id(invoice) == stored


def _apply_invoice_event(
    db: Session,
    org: Organization,
    event: BillingEvent,
    gateway: BillingGateway,
    settings: Settings,
) -> None:
    """Reconcile an invoice event with the subscription's live Stripe state.

    Stripe does not guarantee event ordering: an ``invoice.payment_failed``
    or ``invoice.paid`` event can arrive after the subscription has already
    moved to another state (recovered, unpaid, or canceled). Fetch the
    current subscription when its id is known and apply that authoritative
    snapshot instead of mutating status from the stale invoice event.
    """
    subscription_id = _invoice_subscription_id(event.object) or (
        org.stripe_subscription_id
    )
    snapshot = (
        gateway.fetch_subscription(str(subscription_id)) if subscription_id else None
    )
    if snapshot is not None:
        apply_subscription(db, org, snapshot, settings)
        return
    if event.type == "invoice.paid":
        org.grace_until = None
    else:
        _apply_payment_failed(org)


def _apply_lifecycle_event(
    db: Session,
    org: Organization,
    event: BillingEvent,
    gateway: BillingGateway,
    settings: Settings,
) -> Organization | None:
    """Apply a subscription or invoice event to the organization."""
    if event.type in {
        "customer.subscription.created",
        "customer.subscription.updated",
        "customer.subscription.deleted",
    }:
        _apply_subscription_event(db, org, event, gateway, settings)
    elif event.type in {"invoice.paid", "invoice.payment_failed"}:
        if _invoice_event_applies(org, event.object):
            _apply_invoice_event(db, org, event, gateway, settings)
    else:
        return None
    return org
