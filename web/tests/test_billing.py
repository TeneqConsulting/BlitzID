"""Free-plan fallback and quota-budget rules for subscription snapshots."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.billing import (
    SubscriptionSnapshot,
    apply_subscription,
    assign_plan,
    is_entitled,
    month_requests,
)
from app.config import Settings
from app.db import Database
from app.entitlement import budget_since, budget_used, effective_plan
from app.models import ApiKey, Organization, UsageDaily, User, aware_utc

_CLOSED = ("canceled", "incomplete", "incomplete_expired")
_UNUSABLE = (*_CLOSED, "unpaid")

_SETTINGS = Settings(
    stripe_price_starter="price_starter",
    stripe_price_pro="price_pro",
    stripe_price_scale="price_scale",
)


@pytest.fixture
def db() -> Iterator[Session]:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_all()
    with database.session_factory() as session:
        yield session


def _org(db: Session, **fields: Any) -> Organization:
    org = Organization(name="Acme", **fields)
    db.add(org)
    db.flush()
    return org


def _usage(db: Session, org: Organization, day: date, requests: int) -> None:
    user = User(email=f"{day.isoformat()}-{requests}@example.test")
    db.add(user)
    db.flush()
    key = ApiKey(
        org_id=org.id,
        name="key",
        prefix=f"blz_live_{day.isoformat()}",
        secret_hash="x",
        created_by=user.id,
    )
    db.add(key)
    db.flush()
    db.add(UsageDaily(org_id=org.id, api_key_id=key.id, day=day, requests=requests))
    db.flush()


def _snapshot(status: str, price_id: str | None) -> SubscriptionSnapshot:
    return SubscriptionSnapshot(
        status=status,
        price_id=price_id,
        current_period_end=datetime(2027, 2, 1, tzinfo=UTC),
        customer_id="cus_test",
    )


@pytest.mark.parametrize("status", _CLOSED)
def test_unusable_subscription_returns_self_serve_orgs_to_free(
    db: Session, status: str
) -> None:
    org = _org(db, plan="pro", subscription_status="active")
    apply_subscription(db, org, _snapshot(status, "price_pro"), _SETTINGS)
    assert (org.plan, org.subscription_status) == ("free", "free")
    assert org.cancel_at is None
    assert org.grace_until is None
    assert org.current_period_end is None


def test_unpaid_subscription_keeps_the_paid_plan_at_the_free_floor(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``unpaid`` is recoverable: keep the plan, serve Free with a fresh budget."""
    frozen = datetime(2026, 12, 19, 12, tzinfo=UTC)
    _frozen_clock(monkeypatch, frozen)
    org = _org(
        db,
        plan="pro",
        subscription_status="active",
        plan_changed_at=datetime(2026, 12, 1, tzinfo=UTC),
        usage_base=0,
    )
    _usage(db, org, date(2026, 12, 14), 500)
    apply_subscription(db, org, _snapshot("unpaid", "price_pro"), _SETTINGS)
    assert org.plan == "pro"
    assert org.subscription_status == "unpaid"
    assert org.grace_until is None
    assert org.plan_changed_at == frozen
    assert org.usage_base == 500
    since = budget_since(org.plan_changed_at, aware_utc(org.cancel_at), frozen)
    assert budget_used(500, 0, org.usage_base, org.plan_changed_at, since, frozen) == 0
    assert (
        effective_plan(
            org.plan, org.subscription_status, aware_utc(org.cancel_at), frozen
        )
        == "free"
    )

    # Repeated unpaid events must not keep reopening the Free budget.
    _frozen_clock(monkeypatch, frozen + timedelta(days=1))
    apply_subscription(db, org, _snapshot("unpaid", "price_pro"), _SETTINGS)
    assert org.plan_changed_at == frozen
    assert org.usage_base == 500


@pytest.mark.parametrize("status", _UNUSABLE)
def test_unusable_subscription_keeps_enterprise_plans(db: Session, status: str) -> None:
    org = _org(db, plan="enterprise", subscription_status="active")
    apply_subscription(db, org, _snapshot(status, "price_custom"), _SETTINGS)
    assert org.plan == "enterprise"
    assert org.subscription_status == status


@pytest.mark.parametrize("status", ("active", "trialing", "past_due"))
@pytest.mark.parametrize(
    ("plan", "price_id"),
    [("starter", "price_starter"), ("pro", "price_pro"), ("scale", "price_scale")],
)
def test_usable_subscription_still_maps_the_price_to_a_plan(
    db: Session, status: str, plan: str, price_id: str
) -> None:
    org = _org(db, plan="free", subscription_status="free")
    apply_subscription(db, org, _snapshot(status, price_id), _SETTINGS)
    assert (org.plan, org.subscription_status) == (plan, status)


def test_assign_plan_stamps_a_fresh_budget_base(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = datetime(2026, 12, 15, 12, tzinfo=UTC)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return frozen if tz is None else frozen.astimezone(tz)

    monkeypatch.setattr("app.billing.datetime", FixedDatetime)
    org = _org(db, plan="starter", subscription_status="active")
    org.plan_changed_at = datetime(2020, 1, 1, tzinfo=UTC)
    org.usage_base = 7
    _usage(db, org, date(2026, 12, 1), 3)
    _usage(db, org, date(2026, 12, 15), 5)
    assert month_requests(db, org.id, frozen) == 8

    assign_plan(db, org, "free")
    assert org.plan == "free"
    assert org.plan_changed_at == frozen
    # The new budget starts from the usage metered under the old plan.
    assert org.usage_base == 8

    unchanged = org.plan_changed_at
    assign_plan(db, org, "free")
    assert org.plan_changed_at == unchanged
    assert org.usage_base == 8


def _frozen_clock(monkeypatch: pytest.MonkeyPatch, frozen: datetime) -> None:
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return frozen if tz is None else frozen.astimezone(tz)

    monkeypatch.setattr("app.billing.datetime", FixedDatetime)


def test_assign_plan_force_reopens_the_budget_for_the_same_plan(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: re-purchasing the stored plan must not inherit Free-floor usage."""
    frozen = datetime(2026, 12, 15, 12, tzinfo=UTC)
    _frozen_clock(monkeypatch, frozen)
    org = _org(db, plan="starter", subscription_status="active")
    org.plan_changed_at = datetime(2026, 12, 1, tzinfo=UTC)
    org.usage_base = 0
    _usage(db, org, date(2026, 12, 14), 500)
    assert month_requests(db, org.id, frozen) == 500

    assign_plan(db, org, "starter", force=True)
    assert org.plan == "starter"
    assert org.plan_changed_at == frozen
    assert org.usage_base == 500

    # Without force the same-plan call stays a no-op (duplicate events).
    assign_plan(db, org, "starter")
    assert org.plan_changed_at == frozen
    assert org.usage_base == 500


def test_reactivated_same_plan_subscription_reopens_the_budget(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: a new active snapshot after the Free floor resets the budget."""
    frozen = datetime(2026, 12, 15, 12, tzinfo=UTC)
    _frozen_clock(monkeypatch, frozen)
    org = _org(db, plan="starter", subscription_status="active")
    org.cancel_at = datetime(2026, 12, 10, tzinfo=UTC)
    org.plan_changed_at = datetime(2026, 12, 1, tzinfo=UTC)
    org.usage_base = 0
    _usage(db, org, date(2026, 12, 14), 500)

    apply_subscription(db, org, _snapshot("active", "price_starter"), _SETTINGS)
    assert (org.plan, org.subscription_status) == ("starter", "active")
    assert org.cancel_at is None
    assert org.plan_changed_at == frozen
    assert org.usage_base == 500
    # Usage metered at the Free floor does not consume the new budget.
    since = budget_since(org.plan_changed_at, None, frozen)
    assert budget_used(500, 0, org.usage_base, org.plan_changed_at, since, frozen) == 0


def test_renewal_of_the_same_plan_keeps_the_existing_budget(
    db: Session,
) -> None:
    """Ordinary renewal events must not restamp the budget."""
    org = _org(db, plan="starter", subscription_status="active")
    org.plan_changed_at = datetime(2026, 12, 1, tzinfo=UTC)
    org.usage_base = 3
    apply_subscription(db, org, _snapshot("active", "price_starter"), _SETTINGS)
    assert org.plan_changed_at == datetime(2026, 12, 1, tzinfo=UTC)
    assert org.usage_base == 3


def test_is_entitled_keeps_access_at_the_free_floor() -> None:
    now = datetime(2027, 1, 1, tzinfo=UTC)
    org = Organization(
        name="Acme",
        plan="starter",
        subscription_status="active",
        cancel_at=datetime(2020, 1, 1, tzinfo=UTC),
        plan_changed_at=datetime(2020, 1, 1, tzinfo=UTC),
    )
    assert is_entitled(org, now)
    assert (
        effective_plan(org.plan, org.subscription_status, org.cancel_at, now) == "free"
    )
    assert budget_since(org.plan_changed_at, org.cancel_at, now) == date(2020, 1, 1)


def test_budget_used_subtracts_the_plan_change_baseline() -> None:
    now = datetime(2027, 1, 10, tzinfo=UTC)
    changed = datetime(2027, 1, 3, tzinfo=UTC)
    # Only requests after the change consume the new plan's quota.
    assert budget_used(80, 25, 55, changed, changed.date(), now) == 25
    # A plan taken effect in an earlier month budgets the whole month.
    old = datetime(2026, 6, 1, tzinfo=UTC)
    assert budget_used(80, 25, 55, old, old.date(), now) == 80


def test_canceled_subscription_anchors_free_budget_at_cancel_at(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late deleted event must not restart the Free budget at webhook time."""
    now = datetime(2026, 12, 17, 12, tzinfo=UTC)
    cancel_at = datetime(2026, 12, 15, tzinfo=UTC)
    _frozen_clock(monkeypatch, now)
    org = _org(
        db,
        plan="pro",
        subscription_status="active",
        cancel_at=cancel_at,
        plan_changed_at=datetime(2026, 12, 1, tzinfo=UTC),
        usage_base=0,
    )
    _usage(db, org, date(2026, 12, 14), 500)
    _usage(db, org, date(2026, 12, 15), 300)
    _usage(db, org, date(2026, 12, 16), 200)

    apply_subscription(db, org, _snapshot("canceled", "price_pro"), _SETTINGS)

    assert (org.plan, org.subscription_status) == ("free", "free")
    assert org.plan_changed_at == cancel_at
    assert org.usage_base == 800
    since = budget_since(org.plan_changed_at, None, now)
    assert since == date(2026, 12, 15)
    # Usage metered after cancel_at still consumes the Free budget instead of
    # being discarded when the deleted webhook arrives.
    assert (
        budget_used(1000, 200, org.usage_base, org.plan_changed_at, since, now) == 200
    )


def test_budget_used_falls_back_for_unrecorded_floor_windows() -> None:
    now = datetime(2027, 1, 10, tzinfo=UTC)
    changed = datetime(2027, 1, 3, tzinfo=UTC)
    # Window opened at the closed period end before its event landed:
    # the day-granular count stands in for the missing snapshot.
    assert budget_used(80, 25, 55, changed, date(2027, 1, 9), now) == 25
    assert budget_used(80, 25, 55, None, date(2027, 1, 9), now) == 25
