"""Free-plan fallback and quota-budget rules for subscription snapshots."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime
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
from app.models import ApiKey, Organization, UsageDaily, User

_UNUSABLE = ("canceled", "incomplete", "incomplete_expired", "unpaid")

_SETTINGS = Settings(stripe_price_starter="price_starter", stripe_price_pro="price_pro")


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


@pytest.mark.parametrize("status", _UNUSABLE)
def test_unusable_subscription_returns_self_serve_orgs_to_free(
    db: Session, status: str
) -> None:
    org = _org(db, plan="pro", subscription_status="active")
    apply_subscription(db, org, _snapshot(status, "price_pro"), _SETTINGS)
    assert (org.plan, org.subscription_status) == ("free", "free")
    assert org.cancel_at is None
    assert org.grace_until is None
    assert org.current_period_end is None


@pytest.mark.parametrize("status", _UNUSABLE)
def test_unusable_subscription_keeps_enterprise_plans(db: Session, status: str) -> None:
    org = _org(db, plan="enterprise", subscription_status="active")
    apply_subscription(db, org, _snapshot(status, "price_custom"), _SETTINGS)
    assert org.plan == "enterprise"
    assert org.subscription_status == status


@pytest.mark.parametrize("status", ("active", "trialing", "past_due"))
def test_usable_subscription_still_maps_the_price_to_a_plan(
    db: Session, status: str
) -> None:
    org = _org(db, plan="free", subscription_status="free")
    apply_subscription(db, org, _snapshot(status, "price_starter"), _SETTINGS)
    assert (org.plan, org.subscription_status) == ("starter", status)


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


def test_budget_used_falls_back_for_unrecorded_floor_windows() -> None:
    now = datetime(2027, 1, 10, tzinfo=UTC)
    changed = datetime(2027, 1, 3, tzinfo=UTC)
    # Window opened at the closed period end before its event landed:
    # the day-granular count stands in for the missing snapshot.
    assert budget_used(80, 25, 55, changed, date(2027, 1, 9), now) == 25
    assert budget_used(80, 25, 55, None, date(2027, 1, 9), now) == 25
