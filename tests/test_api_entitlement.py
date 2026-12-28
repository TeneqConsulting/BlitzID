"""Hosted entitlement and quota tests (fake resolver, no Postgres)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from itertools import product

import fakeredis
import pytest
from api_auth_support import (
    VALID_KEY,
    _load_web_module,
    _record,
)

from blitzid.api import _auth, _entitlement
from blitzid.api._auth import SaasError
from blitzid.api._entitlement import PLAN_LIMITS, entitled


def test_job_polls_share_the_organization_rate_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmetered job polling consumes the shared org per-minute budget."""
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    resolver._lookup_limit_per_minute = 1200
    record = _record("abcdefgh")
    monkeypatch.setattr(resolver, "_lookup", lambda _prefix: record)
    resolver._replace_known_prefixes(["abcdefgh"])
    key = "Bearer blz_live_abcdefgh." + "s" * 43
    for _ in range(PLAN_LIMITS["free"][1] or 0):
        result = resolver.authenticate_and_enforce(key, charge_quota=False)
        assert result is not None
    with pytest.raises(SaasError) as exc:
        resolver.authenticate_and_enforce(key, charge_quota=False)
    assert exc.value.code == "rate_limited"
    assert not resolver._redis.keys("quota:*")


def test_scheduled_cancellation_falls_back_to_free_at_the_period_end() -> None:
    end = datetime(2027, 1, 1, tzinfo=UTC)
    record = {
        "plan": "starter",
        "subscription_status": "active",
        "cancel_at": end.isoformat(),
    }
    assert entitled(record, end - timedelta(seconds=1))
    assert _entitlement.effective_plan(record, end - timedelta(seconds=1)) == "starter"
    # Past the paid period the free floor applies immediately, so keys
    # keep working at Free limits until the subscription events land.
    assert entitled(record, end)
    assert _entitlement.effective_plan(record, end) == "free"
    assert _entitlement.budget_since(record, end) == date(2027, 1, 1)


def test_entitlement_survives_only_the_renewal_buffer() -> None:
    end = datetime(2027, 1, 1, tzinfo=UTC)
    record = {
        "plan": "starter",
        "subscription_status": "active",
        "current_period_end": end,
    }
    assert entitled(record, end - timedelta(seconds=1))
    assert entitled(record, end)
    assert entitled(record, end + timedelta(minutes=30))
    assert not entitled(record, end + timedelta(hours=1, seconds=1))


def test_unknown_period_end_leaves_the_status_in_charge() -> None:
    active = {"plan": "starter", "subscription_status": "active"}
    assert entitled(active, datetime(2027, 1, 1, tzinfo=UTC))
    lapsed = {
        "plan": "starter",
        "subscription_status": "past_due",
        "grace_until": datetime(2027, 1, 2, tzinfo=UTC).isoformat(),
    }
    assert entitled(lapsed, datetime(2027, 1, 1, tzinfo=UTC))
    assert not entitled(lapsed, datetime(2027, 1, 3, tzinfo=UTC))


def test_free_plan_is_entitled_at_its_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert PLAN_LIMITS["free"] == (100, 10)
    now = datetime(2027, 1, 1, tzinfo=UTC)
    assert entitled({"plan": "free", "subscription_status": "free"}, now)

    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    record = {
        "key_id": "key-id",
        "org_id": "org-test",
        "secret_hash": _auth._hash_secret("s" * 43),
        "revoked_at": None,
        "expires_at": None,
        "plan": "free",
        "subscription_status": "free",
        "current_period_end": None,
        "cancel_at": None,
        "grace_until": None,
    }
    monkeypatch.setattr(resolver, "_resolve_record", lambda _prefix, _now: record)
    monkeypatch.setattr(
        resolver, "_usage_counts", lambda _org_id, _now, _since: (100, 100)
    )
    with pytest.raises(SaasError) as exc:
        resolver.authenticate_and_enforce(VALID_KEY)
    assert exc.value.code == "quota_exceeded"


def test_ended_subscription_serves_at_free_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = {
        "key_id": "key-id",
        "org_id": "org-test",
        "secret_hash": _auth._hash_secret("s" * 43),
        "revoked_at": None,
        "expires_at": None,
        "plan": "starter",
        "subscription_status": "active",
        "current_period_end": None,
        "cancel_at": datetime(2020, 1, 1, tzinfo=UTC).isoformat(),
        "grace_until": None,
    }
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(resolver, "_resolve_record", lambda _prefix, _now: record)
    monkeypatch.setattr(
        resolver, "_usage_counts", lambda _org_id, _now, _since: (100, 100)
    )
    # The free floor enforces Free's quota (100), not Starter's (2500):
    # usage under the ended paid plan does not stretch the free budget.
    with pytest.raises(SaasError) as exc:
        resolver.authenticate_and_enforce(VALID_KEY)
    assert exc.value.code == "quota_exceeded"


def test_web_plan_limits_match_api_enforcement() -> None:
    """The dashboard must show the same plans and limits the API enforces."""
    web_plans = _load_web_module("plans")
    assert set(web_plans.PLANS) == set(PLAN_LIMITS)
    for plan, (quota, per_minute) in PLAN_LIMITS.items():
        assert web_plans.PLANS[plan].request_quota == quota
        assert web_plans.PLANS[plan].requests_per_minute == per_minute


def test_web_cache_invalidates_api_key_cache_entries() -> None:
    """The web invalidator and the API resolver must share key namespaces."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = redis_client
    org_id = "00000000-0000-0000-0000-000000000001"
    resolver._cache_set("abcdefgh", {"org_id": org_id, "key_id": "key_id"})
    assert redis_client.exists("apikey:abcdefgh")

    cache = _load_web_module("cache").KeyCache(redis_client)
    cache.invalidate_org(org_id)

    assert not redis_client.exists("apikey:abcdefgh")
    assert not redis_client.exists(f"orgkeys:{org_id}")


def test_web_cache_registers_known_prefixes() -> None:
    """The web key-register hooks and the API filter share one set."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    cache = _load_web_module("cache").KeyCache(redis_client)
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = redis_client
    resolver._replace_known_prefixes([])

    cache.register_prefix("abcdefgh")
    assert redis_client.sismember("keyprefixes", "abcdefgh")
    assert resolver._prefix_known("abcdefgh") is True
    assert resolver._prefix_known("zzzzzzzz") is False

    cache.unregister_prefix("abcdefgh")
    assert not redis_client.sismember("keyprefixes", "abcdefgh")
    assert resolver._prefix_known("abcdefgh") is False


def test_web_entitlement_matches_api_enforcement() -> None:
    """The dashboard and API must agree on plan, status, grace,
    cancellation, and billing-period expiry."""
    web = _load_web_module("entitlement")
    now = datetime(2027, 1, 1, tzinfo=UTC)
    # The period values include the exact buffer boundary, so a drifted
    # value in either mirror diverges here.
    cells = product(
        ("free", "playground", "starter", "pro", "enterprise", "none"),
        (
            "active",
            "trialing",
            "past_due",
            "canceled",
            "unpaid",
            "incomplete",
            "paused",
        ),
        (None, now - timedelta(days=1), now + timedelta(days=1)),
        (None, now - timedelta(days=1), now + timedelta(days=1)),
        (
            None,
            now - timedelta(days=1),
            now - timedelta(hours=1),
            now + timedelta(minutes=30),
            now + timedelta(days=1),
        ),
    )
    for plan, status, cancel_at, grace, period_end in cells:
        record = {
            "plan": plan,
            "subscription_status": status,
            "cancel_at": cancel_at.isoformat() if cancel_at else None,
            "grace_until": grace.isoformat() if grace else None,
            "current_period_end": period_end.isoformat() if period_end else None,
        }
        assert entitled(record, now) == web.entitled(
            plan, status, cancel_at, grace, period_end, now
        ), (plan, status, cancel_at, grace, period_end)
        assert _entitlement.effective_plan(record, now) == web.effective_plan(
            plan, status, cancel_at, now
        ), (plan, status, cancel_at)


def test_web_budget_since_matches_api_enforcement() -> None:
    """The dashboard and API must agree on the plan's budget window."""
    web = _load_web_module("entitlement")
    now = datetime(2027, 1, 10, tzinfo=UTC)
    for changed in (None, now - timedelta(days=20), now - timedelta(hours=1)):
        for cancel_at in (None, now - timedelta(days=3), now + timedelta(days=3)):
            record = {
                "plan": "starter",
                "subscription_status": "active",
                "plan_changed_at": changed.isoformat() if changed else None,
                "cancel_at": cancel_at.isoformat() if cancel_at else None,
            }
            assert _entitlement.budget_since(record, now) == web.budget_since(
                changed, cancel_at, now
            ), (changed, cancel_at)


def test_web_budget_used_matches_api_enforcement() -> None:
    """The dashboard and API must agree on the plan's quota budget."""
    web = _load_web_module("entitlement")
    now = datetime(2027, 1, 10, tzinfo=UTC)
    changed = datetime(2027, 1, 3, tzinfo=UTC)
    old = datetime(2026, 6, 1, tzinfo=UTC)
    cells = product(
        (80, 0),
        (25, 0),
        (55, 0),
        (None, changed, old),
        (changed.date(), old.date(), date(2027, 1, 9), date.min),
    )
    for month_total, after_window, usage_base, plan_changed_at, window_start in cells:
        args = (
            month_total,
            after_window,
            usage_base,
            plan_changed_at,
            window_start,
            now,
        )
        assert _entitlement.budget_used(*args) == web.budget_used(*args), args
