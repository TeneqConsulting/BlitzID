"""Hosted quota reservation and usage tests (fake resolver, no Postgres)."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import fakeredis
import pytest
from api_auth_support import (
    VALID_KEY,
    FakeAuth,
    UsageFakeAuth,
    auth_client,
)
from fastapi.testclient import TestClient

from blitzid.api import _auth
from blitzid.api._activity import _record_metering, build_activity_sink
from blitzid.api._auth import SaasError, build_api_auth
from blitzid.exceptions import BlitzIDError

__all__ = ["auth_client"]


def test_quota_seeds_without_incrementing_and_charges_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(resolver, "_usage_counts", lambda org_id, now, since: (42, 42))
    now = datetime(2027, 1, 5, tzinfo=UTC)
    record = {"key_id": "key-1", "org_id": "org-1"}
    first = resolver._enforce_limits(record, quota=50, per_minute=None, now=now)
    second = resolver._enforce_limits(record, quota=50, per_minute=None, now=now)
    reservations = "quota:org-1:202701:00010101:reservations"
    assert resolver._redis.zcard(reservations) == 2

    assert first is not None and second is not None
    resolver.complete_quota_reservation(record, now, first)
    assert resolver._redis.get("quota:org-1:202701:00010101") == "43"
    resolver.release_quota_reservation(record, now, second)
    assert resolver._redis.zcard(reservations) == 0

    # A plan change opens a fresh budget window seeded after the
    # baseline: usage metered under the previous plan does not consume
    # the new plan's quota.
    changed = {
        **record,
        "plan_changed_at": datetime(2027, 1, 3, tzinfo=UTC).isoformat(),
        "usage_base": 20,
    }
    resolver._enforce_limits(changed, quota=50, per_minute=None, now=now)
    assert resolver._redis.get("quota:org-1:202701:20270103T000000+0000") == "22"

    with pytest.raises(SaasError) as exc:
        resolver._enforce_limits(record, quota=43, per_minute=None, now=now)
    assert exc.value.code == "quota_exceeded"

    monkeypatch.setattr(resolver, "_usage_counts", lambda org_id, now, since: (1, 1))
    with pytest.raises(SaasError) as exc:
        resolver._enforce_limits(record, quota=1, per_minute=None, now=now)
    assert exc.value.code == "quota_exceeded"


def test_quota_reservations_are_atomic_under_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(resolver, "_usage_counts", lambda org_id, now, since: (0, 0))
    now = datetime(2027, 1, 5, tzinfo=UTC)
    record = {"key_id": "key-1", "org_id": "org-1"}

    def reserve() -> str | None:
        try:
            return resolver._enforce_limits(record, quota=5, per_minute=None, now=now)
        except SaasError as exc:
            assert exc.code == "quota_exceeded"
            return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        tokens = list(pool.map(lambda _index: reserve(), range(20)))
    admitted = [token for token in tokens if token is not None]
    assert len(admitted) == 5
    assert resolver._redis.zcard("quota:org-1:202701:00010101:reservations") == 5

    for token in admitted:
        resolver.complete_quota_reservation(record, now, token)
    assert resolver._redis.get("quota:org-1:202701:00010101") == "5"
    assert resolver._redis.zcard("quota:org-1:202701:00010101:reservations") == 0
    with pytest.raises(SaasError, match="Monthly request limit reached"):
        resolver._enforce_limits(record, quota=5, per_minute=None, now=now)


def test_quota_reconciles_a_stale_redis_counter_with_persisted_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    usage = 40
    monkeypatch.setattr(
        resolver, "_usage_counts", lambda org_id, now, since: (usage, usage)
    )
    now = datetime(2027, 1, 5, tzinfo=UTC)
    record = {"key_id": "key-1", "org_id": "org-1"}
    token = resolver._enforce_limits(record, quota=50, per_minute=None, now=now)
    assert token is not None
    resolver.complete_quota_reservation(record, now, token)
    resolver.complete_quota_reservation(record, now, token)
    assert resolver._redis.get("quota:org-1:202701:00010101") == "41"

    usage = 41
    resolver._redis.set("quota:org-1:202701:00010101", 40)
    replacement = resolver._enforce_limits(record, quota=42, per_minute=None, now=now)
    assert replacement is not None
    assert resolver._redis.get("quota:org-1:202701:00010101") == "41"
    with pytest.raises(SaasError) as exc:
        resolver._enforce_limits(record, quota=42, per_minute=None, now=now)
    assert exc.value.code == "quota_exceeded"


def test_abandoned_reservation_expires_and_persisted_usage_still_closes_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    usage = 0
    monkeypatch.setattr(
        resolver, "_usage_counts", lambda org_id, now, since: (usage, usage)
    )
    now = datetime(2027, 1, 5, tzinfo=UTC)
    record = {"key_id": "key-1", "org_id": "org-1"}
    token = resolver._enforce_limits(record, quota=1, per_minute=None, now=now)
    assert token is not None

    usage = 1
    with pytest.raises(SaasError) as exc:
        resolver._enforce_limits(record, quota=1, per_minute=None, now=now)
    assert exc.value.code == "quota_exceeded"

    expired = now + timedelta(minutes=16)
    with pytest.raises(SaasError) as exc:
        resolver._enforce_limits(record, quota=1, per_minute=None, now=expired)
    assert exc.value.code == "quota_exceeded"
    assert resolver._redis.zcard("quota:org-1:202701:00010101:reservations") == 0


def test_unsuccessful_response_releases_its_quota_reservation() -> None:
    class Resolver:
        def __init__(self) -> None:
            self.released: list[str] = []

        def release_quota_reservation(
            self, record: dict[str, Any], now: datetime, token: str
        ) -> None:
            self.released.append(token)

    resolver = Resolver()
    record = {"key_id": "key-1", "org_id": "org-1"}
    now = datetime(2027, 1, 5, tzinfo=UTC)
    scope = {
        "state": {
            "metering": (resolver, record, now, "/v1/analyze", "reservation-token")
        }
    }
    _record_metering(scope, 422)
    assert resolver.released == ["reservation-token"]


def test_successful_response_completes_its_quota_reservation() -> None:
    class Resolver:
        def __init__(self) -> None:
            self.recorded = False
            self.completed: list[str] = []

        def record_usage(
            self, record: dict[str, Any], now: datetime, endpoint: str = ""
        ) -> None:
            self.recorded = True

        def complete_quota_reservation(
            self, record: dict[str, Any], now: datetime, token: str
        ) -> None:
            self.completed.append(token)

    resolver = Resolver()
    record = {"key_id": "key-1", "org_id": "org-1"}
    now = datetime(2027, 1, 5, tzinfo=UTC)
    scope = {
        "state": {
            "metering": (resolver, record, now, "/v1/analyze", "reservation-token")
        }
    }
    _record_metering(scope, 202)
    assert resolver.recorded
    assert resolver.completed == ["reservation-token"]


def test_quota_budget_separates_same_day_plan_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(resolver, "_usage_counts", lambda org_id, now, since: (100, 0))
    now = datetime(2027, 1, 5, 12, tzinfo=UTC)
    first = {
        "key_id": "key-1",
        "org_id": "org-1",
        "plan_changed_at": datetime(2027, 1, 5, 8, tzinfo=UTC).isoformat(),
        "usage_base": 0,
    }
    resolver._enforce_limits(first, quota=1000, per_minute=None, now=now)
    second = {
        **first,
        "plan_changed_at": datetime(2027, 1, 5, 9, tzinfo=UTC).isoformat(),
        "usage_base": 100,
    }
    resolver._enforce_limits(second, quota=100, per_minute=None, now=now)


def test_quota_seed_db_failure_fails_closed() -> None:
    class BrokenPool:
        def connection(self) -> None:
            raise RuntimeError("db down")

    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    resolver._pool = BrokenPool()
    with pytest.raises(SaasError) as exc:
        resolver._enforce_limits(
            {"key_id": "key-1", "org_id": "org-1"},
            quota=10,
            per_minute=None,
            now=datetime(2027, 1, 5, tzinfo=UTC),
        )
    assert exc.value.status_code == 503
    assert exc.value.code == "auth_unavailable"


def test_build_api_auth_missing_psycopg_raises_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(BlitzIDError, match="`api` extra"):
        build_api_auth("postgresql://key-store", "redis://localhost:6379/0")


def test_build_activity_sink_missing_psycopg_raises_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(BlitzIDError, match="`api` extra"):
        build_activity_sink("postgresql://key-store")


def test_job_polling_is_free_and_unrecorded(auth_client: TestClient) -> None:
    fake = UsageFakeAuth()
    auth_client.app.state.api_auth = fake
    response = auth_client.get(
        "/v1/jobs/some-job", headers={"Authorization": VALID_KEY}
    )
    assert response.status_code in {200, 404, 410}
    assert fake.recorded == []
    assert fake.charge_flags == [False]
    assert fake.rate_flags == [False]

    auth_client.post("/v1/liveness/challenge", headers={"Authorization": VALID_KEY})
    assert len(fake.recorded) == 1
    assert fake.charge_flags == [False, True]
    assert fake.rate_flags == [False, True]


def test_key_record_without_an_organization_fails_closed(
    auth_client: TestClient,
) -> None:
    class OrglessAuth(FakeAuth):
        def authenticate_and_enforce(
            self,
            authorization: str | None,
            charge_quota: bool = True,
            charge_rate: bool = True,
        ) -> tuple[dict[str, Any], datetime, None]:
            return {"key_id": "key-id"}, datetime(2027, 1, 1, tzinfo=UTC), None

    auth_client.app.state.api_auth = OrglessAuth()
    response = auth_client.post("/v1/analyze", headers={"Authorization": VALID_KEY})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "auth_unavailable"
