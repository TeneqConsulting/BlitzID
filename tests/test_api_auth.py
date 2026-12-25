"""Hosted API-key enforcement tests (fake resolver, no Postgres)."""

from __future__ import annotations

import importlib.util
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient
from test_api import MemoryJobStore, _stub_engines, _tiny_image_bytes

from blitzid.api import _auth
from blitzid.api._activity import _record_metering, build_activity_sink
from blitzid.api._app import create_app
from blitzid.api._auth import (
    PLAN_LIMITS,
    SaasError,
    _entitled,
    build_api_auth,
    parse_authorization,
)
from blitzid.api._liveness import ChallengeStore
from blitzid.exceptions import BlitzIDError

VALID_KEY = "Bearer blz_live_abcdefgh." + "s" * 43
KEY_A = "Bearer blz_live_keyaaaa." + "s" * 43
KEY_A_ROTATED = "Bearer blz_live_keyaaaa." + "t" * 43
KEY_B = "Bearer blz_live_keybbbb." + "s" * 43


class FakeAuth:
    def __init__(self, error: SaasError | None = None, ready: bool = True) -> None:
        self.error = error
        self.ready_value = ready
        self.charge_flags: list[bool] = []
        self.rate_flags: list[bool] = []

    def authenticate_and_enforce(
        self,
        authorization: str | None,
        charge_quota: bool = True,
        charge_rate: bool = True,
    ) -> tuple[dict[str, Any], datetime, None]:
        self.charge_flags.append(charge_quota)
        self.rate_flags.append(charge_rate)
        if self.error is not None:
            raise self.error
        if authorization != VALID_KEY:
            raise SaasError(401, "invalid_api_key", "Invalid API key.")
        return (
            {"key_id": "key-id", "org_id": "org-test"},
            datetime(2027, 1, 1, tzinfo=UTC),
            None,
        )

    def record_usage(
        self, record: dict[str, Any], now: datetime, endpoint: str = ""
    ) -> None:
        pass

    def ready(self) -> bool:
        return self.ready_value


def _challenge_store() -> ChallengeStore:
    """A fakeredis-backed challenge store (no Redis server)."""
    return ChallengeStore(fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def auth_client() -> Any:
    app = create_app(
        store=MemoryJobStore(),
        engines=_stub_engines(),
        challenges=_challenge_store(),
    )
    with TestClient(app) as client:
        app.state.config = replace(app.state.config, auth_required=True)
        app.state.api_auth = FakeAuth()
        yield client


def test_health_is_public_but_minimal_when_auth_is_enabled(
    auth_client: TestClient,
) -> None:
    """Anonymous callers get the load-balancer signal only; engine
    flags, job counts, revision, and auth readiness stay private."""
    response = auth_client.get("/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]
    assert body["models"] is None
    assert body["jobs"] is None
    assert body["redis"] is None
    assert body["revision"] is None
    assert body["auth"] is None


def test_health_details_are_visible_to_a_valid_key(
    auth_client: TestClient,
) -> None:
    response = auth_client.get("/v1/health", headers={"Authorization": VALID_KEY})
    assert response.status_code == 200
    body = response.json()
    assert body["auth"] is True
    assert body["redis"] is True
    assert set(body["models"]) == {
        "face",
        "verify",
        "attributes",
        "antispoof",
        "ocr",
        "mrz",
        "barcode",
        "structured",
    }
    assert set(body["jobs"]) == {"queued", "running", "stored"}


def test_health_detail_check_is_quota_free(auth_client: TestClient) -> None:
    fake = UsageFakeAuth()
    auth_client.app.state.api_auth = fake
    auth_client.get("/v1/health", headers={"Authorization": VALID_KEY})
    assert fake.charge_flags == [False]
    assert fake.rate_flags == [False]
    assert fake.recorded == []


def test_health_authentication_skips_rate_and_quota_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    secret = "s" * 43
    record = {
        "key_id": "key-id",
        "org_id": "org-test",
        "prefix": "abcdefgh",
        "secret_hash": _auth._hash_secret(secret),
        "revoked_at": None,
        "expires_at": None,
        "plan": "free",
        "subscription_status": "free",
        "current_period_end": None,
        "cancel_at": None,
        "grace_until": None,
    }
    monkeypatch.setattr(resolver, "_resolve_record", lambda _prefix, _now: record)
    resolved = resolver.authenticate_and_enforce(
        VALID_KEY, charge_quota=False, charge_rate=False
    )
    assert resolved is not None
    keys = list(resolver._redis.keys())
    assert not [k for k in keys if k.startswith(("rl:", "quota:"))]
    resolver.authenticate_and_enforce(VALID_KEY, charge_quota=False)
    keys = list(resolver._redis.keys())
    assert [k for k in keys if k.startswith("rl:")]
    assert not [k for k in keys if k.startswith("quota:")]


@pytest.mark.parametrize(
    "path",
    ["/v1/analyze", "/v1/crop", "/v1/verify", "/v1/liveness/session"],
)
def test_auth_runs_before_multipart_body_parsing(
    auth_client: TestClient, path: str
) -> None:
    malformed = b"--b\r\nContent-Disposition: form-data\r\n\r\nx\r\n--b--\r\n"
    headers = {"Content-Type": "multipart/form-data; boundary=b"}
    unauthorized = auth_client.post(path, content=malformed, headers=headers)
    assert unauthorized.status_code == 401
    with_bad_key = auth_client.post(
        path,
        content=malformed,
        headers={**headers, "Authorization": "Bearer blz_live_abcdefgh." + "x" * 43},
    )
    assert with_bad_key.status_code == 401


def test_protected_route_requires_a_key(auth_client: TestClient) -> None:
    response = auth_client.post("/v1/analyze")
    assert response.status_code == 401
    assert response.json() == {
        "error": {
            "code": "invalid_api_key",
            "message": "Invalid API key.",
        }
    }


def test_jobs_route_requires_a_key(auth_client: TestClient) -> None:
    assert auth_client.get("/v1/jobs/abc").status_code == 401


def test_valid_key_reaches_normal_validation(auth_client: TestClient) -> None:
    response = auth_client.post("/v1/analyze", headers={"Authorization": VALID_KEY})
    assert response.status_code == 422


def test_plan_and_rate_errors_are_structured(auth_client: TestClient) -> None:
    auth_client.app.state.api_auth = FakeAuth(
        SaasError(403, "plan_required", "An active plan is required.")
    )
    response = auth_client.post("/v1/analyze", headers={"Authorization": VALID_KEY})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "plan_required"

    auth_client.app.state.api_auth = FakeAuth(
        SaasError(
            429, "quota_exceeded", "Monthly request limit reached.", retry_after=42
        )
    )
    response = auth_client.post("/v1/analyze", headers={"Authorization": VALID_KEY})
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "42"
    assert response.json()["error"]["code"] == "quota_exceeded"


def test_auth_unavailable_fails_closed(auth_client: TestClient) -> None:
    auth_client.app.state.api_auth = FakeAuth(
        SaasError(
            503, "auth_unavailable", "Authentication is temporarily unavailable."
        ),
        ready=False,
    )
    response = auth_client.post("/v1/analyze", headers={"Authorization": VALID_KEY})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "auth_unavailable"
    health = auth_client.get("/v1/health")
    assert health.status_code == 503
    assert health.json()["status"] == "degraded"


class UsageFakeAuth(FakeAuth):
    def __init__(self) -> None:
        super().__init__()
        self.recorded: list[tuple[dict[str, Any], datetime, str]] = []

    def authenticate_and_enforce(
        self,
        authorization: str | None,
        charge_quota: bool = True,
        charge_rate: bool = True,
    ) -> tuple[dict[str, Any], datetime, None]:
        self.charge_flags.append(charge_quota)
        self.rate_flags.append(charge_rate)
        return (
            {"key_id": "key_id", "org_id": "org-test"},
            datetime(2027, 1, 1, tzinfo=UTC),
            None,
        )

    def record_usage(
        self, record: dict[str, Any], now: datetime, endpoint: str = ""
    ) -> None:
        self.recorded.append((record, now, endpoint))


def test_usage_is_recorded_after_the_response(auth_client: TestClient) -> None:
    fake = UsageFakeAuth()
    auth_client.app.state.api_auth = fake
    response = auth_client.post(
        "/v1/liveness/challenge", headers={"Authorization": VALID_KEY}
    )
    assert response.status_code == 200
    assert fake.recorded == [
        (
            {"key_id": "key_id", "org_id": "org-test"},
            datetime(2027, 1, 1, tzinfo=UTC),
            "/v1/liveness/challenge",
        )
    ]


def test_failed_validation_is_not_metered(auth_client: TestClient) -> None:
    fake = UsageFakeAuth()
    auth_client.app.state.api_auth = fake
    failed = auth_client.post("/v1/analyze", headers={"Authorization": VALID_KEY})
    assert failed.status_code == 422
    assert fake.recorded == []
    ok = auth_client.post(
        "/v1/liveness/challenge", headers={"Authorization": VALID_KEY}
    )
    assert ok.status_code == 200
    assert len(fake.recorded) == 1


def test_authorization_parsing() -> None:
    prefix, secret = parse_authorization(VALID_KEY)
    assert prefix == "abcdefgh"
    assert secret == "s" * 43
    for bad in (
        None,
        "",
        "Bearer",
        "Bearer nope",
        "Bearer blz_live_short.s",
        "Bearer blz_live_abcdefgh.missingdot",
    ):
        with pytest.raises(SaasError) as exc:
            parse_authorization(bad)
        assert exc.value.code == "invalid_api_key"


def test_self_hosted_default_remains_open() -> None:
    app = create_app(store=MemoryJobStore(), engines=_stub_engines())
    with TestClient(app) as client:
        response = client.post("/v1/analyze")
        assert response.status_code == 422


def test_build_api_auth_requires_a_database_url() -> None:
    with pytest.raises(BlitzIDError, match="BLITZID_SAAS_DATABASE_URL"):
        build_api_auth("", "redis://localhost:6379/0")


def test_unknown_prefix_is_negatively_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    resolver._lookup_limit_per_minute = 1200
    calls: list[str] = []

    def missing(prefix: str) -> None:
        calls.append(prefix)

    monkeypatch.setattr(resolver, "_lookup", missing)
    key = "Bearer blz_live_unknown1." + "s" * 43
    for _ in range(2):
        with pytest.raises(SaasError) as exc:
            resolver.authenticate_and_enforce(key)
        assert exc.value.code == "invalid_api_key"
    assert calls == ["unknown1"]


def test_lookup_flood_is_rate_limited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    resolver._lookup_limit_per_minute = 1
    now = datetime(2027, 1, 1, 0, 0, 30, tzinfo=UTC)
    resolver._allow_lookup(now)
    with pytest.raises(SaasError) as exc:
        resolver._allow_lookup(now)
    assert exc.value.code == "auth_rate_limited"
    assert exc.value.status_code == 429
    assert exc.value.message == "Too many authentication attempts."


class _CrashingIncrRedis:
    """Delegates to Redis but drops the link after a direct INCR."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def incr(self, name: str) -> int:
        self._inner.incr(name)
        raise redis.ConnectionError("connection lost")


def test_lookup_counter_expiry_is_set_atomically() -> None:
    inner = fakeredis.FakeRedis(decode_responses=True)
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = _CrashingIncrRedis(inner)
    resolver._lookup_limit_per_minute = 10
    now = datetime(2027, 1, 1, 0, 0, 30, tzinfo=UTC)
    resolver._allow_lookup(now)
    key = f"authlookup:{int(now.timestamp()) // 60}"
    assert int(inner.get(key)) == 1
    assert int(inner.ttl(key)) > 0


def test_rate_counter_expiry_is_set_atomically() -> None:
    inner = fakeredis.FakeRedis(decode_responses=True)
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = _CrashingIncrRedis(inner)
    now = datetime(2027, 1, 1, 0, 0, 30, tzinfo=UTC)
    resolver._enforce_limits({"key_id": "key-1", "org_id": "org-1"}, None, 10, now)
    minute = int(now.timestamp()) // 60
    key = f"rl:org-1:{minute}"
    assert int(inner.get(key)) == 1
    assert int(inner.ttl(key)) > 0


def test_budget_since_normalizes_non_utc_plan_change_day() -> None:
    changed = datetime(2027, 1, 1, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
    record = {"plan_changed_at": changed.isoformat()}
    now = datetime(2027, 1, 2, 12, tzinfo=UTC)
    assert _auth._budget_since(record, now) == date(2027, 1, 2)


def test_unknown_prefixes_do_not_consume_the_lookup_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S2: a random-key flood must never 429 a valid key."""
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    # Budget for exactly the two legitimate lookups below (initial auth +
    # post-invalidation re-auth): the flood must not consume any of it.
    resolver._lookup_limit_per_minute = 2
    secret = "s" * 43
    record = {
        "key_id": "key-id",
        "org_id": "org-test",
        "prefix": "abcdefgh",
        "secret_hash": _auth._hash_secret(secret),
        "revoked_at": None,
        "expires_at": None,
        "plan": "free",
        "subscription_status": "free",
        "current_period_end": None,
        "cancel_at": None,
        "grace_until": None,
    }

    def lookup(prefix: str) -> dict[str, Any] | None:
        return record if prefix == "abcdefgh" else None

    monkeypatch.setattr(resolver, "_lookup", lookup)
    monkeypatch.setattr(resolver, "_usage_counts", lambda _org_id, _now, _since: (0, 0))
    # The known-prefix filter is synced and contains the valid key's prefix.
    resolver._replace_known_prefixes(["abcdefgh"])

    valid_key = "Bearer blz_live_abcdefgh." + secret
    assert resolver.authenticate_and_enforce(valid_key) is not None
    for index in range(50):
        flooded = "Bearer blz_live_" + f"{index:08d}" + "." + "s" * 43
        with pytest.raises(SaasError) as exc:
            resolver.authenticate_and_enforce(flooded)
        assert exc.value.code == "invalid_api_key"
        assert exc.value.status_code == 401

    # The valid key still authenticates after the flood, both from its
    # cache entry and after a webhook-style invalidation forced a miss.
    assert resolver.authenticate_and_enforce(valid_key) is not None
    resolver._redis.delete("apikey:abcdefgh")
    assert resolver.authenticate_and_enforce(valid_key) is not None


def test_unknown_prefix_fails_open_while_the_prefix_set_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before any sync, unknown prefixes fall back to the budgeted lookup."""
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    resolver._lookup_limit_per_minute = 1200
    calls: list[str] = []

    def missing(prefix: str) -> None:
        calls.append(prefix)

    monkeypatch.setattr(resolver, "_lookup", missing)
    with pytest.raises(SaasError) as exc:
        resolver.authenticate_and_enforce("Bearer blz_live_unknown1." + "s" * 43)
    assert exc.value.code == "invalid_api_key"
    assert calls == ["unknown1"]


def test_unknown_prefix_is_rejected_when_an_empty_set_is_synced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    calls: list[str] = []

    def missing(prefix: str) -> None:
        calls.append(prefix)

    monkeypatch.setattr(resolver, "_lookup", missing)
    resolver._replace_known_prefixes([])
    with pytest.raises(SaasError) as exc:
        resolver.authenticate_and_enforce("Bearer blz_live_unknown1." + "s" * 43)
    assert exc.value.code == "invalid_api_key"
    assert calls == []


def _record(prefix: str) -> dict[str, Any]:
    return {
        "key_id": f"key-{prefix}",
        "org_id": f"org-{prefix}",
        "prefix": prefix,
        "secret_hash": _auth._hash_secret("s" * 43),
        "revoked_at": None,
        "expires_at": None,
        "plan": "free",
        "subscription_status": "free",
        "current_period_end": None,
        "cancel_at": None,
        "grace_until": None,
        "plan_changed_at": None,
        "usage_base": 0,
    }


def test_known_prefix_filter_recovers_after_redis_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A flush clears the ready marker; valid keys stay usable via lookup."""
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    resolver._lookup_limit_per_minute = 1200
    records = {prefix: _record(prefix) for prefix in ("aaaaaaaa", "bbbbbbbb")}
    monkeypatch.setattr(resolver, "_lookup", records.get)
    monkeypatch.setattr(resolver, "_usage_counts", lambda _org_id, _now, _since: (0, 0))
    resolver._replace_known_prefixes(list(records))
    resolver._redis.flushall()

    for prefix in records:
        key = f"Bearer blz_live_{prefix}." + "s" * 43
        assert resolver.authenticate_and_enforce(key) is not None
    assert not resolver._redis.exists("keyprefixes:ready")
    assert resolver._redis.smembers("keyprefixes") == set(records)


class _FakeCursor:
    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, _query: str) -> None:
        return None

    def fetchall(self) -> list[tuple[str]]:
        return [("livepref",)]


class _FakeConnection:
    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor()


class _FakePool:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error

    def connection(self) -> _FakeConnection:
        if self._error is not None:
            raise self._error
        return _FakeConnection()


def test_sync_known_prefixes_replaces_the_set_and_marks_ready() -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    resolver._sync_errors = (RuntimeError,)
    resolver._redis.sadd("keyprefixes", "stale")
    resolver._pool = _FakePool()

    resolver._sync_known_prefixes()

    assert resolver._redis.smembers("keyprefixes") == {"livepref"}
    assert resolver._redis.exists("keyprefixes:ready")

    resolver._redis.flushall()
    resolver._pool = _FakePool(RuntimeError("database down"))
    resolver._sync_known_prefixes()
    assert resolver._redis.smembers("keyprefixes") == set()
    assert not resolver._redis.exists("keyprefixes:ready")


def test_per_minute_rate_limit_is_shared_per_organization() -> None:
    """Two keys of one organization share a single per-minute budget."""
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    now = datetime(2027, 1, 1, 0, 0, 30, tzinfo=UTC)
    minute = int(now.timestamp()) // 60
    first = {"key_id": "key-1", "org_id": "org-a"}
    second = {"key_id": "key-2", "org_id": "org-a"}
    other = {"key_id": "key-3", "org_id": "org-b"}
    resolver._enforce_limits(first, None, 2, now)
    resolver._enforce_limits(second, None, 2, now)
    for record in (first, second):
        with pytest.raises(SaasError) as exc:
            resolver._enforce_limits(record, None, 2, now)
        assert exc.value.code == "rate_limited"
        assert exc.value.org_id == "org-a"
    # The counter is keyed by organization, and other orgs keep
    # their own independent budget.
    assert resolver._redis.get(f"rl:org-a:{minute}") == "4"
    assert resolver._redis.get(f"rl:org-b:{minute}") is None
    resolver._enforce_limits(other, None, 2, now)
    assert resolver._redis.get(f"rl:org-b:{minute}") == "1"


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
    assert _entitled(record, end - timedelta(seconds=1))
    assert _auth._effective_plan(record, end - timedelta(seconds=1)) == "starter"
    # Past the paid period the free floor applies immediately, so keys
    # keep working at Free limits until the subscription events land.
    assert _entitled(record, end)
    assert _auth._effective_plan(record, end) == "free"
    assert _auth._budget_since(record, end) == date(2027, 1, 1)


def test_entitlement_survives_only_the_renewal_buffer() -> None:
    end = datetime(2027, 1, 1, tzinfo=UTC)
    record = {
        "plan": "starter",
        "subscription_status": "active",
        "current_period_end": end,
    }
    assert _entitled(record, end - timedelta(seconds=1))
    assert _entitled(record, end)
    assert _entitled(record, end + timedelta(minutes=30))
    assert not _entitled(record, end + timedelta(hours=1, seconds=1))


def test_unknown_period_end_leaves_the_status_in_charge() -> None:
    active = {"plan": "starter", "subscription_status": "active"}
    assert _entitled(active, datetime(2027, 1, 1, tzinfo=UTC))
    lapsed = {
        "plan": "starter",
        "subscription_status": "past_due",
        "grace_until": datetime(2027, 1, 2, tzinfo=UTC).isoformat(),
    }
    assert _entitled(lapsed, datetime(2027, 1, 1, tzinfo=UTC))
    assert not _entitled(lapsed, datetime(2027, 1, 3, tzinfo=UTC))


def test_free_plan_is_entitled_at_its_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert PLAN_LIMITS["free"] == (100, 10)
    now = datetime(2027, 1, 1, tzinfo=UTC)
    assert _entitled({"plan": "free", "subscription_status": "free"}, now)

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


def _load_web_plans() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "web" / "app" / "plans.py"
    spec = importlib.util.spec_from_file_location("web_plans", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_web_plan_limits_match_api_enforcement() -> None:
    """The dashboard must show the same plans and limits the API enforces."""
    web_plans = _load_web_plans()
    assert set(web_plans.PLANS) == set(PLAN_LIMITS)
    for plan, (quota, per_minute) in PLAN_LIMITS.items():
        assert web_plans.PLANS[plan].request_quota == quota
        assert web_plans.PLANS[plan].requests_per_minute == per_minute


def _load_web_entitlement() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "web" / "app" / "entitlement.py"
    spec = importlib.util.spec_from_file_location("web_entitlement", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_web_cache() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "web" / "app" / "cache.py"
    spec = importlib.util.spec_from_file_location("web_cache", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_web_cache_invalidates_api_key_cache_entries() -> None:
    """The web invalidator and the API resolver must share key namespaces."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = redis_client
    org_id = "00000000-0000-0000-0000-000000000001"
    resolver._cache_set("abcdefgh", {"org_id": org_id, "key_id": "key_id"})
    assert redis_client.exists("apikey:abcdefgh")

    cache = _load_web_cache().KeyCache(redis_client)
    cache.invalidate_org(org_id)

    assert not redis_client.exists("apikey:abcdefgh")
    assert not redis_client.exists(f"orgkeys:{org_id}")


def test_web_cache_registers_known_prefixes() -> None:
    """The web key-register hooks and the API filter share one set."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    cache = _load_web_cache().KeyCache(redis_client)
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
    web = _load_web_entitlement()
    now = datetime(2027, 1, 1, tzinfo=UTC)
    # The period values include the exact buffer boundary, so a drifted
    # value in either mirror diverges here.
    cells = product(
        ("free", "starter", "pro", "enterprise", "none"),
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
        assert _entitled(record, now) == web.entitled(
            plan, status, cancel_at, grace, period_end, now
        ), (plan, status, cancel_at, grace, period_end)
        assert _auth._effective_plan(record, now) == web.effective_plan(
            plan, status, cancel_at, now
        ), (plan, status, cancel_at)


def test_web_budget_since_matches_api_enforcement() -> None:
    """The dashboard and API must agree on the plan's budget window."""
    web = _load_web_entitlement()
    now = datetime(2027, 1, 10, tzinfo=UTC)
    for changed in (None, now - timedelta(days=20), now - timedelta(hours=1)):
        for cancel_at in (None, now - timedelta(days=3), now + timedelta(days=3)):
            record = {
                "plan": "starter",
                "subscription_status": "active",
                "plan_changed_at": changed.isoformat() if changed else None,
                "cancel_at": cancel_at.isoformat() if cancel_at else None,
            }
            assert _auth._budget_since(record, now) == web.budget_since(
                changed, cancel_at, now
            ), (changed, cancel_at)


def test_web_budget_used_matches_api_enforcement() -> None:
    """The dashboard and API must agree on the plan's quota budget."""
    web = _load_web_entitlement()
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
        assert _auth._budget_used(*args) == web.budget_used(*args), args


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

    auth_client.post("/v1/liveness/challenge", headers={"Authorization": VALID_KEY})
    assert len(fake.recorded) == 1
    assert fake.charge_flags == [False, True]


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


class OrgFakeAuth:
    """Fake resolver binding whole keys to organizations."""

    _ORG_BY_KEY: ClassVar[dict[str, str]] = {
        KEY_A: "org-a",
        KEY_A_ROTATED: "org-a",
        KEY_B: "org-b",
    }

    def authenticate_and_enforce(
        self,
        authorization: str | None,
        charge_quota: bool = True,
        charge_rate: bool = True,
    ) -> tuple[dict[str, Any], datetime, None]:
        org = self._ORG_BY_KEY.get(authorization or "")
        if org is None:
            raise SaasError(401, "invalid_api_key", "Invalid API key.")
        return (
            {"key_id": "key-id", "org_id": org},
            datetime(2027, 1, 1, tzinfo=UTC),
            None,
        )

    def record_usage(
        self, record: dict[str, Any], now: datetime, endpoint: str = ""
    ) -> None:
        pass

    def ready(self) -> bool:
        return True


@contextmanager
def _org_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Auth-enabled client with workers disabled for deterministic jobs."""
    monkeypatch.setenv("BLITZID_API_MAX_CONCURRENT_JOBS", "0")
    app = create_app(store=MemoryJobStore(), engines=_stub_engines())
    with TestClient(app) as client:
        app.state.config = replace(app.state.config, auth_required=True)
        app.state.api_auth = OrgFakeAuth()
        yield client


def _submit_job(client: TestClient, key: str) -> str:
    response = client.post(
        "/v1/analyze",
        files={"image": ("doc.png", _tiny_image_bytes(), "image/png")},
        data={"types": "face"},
        headers={"Authorization": key},
    )
    assert response.status_code == 202
    return response.json()["job_id"]


def _poll_job(client: TestClient, key: str, job_id: str) -> Any:
    return client.get(f"/v1/jobs/{job_id}", headers={"Authorization": key})


def _finish_job(client: TestClient, job_id: str) -> None:
    """Run the queued job to a stored result without any client read."""
    store = client.app.state.store
    claimed = store.claim()
    assert claimed is not None and claimed.job_id == job_id
    store.write_result(claimed.job_id, claimed.token, {"state": "done", "face": {}})


def test_same_org_rotated_key_reads_the_result() -> None:
    app = create_app(store=MemoryJobStore(), engines=_stub_engines())
    with TestClient(app) as client:
        app.state.config = replace(app.state.config, auth_required=True)
        app.state.api_auth = OrgFakeAuth()
        job_id = _submit_job(client, KEY_A)
        deadline = time.monotonic() + 5.0
        while True:
            response = _poll_job(client, KEY_A_ROTATED, job_id)
            assert response.status_code == 200
            body = response.json()
            if body.get("status") in ("done", "failed"):
                break
            assert time.monotonic() < deadline, "job did not complete in time"
            time.sleep(0.02)
        assert body["status"] == "done"
        assert "face" in body


def test_owner_still_sees_410_after_the_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        _finish_job(client, job_id)
        assert _poll_job(client, KEY_A, job_id).status_code == 200
        assert _poll_job(client, KEY_A, job_id).status_code == 410
        assert _poll_job(client, KEY_A_ROTATED, job_id).status_code == 410


def test_other_org_gets_404_without_consuming_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        _finish_job(client, job_id)
        intruder = _poll_job(client, KEY_B, job_id)
        unknown = _poll_job(client, KEY_B, "does-not-exist")
        assert intruder.status_code == 404
        assert intruder.json() == unknown.json()
        assert _poll_job(client, KEY_A, job_id).json() == {
            "status": "done",
            "face": {},
        }


def test_other_org_cannot_see_the_job_while_it_is_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        assert _poll_job(client, KEY_B, job_id).status_code == 404
        assert _poll_job(client, KEY_A, job_id).json() == {"status": "queued"}


def test_other_org_cannot_see_the_job_while_it_is_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        assert client.app.state.store.claim() is not None
        assert _poll_job(client, KEY_B, job_id).status_code == 404
        assert _poll_job(client, KEY_A, job_id).json() == {"status": "running"}


def test_other_org_cannot_see_the_job_after_it_is_claimed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        _finish_job(client, job_id)
        assert _poll_job(client, KEY_A, job_id).status_code == 200
        assert _poll_job(client, KEY_A, job_id).status_code == 410
        assert _poll_job(client, KEY_B, job_id).status_code == 404
        assert (
            _poll_job(client, KEY_B, job_id).json()
            == _poll_job(client, KEY_B, "does-not-exist").json()
        )


def test_legacy_job_without_an_owner_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        store = client.app.state.store
        store.submit("legacy-job", _tiny_image_bytes(), ["face"])
        claimed = store.claim()
        assert claimed is not None
        store.write_result(claimed.job_id, claimed.token, {"state": "done"})
        assert _poll_job(client, KEY_A, "legacy-job").status_code == 404
        assert store.get("legacy-job").status == "done"


def test_organization_comes_from_the_key_not_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        response = client.post(
            "/v1/analyze",
            files={"image": ("doc.png", _tiny_image_bytes(), "image/png")},
            data={"types": "face", "org": "org-b"},
            headers={"Authorization": KEY_A, "X-Organization": "org-b"},
        )
        assert response.status_code == 202
        _finish_job(client, response.json()["job_id"])
        assert _poll_job(client, KEY_B, response.json()["job_id"]).status_code == 404
        assert _poll_job(client, KEY_A, response.json()["job_id"]).json() == {
            "status": "done",
            "face": {},
        }


def test_health_with_missing_auth_resolver_is_degraded(
    auth_client: TestClient,
) -> None:
    auth_client.app.state.api_auth = None
    response = auth_client.get("/v1/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
