"""Hosted API-key enforcement tests (fake resolver, no Postgres)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import fakeredis
import pytest
from api_auth_support import (
    VALID_KEY,
    FakeAuth,
    UsageFakeAuth,
    _CrashingIncrRedis,
    _FakePool,
    _record,
    auth_client,
)
from api_fakes import MemoryJobStore, _stub_engines
from fastapi.testclient import TestClient

from blitzid.api import _auth, _entitlement
from blitzid.api._app import create_app
from blitzid.api._auth import SaasError, build_api_auth, parse_authorization
from blitzid.exceptions import BlitzIDError

__all__ = ["auth_client"]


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
    assert _entitlement.budget_since(record, now) == date(2027, 1, 2)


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

    assert not list(resolver._redis.scan_iter(match="apikey_miss:*"))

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


def test_revoked_or_expired_prefix_is_retired_from_the_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = object.__new__(_auth.PostgresApiAuth)
    resolver._redis = fakeredis.FakeRedis(decode_responses=True)
    resolver._lookup_limit_per_minute = 1200
    prefix = "expired1"
    secret = "s" * 43
    record = {
        "key_id": "key-id",
        "org_id": "org-test",
        "prefix": prefix,
        "secret_hash": _auth._hash_secret(secret),
        "revoked_at": "2027-01-01T00:00:00+00:00",
        "expires_at": None,
        "plan": "free",
        "subscription_status": "free",
        "current_period_end": None,
        "cancel_at": None,
        "grace_until": None,
    }
    calls: list[str] = []

    def lookup(candidate: str) -> dict[str, Any] | None:
        calls.append(candidate)
        return record

    monkeypatch.setattr(resolver, "_lookup", lookup)
    resolver._replace_known_prefixes([prefix])
    resolver._redis.sadd("orgkeys:org-test", prefix)
    key = f"Bearer blz_live_{prefix}.{secret}"

    for _ in range(2):
        with pytest.raises(SaasError) as exc:
            resolver.authenticate_and_enforce(key)
        assert exc.value.code == "invalid_api_key"
    assert calls == [prefix]
    assert not resolver._redis.sismember("keyprefixes", prefix)
    assert not resolver._redis.exists(f"apikey:{prefix}")
    assert not resolver._redis.sismember("orgkeys:org-test", prefix)
