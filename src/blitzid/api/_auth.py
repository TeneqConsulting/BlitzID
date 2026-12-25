"""Hosted API-key authentication, rate limits, and monthly quotas.

Self-hosted deployments leave ``BLITZID_API_AUTH_REQUIRED=0`` (the
default); the dependency then does nothing and no Postgres is needed.
Hosted deployments set it to 1, provide ``BLITZID_SAAS_DATABASE_URL``,
and the resolver fails closed when the key store or Redis is down.

``PLAN_LIMITS`` is the single enforcement source for quotas and rate
limits. The web dashboard mirrors the same numbers in
``web/app/plans.py``; a contract test in ``tests/test_api_auth.py``
fails when the two drift.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib
import json
import logging
import secrets
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, cast

import redis
from fastapi import Header, Request

from blitzid.api._routes import UNMETERED_ENDPOINTS
from blitzid.exceptions import BlitzIDError

_LOG = logging.getLogger(__name__)

_KEY_PREFIX = "blz_live_"

#: Unknown-key cache TTL and the default cap on cache-miss database
#: lookups (overridable via ``BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE``).
_MISS_CACHE_SECONDS = 30
_DEFAULT_LOOKUP_LIMIT_PER_MINUTE = 1200
_QUOTA_RESERVATION_SECONDS = 15 * 60
_QUOTA_COUNTER_TTL_SECONDS = 35 * 24 * 3600
_QUOTA_TRANSACTION_ATTEMPTS = 16
_COUNTER_TTL_SECONDS = 120

#: Redis set of live key prefixes, maintained by the dashboard on key
#: create/revoke/delete and replaced atomically from the database at
#: startup. ``_KNOWN_PREFIXES_READY_KEY`` marks a complete sync; without
#: it the resolver fails open so a flushed Redis cannot lock out valid
#: keys. Prefixes absent from a ready set are rejected without a
#: database query, so random-key floods cannot consume the shared
#: lookup budget that protects Postgres for real keys.
_KNOWN_PREFIXES_KEY = "keyprefixes"
_KNOWN_PREFIXES_READY_KEY = "keyprefixes:ready"

#: Monthly request quota and per-minute rate limit per plan (``None`` =
#: unlimited). Enforced here; mirrored for display by the web dashboard.
PLAN_LIMITS: dict[str, tuple[int | None, int | None]] = {
    "free": (100, 10),
    "starter": (2_500, 60),
    "pro": (12_500, 300),
    "scale": (50_000, 600),
    "enterprise": (None, None),
}


class SaasError(Exception):
    """Structured, fail-closed auth/limit error ready for JSON output.

    ``org_id`` is set only for enforcement errors raised after the key
    authenticated (plan, rate, quota); unauthenticated errors carry no
    organization so they are never attributed to one.
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        retry_after: int | None = None,
        org_id: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.org_id = org_id


def _invalid() -> SaasError:
    return SaasError(401, "invalid_api_key", "Invalid API key.")


def parse_authorization(value: str | None) -> tuple[str, str]:
    """Split ``Bearer blz_live_<prefix>.<secret>`` into its two halves."""
    if not value or not value.lower().startswith("bearer "):
        raise _invalid()
    key = value[7:].strip()
    if not key.startswith(_KEY_PREFIX):
        raise _invalid()
    rest = key[len(_KEY_PREFIX) :]
    prefix, sep, secret = rest.partition(".")
    if not sep or len(prefix) != 8 or len(secret) < 20:
        raise _invalid()
    return prefix, secret


def _hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _as_utc(value: Any) -> datetime | None:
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


#: Mirrors ``web/app/entitlement.py`` — kept in sync by the contract test.
_RENEWAL_BUFFER = timedelta(hours=1)

#: Statuses where the subscription grants no paid access: ended, unpaid,
#: paused, or still waiting for a first payment to settle.
_UNUSABLE_STATUSES = frozenset(
    {"canceled", "incomplete", "incomplete_expired", "unpaid", "paused"}
)


def _subscription_over(status: Any, cancel_at: datetime | None, now: datetime) -> bool:
    """Whether no usable paid subscription remains."""
    return (cancel_at is not None and cancel_at <= now) or status in _UNUSABLE_STATUSES


def _effective_plan(record: dict[str, Any], now: datetime) -> str:
    """Plan to serve right now; Free once a self-serve subscription is over.

    Mirrors ``web/app/entitlement.py``'s ``effective_plan``.
    """
    plan = record.get("plan")
    if plan not in PLAN_LIMITS:
        return "none"
    if plan == "free" or plan == "enterprise":
        return str(plan)
    cancel_at = _as_utc(record.get("cancel_at"))
    if _subscription_over(record.get("subscription_status"), cancel_at, now):
        return "free"
    return str(plan)


def _paid_entitled(record: dict[str, Any], now: datetime) -> bool:
    """Whether a live paid subscription grants access at ``now``."""
    cancel_at = _as_utc(record.get("cancel_at"))
    if cancel_at is not None and cancel_at <= now:
        return False
    status = record.get("subscription_status")
    if status not in {"active", "trialing"}:
        grace = _as_utc(record.get("grace_until"))
        return status == "past_due" and grace is not None and grace > now
    period_end = _as_utc(record.get("current_period_end"))
    if period_end is None:
        return True
    return now <= period_end + _RENEWAL_BUFFER


def _entitled(record: dict[str, Any], now: datetime) -> bool:
    """Whether the key's organization may use the API at ``now``.

    Mirrors ``web/app/entitlement.py``'s ``entitled``.
    """
    plan = _effective_plan(record, now)
    if plan == "none":
        return False
    if plan == "free":
        return True
    return _paid_entitled(record, now)


def _budget_anchor(record: dict[str, Any], now: datetime) -> datetime | None:
    """Instant the current quota budget began, if one is recorded."""
    changed = _as_utc(record.get("plan_changed_at"))
    cancel_at = _as_utc(record.get("cancel_at"))
    if (
        cancel_at is not None
        and cancel_at <= now
        and (changed is None or cancel_at > changed)
    ):
        return cancel_at
    return changed


def _budget_since(record: dict[str, Any], now: datetime) -> date:
    """First day counted against the current plan's monthly quota.

    Metered usage before the plan change (or before the paid period's
    end, at the free floor) belonged to the previous plan. Mirrors
    ``web/app/entitlement.py``'s ``budget_since``.
    """
    anchor = _budget_anchor(record, now)
    return anchor.date() if anchor is not None else date.min


def _budget_used(
    month_total: int,
    after_window: int,
    usage_base: int,
    plan_changed_at: datetime | None,
    window_start: date,
    now: datetime,
) -> int:
    """Requests counted against the current plan's quota.

    Mirrors ``web/app/entitlement.py``'s ``budget_used``.
    """
    if plan_changed_at is not None and window_start == plan_changed_at.date():
        if (plan_changed_at.year, plan_changed_at.month) == (now.year, now.month):
            return max(month_total - usage_base, 0)
        return month_total
    return after_window


class PostgresApiAuth:
    """Postgres lookup + Redis cache + rate/quota enforcement.

    Args:
        database_url: Postgres DSN of the key store.
        redis_url: Redis used for caching and limit counters.
        lookup_limit_per_minute: Cap on cache-miss key lookups per
            minute, shared across all tenants (the Postgres-protection
            dial; raise it when legitimate tenant misses outgrow it).
    """

    def __init__(
        self,
        database_url: str,
        redis_url: str,
        lookup_limit_per_minute: int = _DEFAULT_LOOKUP_LIMIT_PER_MINUTE,
    ) -> None:
        try:
            psycopg = importlib.import_module("psycopg")
            psycopg_rows = importlib.import_module("psycopg.rows")
            psycopg_pool = importlib.import_module("psycopg_pool")
        except ImportError as e:
            raise BlitzIDError(
                "hosted API auth requires psycopg[binary] and psycopg-pool; "
                "install the blitzid `api` extra"
            ) from e
        self._dict_row = psycopg_rows.dict_row
        self._pool = psycopg_pool.ConnectionPool(
            database_url, min_size=1, max_size=4, timeout=2, open=False
        )
        self._pool.open(wait=False)
        self._redis = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_timeout=2,
            socket_connect_timeout=2,
        )
        self._lookup_limit_per_minute = lookup_limit_per_minute
        self._sync_errors: tuple[type[Exception], ...] = (
            psycopg.Error,
            redis.RedisError,
        )
        self._sync_known_prefixes()

    def _sync_known_prefixes(self) -> None:
        """Replace the known-prefix set from the key store at startup.

        The Redis set and its ready marker are written in one
        transaction so readers never see a partial or stale snapshot.
        Best effort: when the database or Redis is unavailable at
        startup, the ready marker stays absent, the resolver fails open
        for unknown prefixes (see ``_prefix_known``), and the lookup
        budget alone protects Postgres, exactly as before this set
        existed.
        """
        try:
            with self._pool.connection() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                        SELECT prefix FROM api_keys
                        WHERE revoked_at IS NULL
                          AND (expires_at IS NULL OR expires_at > now())
                    """
                )
                prefixes = [str(row[0]) for row in cur.fetchall()]
            self._replace_known_prefixes(prefixes)
        except self._sync_errors as exc:
            _LOG.warning("known-prefix sync failed: %s", type(exc).__name__)

    def _replace_known_prefixes(self, prefixes: list[str]) -> None:
        """Atomically replace the known-prefix set and mark it complete."""
        pipe = self._redis.pipeline(transaction=True)
        pipe.delete(_KNOWN_PREFIXES_KEY)
        if prefixes:
            pipe.sadd(_KNOWN_PREFIXES_KEY, *prefixes)
        pipe.set(_KNOWN_PREFIXES_READY_KEY, "1")
        pipe.execute()

    def close(self) -> None:
        self._pool.close()
        self._redis.close()

    def ready(self) -> bool:
        try:
            with self._pool.connection() as conn:
                conn.execute("SELECT cancel_at FROM organizations LIMIT 0")
            self._redis.ping()
        except Exception:
            return False
        return True

    def authenticate_and_enforce(
        self,
        authorization: str | None,
        charge_quota: bool = True,
        charge_rate: bool = True,
    ) -> tuple[dict[str, Any], datetime, str | None] | None:
        """Authenticate a key and enforce plan, rate, and quota limits.

        Args:
            authorization: The raw ``Authorization`` header value.
            charge_quota: Whether the request is subject to the monthly
                quota check. Usage (and the counter increment) is recorded
                only after a successful metered response.
            charge_rate: Whether the request counts against the per-minute
                rate limit. Health detail checks pass False so monitoring
                does not consume a key's rate budget.

        Returns:
            The cached key record, request time, and an optional quota
            reservation token. Successful metered responses complete the
            reservation; unsuccessful responses release it.

        Raises:
            SaasError: ``401`` invalid key, ``403`` no active plan,
                ``429`` rate or quota exceeded, ``503`` enforcement
                backend unavailable (fails closed).
        """
        prefix, secret = parse_authorization(authorization)
        now = datetime.now(UTC)
        record = self._resolve_record(prefix, now)
        expected = str(record.get("secret_hash", ""))
        if not hmac.compare_digest(_hash_secret(secret), expected):
            raise _invalid()
        if record.get("revoked_at") is not None:
            raise _invalid()
        expires = _as_utc(record.get("expires_at"))
        if expires is not None and expires <= now:
            raise _invalid()
        if not _entitled(record, now):
            raise SaasError(
                403,
                "plan_required",
                "An active plan is required.",
                org_id=str(record.get("org_id") or ""),
            )
        quota, per_minute = PLAN_LIMITS[_effective_plan(record, now)]
        if not charge_quota:
            quota = None
        if not charge_rate:
            per_minute = None
        reservation = self._enforce_limits(record, quota, per_minute, now)
        return record, now, reservation

    def _resolve_record(self, prefix: str, now: datetime) -> dict[str, Any]:
        """Return the cached key record, looking it up once on a miss.

        Raises:
            SaasError: ``401`` when the key is unknown or negatively
                cached.
        """
        record = self._cache_get(prefix)
        if record is not None:
            return record
        if self._cache_is_missing(prefix):
            raise _invalid()
        if not self._prefix_known(prefix):
            # A prefix the key store has never issued: reject it without
            # a database query so random-key floods cannot exhaust the
            # shared lookup budget that valid keys depend on.
            self._cache_mark_missing(prefix)
            raise _invalid()
        self._allow_lookup(now)
        record = self._lookup(prefix)
        if record is None:
            self._cache_mark_missing(prefix)
            raise _invalid()
        self._cache_set(prefix, record)
        return record

    def _prefix_known(self, prefix: str) -> bool:
        """Whether the prefix may belong to a live key.

        Fails open while no complete prefix-set sync is marked ready (for
        example after a Redis restart) or on Redis errors: the budgeted
        Postgres lookup then protects the database exactly as before.
        """
        try:
            if not self._redis.exists(_KNOWN_PREFIXES_READY_KEY):
                return True
            return bool(self._redis.sismember(_KNOWN_PREFIXES_KEY, prefix))
        except redis.RedisError:
            return True

    def _lookup(self, prefix: str) -> dict[str, Any] | None:
        try:
            with (
                self._pool.connection() as conn,
                conn.cursor(row_factory=self._dict_row) as cur,
            ):
                cur.execute(
                    """
                        SELECT k.id::text AS key_id,
                               k.org_id::text AS org_id,
                               k.prefix,
                               k.secret_hash,
                               k.revoked_at,
                               k.expires_at,
                               o.plan,
                               o.subscription_status,
                               o.current_period_end,
                               o.cancel_at,
                               o.grace_until,
                               o.plan_changed_at,
                               o.usage_base
                        FROM api_keys k
                        JOIN organizations o ON o.id = k.org_id
                        WHERE k.prefix = %s
                        """,
                    (prefix,),
                )
                row = cur.fetchone()
        except Exception as exc:
            _LOG.error("API-key lookup failed: %s", exc)
            raise SaasError(
                503,
                "auth_unavailable",
                "Authentication is temporarily unavailable.",
            ) from exc
        return cast(dict[str, Any] | None, row)

    def _cache_get(self, prefix: str) -> dict[str, Any] | None:
        try:
            raw = self._redis.get(f"apikey:{prefix}")
        except redis.RedisError:
            return None
        if not raw:
            return None
        try:
            return cast(dict[str, Any], json.loads(raw))
        except ValueError:
            return None

    def _cache_set(self, prefix: str, record: dict[str, Any]) -> None:
        payload: dict[str, Any] = {}
        for key, value in record.items():
            if isinstance(value, datetime):
                payload[key] = value.isoformat()
            else:
                payload[key] = value
        org_id = str(record.get("org_id", ""))
        try:
            self._redis.delete(f"apikey_miss:{prefix}")
            self._redis.set(f"apikey:{prefix}", json.dumps(payload), ex=60)
            # Belt and braces: a successful lookup proves the prefix is
            # live, so record it for the unknown-prefix filter.
            self._redis.sadd(_KNOWN_PREFIXES_KEY, prefix)
            if org_id:
                self._redis.sadd(f"orgkeys:{org_id}", prefix)
                self._redis.expire(f"orgkeys:{org_id}", 8 * 24 * 3600)
        except redis.RedisError as exc:
            _LOG.warning("API-key cache write failed: %s", exc)

    def _cache_is_missing(self, prefix: str) -> bool:
        try:
            return bool(self._redis.exists(f"apikey_miss:{prefix}"))
        except redis.RedisError:
            return False

    def _cache_mark_missing(self, prefix: str) -> None:
        with contextlib.suppress(redis.RedisError):
            self._redis.set(f"apikey_miss:{prefix}", "1", ex=_MISS_CACHE_SECONDS)

    def _increment_counter(self, key: str) -> int:
        """Increment a minute counter and set its expiry in one transaction."""
        with self._redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, _COUNTER_TTL_SECONDS, nx=True)
            return int(pipe.execute()[0])

    def _allow_lookup(self, now: datetime) -> None:
        key = f"authlookup:{int(now.timestamp()) // 60}"
        try:
            count = self._increment_counter(key)
        except redis.RedisError as exc:
            raise SaasError(
                503,
                "auth_unavailable",
                "Authentication is temporarily unavailable.",
            ) from exc
        if count > self._lookup_limit_per_minute:
            raise SaasError(
                429,
                # Distinct from the tenant ``rate_limited`` contract: this
                # is authentication-layer protection, not a plan limit.
                "auth_rate_limited",
                "Too many authentication attempts.",
                retry_after=60,
            )

    def _enforce_limits(
        self,
        record: dict[str, Any],
        quota: int | None,
        per_minute: int | None,
        now: datetime,
    ) -> str | None:
        org_id = str(record["org_id"])
        try:
            if per_minute is not None:
                # The published per-minute limit binds the organization, not
                # each key: every active key of one org shares this counter.
                minute = int(now.timestamp()) // 60
                rate_key = f"rl:{org_id}:{minute}"
                count = self._increment_counter(rate_key)
                if count > per_minute:
                    raise SaasError(
                        429,
                        "rate_limited",
                        "Too many requests.",
                        retry_after=60 - (int(now.timestamp()) % 60),
                        org_id=org_id,
                    )
            if quota is not None:
                return self._reserve_quota(record, quota, now)
            return None
        except redis.RedisError as exc:
            _LOG.error("rate limiting unavailable: %s", exc)
            raise SaasError(
                503,
                "rate_limit_unavailable",
                "Rate limiting is temporarily unavailable.",
                org_id=org_id,
            ) from exc

    @staticmethod
    def _quota_key(org_id: str, now: datetime, anchor: datetime | None) -> str:
        # The full instant separates same-day plan changes; a date-only
        # window would reuse the previous budget's counter.
        window = (
            anchor.astimezone(UTC).isoformat().replace("-", "").replace(":", "")
            if anchor is not None
            else date.min.isoformat().replace("-", "")
        )
        return f"quota:{org_id}:{now:%Y%m}:{window}"

    def _reserve_quota(self, record: dict[str, Any], quota: int, now: datetime) -> str:
        """Reserve one slot atomically, including other in-flight requests."""
        org_id = str(record["org_id"])
        since = _budget_since(record, now)
        month_total, after_window = self._usage_counts(org_id, now, since)
        persisted = _budget_used(
            month_total,
            after_window,
            int(record.get("usage_base") or 0),
            _as_utc(record.get("plan_changed_at")),
            since,
            now,
        )
        anchor = _budget_anchor(record, now)
        key = self._quota_key(org_id, now, anchor)
        reservation_key = f"{key}:reservations"
        token = secrets.token_urlsafe(24)
        self._redis.zremrangebyscore(reservation_key, "-inf", int(now.timestamp()))
        for _attempt in range(_QUOTA_TRANSACTION_ATTEMPTS):
            try:
                with self._redis.pipeline() as pipe:
                    # redis-py's transaction watch is untyped at this boundary.
                    pipe.watch(key, reservation_key)  # type: ignore[no-untyped-call]
                    current = max(int(pipe.get(key) or 0), persisted)
                    reserved = pipe.zcard(reservation_key)
                    if current + reserved >= quota:
                        pipe.unwatch()
                        break
                    pipe.multi()
                    pipe.set(key, current, ex=_QUOTA_COUNTER_TTL_SECONDS)
                    pipe.zadd(
                        reservation_key,
                        {token: int(now.timestamp()) + _QUOTA_RESERVATION_SECONDS},
                    )
                    pipe.expire(reservation_key, _QUOTA_COUNTER_TTL_SECONDS)
                    pipe.execute()
                    return token
            except redis.WatchError:
                continue
        else:
            raise redis.RedisError("quota reservation contention")
        next_month = (now.replace(day=1) + timedelta(days=32)).replace(day=1)
        raise SaasError(
            429,
            "quota_exceeded",
            "Monthly request limit reached.",
            retry_after=max(1, int((next_month - now).total_seconds())),
            org_id=org_id,
        )

    def complete_quota_reservation(
        self, record: dict[str, Any], now: datetime, token: str
    ) -> None:
        """Turn a successful request's reservation into persisted usage."""
        org_id = str(record["org_id"])
        key = self._quota_key(org_id, now, _budget_anchor(record, now))
        reservation_key = f"{key}:reservations"
        try:
            for _attempt in range(_QUOTA_TRANSACTION_ATTEMPTS):
                try:
                    with self._redis.pipeline() as pipe:
                        # redis-py's transaction watch is untyped at this boundary.
                        pipe.watch(reservation_key)  # type: ignore[no-untyped-call]
                        if pipe.zscore(reservation_key, token) is None:
                            pipe.unwatch()
                            return
                        pipe.multi()
                        pipe.zrem(reservation_key, token)
                        pipe.incr(key)
                        pipe.execute()
                        return
                except redis.WatchError:
                    continue
            raise redis.RedisError("quota completion contention")
        except redis.RedisError as exc:
            _LOG.warning("quota reservation completion failed: %s", exc)

    def release_quota_reservation(
        self, record: dict[str, Any], now: datetime, token: str
    ) -> None:
        """Release an unsuccessful request's reservation."""
        key = self._quota_key(str(record["org_id"]), now, _budget_anchor(record, now))
        try:
            self._redis.zrem(f"{key}:reservations", token)
        except redis.RedisError as exc:
            _LOG.warning("quota reservation release failed: %s", exc)

    def _usage_counts(self, org_id: str, now: datetime, since: date) -> tuple[int, int]:
        """Month and post-window request counts used to seed the budget."""
        month_start = now.date().replace(day=1)
        try:
            with (
                self._pool.connection() as conn,
                conn.cursor(row_factory=self._dict_row) as cur,
            ):
                cur.execute(
                    """
                        SELECT COALESCE(SUM(requests), 0) AS total,
                               COALESCE(SUM(requests) FILTER (WHERE day >= %s), 0)
                                   AS after_window
                        FROM usage_daily
                        WHERE org_id = %s::uuid AND day >= %s AND day <= %s
                        """,
                    (since, org_id, month_start, now.date()),
                )
                row = cur.fetchone()
        except Exception as exc:
            _LOG.error("quota seed query failed: %s", exc)
            raise SaasError(
                503,
                "auth_unavailable",
                "Authentication is temporarily unavailable.",
            ) from exc
        counts = row or {}
        return int(counts.get("total") or 0), int(counts.get("after_window") or 0)

    def record_usage(
        self, record: dict[str, Any], now: datetime, endpoint: str = ""
    ) -> None:
        try:
            with self._pool.connection() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                        INSERT INTO usage_daily
                            (org_id, api_key_id, day, requests)
                        VALUES (%s::uuid, %s::uuid, %s, 1)
                        ON CONFLICT (org_id, api_key_id, day)
                        DO UPDATE SET requests = usage_daily.requests + 1
                        """,
                    (record["org_id"], record["key_id"], now.date()),
                )
                cur.execute(
                    """
                        UPDATE api_keys
                        SET last_used_at = %s
                        WHERE id = %s::uuid
                          AND (
                            last_used_at IS NULL
                            OR last_used_at < %s - interval '1 minute'
                          )
                        """,
                    (now, record["key_id"], now),
                )
        except Exception as exc:
            _LOG.warning("usage recording failed: %s", exc)
        if not endpoint:
            return
        try:
            with self._pool.connection() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                        INSERT INTO usage_endpoint_daily
                            (org_id, api_key_id, day, endpoint, requests)
                        VALUES (%s::uuid, %s::uuid, %s, %s, 1)
                        ON CONFLICT (org_id, api_key_id, day, endpoint)
                        DO UPDATE SET
                            requests = usage_endpoint_daily.requests + 1
                        """,
                    (record["org_id"], record["key_id"], now.date(), endpoint),
                )
        except Exception as exc:
            _LOG.warning("endpoint usage recording failed: %s", exc)


def build_api_auth(
    database_url: str,
    redis_url: str,
    lookup_limit_per_minute: int = _DEFAULT_LOOKUP_LIMIT_PER_MINUTE,
) -> PostgresApiAuth:
    """Build the resolver.

    Args:
        database_url: Postgres DSN of the key store.
        redis_url: Redis used for caching and limit counters.
        lookup_limit_per_minute: Per-minute cap on cache-miss key
            lookups (defaults to the shared 1200; configured by
            ``BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE``).

    Raises:
        BlitzIDError: If the key store URL is missing or psycopg is
            not installed; hosted auth cannot work without them.
    """
    if not database_url:
        raise BlitzIDError(
            "BLITZID_SAAS_DATABASE_URL is required when API auth is enabled"
        )
    return PostgresApiAuth(database_url, redis_url, lookup_limit_per_minute)


def require_api_key(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> str | None:
    """FastAPI dependency for protected routes (no-op when auth is off).

    Runs once per request: it authenticates, enforces plan, rate, and
    quota availability, and returns the authenticated organization id
    that binds the request's jobs — the organization is never taken from
    a client header, parameter, or body. Metered routes stash the usage
    record on ``request.state``; the activity middleware records usage
    and increments the quota only after a 2xx response.

    Returns:
        The authenticated organization id, or ``None`` when auth is
        disabled (self-hosted).

    Raises:
        SaasError: ``401``/``403``/``429`` on enforcement failures,
            ``503`` when the enforcement backend is unavailable or the
            key record carries no organization (fail closed — the
            request cannot be tenant-bound).
    """
    config = request.app.state.config
    if not config.auth_required:
        return None
    resolver = request.app.state.api_auth
    if resolver is None:
        raise SaasError(
            503, "auth_unavailable", "Authentication is temporarily unavailable."
        )
    route = request.scope.get("route")
    endpoint = getattr(route, "path", "")
    metered = endpoint not in UNMETERED_ENDPOINTS
    usage = resolver.authenticate_and_enforce(authorization, charge_quota=metered)
    if usage is None:
        raise SaasError(
            503, "auth_unavailable", "Authentication is temporarily unavailable."
        )
    record, now, reservation = usage
    if metered:
        request.state.metering = (resolver, record, now, endpoint, reservation)
    org = str(record.get("org_id") or "")
    if not org:
        raise SaasError(
            503, "auth_unavailable", "Authentication is temporarily unavailable."
        )
    request.state.activity_org = org
    return org
