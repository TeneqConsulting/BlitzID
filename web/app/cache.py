"""Redis cache invalidation shared with the API key resolver."""

from __future__ import annotations

import json
import logging
import secrets
import time
from typing import Any

import redis

_LOG = logging.getLogger(__name__)

#: Redis set of live key prefixes, shared with the API resolver
#: (``src/blitzid/api/_auth.py``). The API rejects prefixes absent from
#: the set without a database query, so key-registration here is what
#: keeps newly created keys authenticable while floods are filtered.
KNOWN_PREFIXES_KEY = "keyprefixes"


class KeyCache:
    """Delete cached API-key entitlements when keys or plans change."""

    def __init__(self, client: redis.Redis | None) -> None:
        self._client = client
        self._local_reveals: dict[str, tuple[float, str]] = {}

    def register_prefix(self, prefix: str) -> None:
        """Record a live key prefix for the API's unknown-prefix filter."""
        if self._client is None:
            return
        try:
            self._client.sadd(KNOWN_PREFIXES_KEY, prefix)
        except redis.RedisError as exc:
            _LOG.warning("key prefix registration failed: %s", exc)

    def unregister_prefix(self, prefix: str) -> None:
        """Drop a prefix from the live-key filter (revoked/deleted keys)."""
        if self._client is None:
            return
        try:
            self._client.srem(KNOWN_PREFIXES_KEY, prefix)
        except redis.RedisError as exc:
            _LOG.warning("key prefix unregistration failed: %s", exc)

    def invalidate_key(self, org_id: str, prefix: str) -> None:
        if self._client is None:
            return
        try:
            self._client.delete(f"apikey:{prefix}")
            self._client.srem(f"orgkeys:{org_id}", prefix)
        except redis.RedisError as exc:
            _LOG.warning("key cache invalidation failed: %s", exc)

    def invalidate_org(self, org_id: str) -> None:
        if self._client is None:
            return
        try:
            raw = self._client.smembers(f"orgkeys:{org_id}")
            prefixes = {p.decode() if isinstance(p, bytes) else str(p) for p in raw}
            if prefixes:
                self._client.delete(*(f"apikey:{p}" for p in prefixes))
            self._client.delete(f"orgkeys:{org_id}")
        except redis.RedisError as exc:
            _LOG.warning("org cache invalidation failed: %s", exc)

    def store_reveal(self, payload: dict[str, Any], ttl: int = 300) -> str:
        """Store a one-time key reveal payload and return its URL token."""
        token = secrets.token_urlsafe(24)
        serialized = json.dumps(payload)
        if self._client is not None:
            try:
                self._client.setex(f"keyreveal:{token}", ttl, serialized)
                return token
            except redis.RedisError as exc:
                _LOG.warning("key reveal store failed: %s", type(exc).__name__)
        now = time.monotonic()
        self._local_reveals = {
            key: value for key, value in self._local_reveals.items() if value[0] > now
        }
        self._local_reveals[token] = (now + ttl, serialized)
        return token

    def _pop_local_reveal(self, token: str) -> str | None:
        local = self._local_reveals.pop(token, None)
        if local is None or local[0] <= time.monotonic():
            return None
        return local[1]

    def _pop_redis_reveal(self, token: str) -> str | None:
        if self._client is None:
            return None
        key = f"keyreveal:{token}"
        try:
            pipe = self._client.pipeline(transaction=True)
            pipe.get(key)
            pipe.delete(key)
            result = pipe.execute()
        except redis.RedisError as exc:
            _LOG.warning("key reveal fetch failed: %s", type(exc).__name__)
            return None
        got = result[0]
        if got is None:
            return None
        return got.decode() if isinstance(got, bytes) else str(got)

    def pop_reveal(self, token: str) -> dict[str, Any] | None:
        """Consume a one-time key reveal payload, or None if absent/expired."""
        if not token:
            return None
        raw = self._pop_local_reveal(token) or self._pop_redis_reveal(token)
        if raw is None:
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            _LOG.warning("discarding malformed key reveal payload")
            return None
        return payload if isinstance(payload, dict) else None
