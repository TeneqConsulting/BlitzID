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
        self._local_reveals: dict[str, tuple[float, str, str]] = {}

    def register_prefix(self, prefix: str) -> bool:
        """Record a live key prefix for the API's unknown-prefix filter.

        Returns whether the registration succeeded; ``True`` without a
        client (nothing to protect against) and ``False`` on a Redis
        error, which callers must treat as "key not yet usable".
        """
        if self._client is None:
            return True
        try:
            self._client.sadd(KNOWN_PREFIXES_KEY, prefix)
        except redis.RedisError as exc:
            _LOG.warning("key prefix registration failed: %s", exc)
            return False
        return True

    def unregister_prefix(self, prefix: str) -> bool:
        """Drop a prefix from the live-key filter (revoked/deleted keys).

        Returns whether the removal succeeded; ``False`` on a Redis
        error leaves the stale prefix registered until the next sync.
        """
        if self._client is None:
            return True
        try:
            self._client.srem(KNOWN_PREFIXES_KEY, prefix)
        except redis.RedisError as exc:
            _LOG.warning("key prefix unregistration failed: %s", exc)
            return False
        return True

    def ping(self) -> bool:
        """Return whether Redis responds to a health check."""
        if self._client is None:
            return False
        try:
            return bool(self._client.ping())
        except redis.RedisError:
            return False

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
        raw_org = payload.get("org_id")
        org_id = raw_org if isinstance(raw_org, str) and raw_org else ""
        if self._client is not None:
            try:
                pipe = self._client.pipeline(transaction=True)
                pipe.setex(f"keyreveal:{token}", ttl, serialized)
                if org_id:
                    pipe.sadd(f"orgreveals:{org_id}", token)
                    pipe.expire(f"orgreveals:{org_id}", ttl)
                pipe.execute()
                return token
            except redis.RedisError as exc:
                _LOG.warning("key reveal store failed: %s", type(exc).__name__)
        self._prune_local_reveals()
        now = time.monotonic()
        self._local_reveals[token] = (now + ttl, serialized, org_id)
        return token

    def _prune_local_reveals(self) -> None:
        now = time.monotonic()
        self._local_reveals = {
            key: value for key, value in self._local_reveals.items() if value[0] > now
        }

    def delete_org_reveals(self, org_id: str) -> None:
        """Best-effort delete pending key reveals for one organization."""
        self._prune_local_reveals()
        self._local_reveals = {
            token: value
            for token, value in self._local_reveals.items()
            if value[2] != org_id
        }
        if self._client is None:
            return
        index_key = f"orgreveals:{org_id}"
        try:
            raw = self._client.smembers(index_key)
            tokens = [
                item.decode() if isinstance(item, bytes) else str(item) for item in raw
            ]
            if tokens:
                self._client.delete(*(f"keyreveal:{token}" for token in tokens))
            self._client.delete(index_key)
        except redis.RedisError as exc:
            _LOG.warning("key reveal cleanup failed: %s", type(exc).__name__)

    def _pop_local_reveal(self, token: str) -> str | None:
        self._prune_local_reveals()
        local = self._local_reveals.pop(token, None)
        if local is None:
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
