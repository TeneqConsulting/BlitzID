"""Short-lived liveness challenges (claim-once, Redis-backed).

A challenge is one random action with a one-use id. The session
endpoint consumes it atomically only after frame validation and face
selection, so a response can never be replayed for a second signup and
a bad upload does not burn the challenge. Challenges live in Redis so every
replica behind a load balancer sees the same store — an in-process
dict would tie a session to the replica that issued its challenge.

``consume`` claims the challenge atomically (``GET`` + ``DELETE`` in
one transaction), so two concurrent session posts cannot both win; a
store failure fails closed — liveness is a security decision, and an
unreachable store must not verify anything.
"""

from __future__ import annotations

import secrets
import uuid

import redis

from blitzid.face._motion import LIVENESS_ACTIONS, LivenessAction

__all__ = ["ChallengeStore"]

_CHALLENGE_TTL = 120.0
_CHALLENGE_PREFIX = "blitzid:challenge:"


class ChallengeStore:
    """Issues and consumes one-use, 120-second liveness challenges.

    Thread-safe: all state lives in Redis and every claim is one
    atomic transaction.
    """

    def __init__(
        self, client: redis.Redis, ttl_seconds: float = _CHALLENGE_TTL
    ) -> None:
        self._redis = client
        self._ttl = ttl_seconds

    @property
    def ttl_seconds(self) -> float:
        """Configured challenge lifetime in seconds."""
        return self._ttl

    @classmethod
    def from_url(cls, url: str, ttl_seconds: float = _CHALLENGE_TTL) -> ChallengeStore:
        """Build a store from a Redis URL (``redis://host:port/db``)."""
        return cls(
            redis.Redis.from_url(
                url,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
            ),
            ttl_seconds,
        )

    def issue(self) -> tuple[str, LivenessAction]:
        """Issue a fresh challenge, returning its id and action.

        Raises:
            redis.RedisError: If the store is unreachable.
        """
        challenge_id = uuid.uuid4().hex
        action = LIVENESS_ACTIONS[secrets.randbelow(len(LIVENESS_ACTIONS))]
        self._redis.set(_CHALLENGE_PREFIX + challenge_id, action, ex=int(self._ttl))
        return challenge_id, action

    def consume(self, challenge_id: str) -> LivenessAction | None:
        """Claim one challenge, or None when unknown, used, or expired.

        Raises:
            redis.RedisError: If the store is unreachable.
        """
        key = _CHALLENGE_PREFIX + challenge_id
        pipe = self._redis.pipeline(transaction=True)
        pipe.get(key)
        pipe.delete(key)
        action = pipe.execute()[0]
        return action if action in LIVENESS_ACTIONS else None
