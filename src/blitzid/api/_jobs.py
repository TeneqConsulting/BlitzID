"""Redis-backed job store for the blitzid API.

Jobs live entirely in Redis memory: a queue list, a processing list, a job
hash (image bytes + types + org), token-owned claim leases, result/owner
keys, and a submission registry zset that separates expired/claimed jobs
(``410``) from unknown ids (``404``). Every key carries an ``EXPIRE``
bounded by the job TTL or is deleted with its state transition (the
queued-org marker), and the registry zsets prune to a grace window, so
memory stays bounded.

Claim protocol: ``BLMOVE`` pops a job id into processing and the claiming
worker takes the claim key with a unique token under ``WATCH``/``MULTI``.
Results are written once and read with a short idempotent grace
window: the first read keeps the result for :data:`RESULT_GRACE_SECONDS`,
so retries and lost responses still see the result, and later reads
after the grace window expire see ``410``.
A worker extends its claim lease via :meth:`RedisJobStore.renew`; a lost
lease abandons the result, and the sweeper requeues processing ids past
``BLITZID_API_JOB_LEASE_SECONDS`` (or retires expired payloads).

Memory bounds: with ``max_results`` set, unclaimed results beyond the cap
are evicted oldest-first on every write while the submission registry
survives, so evicted polls see ``410``.

Tenancy: submissions record their organization in an owner key
(``blitzid:owner:<id>``) and every read is gated on it; another
organization sees ``404`` and cannot consume a result. With
``max_queued_per_org`` set, submissions and requeues respect the queued
count (``blitzid:orgqueued``), paired with one ``blitzid:queuedorg:<id>``
marker per counted job (no TTL) so pop/requeue/prune transitions cannot
double-count or drift legacy jobs. Unowned pre-rollout jobs fail closed
once auth is enabled; drain them before rollout.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import redis

from blitzid.api._job_types import (
    ClaimedJob,
    JobSnapshot,
    QueueFullError,
    StaleClaimError,
)

_LOG = logging.getLogger(__name__)

QUEUE_KEY = "blitzid:queue"
PROCESSING_KEY = "blitzid:processing"
JOB_PREFIX = "blitzid:job:"
STATUS_PREFIX = "blitzid:status:"
RESULT_PREFIX = "blitzid:result:"
RESULT_GRACE_PREFIX = "blitzid:resultgrace:"
CLAIM_PREFIX = "blitzid:claim:"
OWNER_PREFIX = "blitzid:owner:"
#: How long a finished result stays readable after its first read.
RESULT_GRACE_SECONDS = 60
SUBMITTED_KEY = "blitzid:submitted"
RESULTS_KEY = "blitzid:results"
#: Hash of organization id -> queued job count, paired with one
#: ``QUEUED_ORG_PREFIX`` marker per counted job (see
#: ``max_queued_per_org``). The payload keeps its ``org`` field so a
#: requeue after claim can recreate the marker.
ORG_QUEUE_KEY = "blitzid:orgqueued"
#: Per-job marker for the queued counter; exists iff the id is counted in
#: ``ORG_QUEUE_KEY``. Deleted atomically with the matching decrement; no
#: TTL, so a long-queued job cannot outlive its accounting.
QUEUED_ORG_PREFIX = "blitzid:queuedorg:"


def _text(value: Any) -> str:
    """Decode bytes-typed Redis replies into str."""
    return value.decode() if isinstance(value, bytes) else value


def _grace_ttl(remaining: int) -> int:
    """Grace-window TTL bounded by the result key's remaining lifetime."""
    if remaining < 0:
        return RESULT_GRACE_SECONDS
    return min(RESULT_GRACE_SECONDS, max(1, remaining))


def _result_with_expiry(raw: str, ttl_seconds: int) -> dict[str, Any]:
    """Decode a stored result and report its actual remaining expiry."""
    result = cast(dict[str, Any], json.loads(raw))
    if "expires_at" in result:
        result["expires_at"] = (
            datetime.now(UTC) + timedelta(seconds=ttl_seconds)
        ).isoformat()
    return result


def _blocking_seconds(timeout: float) -> int:
    """Whole seconds ``BLMOVE`` may block.

    Redis treats a zero blocking timeout as "block forever", so a
    fractional request is clamped up to one second instead of hanging
    the caller.
    """
    return max(1, int(timeout))


class RedisJobStore:
    """Async-job queue over Redis primitives.

    Args:
        client: A ``redis.Redis`` client (``decode_responses=False``).
        ttl_seconds: Lifetime of every job key (``EXPIRE``).
        max_queued: Queue capacity; :meth:`submit` raises
            :class:`QueueFullError` beyond it.
        lease_seconds: Claim lease; a running job whose lease expired
            is requeued by :meth:`sweep` unless :meth:`renew` extends
            it.
        max_results: Cap on unclaimed stored results; the oldest
            (earliest-expiring) results beyond it are evicted on every
            write, and their polls then see ``410``. ``0`` disables the
            cap.
        max_queued_per_org: Cap on one organization's queued jobs;
            ``0`` disables the per-organization cap.
    """

    def __init__(
        self,
        client: redis.Redis,
        ttl_seconds: int = 900,
        max_queued: int = 50,
        lease_seconds: int = 120,
        max_results: int = 0,
        max_queued_per_org: int = 0,
    ) -> None:
        self._redis = client
        self._ttl = ttl_seconds
        self._max_queued = max_queued
        self._lease = lease_seconds
        self._max_results = max_results
        self._max_queued_per_org = max_queued_per_org

    @classmethod
    def from_url(
        cls,
        url: str,
        ttl_seconds: int,
        max_queued: int,
        lease_seconds: int,
        max_results: int = 0,
        max_queued_per_org: int = 0,
    ) -> RedisJobStore:
        """Build a store from a Redis URL (``redis://host:port/db``)."""
        client = redis.Redis.from_url(
            url,
            decode_responses=False,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        return cls(
            client,
            ttl_seconds,
            max_queued,
            lease_seconds,
            max_results,
            max_queued_per_org,
        )

    def ping(self) -> bool:
        """Whether Redis is reachable."""
        try:
            return bool(self._redis.ping())
        except redis.RedisError:
            return False

    def counts(self) -> dict[str, int] | None:
        """Queue, processing, and unclaimed-result counts for /v1/health.

        Returns None when Redis is unreachable so health can report
        unknown rather than empty counts. Unclaimed results are tracked
        in a zset scored by their expiry timestamp (pruned here and on
        every result write), so counting stays O(log n) instead of
        scanning the keyspace.
        """
        try:
            now = time.time()
            pipe = self._redis.pipeline(transaction=False)
            self._prune_results(pipe, now)
            pipe.zcard(RESULTS_KEY)
            pipe.llen(QUEUE_KEY)
            pipe.llen(PROCESSING_KEY)
            _, stored, queued, running = pipe.execute()
            return {
                "queued": int(queued),
                "running": int(running),
                "results_pending_claim": int(stored),
            }
        except redis.RedisError:
            return None

    def submit(
        self,
        job_id: str,
        image: bytes,
        types: list[str],
        org: str | None = None,
        *,
        include_crops: bool = True,
        include_raw_text: bool = False,
    ) -> None:
        """Store the job payload (raw image bytes) and enqueue the id.

        The capacity checks and the enqueue run inside one watched
        transaction, so concurrent submissions cannot push past the
        queue cap or, with ``max_queued_per_org`` set, past one
        organization's share of it. *org* is the owning organization
        resolved by API-key auth (never a client-supplied value);
        ``None`` submits an unowned job in the auth-disabled
        self-hosted flow. The organization is stored on the payload and
        in a per-job marker paired with the queued counter, so claim,
        requeue, and prune transitions stay atomic and idempotent.

        Raises:
            QueueFullError: If the queue or the organization's queue
                share is at capacity.
            redis.RedisError: If Redis is unreachable.
        """
        now = time.time()
        if int(self._redis.llen(QUEUE_KEY)) >= self._max_queued or (
            self._org_queue_at_cap(self._redis, org)
        ):
            self._prune_expired_queue_entries()
        self._raise_if_org_queue_full(self._redis, org)
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(QUEUE_KEY, ORG_QUEUE_KEY)  # type: ignore[no-untyped-call]
                    self._raise_if_queue_full(pipe)
                    self._raise_if_org_queue_full(pipe, org)
                    pipe.multi()
                    self._store_payload(
                        pipe,
                        job_id,
                        image,
                        types,
                        org,
                        include_crops=include_crops,
                        include_raw_text=include_raw_text,
                    )
                    pipe.lpush(QUEUE_KEY, job_id)
                    pipe.zadd(SUBMITTED_KEY, {job_id: now})
                    self._prune_registry(pipe, now)
                    pipe.execute()
                    return
                except redis.WatchError:
                    continue

    def _raise_if_queue_full(self, pipe: Any) -> None:
        """Raise :class:`QueueFullError` when the queue is at capacity."""
        if int(pipe.llen(QUEUE_KEY)) >= self._max_queued:
            raise QueueFullError(f"queue is full ({self._max_queued} queued jobs)")

    def _org_queue_at_cap(self, pipe: Any, org: str | None) -> bool:
        """Whether *org* is at or above its queued-job cap."""
        if org is None or self._max_queued_per_org <= 0:
            return False
        return int(pipe.hget(ORG_QUEUE_KEY, org) or 0) >= self._max_queued_per_org

    def _raise_if_org_queue_full(self, pipe: Any, org: str | None) -> None:
        """Raise :class:`QueueFullError` past the organization's share.

        Works on both a raw client (the fast pre-check) and a watched
        pipeline (the transactional check); a disabled cap or an
        unowned submission never rejects.
        """
        if self._org_queue_at_cap(pipe, org):
            raise QueueFullError(
                f"organization queue is full ({self._max_queued_per_org} queued jobs)"
            )

    def _requeue_exceeds_org_cap(
        self, pipe: Any, marker_org: Any, payload_org: Any
    ) -> bool:
        """Whether restoring the marker would exceed the organization cap."""
        if marker_org is not None or payload_org is None:
            return False
        return self._org_queue_at_cap(pipe, _text(payload_org))

    def _store_payload(
        self,
        pipe: Any,
        job_id: str,
        image: bytes,
        types: list[str],
        org: str | None,
        *,
        include_crops: bool = True,
        include_raw_text: bool = False,
    ) -> None:
        """Write one job's payload, status, owner, marker, and queue count."""
        pipe.hset(JOB_PREFIX + job_id, "image", image)
        pipe.hset(JOB_PREFIX + job_id, "types", json.dumps(types))
        pipe.hset(
            JOB_PREFIX + job_id,
            mapping={
                "include_crops": "1" if include_crops else "0",
                "include_raw_text": "1" if include_raw_text else "0",
            },
        )
        if org is not None:
            pipe.hset(JOB_PREFIX + job_id, "org", org)
            pipe.set(OWNER_PREFIX + job_id, org, ex=2 * self._ttl)
            pipe.set(self._queued_org_key(job_id), org)
            pipe.hincrby(ORG_QUEUE_KEY, org, 1)
        pipe.expire(JOB_PREFIX + job_id, self._ttl)
        pipe.set(STATUS_PREFIX + job_id, "queued", ex=self._ttl)

    def claim(self, timeout: float = 0.0) -> ClaimedJob | None:
        """Pop the oldest queued job into processing, or None if empty.

        Jobs whose payload expired mid-queue are retired (their status
        is cleared, so polls see ``gone``) and skipped. The claim key
        is taken under a unique token guarded by the claim and job
        keys; when the sweeper requeued this id in the pop→claim
        window, or another worker already owns it, the claim is left
        to that owner and the next queued id is tried.

        With a positive *timeout* the queue pop blocks up to that many
        seconds (whole seconds — ``BLMOVE``) for the next job, waking
        the worker the moment one is submitted instead of on its next
        poll; fractional values are clamped up to one second because
        Redis treats a zero blocking timeout as "block forever".

        A claimed job holds a token-owned claim-lease key; the worker
        must call :meth:`renew` while it runs or the sweeper requeues
        the job once the lease expires.
        """
        token = uuid.uuid4().hex
        while True:
            if timeout > 0:
                raw_id = self._redis.blmove(
                    QUEUE_KEY,
                    PROCESSING_KEY,
                    _blocking_seconds(timeout),
                    src="RIGHT",
                    dest="LEFT",
                )
            else:
                raw_id = self._redis.lmove(QUEUE_KEY, PROCESSING_KEY, "RIGHT", "LEFT")
            if raw_id is None:
                return None
            job = self._try_claim(_text(raw_id), token)
            if job is not None:
                return job

    def _try_claim(self, job_id: str, token: str) -> ClaimedJob | None:
        """Take the claim on one popped id, or None when it is not ours.

        Payload presence and claim ownership are re-checked inside one
        watched transaction, so a result write (which deletes the
        payload and claim) racing the claim aborts it instead of
        letting a stale copy run again. When the claim key holds a
        foreign token — a duplicate queue copy from a requeue race —
        the processing entry is left alone: its owner's
        :meth:`write_result` or the sweeper cleans it up, so a crash
        of the owner can never lose the job. Claiming (or retiring an
        expired id) moves the job out of the queue, so the owning
        organization's queued count drops in the same transaction.
        """
        claim_key = CLAIM_PREFIX + job_id
        job_key = JOB_PREFIX + job_id
        marker_key = self._queued_org_key(job_id)
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(claim_key, job_key, marker_key)  # type: ignore[no-untyped-call]
                    if pipe.get(claim_key) is not None:
                        pipe.unwatch()
                        return None
                    raw = pipe.hgetall(job_key)
                    owner = pipe.get(OWNER_PREFIX + job_id)
                    marker_org = pipe.get(marker_key)
                    pipe.multi()
                    if not raw:
                        self._retire_unloadable(pipe, job_id, marker_org)
                        pipe.execute()
                        return None
                    self._take_claim(pipe, job_id, token, marker_org)
                    pipe.execute()
                    return ClaimedJob(
                        job_id=job_id,
                        image=cast(bytes, raw[b"image"]),
                        types=json.loads(_text(raw[b"types"])),
                        token=token,
                        org=_text(owner) if owner is not None else None,
                        include_crops=_text(raw.get(b"include_crops", b"1")) != "0",
                        include_raw_text=_text(raw.get(b"include_raw_text", b"0"))
                        == "1",
                    )
                except redis.WatchError:
                    continue

    @staticmethod
    def _queued_org_key(job_id: str) -> str:
        return QUEUED_ORG_PREFIX + job_id

    def _release_org_marker(self, pipe: Any, job_id: str, marker_org: Any) -> None:
        """Decrement the org count when the job's queued marker is present."""
        if marker_org is None:
            return
        org = _text(marker_org)
        pipe.hincrby(ORG_QUEUE_KEY, org, -1)
        pipe.delete(self._queued_org_key(job_id))

    def _restore_org_marker(
        self, pipe: Any, job_id: str, marker_org: Any, payload_org: Any
    ) -> None:
        """Re-establish the queued marker after a claim is requeued.

        If the marker survived (the claim had not consumed it), keep it.
        Otherwise recreate it from the payload's ``org`` field when
        present; legacy payloads without the field were never counted
        and stay uncounted.
        """
        if marker_org is not None or payload_org is None:
            return
        org = _text(payload_org)
        pipe.set(self._queued_org_key(job_id), org)
        pipe.hincrby(ORG_QUEUE_KEY, org, 1)

    def _take_claim(self, pipe: Any, job_id: str, token: str, marker_org: Any) -> None:
        """Write the claim lease, running status, and retire the marker."""
        pipe.set(CLAIM_PREFIX + job_id, token, ex=self._lease)
        pipe.set(STATUS_PREFIX + job_id, "running", ex=self._ttl)
        self._release_org_marker(pipe, job_id, marker_org)
        self._extend_owner(pipe, job_id)

    def _retire_unloadable(self, pipe: Any, job_id: str, marker_org: Any) -> None:
        """Drop an expired payload from processing and retire its marker."""
        pipe.lrem(PROCESSING_KEY, 0, job_id)
        pipe.delete(STATUS_PREFIX + job_id)
        self._release_org_marker(pipe, job_id, marker_org)

    def renew(self, job_id: str, token: str) -> bool:
        """Extend the claim lease and status TTL (worker heartbeat).

        Returns whether *token* still owns the claim. Renewal keeps
        long analyses from being requeued as abandoned while they run;
        a ``False`` return means the lease was lost (worker crash
        recovery took over) and the worker must abandon its result.
        """
        claim_key = CLAIM_PREFIX + job_id
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(claim_key)  # type: ignore[no-untyped-call]
                    if pipe.get(claim_key) != token.encode():
                        pipe.unwatch()
                        return False
                    pipe.multi()
                    pipe.expire(claim_key, self._lease)
                    pipe.expire(STATUS_PREFIX + job_id, self._ttl)
                    self._extend_owner(pipe, job_id)
                    pipe.execute()
                    return True
                except redis.WatchError:
                    continue

    def release(self, job_id: str, token: str) -> bool:
        """Return a still-owned claim to the queue for another worker.

        Used during graceful shutdown for analyses that did not finish
        within the drain window, so the replacement process can claim
        them immediately instead of waiting for the lease to expire.
        Returns whether *token* owned the claim and it was requeued.
        """
        claim_key = CLAIM_PREFIX + job_id
        job_key = JOB_PREFIX + job_id
        marker_key = self._queued_org_key(job_id)
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(claim_key, job_key, QUEUE_KEY, marker_key, ORG_QUEUE_KEY)  # type: ignore[no-untyped-call]
                    if pipe.get(claim_key) != token.encode():
                        pipe.unwatch()
                        return False
                    if pipe.lpos(PROCESSING_KEY, job_id) is None:
                        pipe.unwatch()
                        return False
                    payload_expired = int(pipe.hlen(job_key)) == 0
                    payload_org = pipe.hget(job_key, "org")
                    marker_org = pipe.get(marker_key)
                    if not payload_expired and (
                        int(pipe.llen(QUEUE_KEY)) >= self._max_queued
                        or self._requeue_exceeds_org_cap(pipe, marker_org, payload_org)
                    ):
                        pipe.unwatch()
                        return False
                    now = time.time()
                    pipe.multi()
                    pipe.delete(claim_key)
                    pipe.lrem(PROCESSING_KEY, 0, job_id)
                    if payload_expired:
                        pipe.delete(STATUS_PREFIX + job_id)
                        self._release_org_marker(pipe, job_id, marker_org)
                    else:
                        pipe.lpush(QUEUE_KEY, job_id)
                        pipe.set(STATUS_PREFIX + job_id, "queued", ex=self._ttl)
                        pipe.zadd(SUBMITTED_KEY, {job_id: now})
                        self._restore_org_marker(pipe, job_id, marker_org, payload_org)
                        self._extend_owner(pipe, job_id)
                        self._prune_registry(pipe, now)
                    pipe.execute()
                    return True
                except redis.WatchError:
                    continue

    def write_result(self, job_id: str, token: str, result: dict[str, Any]) -> None:
        """Store the final result and retire the job from processing.

        The write runs in a watched transaction guarded by the claim
        token: a worker whose lease was lost (the claim now holds a
        different token or vanished) discards its result with a
        :class:`StaleClaimError` instead of clobbering the re-run's.
        With ``max_results`` set, the oldest unclaimed results beyond
        the cap are evicted after the write, bounding result memory
        independently of the queue cap; evicted polls see ``410``
        because the submission registry entry survives.
        """
        claim_key = CLAIM_PREFIX + job_id
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(claim_key)  # type: ignore[no-untyped-call]
                    if pipe.get(claim_key) != token.encode():
                        pipe.unwatch()
                        raise StaleClaimError(
                            f"claim on job {job_id} was lost; result discarded"
                        )
                    now = time.time()
                    pipe.multi()
                    pipe.set(RESULT_PREFIX + job_id, json.dumps(result), ex=self._ttl)
                    pipe.zadd(RESULTS_KEY, {job_id: now + self._ttl})
                    self._prune_results(pipe, now)
                    pipe.lrem(PROCESSING_KEY, 0, job_id)
                    pipe.delete(
                        CLAIM_PREFIX + job_id,
                        STATUS_PREFIX + job_id,
                        JOB_PREFIX + job_id,
                    )
                    self._extend_owner(pipe, job_id)
                    pipe.execute()
                    break
                except redis.WatchError:
                    continue
        if self._max_results > 0:
            try:
                self._evict_overflow_results()
            except redis.RedisError as e:
                _LOG.warning("result eviction failed: %s", type(e).__name__)

    def _evict_overflow_results(self) -> None:
        """Delete the oldest unclaimed results beyond ``max_results``.

        Runs outside the write transaction. ``RESULTS_KEY`` is watched so
        the size check and the delete form one decision: a poll claiming
        a result concurrently aborts the eviction, which then recomputes
        against the smaller set instead of deleting a result that is
        still within the cap. The submission registry entry is kept, so
        a poll of an evicted result reports ``410`` (gone), not ``404``.
        """
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(RESULTS_KEY)  # type: ignore[no-untyped-call]
                    overflow = int(pipe.zcard(RESULTS_KEY)) - self._max_results
                    if overflow <= 0:
                        pipe.unwatch()
                        return
                    oldest = pipe.zrange(RESULTS_KEY, 0, overflow - 1)
                    if not oldest:
                        pipe.unwatch()
                        return
                    evicted_ids = [_text(raw_id) for raw_id in oldest]
                    pipe.multi()
                    for evicted_id in evicted_ids:
                        pipe.delete(RESULT_PREFIX + evicted_id)
                    pipe.zrem(RESULTS_KEY, *evicted_ids)
                    pipe.execute()
                    return
                except redis.WatchError:
                    continue

    def get(self, job_id: str, org: str | None = None) -> JobSnapshot:
        """Read a job's state.

        A stored result stays readable for :data:`RESULT_GRACE_SECONDS`
        after the first read, so retries are idempotent; after that
        grace window the result expires and later reads see ``gone``.

        Args:
            job_id: The job identifier.
            org: The owning organization resolved by API-key auth;
                ``None`` skips tenant gating in the auth-disabled
                self-hosted flow. When given, a job owned by another
                organization — or a legacy job without an owner — reads
                as ``missing``.

        Returns:
            The job's state as seen by this read.
        """
        if org is not None and not self._is_owned_by(job_id, org):
            return JobSnapshot("missing")
        result = self._claim_result(job_id, org)
        if result is not None:
            return JobSnapshot("done", result)
        status = self._redis.get(STATUS_PREFIX + job_id)
        if status is not None:
            return JobSnapshot(_text(status))
        submitted_at = self._redis.zscore(SUBMITTED_KEY, job_id)
        if submitted_at is None:
            return JobSnapshot("missing")
        if submitted_at <= time.time() - 2 * self._ttl:
            self._redis.zrem(SUBMITTED_KEY, job_id)
            return JobSnapshot("missing")
        # A worker can commit the result (and clear the status) between
        # the probe above and the status read; re-probe before declaring
        # the job gone so a completed job is never reported terminal.
        result = self._claim_result(job_id, org)
        if result is not None:
            return JobSnapshot("done", result)
        return JobSnapshot("gone")

    def _is_owned_by(self, job_id: str, org: str) -> bool:
        """Whether *org* owns the job; ownerless legacy jobs are not."""
        owner = self._redis.get(OWNER_PREFIX + job_id)
        return owner is not None and _text(owner) == org

    def _claim_result(self, job_id: str, org: str | None) -> dict[str, Any] | None:
        """Read a stored result, keeping it for the idempotent grace window.

        The first read shortens the result key's TTL to
        :data:`RESULT_GRACE_SECONDS`, records a marker, and removes the
        id from the unclaimed-results index in one watched transaction.
        Concurrent or later reads within the grace window return the
        same result; after the TTL expires the key disappears and the
        job reads as ``gone``.
        """
        result_key = RESULT_PREFIX + job_id
        owner_key = OWNER_PREFIX + job_id
        grace_key = RESULT_GRACE_PREFIX + job_id
        if self._redis.get(result_key) is None:
            return None
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(result_key, owner_key, grace_key)  # type: ignore[no-untyped-call]
                    owner = pipe.get(owner_key)
                    if org is not None and _text(owner) != org:
                        pipe.unwatch()
                        return None
                    raw = pipe.get(result_key)
                    if raw is None:
                        pipe.unwatch()
                        return None
                    already_grace = pipe.get(grace_key) is not None
                    remaining = int(pipe.ttl(result_key))
                    if remaining == -2:
                        pipe.unwatch()
                        return None
                    grace = _grace_ttl(remaining)
                    if already_grace:
                        pipe.unwatch()
                        return _result_with_expiry(_text(raw), grace)
                    pipe.multi()
                    pipe.set(grace_key, "1", ex=grace)
                    pipe.expire(result_key, grace)
                    pipe.zrem(RESULTS_KEY, job_id)
                    pipe.execute()
                    return _result_with_expiry(_text(raw), grace)
                except redis.WatchError:
                    continue

    def sweep(self) -> int:
        """Requeue processing jobs whose claim lease expired.

        Returns the number of recovered jobs (requeued, or retired
        when their payload expired). A crashed worker's job re-runs
        instead of vanishing. A requeue runs inside a watched
        transaction on the claim key, so a claim arriving mid-sweep
        aborts it; it also respects the queue cap (an abandoned id is
        retired when the queue is full and its payload has expired).
        """
        recovered = 0
        now = time.time()
        self._prune_expired_queue_entries()
        for raw_id in self._redis.lrange(PROCESSING_KEY, 0, -1):
            if self._requeue(_text(raw_id), now):
                recovered += 1
        return recovered

    def _requeue(self, job_id: str, now: float) -> bool:
        """Move an abandoned processing job back onto the queue.

        Per-job claim, payload, and queue-marker keys plus the queue are
        watched, not the shared processing list, so unrelated result
        writes cannot abort recovery. A competing requeue still changes
        the queue or removes the processing membership checked below.

        An id whose payload expired is retired outright (releasing its
        queued marker when the pop window never consumed it); a live
        payload is requeued unless the queue is at capacity, in which
        case it stays in processing for a later sweep.
        """
        claim_key = CLAIM_PREFIX + job_id
        job_key = JOB_PREFIX + job_id
        marker_key = self._queued_org_key(job_id)
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(claim_key, job_key, QUEUE_KEY, marker_key, ORG_QUEUE_KEY)  # type: ignore[no-untyped-call]
                    if pipe.get(claim_key) is not None:
                        pipe.unwatch()
                        return False
                    if pipe.lpos(PROCESSING_KEY, job_id) is None:
                        pipe.unwatch()
                        return False
                    payload_expired = int(pipe.hlen(job_key)) == 0
                    payload_org = pipe.hget(job_key, "org")
                    marker_org = pipe.get(marker_key)
                    if not payload_expired and (
                        int(pipe.llen(QUEUE_KEY)) >= self._max_queued
                        or self._requeue_exceeds_org_cap(pipe, marker_org, payload_org)
                    ):
                        pipe.unwatch()
                        return False
                    pipe.multi()
                    pipe.lrem(PROCESSING_KEY, 0, job_id)
                    if payload_expired:
                        pipe.delete(STATUS_PREFIX + job_id)
                        self._release_org_marker(pipe, job_id, marker_org)
                    else:
                        pipe.lpush(QUEUE_KEY, job_id)
                        pipe.set(STATUS_PREFIX + job_id, "queued", ex=self._ttl)
                        pipe.zadd(SUBMITTED_KEY, {job_id: now})
                        self._restore_org_marker(pipe, job_id, marker_org, payload_org)
                        self._extend_owner(pipe, job_id)
                        self._prune_registry(pipe, now)
                    pipe.execute()
                    return True
                except redis.WatchError:
                    continue

    def _prune_expired_queue_entries(self) -> None:
        """Batch expired-ID checks when raw queue capacity is reached.

        Retired ids leave the queue and release their queued-organization
        marker when present. The queue and marker keys are watched so a
        concurrent claim or prune cannot decrement the same marker twice.
        """
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(QUEUE_KEY)  # type: ignore[no-untyped-call]
                    job_ids = list(
                        dict.fromkeys(
                            _text(raw_id) for raw_id in pipe.lrange(QUEUE_KEY, 0, -1)
                        )
                    )
                    expired = [
                        job_id
                        for job_id in job_ids
                        if not pipe.exists(JOB_PREFIX + job_id)
                    ]
                    if not expired:
                        pipe.unwatch()
                        return
                    marker_keys = [self._queued_org_key(job_id) for job_id in expired]
                    pipe.watch(*marker_keys)  # type: ignore[no-untyped-call]
                    markers = {
                        job_id: pipe.get(self._queued_org_key(job_id))
                        for job_id in expired
                    }
                    pipe.multi()
                    for job_id in expired:
                        pipe.lrem(QUEUE_KEY, 0, job_id)
                        pipe.delete(STATUS_PREFIX + job_id)
                        self._release_org_marker(pipe, job_id, markers[job_id])
                    pipe.execute()
                    return
                except redis.WatchError:
                    continue

    def _prune_registry(self, pipe: Any, now: float) -> None:
        """Prune the submission registry to its 2x-TTL grace window."""
        pipe.zremrangebyscore(SUBMITTED_KEY, 0, now - 2 * self._ttl)

    def _extend_owner(self, pipe: Any, job_id: str) -> None:
        """Keep the owner key alive for the registry grace window.

        Called wherever the status TTL is set or the submission registry
        is (re)scored, so the owner outlives every tenant-visible record
        and an owner's poll never falls to ``missing`` mid-job. For
        unowned (legacy) jobs the ``EXPIRE`` is a no-op.
        """
        pipe.expire(OWNER_PREFIX + job_id, 2 * self._ttl)

    def _prune_results(self, pipe: Any, now: float) -> None:
        """Prune the results index to entries not yet expired."""
        pipe.zremrangebyscore(RESULTS_KEY, 0, now)
