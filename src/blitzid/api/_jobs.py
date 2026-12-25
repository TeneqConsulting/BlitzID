"""Redis-backed job store for the blitzid API.

Jobs live entirely in Redis memory (the server runs with persistence
disabled): a queue list, a processing list, a job hash per submitted
job (raw image bytes + requested types), a token-owned claim-lease key
per running job, a result string key per finished job, an owner key
binding each job to one organization, and a submission registry zset
that distinguishes expired/claimed jobs (``410``) from unknown ids
(``404``). Every key carries an ``EXPIRE`` bounded by the job TTL (the
owner key lives to the registry grace window), and the registry zsets
are pruned to a grace window (the results index prunes itself on every
write), so memory stays bounded — nothing ever reaches disk.

Claim protocol: ``BLMOVE`` pops a job id from the queue into the
processing list and the claiming worker takes the claim key holding a
unique token (``WATCH``/``MULTI`` on the claim and job keys — exactly
one worker can own a job at a time, even when the sweeper requeues an
id that was mid-claim). Results are written once and claimed by the
read itself (claim-once — every subsequent read sees the id as gone).
A running worker extends its claim lease (and status TTL) via
:meth:`RedisJobStore.renew`, which only succeeds for the token owner;
a worker whose lease was lost learns this from ``renew`` and abandons
its result. A worker crash is recovered by the lease sweeper: ids
still in processing past ``BLITZID_API_JOB_LEASE_SECONDS`` are pushed
back onto the queue (respecting the queue cap; abandoned ids whose
payload expired are retired outright).

Tenancy: with API-key auth enabled, each submission records its
organization in an owner key (``blitzid:owner:<id>``) and every read is
gated on it. Another organization sees the id as unknown (``404``) —
never ``queued``/``running``/``done``/``410`` — and the result claim
re-checks ownership inside the same watched transaction as the delete,
so a foreign read can never consume a result. The owner key is
extended wherever the status TTL or the submission registry is, so it
outlives every tenant-visible record. Jobs submitted before owners
existed (pre-rollout, or while auth was off) carry no owner and fail
closed once auth is enabled; drain them before rollout: stop
submissions, let workers finish the queue (``/v1/health`` ``jobs``
counts reach zero), then wait out twice ``BLITZID_API_JOB_TTL_SECONDS``
so stale results expire.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, cast

import redis

from blitzid.exceptions import BlitzIDError

QUEUE_KEY = "blitzid:queue"
PROCESSING_KEY = "blitzid:processing"
JOB_PREFIX = "blitzid:job:"
STATUS_PREFIX = "blitzid:status:"
RESULT_PREFIX = "blitzid:result:"
CLAIM_PREFIX = "blitzid:claim:"
OWNER_PREFIX = "blitzid:owner:"
SUBMITTED_KEY = "blitzid:submitted"
RESULTS_KEY = "blitzid:results"


class QueueFullError(BlitzIDError):
    """The queue already holds the maximum number of jobs."""


class StaleClaimError(BlitzIDError):
    """The claim on a job was lost; the calling worker's result is
    discarded because a re-claimed worker owns the job."""


@dataclass(frozen=True)
class JobSnapshot:
    """One job's state as seen by a status read.

    Attributes:
        status: ``"queued"``, ``"running"``, ``"done"`` (a result
            exists — claimed by this read), ``"gone"`` (expired or
            already claimed), or ``"missing"`` (unknown id, expired
            past the 2x-TTL registry grace window, or — with auth
            enabled — a job the requesting organization does not own).
        result: The stored result dict when status is ``"done"``.
    """

    status: str
    result: dict[str, Any] | None = None


@dataclass(frozen=True)
class ClaimedJob:
    """One job claimed by a worker, with its payload and claim token.

    Attributes:
        job_id: The job identifier.
        image: The uploaded image's raw bytes.
        types: The requested analysis types.
        token: The unique claim token; the worker must pass it to
            :meth:`RedisJobStore.renew` and
            :meth:`RedisJobStore.write_result`, which only succeed for
            the current claim owner.
        org: The owning organization id, or ``None`` for jobs submitted
            without one (self-hosted); used for analytics attribution
            only.
    """

    job_id: str
    image: bytes
    types: list[str]
    token: str
    org: str | None = None


def _text(value: Any) -> str:
    """Decode bytes-typed Redis replies into str."""
    return value.decode() if isinstance(value, bytes) else value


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
    """

    def __init__(
        self,
        client: redis.Redis,
        ttl_seconds: int = 900,
        max_queued: int = 50,
        lease_seconds: int = 120,
    ) -> None:
        self._redis = client
        self._ttl = ttl_seconds
        self._max_queued = max_queued
        self._lease = lease_seconds

    @classmethod
    def from_url(
        cls, url: str, ttl_seconds: int, max_queued: int, lease_seconds: int
    ) -> RedisJobStore:
        """Build a store from a Redis URL (``redis://host:port/db``)."""
        client = redis.Redis.from_url(
            url,
            decode_responses=False,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        return cls(client, ttl_seconds, max_queued, lease_seconds)

    def ping(self) -> bool:
        """Whether Redis is reachable."""
        try:
            return bool(self._redis.ping())
        except redis.RedisError:
            return False

    def counts(self) -> dict[str, int]:
        """Queue, processing, and unclaimed-result counts for /v1/health.

        Unclaimed results are tracked in a zset scored by their expiry
        timestamp (pruned here and on every result write), so counting
        stays O(log n) instead of scanning the keyspace.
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
                "stored": int(stored),
            }
        except redis.RedisError:
            return {"queued": 0, "running": 0, "stored": 0}

    def submit(
        self, job_id: str, image: bytes, types: list[str], org: str | None = None
    ) -> None:
        """Store the job payload (raw image bytes) and enqueue the id.

        The capacity check and the enqueue run inside one watched
        transaction, so concurrent submissions cannot push past the
        queue cap. *org* is the owning organization resolved by API-key
        auth (never a client-supplied value); ``None`` submits an
        unowned job in the auth-disabled self-hosted flow.

        Raises:
            QueueFullError: If the queue is at capacity.
            redis.RedisError: If Redis is unreachable.
        """
        now = time.time()
        if int(self._redis.llen(QUEUE_KEY)) >= self._max_queued:
            self._prune_expired_queue_entries()
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(QUEUE_KEY)  # type: ignore[no-untyped-call]
                    if int(pipe.llen(QUEUE_KEY)) >= self._max_queued:
                        pipe.unwatch()
                        raise QueueFullError(
                            f"queue is full ({self._max_queued} queued jobs)"
                        )
                    pipe.multi()
                    pipe.hset(
                        JOB_PREFIX + job_id,
                        mapping={"image": image, "types": json.dumps(types)},
                    )
                    pipe.expire(JOB_PREFIX + job_id, self._ttl)
                    pipe.set(STATUS_PREFIX + job_id, "queued", ex=self._ttl)
                    if org is not None:
                        pipe.set(OWNER_PREFIX + job_id, org, ex=2 * self._ttl)
                    pipe.lpush(QUEUE_KEY, job_id)
                    pipe.zadd(SUBMITTED_KEY, {job_id: now})
                    self._prune_registry(pipe, now)
                    pipe.execute()
                    return
                except redis.WatchError:
                    continue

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
        poll.

        A claimed job holds a token-owned claim-lease key; the worker
        must call :meth:`renew` while it runs or the sweeper requeues
        the job once the lease expires.
        """
        token = uuid.uuid4().hex
        while True:
            if timeout > 0:
                raw_id = self._redis.blmove(
                    QUEUE_KEY, PROCESSING_KEY, int(timeout), src="RIGHT", dest="LEFT"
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
        of the owner can never lose the job.
        """
        claim_key = CLAIM_PREFIX + job_id
        job_key = JOB_PREFIX + job_id
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(claim_key, job_key)  # type: ignore[no-untyped-call]
                    if pipe.get(claim_key) is not None:
                        pipe.unwatch()
                        return None
                    raw = pipe.hgetall(job_key)
                    if not raw:
                        pipe.multi()
                        pipe.lrem(PROCESSING_KEY, 0, job_id)
                        pipe.delete(STATUS_PREFIX + job_id)
                        pipe.execute()
                        return None
                    owner = pipe.get(OWNER_PREFIX + job_id)
                    pipe.multi()
                    pipe.set(claim_key, token, ex=self._lease)
                    pipe.set(STATUS_PREFIX + job_id, "running", ex=self._ttl)
                    self._extend_owner(pipe, job_id)
                    pipe.execute()
                    return ClaimedJob(
                        job_id=job_id,
                        image=cast(bytes, raw[b"image"]),
                        types=json.loads(_text(raw[b"types"])),
                        token=token,
                        org=_text(owner) if owner is not None else None,
                    )
                except redis.WatchError:
                    continue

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
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(claim_key, job_key, QUEUE_KEY)  # type: ignore[no-untyped-call]
                    if pipe.get(claim_key) != token.encode():
                        pipe.unwatch()
                        return False
                    if pipe.lpos(PROCESSING_KEY, job_id) is None:
                        pipe.unwatch()
                        return False
                    payload_expired = int(pipe.hlen(job_key)) == 0
                    if not payload_expired and int(pipe.llen(QUEUE_KEY)) >= (
                        self._max_queued
                    ):
                        pipe.unwatch()
                        return False
                    now = time.time()
                    pipe.multi()
                    pipe.delete(claim_key)
                    pipe.lrem(PROCESSING_KEY, 0, job_id)
                    if payload_expired:
                        pipe.delete(STATUS_PREFIX + job_id)
                    else:
                        pipe.lpush(QUEUE_KEY, job_id)
                        pipe.set(STATUS_PREFIX + job_id, "queued", ex=self._ttl)
                        pipe.zadd(SUBMITTED_KEY, {job_id: now})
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
                    return
                except redis.WatchError:
                    continue

    def get(self, job_id: str, org: str | None = None) -> JobSnapshot:
        """Read a job's state; a stored result is claimed (deleted) by
        the read itself.

        Args:
            job_id: The job identifier.
            org: The owning organization resolved by API-key auth;
                ``None`` skips tenant gating in the auth-disabled
                self-hosted flow. When given, a job owned by another
                organization — or a legacy job without an owner — reads
                as ``missing`` and its result is never consumed.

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
        """Claim the stored result once, deleting it in the same step.

        The ownership re-check and the delete run in one watched
        transaction (an atomic guarded claim), so no reader can consume
        a result it is not allowed to see even when the gating read and
        the claim interleave with another tenant's poll. A plain probe
        keeps polls of still-running jobs (no result yet) off that
        transaction.
        """
        result_key = RESULT_PREFIX + job_id
        owner_key = OWNER_PREFIX + job_id
        if self._redis.get(result_key) is None:
            return None
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(result_key, owner_key)  # type: ignore[no-untyped-call]
                    owner = pipe.get(owner_key)
                    if org is not None and _text(owner) != org:
                        pipe.unwatch()
                        return None
                    raw = pipe.get(result_key)
                    if raw is None:
                        pipe.unwatch()
                        return None
                    pipe.multi()
                    pipe.delete(result_key)
                    pipe.zrem(RESULTS_KEY, job_id)
                    pipe.execute()
                    return cast(dict[str, Any], json.loads(_text(raw)))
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
        for raw_id in self._redis.lrange(PROCESSING_KEY, 0, -1):
            if self._requeue(_text(raw_id), now):
                recovered += 1
        return recovered

    def _requeue(self, job_id: str, now: float) -> bool:
        """Move an abandoned processing job back onto the queue.

        Per-job claim and payload keys plus the queue are watched, not
        the shared processing list, so unrelated result writes cannot
        abort recovery. A competing requeue still changes the queue or
        removes the processing membership checked below.

        An id whose payload expired is retired outright; a still-live
        payload is requeued unless the queue is at capacity, in which
        case it stays in processing for a later sweep.
        """
        claim_key = CLAIM_PREFIX + job_id
        job_key = JOB_PREFIX + job_id
        with self._redis.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(claim_key, job_key, QUEUE_KEY)  # type: ignore[no-untyped-call]
                    if pipe.get(claim_key) is not None:
                        pipe.unwatch()
                        return False
                    if pipe.lpos(PROCESSING_KEY, job_id) is None:
                        pipe.unwatch()
                        return False
                    payload_expired = int(pipe.hlen(JOB_PREFIX + job_id)) == 0
                    if not payload_expired and int(pipe.llen(QUEUE_KEY)) >= (
                        self._max_queued
                    ):
                        pipe.unwatch()
                        return False
                    pipe.multi()
                    pipe.lrem(PROCESSING_KEY, 0, job_id)
                    if payload_expired:
                        # nothing left to run: retire the id instead of
                        # pushing the queue past its cap
                        pipe.delete(STATUS_PREFIX + job_id)
                    else:
                        pipe.lpush(QUEUE_KEY, job_id)
                        pipe.set(STATUS_PREFIX + job_id, "queued", ex=self._ttl)
                        pipe.zadd(SUBMITTED_KEY, {job_id: now})
                        self._extend_owner(pipe, job_id)
                        self._prune_registry(pipe, now)
                    pipe.execute()
                    return True
                except redis.WatchError:
                    continue

    def _prune_expired_queue_entries(self) -> None:
        """Batch expired-ID checks when raw queue capacity is reached."""
        job_ids = [_text(raw_id) for raw_id in self._redis.lrange(QUEUE_KEY, 0, -1)]
        if not job_ids:
            return
        with self._redis.pipeline(transaction=False) as pipe:
            for job_id in job_ids:
                pipe.exists(JOB_PREFIX + job_id)
            present = pipe.execute()
        expired = [
            job_id
            for job_id, payload_exists in zip(job_ids, present, strict=True)
            if not payload_exists
        ]
        if not expired:
            return
        with self._redis.pipeline() as pipe:
            pipe.multi()
            for job_id in expired:
                pipe.lrem(QUEUE_KEY, 0, job_id)
                pipe.delete(STATUS_PREFIX + job_id)
            pipe.execute()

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
