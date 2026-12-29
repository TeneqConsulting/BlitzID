"""Worker threads claiming queued jobs, plus the processing-lease sweeper.

Workers claim jobs from the Redis job store and run analyses locally
(the app's concurrency cap bounds per-process analyses). A heartbeat
thread extends each running job's claim lease, and a lease sweeper
requeues jobs abandoned by a crashed worker.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import redis

from blitzid.api._activity import ActivitySink, classify_analysis
from blitzid.api._analyze import Engines, run_job
from blitzid.api._config import ApiConfig
from blitzid.api._job_types import ClaimedJob, StaleClaimError
from blitzid.api._jobs import RedisJobStore
from blitzid.api._pdf import is_pdf_bytes
from blitzid.api._routes import ANALYZE_ROUTE

_LOG = logging.getLogger(__name__)
#: How long a worker's blocking claim waits for the next job before
#: re-checking the stop event. Job start latency stays near zero (the
#: queue pop wakes on submit) while idle replicas issue about one
#: Redis round trip per worker per second instead of polling.
_CLAIM_BLOCK_SECONDS = 1.0
#: How long shutdown waits for running analyses before handing their
#: claims back to the queue. Must stay below Compose's stop grace period.
_SHUTDOWN_DRAIN_SECONDS = 25.0
#: Backoff after a store error before the next claim attempt.
_STORE_BACKOFF_SECONDS = 1.0


class _JobCancelled(Exception):
    """Raised in a worker whose claim on the running job was lost."""


def _lease_lost(failures: int, interval: float, lease_seconds: float) -> bool:
    """Whether consecutive renewal failures span the claim lease.

    A Redis outage longer than the lease expires the claim key while
    the analysis keeps running; the sweeper then requeues the job and
    another worker re-runs it. Abandoning at the lease boundary keeps
    that duplicate work bounded to one extra run per outage.
    """
    return failures * interval >= lease_seconds


class Workers:
    """Worker threads claiming jobs, plus the processing-lease sweeper."""

    def __init__(
        self,
        store: RedisJobStore,
        engines: Engines,
        config: ApiConfig,
        activity: ActivitySink | None = None,
    ) -> None:
        self._store = store
        self._engines = engines
        self._config = config
        self._activity = activity
        self._stop = threading.Event()
        self._active: dict[str, ClaimedJob] = {}
        self._active_lock = threading.Lock()
        self._threads = [
            threading.Thread(
                target=self._work, name=f"blitzid-worker-{index}", daemon=True
            )
            for index in range(config.max_concurrent)
        ]
        self._sweeper = threading.Thread(
            target=self._sweep, name="blitzid-sweeper", daemon=True
        )

    def start(self) -> None:
        """Recover abandoned jobs, then start workers and the sweeper."""
        self._sweep_once()
        for thread in self._threads:
            thread.start()
        self._sweeper.start()

    def stop(self, drain_seconds: float = _SHUTDOWN_DRAIN_SECONDS) -> None:
        """Stop claiming, drain briefly, then requeue unfinished claims.

        Running analyses are not interrupted; they get up to
        *drain_seconds* to finish. Claims still running after the drain
        window are released back to Redis so a replacement worker can
        pick them up immediately instead of waiting for the lease to
        expire (the old daemon thread discards its stale result).
        """
        self._stop.set()
        deadline = time.monotonic() + max(0.0, drain_seconds)
        for thread in self._threads:
            if thread.ident is None:
                continue
            remaining = deadline - time.monotonic()
            if remaining > 0:
                thread.join(timeout=remaining)
        if self._sweeper.ident is not None:
            self._sweeper.join(timeout=1.0)
        with self._active_lock:
            abandoned = list(self._active.values())
        for claimed in abandoned:
            self._release_on_shutdown(claimed)

    def _release_on_shutdown(self, claimed: ClaimedJob) -> None:
        """Hand a running claim back to the queue, logging failures."""
        try:
            released = self._store.release(claimed.job_id, claimed.token)
        except redis.RedisError as e:
            _LOG.warning(
                "job %s release on shutdown failed: %s",
                claimed.job_id,
                type(e).__name__,
            )
            return
        if released:
            _LOG.info(
                "job %s released for another worker during shutdown",
                claimed.job_id,
            )

    def _work(self) -> None:
        while not self._stop.is_set():
            claimed = self._claim_safely()
            if claimed is None:
                # Real Redis BLMOVE already waited the block window; a
                # fake or server that returns immediately must not spin.
                if not self._stop.is_set():
                    self._stop.wait(0.01)
                continue
            if self._stop.is_set():
                self._release_on_shutdown(claimed)
                break
            with self._track_claim(claimed):
                self._execute(claimed)

    @contextmanager
    def _track_claim(self, claimed: ClaimedJob) -> Iterator[None]:
        """Expose a running claim so shutdown can release it if needed."""
        with self._active_lock:
            self._active[claimed.job_id] = claimed
        try:
            yield
        finally:
            with self._active_lock:
                self._active.pop(claimed.job_id, None)

    def _execute(self, claimed: ClaimedJob) -> None:
        """Run one claimed job; any failure becomes a failed result.

        The claim lease is extended by a heartbeat thread while the
        analysis runs, so the sweeper only requeues jobs whose worker
        actually died. When the lease is lost mid-run (the job was
        re-claimed by another worker), this worker finishes what it
        is doing but discards the result — the new owner's result
        wins.

        An unexpected exception is stored as a failed result without
        its text: third-party errors can embed OCR output and document
        fields, which must not reach the polled result or the logs.
        """
        cancelled = threading.Event()
        started = time.perf_counter()
        try:
            deadline = time.monotonic() + self._config.job_timeout_seconds
            with self._lease_heartbeat(claimed, cancelled, deadline):
                result = run_job(
                    claimed.image,
                    claimed.types,
                    self._engines,
                    deadline,
                    include_crops=claimed.include_crops,
                    include_raw_text=claimed.include_raw_text,
                )
        except _JobCancelled:
            _LOG.warning(
                "job %s abandoned by this worker (claim lost mid-run)",
                claimed.job_id,
            )
            return
        except Exception as e:  # report, never crash the worker
            _LOG.warning("job %s failed: %s", claimed.job_id, type(e).__name__)
            result = {
                "state": "failed",
                "error": f"internal error ({type(e).__name__})",
                "error_code": "internal_error",
                "input": {
                    "kind": "pdf" if is_pdf_bytes(claimed.image) else "image",
                    "types": list(dict.fromkeys(claimed.types)),
                    "page_count": None,
                },
            }
        result["processing_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["expires_at"] = (
            datetime.now(UTC) + timedelta(seconds=self._config.ttl_seconds)
        ).isoformat()
        try:
            self._store.write_result(claimed.job_id, claimed.token, result)
        except StaleClaimError:
            _LOG.warning(
                "job %s result discarded (claim lost before the write)",
                claimed.job_id,
            )
        except redis.RedisError as e:
            _LOG.error(
                "job %s result lost (store unavailable): %s",
                claimed.job_id,
                type(e).__name__,
            )
        else:
            self._record_analysis(claimed, result)

    def _record_analysis(self, claimed: ClaimedJob, result: dict[str, Any]) -> None:
        """Count one terminal job outcome; never raises into the worker.

        Runs only after the result is recorded (a discarded stale claim
        is not counted — the re-claimed worker's write counts), so each
        terminal job is counted exactly once. Jobs without an owning
        organization are never attributed to one.
        """
        if self._activity is None or claimed.org is None:
            return
        try:
            self._activity.record_analysis(
                day=datetime.now(UTC).date(),
                org_id=claimed.org,
                route_template=ANALYZE_ROUTE,
                outcome=classify_analysis(result),
            )
        except Exception as e:
            _LOG.warning("analysis metric dropped: %s", type(e).__name__)

    @contextmanager
    def _lease_heartbeat(
        self,
        claimed: ClaimedJob,
        cancelled: threading.Event,
        deadline: float | None = None,
    ) -> Iterator[None]:
        """Extend a job's claim lease on a background thread.

        Sets *cancelled* when the claim lease is lost (the running
        analysis is not interrupted); the check after the context
        exits raises :class:`_JobCancelled` so the worker discards
        its result. Once *deadline* passes, renewal stops so a wedged
        analysis cannot hold the claim forever.
        """
        stop = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat,
            args=(claimed, stop, cancelled, deadline),
            name=f"blitzid-heartbeat-{claimed.job_id}",
            daemon=True,
        )
        heartbeat.start()
        try:
            yield
        finally:
            stop.set()
            heartbeat.join(timeout=1.0)
        if cancelled.is_set():
            raise _JobCancelled

    def _heartbeat(
        self,
        claimed: ClaimedJob,
        stop: threading.Event,
        cancelled: threading.Event,
        deadline: float | None = None,
    ) -> None:
        """Renew a job's claim lease until told to stop or past deadline.

        A failed renewal (the claim was lost) flags the result for
        discard — the re-claimed worker owns the job now. Store errors
        are transient, but once consecutive failures span the claim
        lease (see :func:`_lease_lost`) the lease has necessarily
        expired, so the worker abandons the result instead of racing
        the sweeper's requeue. Once *deadline* passes, renewal stops
        and the lease is left to expire for the sweeper.
        """
        interval = max(1.0, self._config.lease_seconds / 3)
        failures = 0
        while True:
            wait = interval
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                wait = min(wait, remaining)
            if stop.wait(wait):
                return
            if deadline is not None and time.monotonic() >= deadline:
                return
            try:
                if not self._store.renew(claimed.job_id, claimed.token):
                    cancelled.set()
                    return
                failures = 0
            except redis.RedisError as e:
                failures += 1
                _LOG.warning(
                    "job %s lease renewal failed: %s", claimed.job_id, type(e).__name__
                )
                if _lease_lost(failures, interval, self._config.lease_seconds):
                    cancelled.set()
                    return

    def _claim_safely(self) -> ClaimedJob | None:
        """Claim the next job; a store outage backs off instead of spinning.

        The claim blocks up to :data:`_CLAIM_BLOCK_SECONDS` on the
        queue pop (``BLMOVE``), waking the worker the moment a job is
        submitted; the loop then re-checks the stop event, so shutdown
        latency stays within one block.
        """
        try:
            return self._store.claim(timeout=_CLAIM_BLOCK_SECONDS)
        except redis.RedisError:
            self._stop.wait(_STORE_BACKOFF_SECONDS)
            return None

    def _sweep(self) -> None:
        interval = max(1.0, self._config.lease_seconds / 3)
        while not self._stop.wait(interval):
            self._sweep_once()

    def _sweep_once(self) -> None:
        try:
            recovered = self._store.sweep()
        except redis.RedisError as e:
            _LOG.error("lease sweep failed: %s", type(e).__name__)
        else:
            if recovered:
                _LOG.warning("lease sweep recovered %d abandoned job(s)", recovered)
