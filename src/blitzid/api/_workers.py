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
from datetime import UTC, datetime
from typing import Any

import redis

from blitzid.api._activity import ActivitySink, classify_analysis
from blitzid.api._analyze import Engines, run_job
from blitzid.api._config import ApiConfig
from blitzid.api._jobs import ClaimedJob, RedisJobStore, StaleClaimError
from blitzid.api._routes import ANALYZE_ROUTE

_LOG = logging.getLogger(__name__)
#: Idle claim poll interval. Kept short so a submitted job starts without
#: a perceptible queue delay; the stop event wakes workers immediately.
_IDLE_POLL_SECONDS = 0.01


class _JobCancelled(Exception):
    """Raised in a worker whose claim on the running job was lost."""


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

    def stop(self) -> None:
        """Signal stop and join running analyses (bounded wait)."""
        self._stop.set()
        for thread in [*self._threads, self._sweeper]:
            thread.join(timeout=5.0)

    def _work(self) -> None:
        while not self._stop.is_set():
            claimed = self._claim_safely()
            if claimed is None:
                self._stop.wait(_IDLE_POLL_SECONDS)
                continue
            self._execute(claimed)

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
        try:
            deadline = time.monotonic() + self._config.job_timeout_seconds
            with self._lease_heartbeat(claimed, cancelled):
                result = run_job(claimed.image, claimed.types, self._engines, deadline)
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
            }
        try:
            self._store.write_result(claimed.job_id, claimed.token, result)
        except StaleClaimError:
            _LOG.warning(
                "job %s result discarded (claim lost before the write)",
                claimed.job_id,
            )
        except redis.RedisError as e:
            _LOG.error("job %s result lost (store unavailable): %s", claimed.job_id, e)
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
            _LOG.warning("analysis metric dropped: %s", e)

    @contextmanager
    def _lease_heartbeat(
        self, claimed: ClaimedJob, cancelled: threading.Event
    ) -> Iterator[None]:
        """Extend a job's claim lease on a background thread.

        Sets *cancelled* when the claim lease is lost (the running
        analysis is not interrupted); the check after the context
        exits raises :class:`_JobCancelled` so the worker discards
        its result.
        """
        stop = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat,
            args=(claimed, stop, cancelled),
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
        self, claimed: ClaimedJob, stop: threading.Event, cancelled: threading.Event
    ) -> None:
        """Renew a job's claim lease until told to stop.

        A failed renewal (the claim was lost) flags the result for
        discard — the re-claimed worker owns the job now.
        """
        interval = max(1.0, self._config.lease_seconds / 3)
        while not stop.wait(interval):
            try:
                if not self._store.renew(claimed.job_id, claimed.token):
                    cancelled.set()
                    return
            except redis.RedisError as e:
                _LOG.warning("job %s lease renewal failed: %s", claimed.job_id, e)

    def _claim_safely(self) -> ClaimedJob | None:
        """Claim the next job; a store outage backs off instead of spinning.

        The loop polls quickly (``RedisJobStore.claim()`` is non-blocking);
        self-hosters wanting the blocking variant can call
        ``claim(timeout=...)`` — the store supports ``BLMOVE`` with a
        bounded wait. The short poll keeps job start latency near zero
        against a ~300 ms OCR-bound job without delaying shutdown.
        """
        try:
            return self._store.claim()
        except redis.RedisError:
            self._stop.wait(1.0)
            return None

    def _sweep(self) -> None:
        interval = max(1.0, self._config.lease_seconds / 3)
        while not self._stop.wait(interval):
            self._sweep_once()

    def _sweep_once(self) -> None:
        try:
            recovered = self._store.sweep()
        except redis.RedisError as e:
            _LOG.error("lease sweep failed: %s", e)
        else:
            if recovered:
                _LOG.warning("lease sweep recovered %d abandoned job(s)", recovered)
