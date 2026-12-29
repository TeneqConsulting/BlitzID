"""API submit lifecycle, job-store limits, and concurrency tests."""

from __future__ import annotations

import time
import uuid
from threading import Event
from typing import Any

import pytest

from blitzid import (
    MRZError,
)

pytest.importorskip("fastapi")

import fakeredis
import redis
from api_fakes import (
    MemoryJobStore,
    _face,
    _stub_engines,
    _StubDetector,
    _tiny_image_bytes,
)
from api_helpers import (
    _API,
    _client,
    _decode_base64_jpeg,
    _env_client,
    _poll_done,
    _RecordingActivity,
    _submit,
)

from blitzid.api._config import ApiConfig
from blitzid.api._job_types import ClaimedJob, QueueFullError, StaleClaimError
from blitzid.api._jobs import (
    CLAIM_PREFIX,
    JOB_PREFIX,
    ORG_QUEUE_KEY,
    OWNER_PREFIX,
    PROCESSING_KEY,
    QUEUE_KEY,
    QUEUED_ORG_PREFIX,
    RESULT_PREFIX,
    STATUS_PREFIX,
    RedisJobStore,
    _blocking_seconds,
)
from blitzid.api._routes import UPLOAD_ROUTES, file_count_for_path
from blitzid.api._schemas import UPLOAD_REQUEST_SCHEMAS
from blitzid.api._workers import (
    _CLAIM_BLOCK_SECONDS,
    _STORE_BACKOFF_SECONDS,
    Workers,
    _lease_lost,
)


def _assert_single_face_result(result: dict[str, Any]) -> None:
    """Assert the stubbed single-face job result."""
    assert result["status"] == "done"
    face = result["face"]
    assert len(face["faces"]) == 1
    assert face["faces"][0]["bbox"] == [10, 10, 60, 60]
    assert face["faces"][0]["landmarks"] == [
        [1, 2],
        [3, 4],
        [5, 6],
        [7, 8],
        [9, 10],
    ]
    assert face["processing_time_ms"] >= 0
    crop = _decode_base64_jpeg(face["faces"][0]["crop_base64"])
    assert crop.shape[2] == 3


class TestSubmitLifecycle:
    def test_submit_and_poll_face_job(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = _submit(client)
            assert response.status_code == 202
            body = response.json()
            assert "status" not in body
            assert body["status_path"] == f"/v1/jobs/{body['job_id']}"
            assert (
                response.headers["location"]
                == f"http://testserver/v1/jobs/{body['job_id']}"
            )
            assert body["expires_in"] == 900
            assert body["poll_after_ms"] == 250
            result = _poll_done(client, body["job_id"])
        _assert_single_face_result(result)

    def test_comma_separated_and_repeated_types(self) -> None:
        store = MemoryJobStore()
        with _client(store=store, engines=_stub_engines()) as client:
            response = _submit(client, types=["face,ocr", "face"])
            assert response.status_code == 202
            result = _poll_done(client, response.json()["job_id"])
            assert {"face", "ocr", "status", "input", "processing_time_ms"} <= set(
                result
            )
            assert result["processing_time_ms"] >= 0
            assert result["input"] == {
                "kind": "image",
                "types": ["face", "ocr"],
                "page_count": None,
            }
            assert result["ocr"]["lines"][0]["text"] == "ID"

    def test_result_reads_are_idempotent(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = _submit(client)
            job_id = response.json()["job_id"]
            assert _poll_done(client, job_id)["status"] == "done"
            again = client.get(f"{_API}/jobs/{job_id}")
            assert again.status_code == 200
            assert again.json()["status"] == "done"

    def test_unknown_job_id_404(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.get(f"{_API}/jobs/doesnotexist")
            assert response.status_code == 404

    def test_error_envelope_is_uniform(self) -> None:
        """Client-facing 4xx/5xx responses share one error envelope."""
        with _client(store=MemoryJobStore()) as client:
            unknown = client.get(f"{_API}/jobs/{'a' * 32}")
            malformed = client.get(f"{_API}/jobs/not-a-job")
            missing_route = client.get("/v1/not-a-route")
            wrong_method = client.request("DELETE", f"{_API}/jobs/{'a' * 32}")
        assert unknown.status_code == 404
        assert unknown.json() == {
            "error": {"code": "not_found", "message": "unknown job id"}
        }
        assert malformed.json()["error"]["code"] == "not_found"
        assert missing_route.status_code == 404
        assert missing_route.json() == {
            "error": {"code": "not_found", "message": "Not Found"}
        }
        assert wrong_method.status_code == 405
        assert wrong_method.json() == {
            "error": {"code": "method_not_allowed", "message": "Method Not Allowed"}
        }

    def test_unexpected_section_error_is_sanitized(self) -> None:
        """An unexpected engine failure reports a category, never the
        exception text — third-party errors can embed OCR output and
        document fields (PII) that must not reach the polled result."""
        engines = _stub_engines(faces=RuntimeError("engine exploded: JANE DOE"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client)
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "failed"
            assert result["error"] == {
                "code": "analysis_failed",
                "message": "all requested analysis sections failed",
            }
            error = result["face"]["error"]
            assert error["code"] == "internal_error"
            assert error["message"] == "internal error (RuntimeError)"
            assert "JANE DOE" not in error["message"]

    def test_mrz_not_found_is_section_error(self) -> None:
        engines = _stub_engines(mrz=MRZError("no MRZ found among OCR text lines"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="face,mrz")
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "done"
            assert result["mrz"]["status"] == "error"
            assert "no MRZ found" in result["mrz"]["error"]["message"]
            assert result["face"]["faces"]

    def test_ocr_reader_error_is_section_error(self) -> None:
        engines = _stub_engines(ocr_texts=MRZError("reader broke"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="ocr")
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "failed"
            assert (
                result["error"]["message"] == "all requested analysis sections failed"
            )
            assert "reader broke" in result["ocr"]["error"]["message"]

    def test_ttl_expiry_returns_410(self, monkeypatch: pytest.MonkeyPatch) -> None:
        store = RedisJobStore(
            fakeredis.FakeStrictRedis(), ttl_seconds=1, max_queued=50, lease_seconds=120
        )
        client = _env_client(
            monkeypatch, store=store, BLITZID_API_MAX_CONCURRENT_JOBS="0"
        )
        with client:
            response = _submit(client)
            assert response.status_code == 202
            job_id = response.json()["job_id"]
            assert client.get(f"{_API}/jobs/{job_id}").json()["status"] == "queued"
            time.sleep(1.3)
            response = client.get(f"{_API}/jobs/{job_id}")
            assert response.status_code == 410

    def test_lease_sweeper_requeues_abandoned_job(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = RedisJobStore(
            fakeredis.FakeStrictRedis(),
            ttl_seconds=900,
            max_queued=50,
            lease_seconds=120,
        )
        client = _env_client(
            monkeypatch, store=store, BLITZID_API_MAX_CONCURRENT_JOBS="0"
        )
        with client:
            _submit(client)
            claimed = store.claim()
            assert claimed is not None and claimed.job_id
            store._redis.delete(CLAIM_PREFIX + claimed.job_id)
            assert store.sweep() == 1
            snapshot = store.get(claimed.job_id)
            assert snapshot.status == "queued"
            requeued = store.claim()
            assert requeued is not None and requeued.job_id == claimed.job_id

    def test_lease_sweeper_keeps_live_claims(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = RedisJobStore(
            fakeredis.FakeStrictRedis(),
            ttl_seconds=900,
            max_queued=50,
            lease_seconds=120,
        )
        client = _env_client(
            monkeypatch, store=store, BLITZID_API_MAX_CONCURRENT_JOBS="0"
        )
        with client:
            _submit(client)
            store.claim()
            assert store.sweep() == 0

    def test_idle_worker_claims_with_bounded_block(self) -> None:
        timeouts: list[float] = []

        class _RecordingStore(MemoryJobStore):
            def claim(self, timeout: float = 0.0) -> ClaimedJob | None:
                timeouts.append(timeout)
                return None

        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=1,
            lease_seconds=120,
        )
        workers = Workers(_RecordingStore(), _stub_engines(), config)
        workers._claim_safely()
        assert timeouts == [_CLAIM_BLOCK_SECONDS]

    def test_worker_backs_off_after_store_error(self) -> None:
        waits: list[float] = []

        class _Stop:
            def is_set(self) -> bool:
                return bool(waits)

            def wait(self, timeout: float | None = None) -> bool:
                waits.append(timeout or 0.0)
                return True

        class _FailingStore(MemoryJobStore):
            def claim(self, timeout: float = 0.0) -> ClaimedJob | None:
                raise redis.RedisError("store down")

        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=1,
            lease_seconds=120,
        )
        workers = Workers(_FailingStore(), _stub_engines(), config)
        workers._stop = _Stop()
        workers._work()
        assert waits == [_STORE_BACKOFF_SECONDS]

    def test_running_job_lease_is_renewed(self) -> None:
        """A heartbeat thread extends the claim while a job runs, so a
        long analysis is not requeued as abandoned."""
        renewed: list[str] = []

        class _CountingStore(MemoryJobStore):
            def renew(self, job_id: str, token: str) -> bool:
                renewed.append(job_id)
                return super().renew(job_id, token)

        store = _CountingStore(lease_seconds=3)
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=0,
            lease_seconds=3,
        )
        workers = Workers(store, _stub_engines(), config)
        store.submit("job", b"image", ["face"])
        claimed = store.claim()
        assert claimed is not None
        with workers._lease_heartbeat(claimed, Event()):
            time.sleep(2.0)
        assert renewed.count("job") >= 1
        assert store.renew("job", claimed.token) is True

    def test_heartbeat_stops_renewing_after_job_deadline(self) -> None:
        renewed: list[str] = []

        class _CountingStore(MemoryJobStore):
            def renew(self, job_id: str, token: str) -> bool:
                renewed.append(job_id)
                return super().renew(job_id, token)

        store = _CountingStore(lease_seconds=3)
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=0,
            lease_seconds=3,
        )
        workers = Workers(store, _stub_engines(), config)
        store.submit("job", b"image", ["face"])
        claimed = store.claim()
        assert claimed is not None
        deadline = time.monotonic() + 0.05
        with workers._lease_heartbeat(claimed, Event(), deadline):
            time.sleep(0.15)
        assert renewed == []

    def test_stop_releases_unfinished_claim_for_replacement(self) -> None:
        """Shutdown requeues a job still running past the drain window."""

        class _BlockingDetector(_StubDetector):
            def __init__(self) -> None:
                super().__init__([_face()])
                self.started = Event()
                self.release = Event()

            def detect_face_landmarks(self, image_input: Any) -> list[Any]:
                self.started.set()
                self.release.wait(timeout=5.0)
                return super().detect_face_landmarks(image_input)

        detector = _BlockingDetector()
        engines = _stub_engines()
        engines.detector = detector
        store = MemoryJobStore()
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=1,
            lease_seconds=120,
        )
        workers = Workers(store, engines, config)
        store.submit("job", _tiny_image_bytes(), ["face"])
        workers.start()
        try:
            assert detector.started.wait(timeout=2.0)
            workers.stop(drain_seconds=0.01)
            assert store.get("job").status == "queued"
            replacement = store.claim()
            assert replacement is not None and replacement.job_id == "job"
        finally:
            detector.release.set()

    def test_memory_release_respects_queue_cap(self) -> None:
        store = MemoryJobStore(max_queued=1)
        store.submit("a", _tiny_image_bytes(), ["face"])
        claimed = store.claim()
        assert claimed is not None
        store.submit("b", _tiny_image_bytes(), ["face"])
        assert store.release("a", claimed.token) is False
        assert store.get("a").status == "running"

    def test_worker_abandons_job_when_lease_is_lost(self) -> None:
        """A worker whose renewal fails (lost claim) discards its
        result instead of clobbering the re-claimed worker's."""
        store = RedisJobStore(
            fakeredis.FakeStrictRedis(),
            ttl_seconds=900,
            max_queued=50,
            lease_seconds=120,
        )
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=1,
            lease_seconds=120,
        )
        engines = _stub_engines()
        workers = Workers(store, engines, config)
        store.submit("job", _tiny_image_bytes(), ["face"])
        claimed = store.claim()
        assert claimed is not None
        # a re-claimed worker took over the job mid-run
        store._redis.set(CLAIM_PREFIX + "job", "other-token", ex=120)
        with pytest.raises(StaleClaimError):
            workers._store.write_result("job", claimed.token, {"state": "done"})
        assert store._redis.get(CLAIM_PREFIX + "job") == b"other-token"

    def test_execute_discards_result_when_lease_lost(self) -> None:
        """_execute on a job whose claim is lost mid-run writes no
        result — the re-claimed worker owns the job."""

        class _SlowDetector(_StubDetector):
            def detect_face_landmarks(self, image_input: Any) -> list[Any]:
                time.sleep(2.0)  # outlast a heartbeat interval
                return super().detect_face_landmarks(image_input)

        store = RedisJobStore(
            fakeredis.FakeStrictRedis(),
            ttl_seconds=900,
            max_queued=50,
            lease_seconds=3,
        )
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=1,
            lease_seconds=3,
        )
        engines = _stub_engines()
        engines.detector = _SlowDetector([_face()])
        workers = Workers(store, engines, config)
        store.submit("job", _tiny_image_bytes(), ["face"])
        claimed = store.claim()
        assert claimed is not None
        # a re-claimed worker took over the job mid-run
        store._redis.set(CLAIM_PREFIX + "job", "other-token", ex=3)
        workers._execute(claimed)
        assert store._redis.get(RESULT_PREFIX + "job") is None
        assert store._redis.get(CLAIM_PREFIX + "job") == b"other-token"


class TestJobStoreLimits:
    """Result-count and per-organization caps of the Redis job store."""

    @staticmethod
    def _store(**kwargs: int) -> RedisJobStore:
        options: dict[str, int] = {"max_queued": 50, **kwargs}
        return RedisJobStore(
            fakeredis.FakeStrictRedis(),
            ttl_seconds=900,
            lease_seconds=120,
            **options,
        )

    @staticmethod
    def _submit_and_complete(store: RedisJobStore, org: str | None = None) -> str:
        job_id = uuid.uuid4().hex
        store.submit(job_id, b"image", ["ocr"], org)
        claimed = store.claim()
        assert claimed is not None
        store.write_result(claimed.job_id, claimed.token, {"state": "done"})
        return job_id

    def test_stored_results_cap_evicts_the_oldest(self) -> None:
        store = self._store(max_results=2)
        evicted = self._submit_and_complete(store)
        kept = [self._submit_and_complete(store) for _ in range(2)]

        assert store.counts()["results_pending_claim"] == 2
        assert store.get(evicted).status == "gone"
        for job_id in kept:
            assert store.get(job_id).status == "done"

    def test_results_cap_zero_is_unlimited(self) -> None:
        store = self._store()
        for _ in range(3):
            self._submit_and_complete(store)

        assert store.counts()["results_pending_claim"] == 3

    def test_per_org_cap_rejects_only_that_organization(self) -> None:
        store = self._store(max_queued_per_org=2)
        for _ in range(2):
            store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")

        with pytest.raises(QueueFullError, match="organization queue is full"):
            store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")
        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-b")

    def test_claim_frees_the_organization_slot(self) -> None:
        store = self._store(max_queued_per_org=1)
        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")
        claimed = store.claim()
        assert claimed is not None
        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")

    def test_sweeper_requeue_restores_the_organization_slot(self) -> None:
        store = self._store(max_queued_per_org=1)
        job_id = uuid.uuid4().hex
        store.submit(job_id, b"image", ["ocr"], "org-a")
        claimed = store.claim()
        assert claimed is not None
        store._redis.delete(f"{CLAIM_PREFIX}{job_id}")
        assert store.sweep() == 1

        with pytest.raises(QueueFullError, match="organization queue is full"):
            store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")

    def test_sweeper_requeue_in_pop_window_does_not_leak_organization_slot(
        self,
    ) -> None:
        """A requeue before the first claim transaction must not add a count."""
        store = self._store(max_queued_per_org=1)
        job_id = uuid.uuid4().hex
        store.submit(job_id, b"image", ["ocr"], "org-a")
        store._redis.lmove(QUEUE_KEY, PROCESSING_KEY, "RIGHT", "LEFT")
        assert store.sweep() == 1
        claimed = store.claim()
        assert claimed is not None
        store.write_result(claimed.job_id, claimed.token, {"state": "done"})

        assert int(store._redis.hget(ORG_QUEUE_KEY, "org-a") or 0) == 0
        assert not store._redis.exists(QUEUED_ORG_PREFIX + job_id)
        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")

    def test_sweeper_retiring_expired_payload_in_pop_window_frees_slot(self) -> None:
        store = self._store(max_queued_per_org=1)
        job_id = uuid.uuid4().hex
        store.submit(job_id, b"image", ["ocr"], "org-a")
        store._redis.lmove(QUEUE_KEY, PROCESSING_KEY, "RIGHT", "LEFT")
        store._redis.delete(JOB_PREFIX + job_id)
        assert store.sweep() == 1

        assert int(store._redis.hget(ORG_QUEUE_KEY, "org-a") or 0) == 0
        assert not store._redis.exists(QUEUED_ORG_PREFIX + job_id)
        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")

    def test_prune_ignores_legacy_jobs_without_a_queued_marker(self) -> None:
        store = self._store(max_queued=1, max_queued_per_org=1)
        legacy = uuid.uuid4().hex
        store._redis.lpush(QUEUE_KEY, legacy)
        store._redis.hset(
            JOB_PREFIX + legacy, mapping={"image": b"legacy", "types": '["ocr"]'}
        )
        store._redis.set(OWNER_PREFIX + legacy, "org-a")
        store._redis.set(STATUS_PREFIX + legacy, "queued")
        store._redis.delete(JOB_PREFIX + legacy)

        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")
        assert int(store._redis.hget(ORG_QUEUE_KEY, "org-a") or 0) == 1
        assert store.counts()["queued"] == 1

    def test_expired_payload_prune_frees_the_organization_slot(self) -> None:
        store = self._store(max_queued=1, max_queued_per_org=1)
        expired = uuid.uuid4().hex
        store.submit(expired, b"image", ["ocr"], "org-a")
        store._redis.delete(f"{JOB_PREFIX}{expired}")

        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")
        assert store.counts()["queued"] == 1

    def test_org_count_returns_to_zero_after_the_job_completes(self) -> None:
        store = self._store(max_queued_per_org=2)
        self._submit_and_complete(store, "org-a")

        assert int(store._redis.hget(ORG_QUEUE_KEY, "org-a") or 0) == 0

    def test_org_marker_has_no_ttl(self) -> None:
        store = self._store(max_queued_per_org=1)
        job_id = uuid.uuid4().hex
        store.submit(job_id, b"image", ["ocr"], "org-a")
        assert store._redis.ttl(QUEUED_ORG_PREFIX + job_id) == -1

    def test_submit_prunes_expired_entries_when_only_org_cap_is_hit(self) -> None:
        store = self._store(max_queued=50, max_queued_per_org=1)
        expired = uuid.uuid4().hex
        store.submit(expired, b"image", ["ocr"], "org-a")
        store._redis.delete(JOB_PREFIX + expired)

        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")
        assert int(store._redis.hget(ORG_QUEUE_KEY, "org-a") or 0) == 1
        assert store.counts()["queued"] == 1

    def test_requeue_waits_for_an_organization_queue_slot(self) -> None:
        store = self._store(max_queued=50, max_queued_per_org=1)
        first = uuid.uuid4().hex
        store.submit(first, b"image", ["ocr"], "org-a")
        claimed_a = store.claim()
        assert claimed_a is not None
        second = uuid.uuid4().hex
        store.submit(second, b"image", ["ocr"], "org-a")
        store._redis.delete(f"{CLAIM_PREFIX}{first}")

        assert store.sweep() == 0
        assert first.encode() in store._redis.lrange(PROCESSING_KEY, 0, -1)
        claimed_b = store.claim()
        assert claimed_b is not None
        assert claimed_b.job_id == second
        assert store.sweep() == 1
        assert int(store._redis.hget(ORG_QUEUE_KEY, "org-a") or 0) == 1

    def test_release_waits_for_an_organization_queue_slot(self) -> None:
        store = self._store(max_queued=50, max_queued_per_org=1)
        first = uuid.uuid4().hex
        store.submit(first, b"image", ["ocr"], "org-a")
        claimed = store.claim()
        assert claimed is not None
        store.submit(uuid.uuid4().hex, b"image", ["ocr"], "org-a")

        assert store.release(claimed.job_id, claimed.token) is False
        assert int(store._redis.hget(ORG_QUEUE_KEY, "org-a") or 0) == 1

    def test_eviction_race_with_a_concurrent_claim(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A claim between the size check and the delete keeps the cap."""
        store = self._store(max_results=2)
        real_evict = store._evict_overflow_results
        monkeypatch.setattr(store, "_evict_overflow_results", lambda: None)
        first = self._submit_and_complete(store)
        second = self._submit_and_complete(store)
        third = self._submit_and_complete(store)
        monkeypatch.setattr(store, "_evict_overflow_results", real_evict)

        claimed: dict[str, bool] = {"done": False}
        real_client = store._redis

        class _RacingPipeline:
            def __init__(self, pipe: Any) -> None:
                self._pipe = pipe

            def __enter__(self) -> Any:
                self._pipe.__enter__()
                return self

            def __exit__(self, *args: Any) -> Any:
                return self._pipe.__exit__(*args)

            def zcard(self, key: str) -> int:
                if not claimed["done"]:
                    claimed["done"] = True
                    assert store._claim_result(first, None) is not None
                return self._pipe.zcard(key)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._pipe, name)

        class _RacingClient:
            def __getattr__(self, name: str) -> Any:
                return getattr(real_client, name)

            def pipeline(self, *args: Any, **kwargs: Any) -> Any:
                return _RacingPipeline(real_client.pipeline(*args, **kwargs))

        monkeypatch.setattr(store, "_redis", _RacingClient())

        store._evict_overflow_results()

        assert store.counts()["results_pending_claim"] == 2
        assert store.get(second).status == "done"
        assert store.get(third).status == "done"

    def test_eviction_failure_keeps_result_and_records_analysis(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self._store(max_results=1)

        def fail_eviction() -> None:
            raise redis.RedisError("eviction unavailable")

        monkeypatch.setattr(store, "_evict_overflow_results", fail_eviction)

        class _AnalysisActivity(_RecordingActivity):
            def __init__(self) -> None:
                super().__init__([])
                self.analyses: list[dict[str, Any]] = []

            def record_analysis(self, **kwargs: Any) -> None:
                self.analyses.append(kwargs)

        activity = _AnalysisActivity()
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=1,
            lease_seconds=120,
        )
        workers = Workers(store, _stub_engines(), config, activity)
        job_id = uuid.uuid4().hex
        store.submit(job_id, _tiny_image_bytes(), ["face"], "org-a")
        claimed = store.claim()
        assert claimed is not None
        workers._execute(claimed)

        assert store.get(job_id, "org-a").status == "done"
        assert len(activity.analyses) == 1

    def test_blocking_claim_timeout_is_clamped_to_whole_seconds(self) -> None:
        assert _blocking_seconds(0.01) == 1
        assert _blocking_seconds(0.5) == 1
        assert _blocking_seconds(3) == 3

    def test_heartbeat_abandons_after_failures_span_the_lease(self) -> None:
        assert _lease_lost(3, 1.0, 3.0)
        assert _lease_lost(4, 1.0, 3.0)
        assert not _lease_lost(2, 1.0, 3.0)
        assert not _lease_lost(0, 1.0, 3.0)


class TestUploadRouteDescriptors:
    """The route descriptor table drives limits, parsing, and OpenAPI."""

    def test_descriptors_match_the_openapi_schemas(self) -> None:
        for route in UPLOAD_ROUTES.values():
            schema = UPLOAD_REQUEST_SCHEMAS[route.schema_name]
            assert schema["title"] == route.schema_name
            required = set(schema["required"])
            assert set(route.file_fields) <= required
            for field_name in route.file_fields:
                assert schema["properties"][field_name]["format"] == "binary"
            assert file_count_for_path(route.path) == len(route.file_fields)

    def test_every_descriptor_route_is_registered(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            registered = {getattr(route, "path", "") for route in client.app.routes}
        assert {route.path for route in UPLOAD_ROUTES.values()} <= registered
