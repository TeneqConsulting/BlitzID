"""RedisJobStore, real-engine, and golden OCR baseline tests."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, Thread
from typing import Any
from unittest.mock import Mock

import cv2
import pytest

from blitzid import (
    FaceDetectorDNN,
    MRZReader,
    RapidOCRReader,
)

pytest.importorskip("fastapi")

import fakeredis
import redis
from api_fakes import (
    MemoryJobStore,
    _image_bytes,
    _RecordingMRZReader,
    _RecordingRealOCRReader,
    _structured_record,
    _StubStructuredReader,
)
from api_helpers import (
    _env_client,
    _poll_done,
    _submit,
)

from blitzid.api._analyze import Engines, _run_sections
from blitzid.api._job_types import JobSnapshot, QueueFullError, StaleClaimError
from blitzid.api._jobs import (
    CLAIM_PREFIX,
    JOB_PREFIX,
    PROCESSING_KEY,
    QUEUE_KEY,
    RESULT_GRACE_SECONDS,
    RESULT_PREFIX,
    RedisJobStore,
)

_INTEGRATION = bool(os.environ.get("BLITZID_OCR_INTEGRATION"))
_GOLDEN_FIXTURE = Path(__file__).parent / "fixtures" / "golden_reading_baseline.json"
_GOLDEN_BASELINE: dict[str, dict[str, Any]] = json.loads(_GOLDEN_FIXTURE.read_text())


class TestRedisJobStore:
    def _store(self, **kwargs: int) -> RedisJobStore:
        return RedisJobStore(
            fakeredis.FakeStrictRedis(),
            ttl_seconds=kwargs.get("ttl_seconds", 900),
            max_queued=kwargs.get("max_queued", 50),
            lease_seconds=kwargs.get("lease_seconds", 120),
        )

    def _submit(self, store: RedisJobStore, job_id: str) -> None:
        store.submit(job_id, b"image-bytes", ["face"])

    def _race_gets(
        self, store: RedisJobStore, job_id: str, orgs: list[str]
    ) -> list[tuple[str, JobSnapshot]]:
        """Race concurrent ``get`` calls from several organizations."""
        barrier = Barrier(len(orgs))
        snapshots: list[tuple[str, JobSnapshot]] = []

        def read(org: str) -> None:
            barrier.wait()
            snapshots.append((org, store.get(job_id, org)))

        threads = [Thread(target=read, args=(org,)) for org in orgs]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return snapshots

    def test_submit_claim_fifo(self) -> None:
        store = self._store()
        self._submit(store, "a")
        self._submit(store, "b")
        first = store.claim()
        assert first is not None and first.job_id == "a"
        assert first.image == b"image-bytes"
        assert first.types == ["face"]
        second = store.claim()
        assert second is not None and second.job_id == "b"
        assert store.claim() is None

    def test_status_transitions(self) -> None:
        store = self._store()
        self._submit(store, "a")
        assert store.get("a").status == "queued"
        claimed = store.claim()
        assert claimed is not None and claimed.job_id == "a"
        assert store.get("a").status == "running"
        store.write_result("a", claimed.token, {"state": "done"})
        snapshot = store.get("a")
        assert snapshot.status == "done"
        assert snapshot.result == {"state": "done"}
        # Idempotent retry within the grace window.
        assert store.get("a").status == "done"
        store._redis.delete(RESULT_PREFIX + "a")
        assert store.get("a").status == "gone"

    def test_claim_accepts_legacy_payload_without_option_fields(self) -> None:
        store = self._store()
        store._redis.lpush(QUEUE_KEY, "legacy")
        store._redis.hset(
            JOB_PREFIX + "legacy", mapping={"image": b"legacy", "types": '["face"]'}
        )
        claimed = store.claim()
        assert claimed is not None
        assert (claimed.include_crops, claimed.include_raw_text) == (True, False)

    def test_reported_expiry_matches_the_grace_window(self) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result(
            "a",
            claimed.token,
            {"state": "done", "expires_at": "2099-01-01T00:00:00+00:00"},
        )
        first = store.get("a")
        assert first.status == "done" and first.result is not None
        now = datetime.now(UTC)
        expiry = datetime.fromisoformat(first.result["expires_at"])
        assert now <= expiry <= now + timedelta(seconds=RESULT_GRACE_SECONDS + 2)
        retry = store.get("a")
        assert retry.status == "done" and retry.result is not None
        retry_expiry = datetime.fromisoformat(retry.result["expires_at"])
        assert abs((retry_expiry - expiry).total_seconds()) < 2

    def test_result_committed_during_poll_is_claimed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        original = store._claim_result
        probes: list[int] = []

        def racing_probe(job_id: str, org: str | None) -> dict[str, Any] | None:
            probes.append(1)
            result = original(job_id, org)
            if result is None and len(probes) == 1:
                # Worker finishes between the probe and the status read.
                store.write_result(job_id, claimed.token, {"state": "done"})
                return None
            return result

        monkeypatch.setattr(store, "_claim_result", racing_probe)
        snapshot = store.get("a")
        assert snapshot.status == "done"
        assert snapshot.result == {"state": "done"}
        assert len(probes) == 2

    def test_concurrent_result_reads_are_idempotent(self) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        barrier = Barrier(8)
        snapshots: list[JobSnapshot] = []

        def read_result() -> None:
            barrier.wait()
            snapshots.append(store.get("a"))

        threads = [Thread(target=read_result) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert [snapshot.status for snapshot in snapshots].count("done") == 8

    def test_result_grace_window_is_bounded(self) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        assert store.get("a").status == "done"
        ttl = store._redis.ttl(RESULT_PREFIX + "a")
        assert 0 < ttl <= RESULT_GRACE_SECONDS

    def test_other_org_reads_missing_without_consuming_the_result(self) -> None:
        store = self._store()
        store.submit("a", b"image-bytes", ["face"], "org-a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        intruder = store.get("a", "org-b")
        assert intruder.status == "missing"
        assert intruder.result is None
        assert store.get("a", "org-a").status == "done"

    def test_other_org_reads_missing_while_the_job_is_pending(self) -> None:
        store = self._store()
        store.submit("a", b"image-bytes", ["face"], "org-a")
        assert store.get("a", "org-a").status == "queued"
        assert store.get("a", "org-b").status == "missing"
        claimed = store.claim()
        assert claimed is not None
        assert store.get("a", "org-a").status == "running"
        assert store.get("a", "org-b").status == "missing"

    def test_other_org_reads_missing_for_claimed_records(self) -> None:
        store = self._store()
        store.submit("a", b"image-bytes", ["face"], "org-a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        assert store.get("a", "org-a").status == "done"
        store._redis.delete(RESULT_PREFIX + "a")
        assert store.get("a", "org-a").status == "gone"
        assert store.get("a", "org-b").status == "missing"

    def test_ownerless_job_fails_closed_for_orgs(self) -> None:
        store = self._store()
        store.submit("a", b"image-bytes", ["face"])
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        assert store.get("a", "org-a").status == "missing"
        assert store.get("a").status == "done"

    def test_concurrent_org_claims_have_one_owner_winner(self) -> None:
        store = self._store()
        store.submit("a", b"image-bytes", ["face"], "org-a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        snapshots = self._race_gets(store, "a", ["org-a"] * 4 + ["org-b"] * 4)
        owners = [s.status for org, s in snapshots if org == "org-a"]
        intruders = [s.status for org, s in snapshots if org == "org-b"]
        assert owners == ["done"] * 4
        assert intruders == ["missing"] * 4

    def test_unknown_id_missing(self) -> None:
        assert self._store().get("nope").status == "missing"

    def test_from_url_configures_socket_timeouts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = Mock(return_value=fakeredis.FakeStrictRedis())
        monkeypatch.setattr(redis.Redis, "from_url", factory)
        RedisJobStore.from_url("redis://localhost:6379/0", 900, 50, 120)
        options = factory.call_args.kwargs
        assert options["socket_timeout"] == 5
        assert options["socket_connect_timeout"] == 5

    def test_idle_read_prunes_expired_submission_registry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self._store(ttl_seconds=1)
        monkeypatch.setattr("blitzid.api._jobs.time.time", lambda: 1000.0)
        self._submit(store, "a")
        store._redis.delete("blitzid:status:a")
        monkeypatch.setattr("blitzid.api._jobs.time.time", lambda: 1002.1)
        assert store.get("a").status == "missing"

    def test_active_read_does_not_prune_global_registry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self._store()
        self._submit(store, "a")
        prune = Mock()
        monkeypatch.setattr(store._redis, "zremrangebyscore", prune)
        assert store.get("a").status == "queued"
        prune.assert_not_called()

    def test_max_queued_raises(self) -> None:
        store = self._store(max_queued=1)
        self._submit(store, "a")
        with pytest.raises(QueueFullError, match="queue is full"):
            self._submit(store, "b")

    def test_expired_queue_entry_does_not_consume_capacity(self) -> None:
        store = self._store(max_queued=1)
        self._submit(store, "expired")
        store._redis.delete(JOB_PREFIX + "expired")
        self._submit(store, "fresh")
        assert store._redis.lrange(QUEUE_KEY, 0, -1) == [b"fresh"]

    def test_below_cap_does_not_scan_for_expired_queue_ids(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self._store(max_queued=2)
        prune = Mock()
        monkeypatch.setattr(store, "_prune_expired_queue_entries", prune)
        self._submit(store, "a")
        prune.assert_not_called()

    def test_full_queue_prune_batches_payload_checks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self._store(max_queued=1)
        self._submit(store, "expired")
        store._redis.delete(JOB_PREFIX + "expired")
        monkeypatch.setattr(
            store._redis,
            "exists",
            Mock(side_effect=AssertionError("unbatched Redis EXISTS call")),
        )
        self._submit(store, "fresh")
        assert store.get("fresh").status == "queued"

    def test_concurrent_submits_respect_cap(self) -> None:
        store = self._store(max_queued=5)
        accepted: list[str] = []
        rejected: list[str] = []
        barrier = Barrier(8)

        def worker(index: int) -> None:
            barrier.wait()
            try:
                self._submit(store, f"job-{index}")
            except QueueFullError:
                rejected.append(f"job-{index}")
            else:
                accepted.append(f"job-{index}")

        threads = [Thread(target=worker, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(accepted) == 5
        assert len(rejected) == 3
        assert int(store._redis.llen(QUEUE_KEY)) == 5

    def test_claim_skips_expired_job(self) -> None:
        store = self._store()
        self._submit(store, "expired")
        self._submit(store, "fresh")
        store._redis.delete(JOB_PREFIX + "expired")
        claimed = store.claim()
        assert claimed is not None and claimed.job_id == "fresh"
        assert store.claim() is None
        # the expired id is retired: polls see gone, not forever-queued
        assert store.get("expired").status == "gone"

    def test_renew_extends_claim_and_status_lease(self) -> None:
        store = self._store(lease_seconds=120)
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        assert store.renew("a", claimed.token) is True
        assert 0 < int(store._redis.ttl(CLAIM_PREFIX + "a")) <= 120
        store._redis.delete(CLAIM_PREFIX + "a")
        assert store.renew("a", claimed.token) is False

    def test_renew_rejects_foreign_token(self) -> None:
        store = self._store(lease_seconds=120)
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        assert store.renew("a", "not-the-owner") is False
        assert store.renew("a", claimed.token) is True

    def test_release_returns_claim_to_queue(self) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        assert store.release("a", "not-the-owner") is False
        assert store.get("a").status == "running"
        assert store.release("a", claimed.token) is True
        assert store.get("a").status == "queued"
        replacement = store.claim()
        assert replacement is not None and replacement.job_id == "a"
        assert store.renew("a", claimed.token) is False

    def test_release_respects_queue_cap(self) -> None:
        store = self._store(max_queued=1)
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        self._submit(store, "b")
        assert store.release("a", claimed.token) is False
        assert store.get("a").status == "running"

    def test_write_result_rejects_stale_claim(self) -> None:
        store = self._store(lease_seconds=120)
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store._redis.set(CLAIM_PREFIX + "a", "other-token", ex=120)
        with pytest.raises(StaleClaimError, match="claim on job a was lost"):
            store.write_result("a", claimed.token, {"state": "done"})
        assert store.get("a").status == "running"

    def test_write_result_frees_job_payload(self) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        assert not store._redis.exists(JOB_PREFIX + "a")
        assert not store._redis.exists(CLAIM_PREFIX + "a")

    def test_results_index_self_prunes_on_write(self) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        assert store.counts()["results_pending_claim"] == 1
        # simulate the result key's TTL window passing without a
        # claim-once read: the index entry's expiry score is due
        store._redis.zadd("blitzid:results", {"a": 0})
        self._submit(store, "b")
        claimed_b = store.claim()
        assert claimed_b is not None
        store.write_result("b", claimed_b.token, {"state": "done"})
        assert store.counts()["results_pending_claim"] == 1

    def test_requeued_id_is_claimed_once(self) -> None:
        """When the sweeper requeues an id that a worker popped but
        did not claim, the next claim turn has exactly one winner."""
        store = self._store()
        self._submit(store, "a")
        # worker pops the id; sweeper requeues it before any claim
        store._redis.lmove(QUEUE_KEY, "blitzid:processing", "RIGHT", "LEFT")
        store._redis.lpush(QUEUE_KEY, "a")
        first = store.claim()
        assert first is not None and first.job_id == "a"
        # a second claimant racing the same queue turn loses to the
        # token owner (the claim key exists and holds the token)
        assert store.renew("a", "imposter-token") is False
        with pytest.raises(StaleClaimError, match="claim on job a was lost"):
            store.write_result("a", "imposter-token", {"state": "done"})
        assert store.get("a").status == "running"

    def test_requeue_does_not_watch_global_processing_list(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store._redis.delete(CLAIM_PREFIX + "a")
        original_pipeline = store._redis.pipeline
        watched: list[str] = []

        def recording_pipeline() -> Any:
            pipe = original_pipeline()
            original_watch = pipe.watch

            def record_watch(*keys: str) -> Any:
                watched.extend(keys)
                return original_watch(*keys)

            pipe.watch = record_watch
            return pipe

        monkeypatch.setattr(store._redis, "pipeline", recording_pipeline)
        assert store.sweep() == 1
        assert PROCESSING_KEY not in watched
        assert store.get("a").status == "queued"

    def test_requeue_ignores_id_already_removed_from_processing(self) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store._redis.delete(CLAIM_PREFIX + "a")
        store._redis.lrem(PROCESSING_KEY, 0, "a")
        assert store.sweep() == 0
        assert store._redis.lrange(QUEUE_KEY, 0, -1) == []

    def test_sweep_requeues_expired_leases_only(self) -> None:
        store = self._store()
        self._submit(store, "dead")
        self._submit(store, "live")
        store.claim()
        store.claim()
        store._redis.delete(CLAIM_PREFIX + "dead")
        assert store.sweep() == 1
        assert store.get("dead").status == "queued"
        assert store.get("live").status == "running"

    def test_sweep_respects_queue_cap_and_drops_expired(self) -> None:
        store = self._store(max_queued=2)
        self._submit(store, "queued")
        self._submit(store, "dead")
        # both claimed, then both workers die; the queue refills to cap
        claimed_queued = store.claim()
        claimed_dead = store.claim()
        assert claimed_queued is not None and claimed_dead is not None
        self._submit(store, "filler1")
        self._submit(store, "filler2")
        store._redis.delete(CLAIM_PREFIX + "queued", CLAIM_PREFIX + "dead")
        # queue at cap: the live-payload id stays in processing
        assert store.sweep() == 0
        assert store.get("queued").status == "running"
        assert int(store._redis.llen(QUEUE_KEY)) == 2
        # expired payload: dropped from processing instead of requeued
        store._redis.delete(JOB_PREFIX + "dead")
        assert store.sweep() == 1
        # the id stays known (gone, not missing) — the client that
        # submitted it learns its result will never come
        assert store.get("dead").status == "gone"
        assert int(store._redis.llen(PROCESSING_KEY)) == 1

    def test_counts_and_ping(self) -> None:
        store = self._store()
        self._submit(store, "a")
        claimed = store.claim()
        assert claimed is not None
        store.write_result("a", claimed.token, {"state": "done"})
        self._submit(store, "b")
        assert store.ping() is True
        assert store.counts() == {
            "queued": 1,
            "running": 0,
            "results_pending_claim": 1,
        }
        assert store._redis.llen(QUEUE_KEY) == 1
        assert store.get("a").status == "done"
        assert store.counts()["results_pending_claim"] == 0


class TestRealEngines:
    """Real-engine lifecycle, gated behind BLITZID_OCR_INTEGRATION=1."""

    @pytest.mark.skipif(
        not _INTEGRATION, reason="set BLITZID_OCR_INTEGRATION=1 to download models"
    )
    def test_specimen_full_pipeline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixtures = Path(__file__).parent.parent / "images"
        specimen = fixtures / "nl_td1_id_specimen.jpg"
        ocr_reader = RapidOCRReader(log_level=logging.WARNING)
        engines = Engines(
            detector=FaceDetectorDNN(enable_cache=False, log_level=logging.WARNING),
            ocr_reader=ocr_reader,
            mrz_reader=MRZReader(reader=ocr_reader, log_level=logging.WARNING),
        )
        with _env_client(
            monkeypatch, store=MemoryJobStore(), engines=engines
        ) as client:
            data = _image_bytes(cv2.imread(str(specimen)), ".jpg")
            response = _submit(client, types="face,ocr,mrz", data=data)
            assert response.status_code == 202
            result = _poll_done(client, response.json()["job_id"], timeout=60.0)
            assert result["status"] == "done"
            assert len(result["face"]["faces"]) == 1
            assert result["face"]["faces"][0]["confidence"] > 0.5
            assert result["ocr"]["lines"]
            record = result["mrz"]["record"]
            assert record["mrz_type"] == "TD1"
            assert record["surname"] == "DE BRUIJN"
            assert record["given_names"] == "WILLEKE LISELOTTE"


def _assert_ocr_lines(
    observed: list[dict[str, Any]], expected: list[dict[str, Any]]
) -> None:
    assert len(observed) == len(expected)
    for index, (got, wanted) in enumerate(zip(observed, expected, strict=True)):
        assert got["bbox"] == wanted["bbox"], f"line {index} bbox"
        assert got["text"] == wanted["text"], f"line {index} text"
        assert got["confidence"] == pytest.approx(wanted["confidence"], abs=2e-3), (
            f"line {index} confidence"
        )


def _assert_sections(
    sections: dict[str, Any], expected: dict[str, Any], error_type: str | None
) -> None:
    assert sections["structured"]["record"]["document_type"] == "id"
    if "mrz" in expected:
        assert sections["mrz"]["record"] == expected["mrz"]
        assert error_type is None
    else:
        assert "error" in sections["mrz"]
        assert error_type == expected["mrz_error"]


class TestGoldenReadingBaseline:
    """Golden specimen readings, gated behind BLITZID_OCR_INTEGRATION=1."""

    @pytest.mark.skipif(
        not _INTEGRATION, reason="set BLITZID_OCR_INTEGRATION=1 to download models"
    )
    @pytest.mark.parametrize(
        "relative",
        sorted(_GOLDEN_BASELINE),
        ids=[Path(relative).name for relative in sorted(_GOLDEN_BASELINE)],
    )
    def test_specimen_reading_matches_golden_baseline(self, relative: str) -> None:
        self._assert_specimen_matches(relative, _GOLDEN_BASELINE[relative])

    def _assert_specimen_matches(self, relative: str, expected: dict[str, Any]) -> None:
        ocr_reader = _RecordingRealOCRReader(log_level=40)
        mrz_reader = _RecordingMRZReader(reader=ocr_reader, log_level=40)
        engines = Engines(
            detector=None,
            ocr_reader=ocr_reader,
            mrz_reader=mrz_reader,
            structured_reader=_StubStructuredReader(_structured_record()),
        )
        image = cv2.imread(str(Path(__file__).parent.parent / relative))
        assert image is not None
        sections = _run_sections(image, ["structured", "mrz"], engines)
        observed_lines = json.loads(
            json.dumps([asdict(line) for line in ocr_reader.reads[-1]])
        )
        _assert_ocr_lines(observed_lines, expected["ocr"])
        _assert_sections(sections, expected, mrz_reader.error_type)
