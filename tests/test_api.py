"""Tests for the blitzid API (gated on fastapi).

App tests run against an in-process job-store fake and stub engines —
no Redis server, no models, no network. Store-logic tests run the real
RedisJobStore against fakeredis (no Redis server). Real-engine
variants run behind BLITZID_OCR_INTEGRATION=1 (downloads models).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from datetime import date
from importlib.metadata import version
from pathlib import Path
from threading import Barrier, Event, Thread
from types import MappingProxyType, ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from blitzid import (
    AntiSpoofResult,
    BarcodeError,
    BarcodeRecord,
    ExtractedField,
    Face,
    FaceAttributes,
    FaceDetectorDNN,
    FaceVerificationError,
    ImageError,
    ModelError,
    MRZError,
    MRZReader,
    MRZRecord,
    OCRText,
    QualityReport,
    RapidOCRReader,
    StructuredOCR,
    VerificationResult,
)

pytest.importorskip("fastapi")

import fakeredis
import redis
from fastapi.testclient import TestClient

from blitzid._models import default_intra_op_threads
from blitzid.api._analyze import Engines, _run_sections, run_job
from blitzid.api._app import _WARMUP_SHAPES, _warm_ocr_engine, create_app
from blitzid.api._config import ApiConfig
from blitzid.api._jobs import (
    CLAIM_PREFIX,
    JOB_PREFIX,
    PROCESSING_KEY,
    QUEUE_KEY,
    RESULT_PREFIX,
    ClaimedJob,
    JobSnapshot,
    QueueFullError,
    RedisJobStore,
    StaleClaimError,
)
from blitzid.api._liveness import ChallengeStore
from blitzid.api._workers import _IDLE_POLL_SECONDS, Workers


def _now() -> float:
    """Monotonic-ish clock the fake can be wound forward with."""
    return time.monotonic()


class MemoryJobStore:
    """RedisJobStore-shaped in-process fake (same interface).

    Mirrors the real store's lease and registry semantics: claims are
    token-owned with expiry timestamps, results are claim-once, reads
    are gated on the owning organization when one is given, and the
    submission registry prunes to a 2x-TTL grace window so expired
    ids become ``missing`` (404), not ``gone`` (410), after the window.
    """

    def __init__(
        self, max_queued: int = 50, ttl_seconds: int = 900, lease_seconds: int = 120
    ) -> None:
        self._queue: deque[str] = deque()
        self._processing: list[str] = []
        self._jobs: dict[str, tuple[bytes, list[str]]] = {}
        self._status: dict[str, str] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._claims: dict[str, tuple[str, float]] = {}
        self._submitted: dict[str, float] = {}
        self._owners: dict[str, str] = {}
        self._max_queued = max_queued
        self._ttl = ttl_seconds
        self._lease = lease_seconds

    def ping(self) -> bool:
        return True

    def counts(self) -> dict[str, int]:
        return {
            "queued": len(self._queue),
            "running": len(self._processing),
            "stored": len(self._results),
        }

    def submit(
        self, job_id: str, image: bytes, types: list[str], org: str | None = None
    ) -> None:
        if len(self._queue) >= self._max_queued:
            raise QueueFullError(f"queue is full ({self._max_queued} queued jobs)")
        self._prune_registry()
        self._jobs[job_id] = (image, types)
        self._status[job_id] = "queued"
        self._queue.appendleft(job_id)
        self._submitted[job_id] = _now()
        if org is not None:
            self._owners[job_id] = org

    def claim(self, timeout: float = 0.0) -> ClaimedJob | None:
        """Non-blocking claim; *timeout* is honored as a short wait."""
        deadline = time.monotonic() + timeout
        while True:
            while self._queue:
                job_id = self._queue.pop()
                job = self._jobs.get(job_id)
                if job is None:
                    self._status.pop(job_id, None)
                    continue
                if job_id in self._claims:
                    continue
                token = uuid.uuid4().hex
                self._processing.append(job_id)
                self._status[job_id] = "running"
                self._claims[job_id] = (token, _now() + self._lease)
                return ClaimedJob(
                    job_id=job_id,
                    image=job[0],
                    types=job[1],
                    token=token,
                    org=self._owners.get(job_id),
                )
            if deadline <= time.monotonic():
                return None
            time.sleep(0.01)

    def renew(self, job_id: str, token: str) -> bool:
        claim = self._claims.get(job_id)
        if claim is None or claim[0] != token or claim[1] <= _now():
            return False
        self._claims[job_id] = (token, _now() + self._lease)
        return True

    def release(self, job_id: str, token: str) -> bool:
        claim = self._claims.get(job_id)
        if claim is None or claim[0] != token:
            return False
        if job_id in self._jobs and len(self._queue) >= self._max_queued:
            return False
        self._claims.pop(job_id, None)
        return self._requeue(job_id)

    def write_result(self, job_id: str, token: str, result: dict[str, Any]) -> None:
        claim = self._claims.get(job_id)
        if claim is None or claim[0] != token:
            raise StaleClaimError(f"claim on job {job_id} was lost")
        self._results[job_id] = result
        if job_id in self._processing:
            self._processing.remove(job_id)
        self._claims.pop(job_id, None)
        self._jobs.pop(job_id, None)
        self._status.pop(job_id, None)

    def get(self, job_id: str, org: str | None = None) -> JobSnapshot:
        if org is not None and self._owners.get(job_id) != org:
            return JobSnapshot("missing")
        self._prune_registry()
        result = self._results.pop(job_id, None)
        if result is not None:
            return JobSnapshot("done", result)
        status = self._status.get(job_id)
        if status is not None:
            return JobSnapshot(status)
        if job_id in self._submitted:
            return JobSnapshot("gone")
        return JobSnapshot("missing")

    def sweep(self) -> int:
        requeued = 0
        for job_id in list(self._processing):
            claim = self._claims.get(job_id)
            if claim is not None and claim[1] > _now():
                continue
            self._claims.pop(job_id, None)
            if self._requeue(job_id):
                requeued += 1
        return requeued

    def _requeue(self, job_id: str) -> bool:
        if job_id not in self._jobs:
            self._processing.remove(job_id)
            self._status.pop(job_id, None)
            return True
        if len(self._queue) >= self._max_queued:
            return False
        self._processing.remove(job_id)
        self._queue.appendleft(job_id)
        self._status[job_id] = "queued"
        return True

    def _prune_registry(self) -> None:
        """Drop submitted ids past the 2x-TTL grace window (404)."""
        cutoff = _now() - 2 * self._ttl
        for job_id, submitted_at in list(self._submitted.items()):
            if submitted_at <= cutoff:
                del self._submitted[job_id]
                self._owners.pop(job_id, None)


class _StubDetector:
    """FaceDetectorDNN stand-in returning a fixed result or error."""

    def __init__(self, faces: list[Any] | Exception) -> None:
        self._faces = faces
        self.calls = 0

    def detect_face_landmarks(self, image_input: Any) -> list[Any]:
        self.calls += 1
        if isinstance(self._faces, Exception):
            raise self._faces
        return self._faces


class _StubOCRReader:
    """RapidOCRReader stand-in returning fixed lines or an error."""

    def __init__(self, texts: list[OCRText] | Exception) -> None:
        self._texts = texts
        self.calls = 0

    def read(self, image_input: Any) -> list[OCRText]:
        self.calls += 1
        if isinstance(self._texts, Exception):
            raise self._texts
        return self._texts


class _StubMRZReader:
    """MRZReader stand-in returning a fixed record or error."""

    def __init__(self, record: MRZRecord | Exception) -> None:
        self._record = record
        self.calls = 0
        self.read_calls = 0
        self.parse_calls = 0
        self.parse_images: list[Any] = []

    def _result(self) -> MRZRecord:
        self.calls += 1
        if isinstance(self._record, Exception):
            raise self._record
        return self._record

    def read(self, image_input: Any) -> MRZRecord:
        self.read_calls += 1
        return self._result()

    def parse(self, lines: Any, img: Any = None) -> MRZRecord:
        self.parse_calls += 1
        self.parse_images.append(img)
        return self._result()


class _StubBarcodeReader:
    """BarcodeReader stand-in returning a fixed record or error."""

    def __init__(self, record: BarcodeRecord | Exception) -> None:
        self._record = record
        self.calls = 0

    def read(self, image_input: Any) -> BarcodeRecord:
        self.calls += 1
        if isinstance(self._record, Exception):
            raise self._record
        return self._record


class _StubAttributeReader:
    """FaceAttributeReader stand-in returning a fixed result or error."""

    def __init__(self, attributes: list[Any] | Exception) -> None:
        self._attributes = attributes
        self.calls = 0

    def read_faces(self, img: Any, faces: Any) -> list[Any]:
        self.calls += 1
        if isinstance(self._attributes, Exception):
            raise self._attributes
        return self._attributes


class _StubAntiSpoofReader:
    """AntiSpoofReader stand-in returning fixed scores or an error."""

    def __init__(self, scores: list[Any] | Exception) -> None:
        self._scores = scores
        self.calls = 0

    def read_faces(self, img: Any, faces: Any) -> list[Any]:
        self.calls += 1
        if isinstance(self._scores, Exception):
            raise self._scores
        return self._scores


class _SequenceDetector(_StubDetector):
    """Detector stub returning one face list per call, frame by frame."""

    def __init__(self, batches: list[list[Any]]) -> None:
        super().__init__([_face()])
        self._batches = list(batches)

    def detect_face_landmarks(self, image_input: Any) -> list[Any]:
        return self._batches.pop(0)


class _StubVerifier:
    """FaceVerifier stand-in recording the faces it is asked to compare."""

    def __init__(self, result: VerificationResult | Exception) -> None:
        self._result = result
        self.compared: list[tuple[Any, Any]] = []

    def verify_faces(
        self, image1: Any, face1: Any, image2: Any, face2: Any
    ) -> VerificationResult:
        self.compared.append((face1, face2))
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class _StubStructuredReader:
    """StructuredOCRReader stand-in returning a fixed record or error."""

    def __init__(self, record: StructuredOCR | Exception) -> None:
        self._record = record
        self.calls = 0

    def read(self, texts: Any, kind: str = "auto") -> StructuredOCR:
        self.calls += 1
        if isinstance(self._record, Exception):
            raise self._record
        return self._record


class _StubCropper:
    """DocumentCropper classical-pass stand-in returning a fixed result."""

    def __init__(
        self, result: tuple[np.ndarray | None, QualityReport] | Exception
    ) -> None:
        self._result = result
        self.calls = 0

    def crop_classical(
        self, image_input: Any, side: str = "unknown"
    ) -> tuple[np.ndarray | None, QualityReport]:
        self.calls += 1
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class _RecordingOCRReader(_StubOCRReader):
    """OCR stub recording the image it was asked to read."""

    def __init__(self, texts: list[OCRText] | Exception) -> None:
        super().__init__(texts)
        self.inputs: list[np.ndarray] = []

    def read(self, image_input: Any) -> list[OCRText]:
        self.inputs.append(image_input)
        return super().read(image_input)


class _RecordingRealOCRReader(RapidOCRReader):
    """Real RapidOCR reader recording the text lines of each read."""

    def __init__(self, log_level: int) -> None:
        super().__init__(log_level=log_level)
        self.reads: list[list[OCRText]] = []

    def read(self, image_input: Any) -> list[OCRText]:
        lines = super().read(image_input)
        self.reads.append(lines)
        return lines


class _RecordingMRZReader(MRZReader):
    """Real MRZ reader recording the error class name on failure."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.error_type: str | None = None

    def parse(self, lines: Any, img: Any = None) -> MRZRecord:
        try:
            return super().parse(lines, img=img)
        except MRZError as exc:
            self.error_type = type(exc).__name__
            raise


def _face() -> Face:
    return Face(
        bbox=(10, 10, 60, 60),
        confidence=0.9,
        landmarks=((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)),
    )


def _ghost_face() -> Face:
    return Face(
        bbox=(200, 200, 30, 30),
        confidence=0.6,
        landmarks=((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)),
    )


def _ocr_text() -> OCRText:
    return OCRText(bbox=(0, 0, 20, 8), text="ID", confidence=0.91)


def _mrz_record() -> MRZRecord:
    return MRZRecord(
        mrz_type="TD1",
        document_code="I<",
        issuer="NLD",
        document_number="123456789",
        birth_date="940120",
        sex="M",
        expiry_date="260120",
        nationality="NLD",
        surname="SPECIMEN",
        given_names="VORBEILD",
        optional_data1="",
        optional_data2="",
    )


def _barcode_record() -> BarcodeRecord:
    return BarcodeRecord(
        jurisdiction="636014",
        aamva_version="08",
        jurisdiction_version="00",
        family_name="PUBLIC",
        given_name="JOHN",
        middle_name="QUINCY",
        birth_date=date(1989, 1, 24),
        issue_date=date(2013, 6, 4),
        expiry_date=date(2035, 1, 31),
        sex="M",
        license_number="D12345678",
        height="069 in",
        extra_tags=MappingProxyType({"ZCZ": "EXTRA"}),
        symbology="PDF417",
    )


def _structured_record() -> StructuredOCR:
    return StructuredOCR(
        document_type="id",
        fields=[ExtractedField(name="surname", value="MUSTERMANN", confidence=0.9)],
        raw_text="ID",
    )


def _consistent_record() -> StructuredOCR:
    """Printed side matching the MRZ stub record field for field."""
    return StructuredOCR(
        document_type="id",
        fields=[
            ExtractedField(name="surname", value="SPECIMEN", confidence=0.9),
            ExtractedField(name="given_names", value="VORBEILD", confidence=0.9),
            ExtractedField(name="document_number", value="123456789", confidence=0.9),
            ExtractedField(name="date_of_birth", value="1994-01-20", confidence=0.9),
            ExtractedField(name="date_of_expiry", value="2026-01-20", confidence=0.9),
            ExtractedField(name="sex", value="M", confidence=0.9),
        ],
        raw_text="ID",
    )


def _consistent_barcode() -> BarcodeRecord:
    """Barcode matching the MRZ/printed stub field for field."""
    return BarcodeRecord(
        jurisdiction="636014",
        aamva_version="08",
        jurisdiction_version="00",
        family_name="SPECIMEN",
        given_name="VORBEILD",
        middle_name="",
        birth_date=date(1994, 1, 20),
        issue_date=date(2016, 1, 20),
        expiry_date=date(2026, 1, 20),
        sex="M",
        license_number="123456789",
        height="069 in",
        extra_tags=MappingProxyType({"ZCZ": "EXTRA"}),
        symbology="PDF417",
    )


def _verification() -> VerificationResult:
    return VerificationResult(
        verified=True,
        similarity=0.97,
        threshold=0.363,
        processing_time=0.123,
        backend="OpenCV DNN (SFace)",
    )


def _face_attributes() -> Any:
    return FaceAttributes(
        bbox=(10, 10, 60, 60),
        confidence=0.9,
        age="30-39",
        gender="Male",
        age_confidence=0.6,
        gender_confidence=0.95,
    )


def _zoom_face(height: int) -> Face:
    return Face(
        bbox=(30, 10, 40, height),
        confidence=0.9,
        landmarks=((40, 40), (60, 40), (50, 55), (40, 70), (60, 70)),
    )


def _spoof_result() -> Any:
    return AntiSpoofResult(
        bbox=(10, 10, 60, 60),
        confidence=0.9,
        live_score=0.93,
        spoof_score=0.07,
    )


def _frames() -> dict[str, tuple[str, bytes, str]]:
    return {
        name: (f"{name}.png", _tiny_image_bytes(), "image/png")
        for name in ("frame1", "frame2", "frame3")
    }


def _stub_engines(
    faces: list[Any] | Exception | None = None,
    ocr_texts: list[OCRText] | Exception | None = None,
    mrz: MRZRecord | Exception | None = None,
    barcode: BarcodeRecord | Exception | None = None,
    verification: VerificationResult | Exception | None = None,
    structured: StructuredOCR | Exception | None = None,
    attributes: list[Any] | Exception | None = None,
    antispoof: list[Any] | Exception | None = None,
) -> Engines:
    return Engines(
        detector=_StubDetector([_face()] if faces is None else faces),
        ocr_reader=_StubOCRReader([_ocr_text()] if ocr_texts is None else ocr_texts),
        mrz_reader=_StubMRZReader(_mrz_record() if mrz is None else mrz),
        barcode_reader=_StubBarcodeReader(
            _barcode_record() if barcode is None else barcode
        ),
        verifier=_StubVerifier(
            _verification() if verification is None else verification
        ),
        structured_reader=_StubStructuredReader(
            _structured_record() if structured is None else structured
        ),
        attribute_reader=_StubAttributeReader(
            [_face_attributes()] if attributes is None else attributes
        ),
        antispoof_reader=_StubAntiSpoofReader(
            [_spoof_result()] if antispoof is None else antispoof
        ),
    )


def _quality_report(
    verdict: str = "pass",
    *,
    quad: tuple[tuple[int, int], ...] | None = (
        (0, 0),
        (140, 0),
        (140, 90),
        (0, 90),
    ),
    **checks: str,
) -> QualityReport:
    """Build a QualityReport with passing checks unless overridden."""
    quality_checks: dict[str, Any] = {
        "document_found": "pass",
        "aspect_ratio": "pass",
        "resolution": "pass",
        "sharpness": "pass",
        "brightness": "pass",
        "face_present": "n/a",
    }
    quality_checks.update(checks)
    return QualityReport(
        quad=quad,
        width=140 if quad is not None else 0,
        height=90 if quad is not None else 0,
        side="unknown",
        face_found=None,
        checks=quality_checks,
        verdict=verdict,
    )


class _BrokenStore(MemoryJobStore):
    """Store fake simulating an unreachable Redis."""

    def ping(self) -> bool:
        return False

    def submit(
        self, job_id: str, image: bytes, types: list[str], org: str | None = None
    ) -> None:
        raise redis.ConnectionError("redis://internal-host:6379 secret detail")

    def get(self, job_id: str, org: str | None = None) -> tuple[str, Any]:
        raise redis.ConnectionError("redis://internal-host:6379 secret detail")


def _image_bytes(img: np.ndarray, ext: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(ext, img)
    assert ok
    return buffer.tobytes()


def _tiny_image_bytes() -> bytes:
    return _image_bytes(np.zeros((60, 80, 3), dtype=np.uint8))


def _without_timing(section: dict[str, Any]) -> dict[str, Any]:
    """Drop the non-deterministic processing_time_ms from a section body."""
    return {key: value for key, value in section.items() if key != "processing_time_ms"}


def _assert_face_sections(body: dict[str, Any]) -> None:
    """Assert the face-branch sections carry the stub results."""
    assert body["face"]["faces"][0]["bbox"] == [10, 10, 60, 60]
    assert body["attributes"]["faces"][0]["age"] == "30-39"
    assert body["attributes"]["faces"][0]["gender"] == "Male"
    assert body["antispoof"]["faces"][0]["live_score"] == pytest.approx(0.93)


def _assert_reading_sections(body: dict[str, Any]) -> None:
    """Assert the OCR-branch sections carry the stub results."""
    assert body["ocr"]["lines"] == [
        {"bbox": [0, 0, 20, 8], "text": "ID", "confidence": pytest.approx(0.91)}
    ]
    assert body["mrz"]["record"]["surname"] == "SPECIMEN"
    assert body["barcode"]["record"]["license_number"] == "123456789"
    assert body["structured"]["record"]["fields"][0]["value"] == "SPECIMEN"
    assert body["consistency"]["consistent"] is True


def _assert_full_analyze_sections(body: dict[str, Any]) -> None:
    """Assert the stub-backed full analyze result is populated exactly."""
    _assert_face_sections(body)
    _assert_reading_sections(body)
    assert (body["forensics"]["width"], body["forensics"]["height"]) == (80, 60)
    for section in (
        "face",
        "attributes",
        "antispoof",
        "ocr",
        "mrz",
        "barcode",
        "structured",
        "consistency",
        "forensics",
    ):
        assert "error" not in body[section]


class _RecordingAuth:
    """Auth stub recording its close on a shared list."""

    def __init__(self, closed: list[str]) -> None:
        self._closed = closed

    def close(self) -> None:
        self._closed.append("auth")


class _RecordingActivity:
    """Activity sink stub recording its close on a shared list."""

    def __init__(self, closed: list[str]) -> None:
        self._closed = closed

    def close(self) -> None:
        self._closed.append("activity")

    def record_request(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def record_analysis(self, *_args: Any, **_kwargs: Any) -> None:
        pass


def _challenge_store() -> ChallengeStore:
    """A fakeredis-backed challenge store (no Redis server)."""
    return ChallengeStore(fakeredis.FakeRedis(decode_responses=True))


def _client(
    store: MemoryJobStore | RedisJobStore | None = None,
    engines: Engines | None = None,
) -> TestClient:
    app = create_app(
        store=store,
        engines=engines if engines is not None else _stub_engines(),
        challenges=_challenge_store(),
    )
    return TestClient(app)


_API = "/v1"


def _env_client(
    monkeypatch: pytest.MonkeyPatch,
    store: MemoryJobStore | RedisJobStore | None = None,
    engines: Engines | None = None,
    **env: str,
) -> TestClient:
    """Build a TestClient with BLITZID_API_* env knobs set for its lifespan."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return _client(store, engines)


def _submit(
    client: TestClient,
    types: str | list[str] = "face",
    data: bytes | None = None,
) -> Any:
    return client.post(
        f"{_API}/analyze",
        files={
            "image": (
                "doc.png",
                _tiny_image_bytes() if data is None else data,
                "image/png",
            )
        },
        data={"types": types},
    )


def _poll_done(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"{_API}/jobs/{job_id}")
        assert response.status_code == 200
        body = response.json()
        if body.get("status") in ("done", "failed"):
            return body
        time.sleep(0.02)
    pytest.fail("job did not complete in time")


def _decode_base64_jpeg(data: str) -> np.ndarray:
    img = cv2.imdecode(
        np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR
    )
    assert img is not None
    return img


class TestSubmitLifecycle:
    def test_submit_and_poll_face_job(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = _submit(client)
            assert response.status_code == 202
            body = response.json()
            assert body["status"] == "queued"
            assert body["status_url"] == f"/v1/jobs/{body['job_id']}"
            result = _poll_done(client, body["job_id"])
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

    def test_comma_separated_and_repeated_types(self) -> None:
        store = MemoryJobStore()
        with _client(store=store, engines=_stub_engines()) as client:
            response = _submit(client, types=["face,ocr", "face"])
            assert response.status_code == 202
            result = _poll_done(client, response.json()["job_id"])
            assert set(result) == {"status", "face", "ocr"}
            assert result["ocr"]["lines"][0]["text"] == "ID"

    def test_claim_once_second_read_gone(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = _submit(client)
            job_id = response.json()["job_id"]
            assert _poll_done(client, job_id)["status"] == "done"
            assert client.get(f"{_API}/jobs/{job_id}").status_code == 410

    def test_unknown_job_id_404(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.get(f"{_API}/jobs/doesnotexist")
            assert response.status_code == 404

    def test_failed_job_error_is_sanitized(self) -> None:
        """An unexpected engine failure reports a category, never the
        exception text — third-party errors can embed OCR output and
        document fields (PII) that must not reach the polled result."""
        engines = _stub_engines(faces=RuntimeError("engine exploded: JANE DOE"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client)
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "failed"
            assert result["error"] == "internal error (RuntimeError)"
            assert "JANE DOE" not in result["error"]

    def test_mrz_not_found_is_section_error(self) -> None:
        engines = _stub_engines(mrz=MRZError("no MRZ found among OCR text lines"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="face,mrz")
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "done"
            assert "no MRZ found" in result["mrz"]["error"]
            assert result["face"]["faces"]

    def test_ocr_reader_error_is_section_error(self) -> None:
        engines = _stub_engines(ocr_texts=MRZError("reader broke"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="ocr")
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "done"
            assert "reader broke" in result["ocr"]["error"]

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

    def test_idle_worker_polls_for_jobs_quickly(self) -> None:
        waits: list[float] = []

        class _Stop:
            def is_set(self) -> bool:
                return bool(waits)

            def wait(self, timeout: float | None = None) -> bool:
                waits.append(timeout or 0.0)
                return True

        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=1,
            lease_seconds=120,
        )
        workers = Workers(MemoryJobStore(), _stub_engines(), config)
        workers._stop = _Stop()
        workers._work()
        assert waits == [_IDLE_POLL_SECONDS]
        assert waits[0] <= 0.02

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
        # the lease survived past the original expiry
        assert store.renew("job", claimed.token) is True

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


class TestSubmitValidation:
    def test_unknown_type_422(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            assert _submit(client, types="lipsum").status_code == 422

    def test_missing_types_422(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                files={"image": ("d.png", _tiny_image_bytes(), "image/png")},
            )
            assert response.status_code == 422

    def test_missing_image_422(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(f"{_API}/analyze", data={"types": "face"})
            assert response.status_code == 422

    def test_malformed_multipart_400(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                content=(
                    b"--b\r\nContent-Disposition: form-data\r\n\r\nx\r\n--b--\r\n"
                ),
                headers={"Content-Type": "multipart/form-data; boundary=b"},
            )
        assert response.status_code == 400

    def test_unsupported_multipart_charset_400(self) -> None:
        body = (
            b'--b\r\nContent-Disposition: form-data; name="image"; '
            b'filename="\x82\x81\x80"\r\n'
            b"Content-Type: image/png\r\n\r\nabc\r\n--b--\r\n"
        )
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                content=body,
                headers={
                    "Content-Type": (
                        "multipart/form-data; boundary=b; charset=punycode"
                    )
                },
            )
        assert response.status_code == 400
        assert "unsupported multipart charset" in response.json()["detail"]
        assert "use utf-8 or latin-1" in response.json()["detail"]

    @pytest.mark.parametrize(
        "body",
        [
            (
                b'--b\r\nContent-Disposition: form-data; name="types"\r\n\r\n'
                b"\xff\xfe\r\n--b--\r\n"
            ),
            (
                b'--b\r\nContent-Disposition: form-data; name="\xff"\r\n\r\n'
                b"abc\r\n--b--\r\n"
            ),
        ],
        ids=["field-value", "part-name"],
    )
    def test_invalid_utf8_multipart_400(self, body: bytes) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                content=body,
                headers={"Content-Type": "multipart/form-data; boundary=b"},
            )
        assert response.status_code == 400
        assert "not valid utf-8" in response.json()["detail"]

    def test_upload_parse_holds_a_concurrency_slot_until_request_end(self) -> None:
        """Hold the parse permit for the whole request.

        The permit spans a yield dependency, which is awkward to hold
        deterministically through TestClient, so the dependency is
        exercised directly with an event-signaling semaphore.
        """
        from starlette.requests import Request

        from blitzid.api._multipart import parse_upload_form

        class _SignalingSemaphore(asyncio.Semaphore):
            def __init__(self, value: int) -> None:
                super().__init__(value)
                self.waiting = asyncio.Event()

            async def acquire(self) -> bool:
                if self.locked():
                    self.waiting.set()
                return await super().acquire()

        semaphore = _SignalingSemaphore(1)
        app = SimpleNamespace(
            state=SimpleNamespace(
                config=SimpleNamespace(max_upload_bytes=1024 * 1024),
                upload_parse_semaphore=semaphore,
            )
        )
        body = (
            b'--b\r\nContent-Disposition: form-data; name="image"; '
            b'filename="x.png"\r\nContent-Type: image/png\r\n\r\nabc\r\n'
            b"--b--\r\n"
        )

        def make_request() -> Request:
            async def receive() -> dict[str, Any]:
                return {"type": "http.request", "body": body, "more_body": False}

            return Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/analyze",
                    "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
                    "app": app,
                },
                receive,
            )

        async def scenario() -> None:
            first = parse_upload_form(make_request())
            form = await anext(first)
            assert form.require_file("image").data == b"abc"
            second = parse_upload_form(make_request())
            pending = asyncio.create_task(anext(second))
            await asyncio.wait_for(semaphore.waiting.wait(), timeout=1.0)
            assert not pending.done()
            await first.aclose()
            form2 = await asyncio.wait_for(pending, timeout=1.0)
            assert form2.require_file("image").data == b"abc"
            await second.aclose()

        asyncio.run(scenario())

    def test_oversized_text_field_413(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                files={"image": ("d.png", _tiny_image_bytes(), "image/png")},
                data={"types": "a" * 70_000},
            )
        assert response.status_code == 413
        assert "form field" in response.json()["detail"]

    def test_upload_never_uses_starlette_multipart_parser(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from starlette.formparsers import MultiPartParser

        async def boom(self: MultiPartParser) -> None:
            raise AssertionError("Starlette multipart parser must not run")

        monkeypatch.setattr(MultiPartParser, "parse", boom)
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, types="face")
        assert response.status_code == 202

    def test_analyze_validation_uses_reduced_decode(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(_data: bytes) -> np.ndarray | None:
            raise AssertionError("full decode should not run for a valid upload")

        monkeypatch.setattr("blitzid.api._upload.decode_image_bytes", boom)
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, types="face")
        assert response.status_code == 202
        assert response.json()["status"] == "queued"

    @pytest.mark.parametrize("data", [b"", b"\x00\x01\x02not-an-image"])
    def test_corrupt_bytes_400(self, data: bytes) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, data=data)
            assert response.status_code == 400

    def test_pdf_bytes_415_on_crop(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/crop",
                files={"image": ("d.pdf", b"%PDF-1.4 fake", "application/pdf")},
            )
            assert response.status_code == 415
            assert "jpg/png/webp/bmp/tiff" in response.json()["detail"]

    def test_corrupt_pdf_400(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, data=b"%PDF-1.4 fake letter page")
            assert response.status_code == 400

    def test_pdf_pages_job(self, pdf_factory: Callable[..., bytes]) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = _submit(client, types="face,ocr", data=pdf_factory(2))
            assert response.status_code == 202
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "done"
            assert [page["page"] for page in result["pages"]] == [1, 2]
            for page in result["pages"]:
                assert set(page) == {"page", "face", "ocr"}
                assert page["ocr"]["lines"][0]["text"] == "ID"
                assert page["face"]["processing_time_ms"] >= 0

    def test_pdf_too_many_pages_400(self, pdf_factory: Callable[..., bytes]) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, data=pdf_factory(11))
            assert response.status_code == 400
            assert "limit is 10" in response.json()["detail"]

    def test_oversized_upload_413(self, monkeypatch: pytest.MonkeyPatch) -> None:
        big = b"\xff" * (1024 * 1024 + 1)
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            BLITZID_API_MAX_UPLOAD_MB="1",
        ) as client:
            response = _submit(client, data=big)
            assert response.status_code == 413

    def test_oversized_dimensions_400(self) -> None:
        huge = _image_bytes(np.zeros((10001, 32, 3), dtype=np.uint8))
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            assert _submit(client, data=huge).status_code == 400

    def test_queue_full_503(self, monkeypatch: pytest.MonkeyPatch) -> None:
        store = MemoryJobStore(max_queued=1)
        with _env_client(
            monkeypatch,
            store=store,
            BLITZID_API_MAX_CONCURRENT_JOBS="0",
        ) as client:
            assert _submit(client).status_code == 202
            response = _submit(client)
            assert response.status_code == 503
            assert response.headers["Retry-After"] == "1"

    def test_redis_down_503(self) -> None:
        with _client(store=_BrokenStore()) as client:
            response = _submit(client)
            assert response.status_code == 503
            assert response.headers["Retry-After"] == "1"
            assert "internal-host" not in response.json()["detail"]
            assert "secret" not in response.json()["detail"]
            poll = client.get(f"{_API}/jobs/{'a' * 32}")
            assert poll.status_code == 503
            assert poll.headers["Retry-After"] == "1"
            assert "internal-host" not in poll.json()["detail"]

    def test_engine_unavailable_400(self) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="face")
            assert response.status_code == 400
            response = _submit(client, types="ocr,mrz")
            assert response.status_code == 400

    def test_mrz_engine_unavailable_400(self) -> None:
        engines = Engines(
            detector=None,
            ocr_reader=_StubOCRReader([_ocr_text()]),
            mrz_reader=None,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert _submit(client, types="mrz").status_code == 400
            assert _submit(client, types="ocr").status_code == 202


class TestHealth:
    @pytest.mark.parametrize("revision", [None, "", "a" * 40])
    def test_package_version_and_build_revision(
        self, monkeypatch: pytest.MonkeyPatch, revision: str | None
    ) -> None:
        monkeypatch.delenv("BLITZID_BUILD_REVISION", raising=False)
        if revision is not None:
            monkeypatch.setenv("BLITZID_BUILD_REVISION", revision)
        with _client(store=MemoryJobStore()) as client:
            monkeypatch.setenv("BLITZID_BUILD_REVISION", "changed-after-app-creation")
            body = client.get(f"{_API}/health").json()
            schema = client.get("/openapi.json").json()
        assert body["version"] == schema["info"]["version"] == version("blitzid")
        assert body["revision"] == (revision or None)

    def test_reports_engines_redis_and_jobs(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = client.get(f"{_API}/health")
            assert response.status_code == 200
            body = response.json()
            assert body["status"] == "ok"
            assert body["models"] == {
                "face": True,
                "verify": True,
                "attributes": True,
                "antispoof": True,
                "ocr": True,
                "mrz": True,
                "barcode": True,
                "structured": True,
            }
            assert body["redis"] is True
            assert set(body["jobs"]) == {"queued", "running", "stored"}

    def test_degraded_without_engines_and_redis(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_BUILD_REVISION", "a" * 40)
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=_BrokenStore(), engines=engines) as client:
            response = client.get(f"{_API}/health")
            assert response.status_code == 503
            body = response.json()
            assert body["status"] == "degraded"
            assert (body["version"], body["revision"]) == (version("blitzid"), "a" * 40)
            assert body["redis"] is False
            assert body["models"] == {
                "face": False,
                "verify": False,
                "attributes": False,
                "antispoof": False,
                "ocr": False,
                "mrz": False,
                "barcode": False,
                "structured": False,
            }

    def test_missing_engines_stay_200(self) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = client.get(f"{_API}/health")
            assert response.status_code == 200
            assert response.json()["status"] == "ok"

    def test_required_engines_missing_return_503(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            engines=engines,
            BLITZID_API_HEALTH_REQUIRE_ENGINES="face,ocr",
        ) as client:
            response = client.get(f"{_API}/health")
        assert response.status_code == 503
        assert response.json()["status"] == "degraded"

    def test_unknown_required_engine_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_API_HEALTH_REQUIRE_ENGINES", "face,nope")
        with pytest.raises(ValueError, match="unknown engine"):
            ApiConfig.from_env()


def _assert_openapi_description(description: str) -> None:
    assert "## Quickstart" in description
    assert "docs/integration.md#hosted-quickstart" in description
    assert "`POST /v1/verify` is a separate endpoint" in description
    assert "429 rate_limited" in description
    assert "429 quota_exceeded" in description


class TestOpenAPI:
    def test_info_tags_servers_and_auth(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        info = schema["info"]
        assert info["title"] == "BlitzID API"
        assert info["contact"]["email"] == "open@teneq.co"
        assert info["license"]["name"] == "MIT"
        _assert_openapi_description(info["description"])
        assert [server["url"] for server in schema["servers"]] == [
            "https://api.blitzid.io",
            "http://localhost:8000",
        ]
        assert [tag["name"] for tag in schema["tags"]] == [
            "Jobs",
            "Documents",
            "Faces",
            "Liveness",
            "Health",
        ]
        assert schema["security"] == [{"bearerAuth": []}, {}]
        scheme = schema["components"]["securitySchemes"]["bearerAuth"]
        assert (scheme["type"], scheme["scheme"]) == ("http", "bearer")

    def test_operations_are_tagged(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            paths = client.get("/openapi.json").json()["paths"]
        expected = {
            "/v1/analyze": "Jobs",
            "/v1/jobs/{job_id}": "Jobs",
            "/v1/crop": "Documents",
            "/v1/verify": "Faces",
            "/v1/liveness/challenge": "Liveness",
            "/v1/liveness/session": "Liveness",
            "/v1/health": "Health",
        }
        for path, tag in expected.items():
            operations = paths[path]
            assert [op["tags"] for op in operations.values()] == [[tag]]
            if path != "/v1/health":
                assert [op.get("security") for op in operations.values()] == [
                    [{"bearerAuth": []}]
                ]

    def test_job_result_is_typed_and_documented(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        operation = schema["paths"]["/v1/jobs/{job_id}"]["get"]
        assert {"200", "404", "410"} <= set(operation["responses"])
        claimed = operation["responses"]["200"]["content"]["application/json"]
        assert claimed["schema"]["$ref"] == "#/components/schemas/JobResponse"
        job = schema["components"]["schemas"]["JobResponse"]
        assert job["properties"]["status"]["enum"] == [
            "queued",
            "running",
            "done",
            "failed",
        ]
        landmarks = schema["components"]["schemas"]["FaceItem"]["properties"][
            "landmarks"
        ]
        assert landmarks["items"]["items"]["type"] == "number"
        for section in (
            "face",
            "attributes",
            "antispoof",
            "ocr",
            "mrz",
            "barcode",
            "structured",
            "consistency",
            "forensics",
            "pages",
        ):
            assert section in job["properties"]
        forensics = schema["components"]["schemas"]["ForensicsSection"]
        assert {
            "width",
            "height",
            "analyzed_width",
            "analyzed_height",
            "flagged",
            "advisory",
            "copy_move",
            "ela",
            "jpeg_grid",
            "metadata",
        } <= set(forensics["properties"])
        consistency = schema["components"]["schemas"]["ConsistencySection"]
        assert {
            "comparisons",
            "photo_comparisons",
            "barcode_comparisons",
            "consistent",
        } <= set(consistency["properties"])
        barcode_row = schema["components"]["schemas"]["BarcodeComparison"]
        assert {
            "field",
            "verdict",
            "barcode_value",
            "printed_value",
            "printed_confidence",
            "mrz_value",
        } == set(barcode_row["properties"])

    def test_uploads_are_documented_and_named(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        schemas = schema["components"]["schemas"]
        assert not [name for name in schemas if name.startswith("Body_")]
        bodies = {
            "/v1/analyze": "AnalyzeUpload",
            "/v1/crop": "CropUpload",
            "/v1/verify": "VerifyUpload",
            "/v1/liveness/session": "LivenessFrames",
        }
        for path, name in bodies.items():
            operation = next(iter(schema["paths"][path].values()))
            ref = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
            assert ref["$ref"] == f"#/components/schemas/{name}"
        upload = schemas["AnalyzeUpload"]
        assert upload["properties"]["image"]["description"]
        assert upload["properties"]["types"]["examples"] == [["ocr", "mrz"]]
        assert set(upload["required"]) == {"image", "types"}
        assert {"400", "413", "422", "503"} <= set(
            schema["paths"]["/v1/analyze"]["post"]["responses"]
        )

    def test_protected_operations_document_auth_and_limit_responses(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        paths = schema["paths"]
        operations = [
            paths["/v1/analyze"]["post"],
            paths["/v1/jobs/{job_id}"]["get"],
            paths["/v1/crop"]["post"],
            paths["/v1/verify"]["post"],
            paths["/v1/liveness/challenge"]["post"],
            paths["/v1/liveness/session"]["post"],
        ]
        for operation in operations:
            responses = operation["responses"]
            assert {"401", "403", "429"} <= set(responses)
            for code in ("401", "403", "429"):
                schema_ref = responses[code]["content"]["application/json"]["schema"]
                assert schema_ref["$ref"] == "#/components/schemas/ErrorResponse"
            assert "Retry-After" in responses["429"]["headers"]
        error = schema["components"]["schemas"]["ErrorResponse"]
        assert set(error["properties"]) == {"error"}

    def test_health_status_description_matches_degraded_conditions(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        description = schema["components"]["schemas"]["HealthResponse"]["properties"][
            "status"
        ]["description"].lower()
        assert "redis" in description
        assert "auth" in description
        assert "required engine" in description


class TestCrop:
    def _crop(self, client: TestClient, img: np.ndarray, side: str = "") -> Any:
        files = {"image": ("doc.png", _image_bytes(img), "image/png")}
        data = {"side": side} if side else None
        return client.post(f"{_API}/crop", files=files, data=data)

    def test_document_crop_passes(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._crop(client, synthetic_document(), side="front")
            assert response.status_code == 200
            body = response.json()
            assert body["verdict"] == "pass"
            assert body["quad"] is not None and len(body["quad"]) == 4
            assert body["face_found"] is True
            assert body["checks"]["face_present"] == "pass"
            crop = _decode_base64_jpeg(body["crop_base64"])
            assert crop.shape[:2] == (body["height"], body["width"])

    def test_uniform_image_rejected_without_crop(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = self._crop(client, np.full((600, 800, 3), 128, dtype=np.uint8))
            assert response.status_code == 200
            body = response.json()
            assert body["verdict"] == "reject"
            assert body["checks"]["document_found"] == "fail"
            assert body["quad"] is None
            assert body["crop_base64"] is None

    def test_crop_model_unavailable_returns_503(self) -> None:
        class _UnavailableCropper:
            def crop(self, img: np.ndarray, side: str) -> Any:
                raise ModelError("DocAligner weights missing")

        with _client(store=MemoryJobStore()) as client:
            client.app.state.cropper = _UnavailableCropper()
            response = self._crop(client, np.full((600, 800, 3), 128, dtype=np.uint8))
            assert response.status_code == 503
            assert response.headers["Retry-After"] == "60"
            assert "fallback unavailable" in response.json()["detail"]
            assert "BLITZID_API_CROP_ALLOW_DOWNLOADS" in response.json()["detail"]

    def test_back_side_face_not_expected(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        engines = _stub_engines(faces=[])
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._crop(client, synthetic_document(), side="back")
            assert response.status_code == 200
            body = response.json()
            assert body["checks"]["face_present"] == "n/a"
            assert body["verdict"] == "pass"

    def test_front_without_face_warns_not_rejects(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        engines = _stub_engines(faces=[])
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._crop(client, synthetic_document(), side="front")
            body = response.json()
            assert body["checks"]["face_present"] == "warn"
            assert body["verdict"] == "warn"

    def test_invalid_side_422(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = self._crop(client, synthetic_document(), side="left")
            assert response.status_code == 422

    def test_oversized_413(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_document: Callable[..., np.ndarray],
    ) -> None:
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            BLITZID_API_MAX_UPLOAD_MB="1",
        ) as client:
            response = self._crop(client, synthetic_document())
            assert response.status_code == 413

    def test_corrupt_bytes_400(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/crop", files={"image": ("d.png", b"garbage", "image/png")}
            )
            assert response.status_code == 400

    def test_pdf_bytes_415(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/crop",
                files={"image": ("d.pdf", b"%PDF-1.4 x", "application/pdf")},
            )
            assert response.status_code == 415

    def test_crop_face_check_holds_detector_lock(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        """The /crop face check must serialize via the engine lock."""

        class _RecordingDetector(_StubDetector):
            def __init__(self, lock: Any, faces: list[Any]) -> None:
                super().__init__(faces)
                self._lock = lock
                self.observed: list[bool] = []

            def detect_face_landmarks(self, image_input: Any) -> list[Any]:
                self.observed.append(self._lock.locked())
                return super().detect_face_landmarks(image_input)

        stub = _stub_engines()
        detector = _RecordingDetector(stub.detector_lock, [_face()])
        engines = Engines(
            detector=detector,
            ocr_reader=stub.ocr_reader,
            mrz_reader=stub.mrz_reader,
            detector_lock=stub.detector_lock,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._crop(client, synthetic_document(), side="front")
            assert response.status_code == 200
            assert detector.observed == [True]


class TestStructuredJob:
    def test_structured_section_returns_record(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="structured")
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])
            record = body["structured"]["record"]
            assert record["document_type"] == "id"
            assert record["fields"][0]["name"] == "surname"
            assert record["fields"][0]["value"] == "MUSTERMANN"
            assert record["raw_text"] == "ID"
            assert "processing_time_ms" in body["structured"]

    def test_structured_error_is_section_error(self) -> None:
        engines = _stub_engines(structured=ModelError("LLM endpoint unreachable"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="structured,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["structured"]["error"] == "LLM endpoint unreachable"
            assert "faces" in body["face"]

    def test_structured_engine_unavailable_400(self) -> None:
        engines = Engines(
            detector=None,
            ocr_reader=_StubOCRReader([_ocr_text()]),
            mrz_reader=None,
            structured_reader=None,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert _submit(client, types="structured").status_code == 400
            assert _submit(client, types="ocr").status_code == 202

    def test_structured_requires_ocr_reader_400(self) -> None:
        engines = Engines(
            detector=None,
            ocr_reader=None,
            mrz_reader=None,
            structured_reader=_StubStructuredReader(_structured_record()),
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert _submit(client, types="structured").status_code == 400


class TestCropFirstReading:
    PLANE = np.full((200, 320, 3), 120, dtype=np.uint8)
    CROP = np.full((90, 140, 3), 120, dtype=np.uint8)

    @pytest.mark.parametrize(
        "report",
        [_quality_report("pass"), _quality_report("warn", resolution="warn")],
        ids=["pass", "warn"],
    )
    def test_reading_uses_accepted_crop_once(self, report: QualityReport) -> None:
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        ocr = _RecordingOCRReader([_ocr_text()])
        cropper = _StubCropper((self.CROP, report))
        engines.ocr_reader = ocr
        engines.cropper = cropper
        sections = _run_sections(self.PLANE, ["structured", "consistency"], engines)
        assert cropper.calls == 1
        assert ocr.calls == 1
        assert len(ocr.inputs) == 1
        assert ocr.inputs[0].shape == self.CROP.shape
        assert sections["structured"]["record"]["fields"][0]["value"] == "SPECIMEN"
        assert sections["consistency"]["consistent"] is True

    @pytest.mark.parametrize(
        "result",
        [
            (CROP, _quality_report("reject", resolution="fail")),
            (
                None,
                _quality_report(
                    "reject", quad=None, document_found="fail", resolution="n/a"
                ),
            ),
            ImageError("crop failed"),
        ],
        ids=["rejected", "no-quad", "error"],
    )
    def test_reading_falls_back_to_full_page(
        self, result: tuple[np.ndarray | None, QualityReport] | Exception
    ) -> None:
        engines = _stub_engines()
        ocr = _RecordingOCRReader([_ocr_text()])
        cropper = _StubCropper(result)
        engines.ocr_reader = ocr
        engines.cropper = cropper
        sections = _run_sections(self.PLANE, ["structured"], engines)
        assert sections["structured"]["record"]["fields"][0]["value"] == "MUSTERMANN"
        assert cropper.calls == 1
        assert ocr.calls == 1
        assert len(ocr.inputs) == 1
        assert ocr.inputs[0].shape == self.PLANE.shape

    def test_missing_cropper_falls_back_to_full_page(self) -> None:
        engines = _stub_engines()
        ocr = _RecordingOCRReader([_ocr_text()])
        engines.ocr_reader = ocr
        engines.cropper = None
        sections = _run_sections(self.PLANE, ["structured"], engines)
        assert sections["structured"]["record"]["fields"][0]["value"] == "MUSTERMANN"
        assert ocr.calls == 1
        assert ocr.inputs[0].shape == self.PLANE.shape

    def test_mrz_parse_receives_the_crop_image(self) -> None:
        engines = _stub_engines()
        ocr = _RecordingOCRReader([_ocr_text()])
        engines.ocr_reader = ocr
        engines.cropper = _StubCropper((self.CROP, _quality_report("pass")))
        sections = _run_sections(self.PLANE, ["structured", "mrz"], engines)
        assert engines.cropper.calls == 1
        assert ocr.calls == 1
        assert ocr.inputs[0].shape == self.CROP.shape
        assert engines.mrz_reader.parse_images == [self.CROP]
        assert sections["mrz"]["record"]["surname"] == "SPECIMEN"

    def test_mrz_parse_receives_the_original_when_crop_unusable(self) -> None:
        engines = _stub_engines()
        ocr = _RecordingOCRReader([_ocr_text()])
        engines.ocr_reader = ocr
        engines.cropper = _StubCropper(
            (
                None,
                _quality_report(
                    "reject", quad=None, document_found="fail", resolution="n/a"
                ),
            )
        )
        _run_sections(self.PLANE, ["structured", "mrz"], engines)
        assert engines.cropper.calls == 1
        assert ocr.calls == 1
        assert ocr.inputs[0].shape == self.PLANE.shape
        assert engines.mrz_reader.parse_images == [self.PLANE]

    def test_crop_failure_logs_only_exception_type(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        engines = _stub_engines()
        engines.cropper = _StubCropper(ImageError("sensitive document text"))
        with caplog.at_level(logging.WARNING, logger="blitzid.api._analyze"):
            _run_sections(self.PLANE, ["structured"], engines)
        messages = [record.getMessage() for record in caplog.records]
        assert any("ImageError" in message for message in messages)
        assert all("sensitive document text" not in message for message in messages)

    def test_ocr_section_shares_full_page_pass(self) -> None:
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        ocr = _RecordingOCRReader([_ocr_text()])
        cropper = _StubCropper((self.CROP, _quality_report("pass")))
        engines.ocr_reader = ocr
        engines.cropper = cropper
        sections = _run_sections(self.PLANE, ["ocr", "structured"], engines)
        assert ocr.calls == 1
        assert ocr.inputs[0].shape == self.PLANE.shape
        assert sections["ocr"]["lines"][0]["text"] == "ID"
        assert sections["structured"]["record"]["document_type"] == "id"


class TestBarcodeJob:
    def test_barcode_section_returns_record(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="barcode")
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])
        record = body["barcode"]["record"]
        assert record["jurisdiction"] == "636014"
        assert record["aamva_version"] == "08"
        assert record["family_name"] == "PUBLIC"
        assert record["birth_date"] == "1989-01-24"
        assert record["sex"] == "M"
        assert record["symbology"] == "PDF417"
        assert record["extra_tags"] == {"ZCZ": "EXTRA"}
        assert "processing_time_ms" in body["barcode"]

    def test_barcode_error_is_section_error(self) -> None:
        engines = _stub_engines(barcode=BarcodeError("no PDF417 barcode found"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="barcode,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["barcode"]["error"] == "no PDF417 barcode found"
            assert "faces" in body["face"]

    def test_barcode_engine_unavailable_400(self) -> None:
        engines = Engines(
            detector=None,
            ocr_reader=None,
            mrz_reader=None,
            barcode_reader=None,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert _submit(client, types="barcode").status_code == 400


class TestSmokeChecks:
    @pytest.mark.parametrize(
        ("reported_version", "reported_revision"),
        [("0.0.0", None), (version("blitzid"), "b" * 40)],
    )
    def test_health_smoke_rejects_mismatched_release_metadata(
        self,
        smoke_module: Callable[[str], ModuleType],
        monkeypatch: pytest.MonkeyPatch,
        reported_version: str,
        reported_revision: str | None,
    ) -> None:
        monkeypatch.delenv("BLITZID_BUILD_REVISION", raising=False)
        client = Mock(spec=TestClient)
        client.get.return_value.status_code = 200
        client.get.return_value.json.return_value = {
            "status": "ok",
            "redis": True,
            "models": dict.fromkeys(
                (
                    "face",
                    "verify",
                    "attributes",
                    "antispoof",
                    "ocr",
                    "mrz",
                    "barcode",
                    "structured",
                ),
                True,
            ),
            "version": reported_version,
            "revision": reported_revision,
        }
        with pytest.raises(AssertionError, match="release metadata mismatch"):
            smoke_module("api")._check_health(client)

    @pytest.mark.parametrize("models", [{}, {"face": True}])
    def test_health_smoke_rejects_missing_flags(
        self, smoke_module: Callable[[str], ModuleType], models: dict[str, bool]
    ) -> None:
        client = Mock(spec=TestClient)
        client.get.return_value.status_code = 200
        client.get.return_value.json.return_value = {
            "status": "ok",
            "redis": True,
            "models": models,
        }
        with pytest.raises(AssertionError, match="engine"):
            smoke_module("api")._check_health(client)

    def test_section_smoke_rejects_partial_job_failure(
        self, smoke_module: Callable[[str], ModuleType]
    ) -> None:
        with pytest.raises(AssertionError, match="ocr section failed"):
            smoke_module("api")._section(
                {"status": "done", "ocr": {"error": "failed OCR"}}, "ocr"
            )

    def test_liveness_smoke_uses_real_routes_and_covers_each_action(
        self,
        smoke_module: Callable[[str], ModuleType],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        smoke = smoke_module("api")
        monkeypatch.setattr(
            smoke.cv2, "imread", lambda path: np.zeros((100, 100, 3), np.uint8)
        )
        detector = _SequenceDetector(
            [[_zoom_face(height)] for height in (40, 50, 60)] * 3
        )
        engines = _stub_engines()
        engines.detector = detector
        with _client(store=MemoryJobStore(), engines=engines) as client:
            smoke._check_liveness(client)
        assert detector._batches == []


class TestLiveness:
    def test_challenge_issues_random_action(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("blitzid.api._liveness.secrets.randbelow", lambda n: 2)
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            body = client.post(f"{_API}/liveness/challenge").json()
        assert body["action"] == "move_closer"
        assert body["expires_in"] == pytest.approx(120.0)

    def test_session_verifies_the_action(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("blitzid.api._liveness.secrets.randbelow", lambda n: 2)
        detector = _SequenceDetector(
            [[_zoom_face(60)], [_zoom_face(70)], [_zoom_face(80)]]
        )
        stub = _stub_engines()
        engines = Engines(
            detector=detector,
            ocr_reader=stub.ocr_reader,
            mrz_reader=stub.mrz_reader,
            detector_lock=stub.detector_lock,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            challenge = client.post(f"{_API}/liveness/challenge").json()
            body = client.post(
                f"{_API}/liveness/session",
                data={"challenge_id": challenge["challenge_id"]},
                files=_frames(),
            ).json()
        assert body["live"] is True
        assert body["action"] == "move_closer"
        assert body["size_ratio"] == pytest.approx(8 / 6, rel=1e-3)

    def test_challenge_is_claim_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("blitzid.api._liveness.secrets.randbelow", lambda n: 0)
        stub = _stub_engines()
        detector = _SequenceDetector([[_face()], [_face()], [_face()]])
        engines = Engines(
            detector=detector,
            ocr_reader=stub.ocr_reader,
            mrz_reader=stub.mrz_reader,
            detector_lock=stub.detector_lock,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            challenge = client.post(f"{_API}/liveness/challenge").json()
            data = {"challenge_id": challenge["challenge_id"]}
            first = client.post(f"{_API}/liveness/session", data=data, files=_frames())
            replay = client.post(f"{_API}/liveness/session", data=data, files=_frames())
        assert first.status_code == 200
        assert replay.status_code == 410

    def test_missing_face_in_a_frame_422(self) -> None:
        detector = _SequenceDetector([[_face()], [], [_face()]])
        stub = _stub_engines()
        engines = Engines(
            detector=detector,
            ocr_reader=stub.ocr_reader,
            mrz_reader=stub.mrz_reader,
            detector_lock=stub.detector_lock,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            challenge = client.post(f"{_API}/liveness/challenge").json()
            response = client.post(
                f"{_API}/liveness/session",
                data={"challenge_id": challenge["challenge_id"]},
                files=_frames(),
            )
        assert response.status_code == 422
        assert "frame 2" in response.json()["detail"]

    def test_liveness_engine_unavailable_400(self) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=MemoryJobStore(), engines=engines) as client:
            challenge = client.post(f"{_API}/liveness/challenge").json()
            response = client.post(
                f"{_API}/liveness/session",
                data={"challenge_id": challenge["challenge_id"]},
                files=_frames(),
            )
        assert response.status_code == 400

    def test_challenge_store_down_fails_closed_503(self) -> None:
        """An unreachable challenge store must never verify anything:
        both liveness routes return 503, not 410 or 200."""

        class _BrokenChallengeStore:
            def issue(self) -> Any:
                raise redis.ConnectionError("Redis is down")

            def consume(self, challenge_id: str) -> Any:
                raise redis.ConnectionError("Redis is down")

        app = create_app(
            store=MemoryJobStore(),
            engines=_stub_engines(),
            challenges=_BrokenChallengeStore(),  # type: ignore[arg-type]
        )
        with TestClient(app) as client:
            assert client.post(f"{_API}/liveness/challenge").status_code == 503
            response = client.post(
                f"{_API}/liveness/session",
                data={"challenge_id": "any"},
                files=_frames(),
            )
            assert response.status_code == 503

    def test_challenges_are_shared_across_store_instances(self) -> None:
        """Challenges live in Redis, so the replica that issues a
        challenge and the one that consumes it may differ — the
        single-process assumption of an in-RAM store must not return."""
        shared = fakeredis.FakeRedis(decode_responses=True)
        issuing, consuming = ChallengeStore(shared), ChallengeStore(shared)
        challenge_id, action = issuing.issue()
        assert consuming.consume(challenge_id) == action
        assert issuing.consume(challenge_id) is None
        assert consuming.consume(challenge_id) is None

    def test_from_url_configures_socket_timeouts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = Mock(return_value=fakeredis.FakeRedis(decode_responses=True))
        monkeypatch.setattr(redis.Redis, "from_url", factory)
        ChallengeStore.from_url("redis://localhost:6379/0")
        options = factory.call_args.kwargs
        assert options["socket_timeout"] == 5
        assert options["socket_connect_timeout"] == 5


class TestAntiSpoofJob:
    def test_antispoof_section_reports_scores(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="antispoof")
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])["antispoof"]
        first = body["faces"][0]
        assert "processing_time_ms" in body
        assert first["bbox"] == [10, 10, 60, 60]
        assert first["live_score"] == pytest.approx(0.93)
        assert first["spoof_score"] == pytest.approx(0.07)

    def test_antispoof_error_is_section_error(self) -> None:
        engines = _stub_engines(antispoof=ModelError("weights not loaded"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="antispoof,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["antispoof"]["error"] == "weights not loaded"
            assert "faces" in body["face"]

    def test_antispoof_engine_unavailable_400(self) -> None:
        engines = Engines(
            detector=None,
            ocr_reader=None,
            mrz_reader=None,
            antispoof_reader=None,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert _submit(client, types="antispoof").status_code == 400


class TestAttributesJob:
    def test_attributes_section_reports_faces(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="attributes")
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])["attributes"]
        assert "processing_time_ms" in body
        first = body["faces"][0]
        assert first["bbox"] == [10, 10, 60, 60]
        assert first["age"] == "30-39"
        assert first["gender"] == "Male"
        assert set(first) == {
            "bbox",
            "confidence",
            "age",
            "gender",
            "age_confidence",
            "gender_confidence",
        }

    def test_attributes_error_is_section_error(self) -> None:
        engines = _stub_engines(attributes=ModelError("weights not loaded"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="attributes,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["attributes"]["error"] == "weights not loaded"
            assert "faces" in body["face"]

    def test_attributes_engine_unavailable_400(self) -> None:
        engines = Engines(
            detector=None,
            ocr_reader=None,
            mrz_reader=None,
            attribute_reader=None,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert _submit(client, types="attributes").status_code == 400


class TestConsistencyJob:
    def test_consistency_section_reports_rows(self) -> None:
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency")
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])["consistency"]
        assert body["consistent"] is True
        verdicts = {row["field"]: row["verdict"] for row in body["comparisons"]}
        assert verdicts["document_number"] == "match"
        assert verdicts["date_of_birth"] == "match"
        assert verdicts["surname"] == "match"

    def test_consistency_rows_carry_both_sides(self) -> None:
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency")
            body = _poll_done(client, response.json()["job_id"])["consistency"]
        birth = next(
            row for row in body["comparisons"] if row["field"] == "date_of_birth"
        )
        assert birth["mrz_value"] == "940120"
        assert birth["printed_value"] == "1994-01-20"
        assert birth["printed_confidence"] == pytest.approx(0.9)

    def test_consistency_includes_barcode_rows(self) -> None:
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency")
            body = _poll_done(client, response.json()["job_id"])["consistency"]
        assert body["consistent"] is True
        bar = {row["field"]: row for row in body["barcode_comparisons"]}
        assert bar["license_number"]["verdict"] == "match"
        assert bar["license_number"]["barcode_value"] == "123456789"
        assert bar["license_number"]["printed_value"] == "123456789"
        # The MRZ holds no license number, so that side stays empty.
        assert bar["license_number"]["mrz_value"] is None
        # Shared fields carry all three sides.
        assert bar["date_of_birth"]["mrz_value"] == "940120"
        assert bar["date_of_birth"]["verdict"] == "match"

    def test_consistency_works_without_mrz_when_barcode_reads(self) -> None:
        """A US-style license back: no MRZ, one usable barcode copy."""
        engines = _stub_engines(
            structured=_consistent_record(),
            mrz=MRZError("no MRZ found among OCR text lines"),
            barcode=_consistent_barcode(),
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency")
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])["consistency"]
        assert body["barcode_comparisons"]
        verdicts = {row["field"]: row["verdict"] for row in body["barcode_comparisons"]}
        assert verdicts["license_number"] == "match"
        assert body["consistent"] is True

    def test_consistency_raises_the_mrz_error_when_neither_copy_reads(self) -> None:
        engines = _stub_engines(
            structured=_consistent_record(),
            mrz=MRZError("no MRZ found among OCR text lines"),
            barcode=BarcodeError("no barcode found"),
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency")
            body = _poll_done(client, response.json()["job_id"])
        assert body["consistency"]["error"].startswith("no MRZ found")

    def test_photo_rows_check_age_and_sex(self) -> None:
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency")
            body = _poll_done(client, response.json()["job_id"])["consistency"]
        photo = {row["field"]: row for row in body["photo_comparisons"]}
        assert photo["age"]["verdict"] == "match"
        assert photo["age"]["document_value"] == "32"
        assert photo["sex"]["verdict"] == "match"
        assert photo["sex"]["document_value"] == "M"

    @pytest.mark.parametrize(
        "types",
        [
            "face,attributes,antispoof,ocr,mrz,barcode,structured,consistency,"
            "forensics",
            "consistency,structured,barcode,mrz,ocr,antispoof,attributes,face,"
            "barcode,antispoof,forensics",
        ],
    )
    def test_sections_share_per_job_work(self, types: str) -> None:
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types=types)
            body = _poll_done(client, response.json()["job_id"])
        assert body["status"] == "done"
        _assert_full_analyze_sections(body)
        assert engines.detector.calls == 1
        assert engines.ocr_reader.calls == 1
        assert engines.mrz_reader.calls == 1
        assert engines.barcode_reader.calls == 1
        assert engines.structured_reader.calls == 1
        assert engines.attribute_reader.calls == 1
        assert engines.antispoof_reader.calls == 1

    @pytest.mark.parametrize("types", ["mrz", "face,mrz", "mrz,barcode"])
    def test_mrz_without_full_ocr_uses_fast_path(self, types: str) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types=types)
            body = _poll_done(client, response.json()["job_id"])
        assert body["status"] == "done"
        assert engines.ocr_reader.calls == 0
        assert engines.mrz_reader.read_calls == 1
        assert engines.mrz_reader.parse_calls == 0

    def test_mrz_with_full_ocr_shares_the_shared_pass(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="mrz,ocr")
            body = _poll_done(client, response.json()["job_id"])
        assert body["status"] == "done"
        assert engines.ocr_reader.calls == 1
        assert engines.mrz_reader.read_calls == 0
        assert engines.mrz_reader.parse_calls == 1

    def test_sections_share_failed_ocr_work(self) -> None:
        engines = _stub_engines(ocr_texts=ModelError("OCR failed"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="ocr,mrz,structured")
            body = _poll_done(client, response.json()["job_id"])
        assert engines.ocr_reader.calls == 1
        assert engines.structured_reader.calls == 0
        assert body["ocr"]["error"] == "OCR failed"
        assert body["mrz"]["error"] == "OCR failed"
        assert body["structured"]["error"] == "OCR failed"

    def test_sections_share_failed_llm_work(self) -> None:
        engines = _stub_engines(structured=ModelError("LLM failed"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="structured,consistency")
            _poll_done(client, response.json()["job_id"])
        assert engines.structured_reader.calls == 1

    def test_ocr_warmup_reads_synthetic_text(self) -> None:
        reader = _StubOCRReader([_ocr_text()])
        _warm_ocr_engine(reader)
        assert reader.calls == 1

    def test_ocr_warmup_failure_is_swallowed(self) -> None:
        reader = _StubOCRReader(ModelError("warm-up failed"))
        _warm_ocr_engine(reader)
        assert reader.calls == 1

    def test_ocr_warmup_runs_every_shape(self) -> None:
        reader = _RecordingOCRReader([_ocr_text()])
        _warm_ocr_engine(reader, _WARMUP_SHAPES)
        assert [image.shape[:2] for image in reader.inputs] == list(_WARMUP_SHAPES)

    def test_ocr_warmup_failure_on_one_shape_continues(self) -> None:
        failing_shape = _WARMUP_SHAPES[1]

        class _FlakyReader(_RecordingOCRReader):
            def read(self, image_input: Any) -> list[OCRText]:
                if image_input.shape[:2] == failing_shape:
                    self.inputs.append(image_input)
                    self.calls += 1
                    raise ModelError("warm-up failed")
                return super().read(image_input)

        reader = _FlakyReader([_ocr_text()])
        _warm_ocr_engine(reader, _WARMUP_SHAPES)
        assert [image.shape[:2] for image in reader.inputs] == list(_WARMUP_SHAPES)
        assert reader.calls == len(_WARMUP_SHAPES)

    def test_mismatch_flips_consistent(self) -> None:
        record = StructuredOCR(
            document_type="id",
            fields=[
                ExtractedField(name="document_number", value="999", confidence=0.9)
            ],
            raw_text="ID",
        )
        engines = _stub_engines(structured=record)
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency")
            body = _poll_done(client, response.json()["job_id"])["consistency"]
            assert body["consistent"] is False
            verdicts = {row["field"]: row["verdict"] for row in body["comparisons"]}
            assert verdicts["document_number"] == "mismatch"
            assert verdicts["surname"] == "unavailable"

    def test_consistency_error_is_section_error(self) -> None:
        engines = _stub_engines(structured=ModelError("LLM endpoint unreachable"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["consistency"]["error"] == "LLM endpoint unreachable"
            assert "faces" in body["face"]

    def test_consistency_engine_unavailable_400(self) -> None:
        engines = Engines(
            detector=None,
            ocr_reader=_StubOCRReader([_ocr_text()]),
            mrz_reader=None,
            structured_reader=_StubStructuredReader(_structured_record()),
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert _submit(client, types="consistency").status_code == 400


class TestParallelSectionBranches:
    TYPES = (
        "face",
        "attributes",
        "antispoof",
        "ocr",
        "mrz",
        "barcode",
        "structured",
        "consistency",
        "forensics",
    )

    def test_parallel_result_matches_single_type_results(self) -> None:
        img = np.zeros((60, 80, 3), dtype=np.uint8)
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        combined = _run_sections(img, list(self.TYPES), engines)
        for section_type in self.TYPES:
            single_engines = _stub_engines(
                structured=_consistent_record(), barcode=_consistent_barcode()
            )
            single = _run_sections(img, [section_type], single_engines)[section_type]
            assert _without_timing(combined[section_type]) == _without_timing(single)

    def test_face_branch_failure_does_not_affect_structured(self) -> None:
        engines = _stub_engines(
            faces=ModelError("face engine broke"), structured=_structured_record()
        )
        result = run_job(
            _tiny_image_bytes(),
            ["face", "attributes", "antispoof", "structured"],
            engines,
        )
        assert result["state"] == "done"
        for section_type in ("face", "attributes", "antispoof"):
            assert result[section_type]["error"] == "face engine broke"
        assert result["structured"]["record"]["fields"][0]["value"] == "MUSTERMANN"

    def test_structured_failure_does_not_affect_face(self) -> None:
        engines = _stub_engines(structured=ModelError("LLM broke"))
        result = run_job(
            _tiny_image_bytes(),
            ["structured", "face", "attributes", "antispoof"],
            engines,
        )
        assert result["state"] == "done"
        assert result["structured"]["error"] == "LLM broke"
        assert result["face"]["faces"][0]["bbox"] == [10, 10, 60, 60]
        assert result["attributes"]["faces"][0]["age"] == "30-39"
        assert result["antispoof"]["faces"][0]["live_score"] == pytest.approx(0.93)


class TestForensicsJob:
    @staticmethod
    def _noisy_image() -> np.ndarray:
        rng = np.random.default_rng(11)
        return np.clip(rng.normal(190, 12, (300, 400, 3)), 0, 255).astype(np.uint8)

    @staticmethod
    def _assert_basic_section(section: dict[str, Any]) -> None:
        assert "error" not in section
        assert section["flagged"] is False
        assert section["advisory"] == (
            "Advisory tamper signals only; not proof of forgery."
        )
        assert (section["width"], section["height"]) == (400, 300)
        assert section["metadata"]["format"] == "PNG"
        assert section["processing_time_ms"] >= 0
        for key in ("copy_move", "ela", "jpeg_grid"):
            assert key in section

    def test_forensics_runs_without_engines(self) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        image = self._noisy_image()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = client.post(
                f"{_API}/analyze",
                files={"image": ("doc.png", _image_bytes(image), "image/png")},
                data={"types": "forensics"},
            )
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])
        assert body["status"] == "done"
        section = body["forensics"]
        self._assert_basic_section(section)

    def test_forensics_metadata_uses_uploaded_bytes(self) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        image = self._noisy_image()
        exif = Image.Exif()
        exif[0x0131] = "Adobe Photoshop 25.0"
        buffer = io.BytesIO()
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(
            buffer, format="JPEG", quality=90, exif=exif.tobytes()
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = client.post(
                f"{_API}/analyze",
                files={"image": ("doc.jpg", buffer.getvalue(), "image/jpeg")},
                data={"types": "forensics"},
            )
            body = _poll_done(client, response.json()["job_id"])
        section = body["forensics"]
        assert section["metadata"]["editing_software"] is True
        assert section["metadata"]["software"] == "Adobe Photoshop 25.0"
        assert section["metadata"]["format"] == "JPEG"
        assert section["flagged"] is True

    def test_forensics_in_pdf_page_has_no_file_metadata(
        self, pdf_factory: Callable[..., bytes]
    ) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="forensics", data=pdf_factory(1))
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])
        assert body["status"] == "done"
        section = body["pages"][0]["forensics"]
        assert "error" not in section
        assert section["metadata"]["format"] is None
        assert section["metadata"]["flagged"] is False


class TestVerify:
    def _verify(
        self,
        client: TestClient,
        *,
        image_data: bytes | None = None,
        **data: str,
    ) -> Any:
        payload = image_data or _tiny_image_bytes()
        return client.post(
            f"{_API}/verify",
            files={
                "image1": ("a.png", payload, "image/png"),
                "image2": ("b.png", payload, "image/png"),
            },
            data=data,
        )

    def test_verify_returns_result(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._verify(client)
            assert response.status_code == 200
            body = response.json()
            assert body["verified"] is True
            assert body["similarity"] == pytest.approx(0.97)
            assert body["threshold"] == pytest.approx(0.363)
            assert body["processing_time_ms"] == pytest.approx(123.0)
            assert body["backend"] == "OpenCV DNN (SFace)"

    def test_verify_reports_face_evidence(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            body = self._verify(client).json()
        assert body["face1"]["bbox"] == [10, 10, 60, 60]
        assert body["face1"]["confidence"] == pytest.approx(0.9)
        assert body["face1"]["alternatives"] == []
        assert body["face2"]["bbox"] == [10, 10, 60, 60]
        assert _decode_base64_jpeg(body["face1"]["crop_base64"]).ndim == 3

    def test_threshold_override_redecides_both_ways(self) -> None:
        strict = _stub_engines(
            verification=VerificationResult(
                verified=True,
                similarity=0.5,
                threshold=0.363,
                processing_time=0.01,
                backend="OpenCV DNN (SFace)",
            )
        )
        with _client(store=MemoryJobStore(), engines=strict) as client:
            body = self._verify(client, threshold="0.9").json()
            assert body["verified"] is False
            assert body["threshold"] == pytest.approx(0.9)
        lenient = _stub_engines(
            verification=VerificationResult(
                verified=False,
                similarity=0.3,
                threshold=0.363,
                processing_time=0.01,
                backend="OpenCV DNN (SFace)",
            )
        )
        with _client(store=MemoryJobStore(), engines=lenient) as client:
            body = self._verify(client, threshold="0.2").json()
            assert body["verified"] is True
            assert body["threshold"] == pytest.approx(0.2)

    def test_no_face_422(self) -> None:
        engines = _stub_engines(faces=[])
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._verify(client)
            assert response.status_code == 422
            assert "No face detected" in response.json()["detail"]

    def test_embedding_failure_422(self) -> None:
        engines = _stub_engines(verification=FaceVerificationError("alignment failed"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert self._verify(client).status_code == 422

    def test_pinned_bbox_selects_overlapping_face(self) -> None:
        engines = _stub_engines(faces=[_face(), _ghost_face()])
        big = _image_bytes(np.zeros((300, 300, 3), dtype=np.uint8))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._verify(client, face1_bbox="200,200,30,30", image_data=big)
            assert response.status_code == 200
            body = response.json()
            assert body["face1"]["bbox"] == [200, 200, 30, 30]
            assert body["face1"]["alternatives"][0]["bbox"] == [10, 10, 60, 60]
        assert engines.verifier.compared[0][0].bbox == (200, 200, 30, 30)

    def test_unpinned_uses_highest_confidence_and_lists_alternatives(self) -> None:
        engines = _stub_engines(faces=[_ghost_face(), _face()])
        with _client(store=MemoryJobStore(), engines=engines) as client:
            body = self._verify(client).json()
            assert body["face1"]["bbox"] == [10, 10, 60, 60]
            assert [a["bbox"] for a in body["face1"]["alternatives"]] == [
                [200, 200, 30, 30]
            ]

    def test_pinned_bbox_without_face_422(self) -> None:
        engines = _stub_engines(faces=[_face()])
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._verify(client, face1_bbox="500,500,10,10")
            assert response.status_code == 422
            assert "No face" in response.json()["detail"]

    def test_malformed_bbox_422(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            assert self._verify(client, face1_bbox="1,2,3").status_code == 422
            assert self._verify(client, face2_bbox="a,b,c,d").status_code == 422
            assert self._verify(client, face1_bbox="10,10,0,5").status_code == 422

    def test_invalid_threshold_422(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            assert self._verify(client, threshold="2").status_code == 422

    def test_engine_unavailable_400(self) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert self._verify(client).status_code == 400

    def test_missing_image_422(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = client.post(
                f"{_API}/verify",
                files={"image1": ("a.png", _tiny_image_bytes(), "image/png")},
            )
            assert response.status_code == 422

    def test_corrupt_bytes_400(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = client.post(
                f"{_API}/verify",
                files={
                    "image1": ("a.png", _tiny_image_bytes(), "image/png"),
                    "image2": ("b.png", b"garbage", "image/png"),
                },
            )
            assert response.status_code == 400

    def test_pdf_bytes_415(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = client.post(
                f"{_API}/verify",
                files={
                    "image1": ("a.pdf", b"%PDF-1.4 x", "application/pdf"),
                    "image2": ("b.png", _tiny_image_bytes(), "image/png"),
                },
            )
            assert response.status_code == 415

    def test_oversized_413(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_document: Callable[..., np.ndarray],
    ) -> None:
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            engines=_stub_engines(),
            BLITZID_API_MAX_UPLOAD_MB="1",
        ) as client:
            response = client.post(
                f"{_API}/verify",
                files={
                    "image1": (
                        "a.png",
                        _image_bytes(synthetic_document()),
                        "image/png",
                    ),
                    "image2": ("b.png", _tiny_image_bytes(), "image/png"),
                },
            )
            assert response.status_code == 413

    def test_verify_holds_detector_lock(self) -> None:
        """/verify must serialize detector access via the engine lock."""

        class _RecordingDetector(_StubDetector):
            def __init__(self, lock: Any, faces: list[Any]) -> None:
                super().__init__(faces)
                self._lock = lock
                self.observed: list[bool] = []

            def detect_face_landmarks(self, image_input: Any) -> list[Any]:
                self.observed.append(self._lock.locked())
                return super().detect_face_landmarks(image_input)

        stub = _stub_engines()
        detector = _RecordingDetector(stub.detector_lock, [_face()])
        engines = Engines(
            detector=detector,
            ocr_reader=stub.ocr_reader,
            mrz_reader=stub.mrz_reader,
            verifier=stub.verifier,
            structured_reader=stub.structured_reader,
            detector_lock=stub.detector_lock,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._verify(client)
            assert response.status_code == 200
            assert detector.observed == [True, True]

    def test_verify_holds_verifier_lock(self) -> None:
        """/verify must serialize SFace access via the verifier lock."""

        class _RecordingVerifier(_StubVerifier):
            def __init__(self, result: VerificationResult, lock: Any) -> None:
                super().__init__(result)
                self._lock = lock
                self.observed: list[bool] = []

            def verify_faces(
                self, image1: Any, face1: Any, image2: Any, face2: Any
            ) -> VerificationResult:
                self.observed.append(self._lock.locked())
                return super().verify_faces(image1, face1, image2, face2)

        stub = _stub_engines()
        verifier = _RecordingVerifier(_verification(), stub.verifier_lock)
        engines = Engines(
            detector=stub.detector,
            ocr_reader=stub.ocr_reader,
            mrz_reader=stub.mrz_reader,
            verifier=verifier,
            verifier_lock=stub.verifier_lock,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._verify(client)
            assert response.status_code == 200
            assert verifier.observed == [True]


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
        assert store.get("a").status == "gone"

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

    def test_concurrent_result_reads_have_one_winner(self) -> None:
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
        assert [snapshot.status for snapshot in snapshots].count("done") == 1
        assert [snapshot.status for snapshot in snapshots].count("gone") == 7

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
        assert owners.count("done") == 1
        assert owners.count("gone") == 3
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
        with pytest.raises(StaleClaimError):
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
        assert store.counts()["stored"] == 1
        # simulate the result key's TTL window passing without a
        # claim-once read: the index entry's expiry score is due
        store._redis.zadd("blitzid:results", {"a": 0})
        self._submit(store, "b")
        claimed_b = store.claim()
        assert claimed_b is not None
        store.write_result("b", claimed_b.token, {"state": "done"})
        assert store.counts()["stored"] == 1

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
        with pytest.raises(StaleClaimError):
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
        assert store.counts() == {"queued": 1, "running": 0, "stored": 1}
        assert store._redis.llen(QUEUE_KEY) == 1
        assert store.get("a").status == "done"  # claim-once drops stored count
        assert store.counts()["stored"] == 0


_INTEGRATION = bool(os.environ.get("BLITZID_OCR_INTEGRATION"))
_GOLDEN_FIXTURE = Path(__file__).parent / "fixtures" / "golden_reading_baseline.json"
_GOLDEN_BASELINE: dict[str, dict[str, Any]] = json.loads(_GOLDEN_FIXTURE.read_text())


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


class TestResponseHardening:
    @pytest.fixture
    def closed_resources(self) -> list[str]:
        return []

    @pytest.fixture
    def recording_auth(
        self,
        monkeypatch: pytest.MonkeyPatch,
        closed_resources: list[str],
    ) -> None:
        monkeypatch.setattr(
            "blitzid.api._app.build_api_auth",
            lambda *_args, **_kwargs: _RecordingAuth(closed_resources),
        )
        monkeypatch.setenv("BLITZID_API_AUTH_REQUIRED", "1")

    @pytest.fixture
    def recording_activity(
        self,
        monkeypatch: pytest.MonkeyPatch,
        closed_resources: list[str],
    ) -> None:
        monkeypatch.setattr(
            "blitzid.api._app.build_activity_sink",
            lambda _url: _RecordingActivity(closed_resources),
        )

    def test_responses_are_no_store_and_nosniff(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            responses = [
                client.get(f"{_API}/health"),
                client.get(f"{_API}/jobs/doesnotexist"),
                client.post(f"{_API}/analyze"),
            ]
        for response in responses:
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["x-content-type-options"] == "nosniff"

    def test_body_limit_rejection_carries_privacy_headers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        big = b"x" * (2 * 1024 * 1024)
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            BLITZID_API_MAX_UPLOAD_MB="1",
        ) as client:
            response = _submit(client, data=big)
        assert response.status_code == 413
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"

    def test_api_cv_threads_are_pinned_and_restored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = cv2.getNumThreads()
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            BLITZID_API_CV_THREADS="3",
        ) as client:
            assert cv2.getNumThreads() == default_intra_op_threads(3)
            assert client.get(f"{_API}/health").status_code == 200
        assert cv2.getNumThreads() == before

    def test_unhandled_500_carries_privacy_headers(self) -> None:
        app = create_app(store=MemoryJobStore(), engines=_stub_engines())

        @app.get("/boom")
        def boom() -> None:
            raise RuntimeError("boom")

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/boom")
        assert response.status_code == 500
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"

    def test_lifespan_start_failure_restores_cv_threads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = cv2.getNumThreads()

        def fail_start(self: Workers) -> None:
            raise RuntimeError("worker start failed")

        monkeypatch.setattr("blitzid.api._app.Workers.start", fail_start)
        app = create_app(store=MemoryJobStore(), engines=_stub_engines())
        with (
            pytest.raises(RuntimeError, match="worker start failed"),
            TestClient(app),
        ):
            pass
        assert cv2.getNumThreads() == before

    def test_lifespan_cropper_failure_closes_api_auth(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recording_auth: None,
        closed_resources: list[str],
    ) -> None:
        def fail_cropper(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("cropper init failed")

        monkeypatch.setattr("blitzid.api._app.DocumentCropper", fail_cropper)
        with (
            pytest.raises(RuntimeError, match="cropper init failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert closed_resources == ["auth"]

    def test_lifespan_activity_failure_closes_api_auth(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recording_auth: None,
        closed_resources: list[str],
    ) -> None:
        def fail_activity(_url: str) -> Any:
            raise RuntimeError("activity sink failed")

        monkeypatch.setattr("blitzid.api._app.build_activity_sink", fail_activity)
        with (
            pytest.raises(RuntimeError, match="activity sink failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert closed_resources == ["auth"]

    def test_lifespan_start_failure_closes_auth_and_activity(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recording_auth: None,
        recording_activity: None,
        closed_resources: list[str],
    ) -> None:
        before = cv2.getNumThreads()

        def fail_start(self: Workers) -> None:
            raise RuntimeError("worker start failed")

        monkeypatch.setattr("blitzid.api._app.Workers.start", fail_start)
        with (
            pytest.raises(RuntimeError, match="worker start failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert cv2.getNumThreads() == before
        assert sorted(closed_resources) == ["activity", "auth"]

    def test_lifespan_workers_failure_closes_auth_and_activity(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recording_auth: None,
        recording_activity: None,
        closed_resources: list[str],
    ) -> None:
        def fail_workers(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("workers init failed")

        monkeypatch.setattr("blitzid.api._app.Workers", fail_workers)
        with (
            pytest.raises(RuntimeError, match="workers init failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert sorted(closed_resources) == ["activity", "auth"]

    def test_lifespan_partial_start_stops_started_threads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created: list[Workers] = []

        def partial_start(workers: Workers) -> None:
            created.append(workers)
            workers._threads[0].start()
            raise RuntimeError("partial start failed")

        monkeypatch.setattr("blitzid.api._app.Workers.start", partial_start)
        monkeypatch.setenv("BLITZID_API_MAX_CONCURRENT_JOBS", "1")
        with (
            pytest.raises(RuntimeError, match="partial start failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert created
        assert not created[0]._threads[0].is_alive()

    def test_malformed_job_id_is_404_without_a_store_lookup(self) -> None:
        class _RecordingStore(MemoryJobStore):
            def get(self, job_id: str, org: str | None = None) -> tuple[str, Any]:
                raise AssertionError("malformed job ids must not query the store")

        with _client(store=_RecordingStore()) as client:
            response = client.get(f"{_API}/jobs/not-a-valid-job-id")
        assert response.status_code == 404


class TestIngestLimits:
    def test_oversized_body_is_rejected_before_parsing(self) -> None:
        client = _client()
        response = _submit(client, data=b"x" * (22 * 1024 * 1024))
        assert response.status_code == 413
        assert "upload limit" in response.json()["detail"]

    def test_image_bomb_rejected_before_decoder(
        self,
        monkeypatch: pytest.MonkeyPatch,
        png_header_factory: Callable[[int, int], bytes],
    ) -> None:
        from fastapi import HTTPException

        from blitzid.api import _upload

        def boom(_data: bytes) -> None:
            raise AssertionError("decoder must not run for an oversized header")

        monkeypatch.setattr(_upload, "decode_image_bytes", boom)
        data = png_header_factory(8000, 8000)
        with pytest.raises(HTTPException) as excinfo:
            _upload.validate_image_upload(data, 20 * 1024 * 1024)
        assert excinfo.value.status_code == 400

    def test_crop_response_jpeg_is_bounded(self) -> None:
        from blitzid.api._upload import encode_jpeg_b64

        img = np.zeros((3000, 4000, 3), dtype=np.uint8)
        data = encode_jpeg_b64(img)
        decoded = cv2.imdecode(
            np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR
        )
        assert max(decoded.shape[:2]) <= 2400


def test_job_deadline_is_enforced() -> None:
    from blitzid.api._analyze import run_job

    engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
    result = run_job(b"not-an-image", ["face"], engines, deadline=time.monotonic() - 1)
    assert result["state"] == "failed"
    assert "deadline" in result["error"]


class TestOcrConfig:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("BLITZID_OCR_ENGINE", raising=False)
        monkeypatch.delenv("BLITZID_OCR_MODEL_TYPE", raising=False)
        monkeypatch.delenv("BLITZID_OCR_DET_LIMIT_SIDE_LEN", raising=False)
        monkeypatch.delenv("BLITZID_OCR_DET_LIMIT_TYPE", raising=False)
        config = ApiConfig.from_env()
        assert config.ocr_engine == "auto"
        assert config.ocr_model_type == "small"
        assert config.ocr_det_limit_side_len == 736
        assert config.ocr_det_limit_type == "min"

    def test_env_overrides_and_invalid_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_OCR_ENGINE", "ONNXRUNTIME")
        monkeypatch.setenv("BLITZID_OCR_MODEL_TYPE", "medium")
        config = ApiConfig.from_env()
        assert config.ocr_engine == "onnxruntime"
        assert config.ocr_model_type == "medium"
        monkeypatch.setenv("BLITZID_OCR_ENGINE", "bogus")
        with pytest.raises(ValueError, match="BLITZID_OCR_ENGINE"):
            ApiConfig.from_env()
        monkeypatch.setenv("BLITZID_OCR_ENGINE", "auto")
        monkeypatch.setenv("BLITZID_OCR_MODEL_TYPE", "large")
        with pytest.raises(ValueError, match="BLITZID_OCR_MODEL_TYPE"):
            ApiConfig.from_env()

    def test_det_limit_env_overrides_and_invalid_type(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_OCR_DET_LIMIT_SIDE_LEN", "960")
        monkeypatch.setenv("BLITZID_OCR_DET_LIMIT_TYPE", "MAX")
        config = ApiConfig.from_env()
        assert config.ocr_det_limit_side_len == 960
        assert config.ocr_det_limit_type == "max"
        monkeypatch.setenv("BLITZID_OCR_DET_LIMIT_TYPE", "longest")
        with pytest.raises(ValueError, match="BLITZID_OCR_DET_LIMIT_TYPE"):
            ApiConfig.from_env()
