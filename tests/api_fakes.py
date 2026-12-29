"""Shared fakes, stubs, and record builders for API tests."""

from __future__ import annotations

import time
import uuid
from collections import deque
from datetime import UTC, date, datetime, timedelta
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np
import pytest

from blitzid import (
    AntiSpoofResult,
    BarcodeHeight,
    BarcodeRecord,
    ExtractedField,
    Face,
    FaceAttributes,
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

import redis

from blitzid.api._analyze import Engines
from blitzid.api._job_types import (
    ClaimedJob,
    JobSnapshot,
    QueueFullError,
    StaleClaimError,
)


def _now() -> float:
    """Monotonic-ish clock the fake can be wound forward with."""
    return time.monotonic()


def _with_result_expiry(result: dict[str, Any], ttl_seconds: float) -> dict[str, Any]:
    """Copy a result with its reported expiry matching the remaining TTL."""
    body = dict(result)
    if "expires_at" in body:
        body["expires_at"] = (
            datetime.now(UTC) + timedelta(seconds=max(1.0, ttl_seconds))
        ).isoformat()
    return body


class MemoryJobStore:
    """RedisJobStore-shaped in-process fake (same interface).

    Mirrors the real store's lease and registry semantics: claims are
    token-owned with expiry timestamps, results stay readable for a
    grace window, reads are gated on the owning organization when one is
    given, and the submission registry prunes to a 2x-TTL grace window
    so expired ids become ``missing`` (404), not ``gone`` (410), after
    the window.
    """

    def __init__(
        self, max_queued: int = 50, ttl_seconds: int = 900, lease_seconds: int = 120
    ) -> None:
        self._queue: deque[str] = deque()
        self._processing: list[str] = []
        self._jobs: dict[str, tuple[bytes, list[str]]] = {}
        self._status: dict[str, str] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._claimed_results: dict[str, tuple[dict[str, Any], float]] = {}
        self._claims: dict[str, tuple[str, float]] = {}
        self._submitted: dict[str, float] = {}
        self._owners: dict[str, str] = {}
        self._options: dict[str, tuple[bool, bool]] = {}
        self._max_queued = max_queued
        self._ttl = ttl_seconds
        self._lease = lease_seconds
        self._grace = 60.0

    def ping(self) -> bool:
        return True

    def counts(self) -> dict[str, int] | None:
        return {
            "queued": len(self._queue),
            "running": len(self._processing),
            "results_pending_claim": len(self._results),
        }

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
        if len(self._queue) >= self._max_queued:
            raise QueueFullError(f"queue is full ({self._max_queued} queued jobs)")
        self._prune_registry()
        self._jobs[job_id] = (image, types)
        self._status[job_id] = "queued"
        self._queue.appendleft(job_id)
        self._submitted[job_id] = _now()
        self._options[job_id] = (include_crops, include_raw_text)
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
                include_crops, include_raw_text = self._options[job_id]
                return ClaimedJob(
                    job_id=job_id,
                    image=job[0],
                    types=job[1],
                    token=token,
                    org=self._owners.get(job_id),
                    include_crops=include_crops,
                    include_raw_text=include_raw_text,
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
        self._options.pop(job_id, None)

    def get(self, job_id: str, org: str | None = None) -> JobSnapshot:
        if org is not None and self._owners.get(job_id) != org:
            return JobSnapshot("missing")
        self._prune_registry()
        result = self._results.pop(job_id, None)
        if result is not None:
            grace = min(self._grace, float(self._ttl))
            self._claimed_results[job_id] = (result, _now() + grace)
            return JobSnapshot("done", _with_result_expiry(result, grace))
        claimed = self._claimed_results.get(job_id)
        if claimed is not None:
            remaining = claimed[1] - _now()
            if remaining > 0:
                return JobSnapshot("done", _with_result_expiry(claimed[0], remaining))
            self._claimed_results.pop(job_id, None)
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
                self._claimed_results.pop(job_id, None)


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
        height=BarcodeHeight(value=69, unit="in"),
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
        height=BarcodeHeight(value=69, unit="in"),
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


def _image_bytes(img: np.ndarray, ext: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(ext, img)
    assert ok
    return buffer.tobytes()


def _tiny_image_bytes() -> bytes:
    return _image_bytes(np.zeros((60, 80, 3), dtype=np.uint8))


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
        self,
        job_id: str,
        image: bytes,
        types: list[str],
        org: str | None = None,
        *,
        include_crops: bool = True,
        include_raw_text: bool = False,
    ) -> None:
        raise redis.ConnectionError("redis://internal-host:6379 secret detail")

    def get(self, job_id: str, org: str | None = None) -> tuple[str, Any]:
        raise redis.ConnectionError("redis://internal-host:6379 secret detail")
