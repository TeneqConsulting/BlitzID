"""API crop, structured, barcode, liveness, and face-section tests."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from importlib.metadata import version
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from blitzid import (
    BarcodeError,
    Face,
    ImageError,
    ModelError,
    MRZWarning,
    QualityReport,
)

pytest.importorskip("fastapi")

import fakeredis
import redis
from api_fakes import (
    MemoryJobStore,
    _consistent_barcode,
    _consistent_record,
    _face,
    _frames,
    _image_bytes,
    _mrz_record,
    _ocr_text,
    _quality_report,
    _RecordingOCRReader,
    _SequenceDetector,
    _structured_record,
    _stub_engines,
    _StubCropper,
    _StubDetector,
    _StubOCRReader,
    _StubStructuredReader,
    _zoom_face,
)
from api_helpers import (
    _API,
    _client,
    _decode_base64_jpeg,
    _env_client,
    _poll_done,
    _submit,
)
from fastapi.testclient import TestClient

from blitzid.api._analyze import Engines, _run_sections
from blitzid.api._app import create_app
from blitzid.api._liveness import ChallengeStore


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
            assert body["checks"]["face_present"]["status"] == "pass"
            assert body["checks"]["face_present"]["found"] is True
            assert body["checks"]["sharpness"]["value"] is not None
            assert body["checks"]["sharpness"]["reason"] is None
            crop = _decode_base64_jpeg(body["crop"]["base64"])
            assert crop.shape[:2] == (body["crop"]["height"], body["crop"]["width"])
            assert body["crop"]["mime"] == "image/jpeg"

    def test_uniform_image_rejected_without_crop(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = self._crop(client, np.full((600, 800, 3), 128, dtype=np.uint8))
            assert response.status_code == 200
            body = response.json()
            assert body["verdict"] == "reject"
            assert body["checks"]["document_found"]["status"] == "fail"
            assert body["checks"]["document_found"]["reason"]
            assert body["quad"] is None
            assert body["crop"] is None

    def test_crop_model_unavailable_returns_503(self) -> None:
        class _UnavailableCropper:
            def crop(self, img: np.ndarray, side: str) -> Any:
                raise ModelError("DocAligner weights missing")

        with _client(store=MemoryJobStore()) as client:
            client.app.state.cropper = _UnavailableCropper()
            response = self._crop(client, np.full((600, 800, 3), 128, dtype=np.uint8))
            assert response.status_code == 503
            assert response.headers["Retry-After"] == "60"
            error = response.json()["error"]
            assert error["code"] == "crop_unavailable"
            assert "unavailable" in error["message"]
            assert "BLITZID_API_CROP_ALLOW_DOWNLOADS" not in error["message"]

    def test_back_side_face_not_expected(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        engines = _stub_engines(faces=[])
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._crop(client, synthetic_document(), side="back")
            assert response.status_code == 200
            body = response.json()
            assert body["checks"]["face_present"]["status"] == "n/a"
            assert body["verdict"] == "pass"

    def test_front_without_face_warns_not_rejects(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        engines = _stub_engines(faces=[])
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._crop(client, synthetic_document(), side="front")
            body = response.json()
            assert body["checks"]["face_present"]["status"] == "warn"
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
            assert record["fields"]["surname"]["value"] == "MUSTERMANN"
            assert record["fields"]["surname"]["confidence"] == pytest.approx(0.9)
            assert "raw_text" not in record
            assert record["empty"] is False
            assert "processing_time_ms" in body["structured"]

    def test_structured_raw_text_is_opt_in(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(
                client, types="structured", fields={"include_raw_text": "true"}
            )
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])
            assert body["structured"]["record"]["raw_text"] == "ID"

    def test_mrz_section_returns_iso_dates_and_warning(self) -> None:
        record = replace(
            _mrz_record(),
            warning=MRZWarning(
                message="TD3 composite check digit mismatch: printed '1', computed 2"
            ),
        )
        with _client(
            store=MemoryJobStore(), engines=_stub_engines(mrz=record)
        ) as client:
            response = _submit(client, types="mrz")
            body = _poll_done(client, response.json()["job_id"])
        section = body["mrz"]["record"]
        assert section["birth_date"] == "1994-01-20"
        assert section["expiry_date"] == "2026-01-20"
        assert section["warning"]["code"] == "mrz_composite_mismatch"
        assert section["warning"]["advisory"] is True
        assert "composite" in section["warning"]["message"]

    def test_analyze_include_crops_false_omits_face_evidence(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = _submit(client, types="face", fields={"include_crops": "false"})
            body = _poll_done(client, response.json()["job_id"])
        assert body["face"]["faces"][0]["bbox"] == [10, 10, 60, 60]
        assert body["face"]["faces"][0].get("crop_base64") is None

    def test_structured_error_is_section_error(self) -> None:
        engines = _stub_engines(structured=ModelError("LLM endpoint unreachable"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="structured,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["structured"]["error"]["message"] == "LLM endpoint unreachable"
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
        assert (
            sections["structured"]["record"]["fields"]["surname"]["value"] == "SPECIMEN"
        )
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
        assert (
            sections["structured"]["record"]["fields"]["surname"]["value"]
            == "MUSTERMANN"
        )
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
        assert (
            sections["structured"]["record"]["fields"]["surname"]["value"]
            == "MUSTERMANN"
        )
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

    def test_ocr_section_orders_jittered_rows_left_to_right(self) -> None:
        from blitzid.api._sections import _reading_order
        from blitzid.reading.ocr import OCRText

        lines = [
            OCRText(bbox=(80, 112, 20, 20), text="RIGHT", confidence=0.9),
            OCRText(bbox=(0, 110, 20, 20), text="LEFT", confidence=0.9),
            OCRText(bbox=(0, 0, 60, 20), text="TOP", confidence=0.9),
        ]
        assert [line.text for line in _reading_order(lines)] == [
            "TOP",
            "LEFT",
            "RIGHT",
        ]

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


def _assert_barcode_record(record: dict[str, Any]) -> None:
    assert record["issuer_id"] == "636014"
    assert record["aamva_version"] == "08"
    assert record["family_name"] == "PUBLIC"
    assert record["birth_date"] == "1989-01-24"
    assert record["sex"] == "M"
    assert record["height"] == {"value": 69, "unit": "in"}
    assert "symbology" not in record
    assert "extra_tags" not in record


class TestBarcodeJob:
    def test_barcode_section_returns_record(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="barcode")
            assert response.status_code == 202
            body = _poll_done(client, response.json()["job_id"])
        _assert_barcode_record(body["barcode"]["record"])
        assert "processing_time_ms" in body["barcode"]

    def test_barcode_error_is_section_error(self) -> None:
        engines = _stub_engines(barcode=BarcodeError("no PDF417 barcode found"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="barcode,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["barcode"]["error"]["message"] == "no PDF417 barcode found"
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
                    "consistency",
                    "forensics",
                    "crop",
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
                {"status": "done", "ocr": {"error": {"message": "failed OCR"}}},
                "ocr",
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
            [[_zoom_face(height)] for height in (40, 50, 60)] * 6
        )
        engines = _stub_engines()
        engines.detector = detector
        with _client(store=MemoryJobStore(), engines=engines) as client:
            smoke._check_liveness(client)
        assert detector._batches == []


def _assert_liveness_evidence(body: dict[str, Any]) -> None:
    assert body["reason"] is None or "below threshold" in body["reason"]
    assert "signed_nose_shift" in body
    assert [frame["frame"] for frame in body["frames"]] == [1, 2, 3]
    assert len(body["frames"][0]["bbox"]) == 4


class TestLiveness:
    def test_challenge_issues_random_action(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("blitzid.api._liveness.secrets.randbelow", lambda n: 2)
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            body = client.post(f"{_API}/liveness/challenge").json()
        assert body["action"] == "move_closer"
        assert body["expires_in_seconds"] == 120
        assert isinstance(body["expires_in_seconds"], int)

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
        assert body["check"]["metric"] == "size_ratio"
        assert body["check"]["value"] == pytest.approx(8 / 6, rel=1e-3)
        assert body["check"]["threshold"] == pytest.approx(1.25)
        assert body["check"]["passed"] is True
        _assert_liveness_evidence(body)
        assert body["signed_nose_shift"] == pytest.approx(0.0)

    def test_challenge_is_claim_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("blitzid.api._liveness.secrets.randbelow", lambda n: 0)
        stub = _stub_engines()
        detector = _SequenceDetector([[_face()]] * 9)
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
        detector = _SequenceDetector([[_face()], [], [_face()]] + [[_face()]] * 6)
        stub = _stub_engines()
        engines = Engines(
            detector=detector,
            ocr_reader=stub.ocr_reader,
            mrz_reader=stub.mrz_reader,
            detector_lock=stub.detector_lock,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            challenge = client.post(f"{_API}/liveness/challenge").json()
            data = {"challenge_id": challenge["challenge_id"]}
            response = client.post(
                f"{_API}/liveness/session",
                data=data,
                files=_frames(),
            )
            # A no-face frame does not consume the challenge; a retry works.
            assert response.status_code == 422
            retry = client.post(f"{_API}/liveness/session", data=data, files=_frames())
            assert retry.status_code == 200
            replay = client.post(f"{_API}/liveness/session", data=data, files=_frames())
            assert replay.status_code == 410
            assert replay.json()["error"]["code"] == "challenge_expired"
        assert "frame 2" in response.json()["error"]["message"]

    def test_degenerate_geometry_does_not_burn_challenge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("blitzid.api._liveness.secrets.randbelow", lambda n: 2)
        degenerate = Face(
            bbox=(30, 10, 40, 60),
            confidence=0.9,
            landmarks=((40.0, 40.0),) * 5,
        )
        detector = _SequenceDetector(
            [
                [degenerate],
                [degenerate],
                [degenerate],
                [_zoom_face(60)],
                [_zoom_face(70)],
                [_zoom_face(80)],
            ]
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
            data = {"challenge_id": challenge["challenge_id"]}
            failed = client.post(f"{_API}/liveness/session", data=data, files=_frames())
            retry = client.post(f"{_API}/liveness/session", data=data, files=_frames())
        assert failed.status_code == 422
        assert retry.status_code == 200
        assert retry.json()["live"] is True

    def test_failed_check_reports_reason_and_signed_shift(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("blitzid.api._liveness.secrets.randbelow", lambda n: 0)
        detector = _SequenceDetector([[_face()], [_face()], [_face()]])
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
        assert body["live"] is False
        assert body["check"]["passed"] is False
        assert "below threshold" in body["reason"]
        _assert_liveness_evidence(body)
        assert body["signed_nose_shift"] == pytest.approx(0.0)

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
        assert first["index"] == 0
        assert first["live_score"] == pytest.approx(0.93)
        assert "spoof_score" not in first

    def test_antispoof_error_is_section_error(self) -> None:
        engines = _stub_engines(antispoof=ModelError("weights not loaded"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="antispoof,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["antispoof"]["error"]["message"] == "weights not loaded"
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
        assert first["index"] == 0
        assert first["age"] == "30-39"
        assert first["sex"] == "M"
        assert set(first) == {
            "index",
            "bbox",
            "confidence",
            "age",
            "sex",
            "age_confidence",
            "gender_confidence",
        }

    def test_attributes_error_is_section_error(self) -> None:
        engines = _stub_engines(attributes=ModelError("weights not loaded"))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="attributes,face")
            body = _poll_done(client, response.json()["job_id"])
            assert body["attributes"]["error"]["message"] == "weights not loaded"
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
