"""API verify, consistency, branch-pool, and forensics tests."""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from blitzid import (
    BarcodeError,
    ExtractedField,
    FaceVerificationError,
    ModelError,
    MRZError,
    OCRText,
    StructuredOCR,
    VerificationResult,
)

pytest.importorskip("fastapi")

from api_fakes import (
    MemoryJobStore,
    _consistent_barcode,
    _consistent_record,
    _face,
    _ghost_face,
    _image_bytes,
    _ocr_text,
    _RecordingOCRReader,
    _structured_record,
    _stub_engines,
    _StubDetector,
    _StubOCRReader,
    _StubStructuredReader,
    _StubVerifier,
    _tiny_image_bytes,
    _verification,
)
from api_helpers import (
    _API,
    _assert_full_analyze_sections,
    _client,
    _decode_base64_jpeg,
    _env_client,
    _poll_done,
    _submit,
    _without_timing,
)
from fastapi.testclient import TestClient

from blitzid.api._analyze import Engines, _run_sections, run_job
from blitzid.api._runtime import (
    _WARMUP_SHAPES,
    _warm_ocr_engine,
)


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
        assert birth["code_value"] == "1994-01-20"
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
        assert bar["license_number"].get("code_value") is None
        # Shared fields carry all three sides.
        assert bar["date_of_birth"]["code_value"] == "1994-01-20"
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
        assert body["comparisons"] == []
        verdicts = {row["field"]: row["verdict"] for row in body["barcode_comparisons"]}
        assert verdicts["license_number"] == "match"
        assert body["consistent"] is True

    def test_consistency_without_photo_attributes_omits_photo_rows(self) -> None:
        engines = _stub_engines(
            structured=_consistent_record(), barcode=_consistent_barcode()
        )
        engines.attribute_reader = None
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="consistency")
            body = _poll_done(client, response.json()["job_id"])["consistency"]
        assert body["photo_comparisons"] == []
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
        assert body["consistency"]["error"]["message"].startswith("no MRZ found")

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
        assert body["ocr"]["error"]["message"] == "OCR failed"
        assert body["mrz"]["error"]["message"] == "OCR failed"
        assert body["structured"]["error"]["message"] == "OCR failed"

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
            assert body["consistency"]["error"]["message"] == "LLM endpoint unreachable"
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
            assert result[section_type]["error"]["message"] == "face engine broke"
        assert (
            result["structured"]["record"]["fields"]["surname"]["value"] == "MUSTERMANN"
        )

    def test_structured_failure_does_not_affect_face(self) -> None:
        engines = _stub_engines(structured=ModelError("LLM broke"))
        result = run_job(
            _tiny_image_bytes(),
            ["structured", "face", "attributes", "antispoof"],
            engines,
        )
        assert result["state"] == "done"
        assert result["structured"]["error"]["message"] == "LLM broke"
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
        assert "advisory" not in section
        assert (section["width"], section["height"]) == (400, 300)
        assert section["metadata"]["format"] == "PNG"
        assert "flagged" not in section["metadata"]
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
        assert section.get("metadata") is None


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
            assert body["processing_time_ms"] >= 0
            assert "backend" not in body

    def test_verify_reports_face_evidence(self) -> None:
        engines = _stub_engines()
        with _client(store=MemoryJobStore(), engines=engines) as client:
            body = self._verify(client).json()
        assert body["faces"]["image1"]["index"] == 0
        assert body["faces"]["image1"]["bbox"] == [10, 10, 60, 60]
        assert body["faces"]["image1"]["confidence"] == pytest.approx(0.9)
        assert body["faces"]["image1"]["alternatives"] == []
        assert body["faces"]["image2"]["bbox"] == [10, 10, 60, 60]
        assert _decode_base64_jpeg(body["faces"]["image1"]["crop_base64"]).ndim == 3
        assert body["margin"] == pytest.approx(0.97 - 0.363)

    def test_verify_include_crops_false_omits_evidence_crops(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            body = self._verify(client, include_crops="false").json()
        assert body["faces"]["image1"].get("crop_base64") is None
        assert body["faces"]["image1"]["bbox"] == [10, 10, 60, 60]
        assert body["faces"]["image1"]["index"] == 0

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
            assert "No face detected" in response.json()["error"]["message"]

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
            assert body["faces"]["image1"]["bbox"] == [200, 200, 30, 30]
            assert body["faces"]["image1"]["alternatives"][0]["bbox"] == [
                10,
                10,
                60,
                60,
            ]
            alternative = body["faces"]["image1"]["alternatives"][0]
            assert alternative["index"] == 0
            assert alternative["crop_base64"]
        assert engines.verifier.compared[0][0].bbox == (200, 200, 30, 30)

    def test_unpinned_uses_highest_confidence_and_lists_alternatives(self) -> None:
        engines = _stub_engines(faces=[_ghost_face(), _face()])
        big = _image_bytes(np.zeros((300, 300, 3), dtype=np.uint8))
        with _client(store=MemoryJobStore(), engines=engines) as client:
            body = self._verify(client, image_data=big).json()
            assert body["faces"]["image1"]["bbox"] == [10, 10, 60, 60]
            alternative = body["faces"]["image1"]["alternatives"][0]
            assert alternative["bbox"] == [200, 200, 30, 30]
            assert alternative["index"] == 0
            assert alternative["crop_base64"]

    def test_pinned_bbox_without_face_422(self) -> None:
        engines = _stub_engines(faces=[_face()])
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = self._verify(client, face1_bbox="500,500,10,10")
            assert response.status_code == 422
            assert "No face" in response.json()["error"]["message"]

    def test_malformed_bbox_422(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            bad = self._verify(client, face1_bbox="1,2,3")
            assert bad.status_code == 422
            assert bad.json()["error"]["details"] == {"field": "face1_bbox"}
            assert self._verify(client, face2_bbox="a,b,c,d").status_code == 422
            assert self._verify(client, face1_bbox="10,10,0,5").status_code == 422

    def test_verify_similarity_rounding_matches_the_verdict(self) -> None:
        engines = _stub_engines(
            verification=VerificationResult(
                verified=False,
                similarity=0.36296,
                threshold=0.363,
                processing_time=0.01,
                backend="OpenCV DNN (SFace)",
            )
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            body = self._verify(client).json()
        assert body["similarity"] == pytest.approx(0.363)
        assert body["verified"] is True
        assert body["margin"] == pytest.approx(0.0)

    def test_invalid_threshold_422(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            out_of_range = self._verify(client, threshold="2")
            assert out_of_range.status_code == 422
            assert out_of_range.json()["error"]["details"] == {"field": "threshold"}
            not_a_number = self._verify(client, threshold="abc")
            assert not_a_number.status_code == 422
            assert not_a_number.json()["error"]["details"] == {"field": "threshold"}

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
