"""Tests for blitzid.reading.document — quad detection, warp, and QC.

Synthetic-image tests run without models or network (the synthetic
document factory lives in ``conftest.py``). The face_present tests on
the specimen fixture use the real YuNet detector (weights download on
first use, same as tests/test_detector.py).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from blitzid import BlitzIDError, DocumentCropper, Face, FaceDetectorDNN, ModelError
from blitzid.reading.document import _check_aspect_ratio, _order_corners

_FIXTURES = Path(__file__).parent.parent / "images"


class _StubDetector:
    """FaceDetectorDNN stand-in returning a fixed detection result."""

    def __init__(self, faces: list[Any]) -> None:
        self._faces = faces

    def detect_face_landmarks(self, image_input: Any) -> list[Any]:
        return self._faces


class _StubCornerDetector:
    """DocAligner stand-in returning fixed corner points."""

    def __init__(self, points: list[tuple[float, float]] | None) -> None:
        self._points = points
        self.calls = 0

    def detect(self, img: np.ndarray) -> tuple[tuple[float, float], ...] | None:
        self.calls += 1
        return tuple(self._points) if self._points is not None else None


def _face() -> Face:
    return Face(bbox=(100, 100, 80, 80), confidence=0.9)


class TestQuadDetection:
    def test_symmetric_quad_keeps_all_four_corners(self) -> None:
        points = np.array([[50, 10], [90, 50], [50, 90], [10, 50]])
        ordered = _order_corners(points)
        assert ordered == ((50, 10), (90, 50), (50, 90), (10, 50))
        assert len(set(ordered)) == 4

    def test_document_found_with_matching_aspect(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        crop, report = DocumentCropper().crop(synthetic_document())
        assert report.checks["document_found"] == "pass"
        assert report.quad is not None and len(report.quad) == 4
        assert crop is not None
        assert report.width / report.height == pytest.approx(983 / 620, rel=0.02)
        assert report.verdict == "pass"

    def test_uniform_noise_rejected(self) -> None:
        noise = (
            np.random.default_rng(1)
            # same canvas size as the synthetic-document factory
            .integers(0, 255, (820, 1240, 3))
            .astype(np.uint8)
        )
        crop, report = DocumentCropper(deep_fallback=False).crop(noise)
        assert crop is None
        assert report.quad is None
        assert report.checks["document_found"] == "fail"
        assert report.verdict == "reject"

    def test_hull_over_plus_shape_rejected(self) -> None:
        """A diamond hull over a plus sign has unsupported chords.

        The quad approximated from the plus spans the arm tips, but
        its sides cut across empty background — no edge support.
        """
        img = np.full((820, 1240, 3), 235, dtype=np.uint8)
        cv2.rectangle(img, (520, 60), (720, 760), (20, 20, 20), -1)
        cv2.rectangle(img, (120, 310), (1120, 510), (20, 20, 20), -1)
        crop, report = DocumentCropper(deep_fallback=False).crop(img)
        assert crop is None
        assert report.quad is None
        assert report.checks["document_found"] == "fail"
        assert report.verdict == "reject"

    @pytest.mark.parametrize("rotation", [8.0, -8.0])
    def test_rotation_recovered_by_warp(
        self, synthetic_document: Callable[..., np.ndarray], rotation: float
    ) -> None:
        crop, report = DocumentCropper().crop(synthetic_document(rotation=rotation))
        assert report.checks["document_found"] == "pass"
        assert crop is not None
        assert report.width / report.height == pytest.approx(983 / 620, rel=0.02)

    def test_perspective_skew_recovered_by_warp(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        crop, report = DocumentCropper().crop(synthetic_document(skew=0.15))
        assert report.checks["document_found"] == "pass"
        assert crop is not None
        assert report.width / report.height == pytest.approx(983 / 620, rel=0.02)


class TestDeepCropFallback:
    def test_classical_failure_uses_deep_quad(self) -> None:
        noise = (
            np.random.default_rng(2).integers(0, 255, (820, 1240, 3)).astype(np.uint8)
        )
        detector = _StubCornerDetector([(100, 100), (800, 100), (800, 541), (100, 541)])
        crop, report = DocumentCropper(deep_detector=detector).crop(noise)
        assert detector.calls == 1
        assert crop is not None
        assert report.checks["document_found"] == "pass"
        assert report.quad is not None and len(report.quad) == 4
        assert report.width / report.height == pytest.approx(700 / 441, rel=0.02)

    def test_classical_aspect_failure_uses_deep_quad(self) -> None:
        img = np.full((820, 1240, 3), 235, dtype=np.uint8)
        cv2.rectangle(img, (120, 360), (1120, 460), (20, 20, 20), -1)
        detector = _StubCornerDetector([(100, 100), (800, 100), (800, 541), (100, 541)])
        crop, report = DocumentCropper(deep_detector=detector).crop(img)
        assert detector.calls == 1
        assert crop is not None
        assert report.checks["document_found"] == "pass"

    def test_uniform_image_skips_deep_model(self) -> None:
        detector = _StubCornerDetector([(100, 100), (800, 100), (800, 541), (100, 541)])
        crop, report = DocumentCropper(deep_detector=detector).crop(
            np.full((820, 1240, 3), 128, dtype=np.uint8)
        )
        assert detector.calls == 0
        assert crop is None
        assert report.checks["document_found"] == "fail"

    def test_deep_incomplete_quad_is_rejected(self) -> None:
        noise = (
            np.random.default_rng(3).integers(0, 255, (820, 1240, 3)).astype(np.uint8)
        )
        detector = _StubCornerDetector([(100, 100), (800, 100), (800, 541)])
        crop, report = DocumentCropper(deep_detector=detector).crop(noise)
        assert crop is None
        assert report.quad is None
        assert report.checks["document_found"] == "fail"

    def test_deep_duplicate_corners_are_rejected(self) -> None:
        noise = (
            np.random.default_rng(6).integers(0, 255, (820, 1240, 3)).astype(np.uint8)
        )
        detector = _StubCornerDetector([(100, 100), (800, 100), (800, 100), (100, 541)])
        crop, report = DocumentCropper(deep_detector=detector).crop(noise)
        assert crop is None
        assert report.quad is None
        assert report.checks["document_found"] == "fail"

    def test_deep_concave_quad_is_rejected(self) -> None:
        noise = (
            np.random.default_rng(7).integers(0, 255, (820, 1240, 3)).astype(np.uint8)
        )
        detector = _StubCornerDetector([(100, 100), (200, 200), (800, 100), (100, 700)])
        crop, report = DocumentCropper(deep_detector=detector).crop(noise)
        assert crop is None
        assert report.quad is None
        assert report.checks["document_found"] == "fail"

    def test_deep_sub_area_quad_is_rejected(self) -> None:
        noise = (
            np.random.default_rng(8).integers(0, 255, (820, 1240, 3)).astype(np.uint8)
        )
        detector = _StubCornerDetector([(100, 100), (200, 100), (200, 200), (100, 200)])
        crop, report = DocumentCropper(deep_detector=detector).crop(noise)
        assert crop is None
        assert report.quad is None
        assert report.checks["document_found"] == "fail"

    def test_deep_implausible_aspect_is_rejected(self) -> None:
        noise = (
            np.random.default_rng(4).integers(0, 255, (820, 1240, 3)).astype(np.uint8)
        )
        detector = _StubCornerDetector([(100, 100), (400, 100), (400, 700), (100, 700)])
        crop, report = DocumentCropper(deep_detector=detector).crop(noise)
        assert crop is None
        assert report.quad is None
        assert report.checks["document_found"] == "fail"

    def test_deep_is_not_called_when_classical_succeeds(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        detector = _StubCornerDetector([(100, 100), (800, 100), (800, 541), (100, 541)])
        crop, report = DocumentCropper(deep_detector=detector).crop(
            synthetic_document()
        )
        assert detector.calls == 0
        assert crop is not None
        assert report.checks["document_found"] == "pass"

    def test_deep_available_reflects_weights(self, tmp_path: Path) -> None:
        assert (
            DocumentCropper(model_dir=tmp_path, allow_downloads=False).deep_available
            is False
        )
        assert DocumentCropper(deep_fallback=False).deep_available is True
        assert DocumentCropper(deep_detector=_StubCornerDetector(None)).deep_available

    def test_missing_deep_weights_raise_model_error(self, tmp_path: Path) -> None:
        noise = (
            np.random.default_rng(5).integers(0, 255, (820, 1240, 3)).astype(np.uint8)
        )
        cropper = DocumentCropper(
            model_dir=tmp_path,
            allow_downloads=False,
        )
        with pytest.raises(ModelError, match="Missing model file"):
            cropper.crop(noise)


class TestClassicalOnlyCrop:
    def test_matches_crop_when_deep_fallback_disabled(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        img = synthetic_document()
        classical_crop, classical_report = DocumentCropper(
            deep_fallback=False
        ).crop_classical(img)
        crop, report = DocumentCropper(deep_fallback=False).crop(img)
        assert classical_crop is not None
        assert report.verdict == "pass"
        assert np.array_equal(classical_crop, crop)
        assert classical_report == report

    def test_never_invokes_deep_detector(self) -> None:
        noise = (
            np.random.default_rng(9).integers(0, 255, (820, 1240, 3)).astype(np.uint8)
        )
        detector = _StubCornerDetector([(100, 100), (800, 100), (800, 541), (100, 541)])
        crop, report = DocumentCropper(deep_detector=detector).crop_classical(noise)
        assert detector.calls == 0
        assert crop is None
        assert report.quad is None
        assert report.verdict == "reject"

    def test_reports_failing_quality_without_discarding_crop(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        crop, report = DocumentCropper(deep_fallback=False).crop_classical(
            synthetic_document(width=520, height=330)
        )
        assert crop is not None
        assert report.checks["resolution"] == "fail"
        assert report.verdict == "reject"

    def test_invalid_side_raises(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        with pytest.raises(BlitzIDError, match="side"):
            DocumentCropper().crop_classical(synthetic_document(), side="left")


class TestQualityChecks:
    def test_id3_aspect_ratio_uses_standard_dimensions(self) -> None:
        crop = np.zeros((1000, 1200, 3), dtype=np.uint8)
        assert _check_aspect_ratio(crop) == "warn"

    @pytest.mark.parametrize(("width", "height"), [(630, 1000), (704, 1000)])
    def test_portrait_id_aspect_passes(self, width: int, height: int) -> None:
        crop = np.zeros((height, width, 3), dtype=np.uint8)
        assert _check_aspect_ratio(crop) == "pass"

    def test_portrait_aspect_warns_near_the_pass_band(self) -> None:
        crop = np.zeros((1000, 750, 3), dtype=np.uint8)
        assert _check_aspect_ratio(crop) == "warn"

    def test_spaced_composite_aspect_fails(self) -> None:
        crop = np.zeros((1000, 782, 3), dtype=np.uint8)
        assert _check_aspect_ratio(crop) == "fail"

    def test_stacked_card_composite_aspect_fails(self) -> None:
        crop = np.zeros((1000, 800, 3), dtype=np.uint8)
        assert _check_aspect_ratio(crop) == "fail"

    def test_sharpness_and_brightness_share_grayscale_after_face_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        detector = _StubDetector([])

        def detect(img: np.ndarray) -> list[Face]:
            img[:] = 15
            return []

        monkeypatch.setattr(detector, "detect_face_landmarks", detect)
        conversions: list[int] = []
        convert = cv2.cvtColor

        def to_gray(img: np.ndarray, code: int) -> np.ndarray:
            assert img[0, 0, 0] == 15
            conversions.append(code)
            return convert(img, code)

        monkeypatch.setattr(cv2, "cvtColor", to_gray)
        cropper = DocumentCropper(detector=detector)  # type: ignore[arg-type]
        crop = np.full((600, 960, 3), 110, dtype=np.uint8)
        report = cropper._quality_report(
            crop, ((0, 0), (959, 0), (959, 599), (0, 599)), "front"
        )
        assert conversions == [cv2.COLOR_BGR2GRAY]
        assert report.checks["brightness"] == "fail"

    def test_small_document_fails_resolution(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        _crop, report = DocumentCropper().crop(
            synthetic_document(width=520, height=330)
        )
        assert report.checks["document_found"] == "pass"
        assert report.checks["resolution"] == "fail"
        assert report.verdict == "reject"

    def test_dark_document_fails_brightness(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        _crop, report = DocumentCropper().crop(synthetic_document(mean=15.0))
        assert report.checks["brightness"] == "fail"
        assert report.verdict == "reject"

    def test_blurred_document_flags_sharpness(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        _crop, report = DocumentCropper().crop(synthetic_document(blur=3.0))
        assert report.checks["sharpness"] in {"warn", "fail"}


class TestSideSemantics:
    def test_front_with_face_passes(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        cropper = DocumentCropper(detector=_StubDetector([_face()]))  # type: ignore[arg-type]
        _crop, report = cropper.crop(synthetic_document(), side="front")
        assert report.checks["face_present"] == "pass"
        assert report.face_found is True
        assert report.verdict == "pass"

    def test_front_without_face_warns_not_rejects(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        cropper = DocumentCropper(detector=_StubDetector([]))  # type: ignore[arg-type]
        _crop, report = cropper.crop(synthetic_document(), side="front")
        assert report.checks["face_present"] == "warn"
        assert report.face_found is False
        assert report.verdict == "warn"

    def test_back_face_not_expected(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        cropper = DocumentCropper(detector=_StubDetector([]))  # type: ignore[arg-type]
        _crop, report = cropper.crop(synthetic_document(), side="back")
        assert report.checks["face_present"] == "n/a"
        assert report.face_found is None
        assert report.verdict == "pass"

    def test_unknown_reports_face_found_as_information(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        cropper = DocumentCropper(detector=_StubDetector([_face()]))  # type: ignore[arg-type]
        _crop, report = cropper.crop(synthetic_document(), side="unknown")
        assert report.checks["face_present"] == "n/a"
        assert report.face_found is True

    def test_no_detector_reports_na(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        _crop, report = DocumentCropper().crop(synthetic_document(), side="front")
        assert report.checks["face_present"] == "n/a"
        assert report.face_found is None

    def test_invalid_side_raises(
        self, synthetic_document: Callable[..., np.ndarray]
    ) -> None:
        with pytest.raises(BlitzIDError, match="side"):
            DocumentCropper().crop(synthetic_document(), side="left")


@pytest.fixture(scope="module")
def detector() -> FaceDetectorDNN:
    return FaceDetectorDNN(enable_cache=False, log_level=30)


class TestSpecimenFixture:
    def test_face_present_passes_on_specimen(self, detector: FaceDetectorDNN) -> None:
        image = cv2.imread(str(_FIXTURES / "nl_td1_id_specimen.jpg"))
        crop, report = DocumentCropper(detector=detector).crop(image, side="front")
        assert crop is not None
        assert report.checks["face_present"] == "pass"
        assert report.face_found is True

    def test_face_maps_back_inside_quad(self, detector: FaceDetectorDNN) -> None:
        image = cv2.imread(str(_FIXTURES / "nl_td1_id_specimen.jpg"))
        crop, report = DocumentCropper(detector=detector).crop(image, side="front")
        assert crop is not None and report.quad is not None
        face = detector.detect_face_landmarks(crop)[0]
        fx, fy = face.bbox[0] + face.bbox[2] / 2, face.bbox[1] + face.bbox[3] / 2
        w, h = report.width - 1, report.height - 1
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(
            src, np.array(report.quad, dtype=np.float32)
        )
        point = matrix @ np.array([fx, fy, 1.0])
        px, py = point[0] / point[2], point[1] / point[2]
        quad = np.array(report.quad, dtype=np.float32)
        assert cv2.pointPolygonTest(quad, (float(px), float(py)), False) >= 0

    def test_nys_license_cropped_by_deep_fallback(self) -> None:
        image = cv2.imread(str(_FIXTURES / "nys_driver_license_sample.webp"))
        crop, report = DocumentCropper().crop(image)
        assert crop is not None
        assert report.quad is not None and len(report.quad) == 4
        assert report.checks["document_found"] == "pass"


class TestFailClosedGates:
    def test_aspect_failing_quad_without_deep_fallback_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wide = ((100, 100), (500, 100), (500, 200), (100, 200))
        monkeypatch.setattr(
            "blitzid.reading.document._detect_document_quad",
            lambda _img: wide,
        )
        img = np.zeros((600, 600, 3), dtype=np.uint8)
        crop, report = DocumentCropper(deep_fallback=False, log_level=50).crop(
            img, "back"
        )
        assert crop is None
        assert report.verdict == "reject"

    def test_non_finite_deep_corners_raise_model_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        detector = _StubCornerDetector(
            [(np.nan, 10.0), (100.0, 10.0), (100.0, 100.0), (10.0, 100.0)]
        )
        monkeypatch.setattr(
            "blitzid.reading.document._has_document_evidence", lambda _img: True
        )
        img = np.full((600, 800, 3), 128, dtype=np.uint8)
        with pytest.raises(ModelError, match="non-finite"):
            DocumentCropper(deep_detector=detector, log_level=50).crop(img, "back")


def test_float32_image_is_normalized_before_document_ops() -> None:
    img = np.full((820, 1240, 3), 128.0, dtype=np.float32)
    crop, report = DocumentCropper(deep_fallback=False, log_level=50).crop(img, "back")
    assert crop is None
    assert report.verdict == "reject"
