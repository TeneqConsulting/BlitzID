"""DocumentCropper — ID document localization, perspective crop, and QC.

A fast classical pass locates the largest high-contrast convex
quadrilateral via Canny edges + contour approximation. When that pass
finds no plausible quad, or a quad with an implausible aspect ratio,
the DocAligner FastViT-T8 ONNX model is used as a fallback, enabled by
default. :func:`cv2.warpPerspective` lifts the chosen quad into an
axis-aligned canonical crop at the quad's own aspect ratio (no forced
ID-1 size). The crop is quality-checked; thresholds are module
constants.

Quality checks, each ``"pass"`` / ``"warn"`` / ``"fail"`` / ``"n/a"``:

- ``document_found`` — a plausible quad (convex, at least
  :data:`MIN_DOCUMENT_AREA_FRACTION` of the image area, its boundary
  supported by image edges) was found.
- ``aspect_ratio`` — crop w/h near ID-1 or ID-3 in either orientation.
  Portrait uses a tighter pass/warn band (5%/8%) so stacked front/back
  composites are not accepted as a single card; landscape uses 15%/35%
  (:data:`ASPECT_PASS_TOLERANCE` / :data:`PORTRAIT_ASPECT_PASS_TOLERANCE` /
  :data:`PORTRAIT_ASPECT_WARN_TOLERANCE` / :data:`ASPECT_WARN_TOLERANCE`).
- ``resolution`` — short side in pixels: >= 600 pass, >= 400 warn,
  below fail.
- ``sharpness`` — Laplacian variance of the crop: >=
  :data:`SHARPNESS_PASS_VAR` pass, >= :data:`SHARPNESS_WARN_VAR` warn,
  below fail.
- ``brightness`` — mean intensity in ``[60, 200]`` pass, in the warn
  margins around it warn, outside fail.
- ``face_present`` — side-aware (see :class:`DocumentCropper`); never
  fails a document.

The face detector type is imported only for type checking, so the
reading domain gains no runtime dependency on the face domain. The
optional ``detector_lock`` constructor argument serializes the
detection call when the detector is shared across threads. The
DocAligner fallback is loaded lazily on the first hard crop and can be
disabled with ``deep_fallback=False``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal, Protocol

import cv2
import numpy as np

from blitzid._image import ImageInput, load_image
from blitzid._models import default_model_dir
from blitzid.exceptions import BlitzIDError, ModelError
from blitzid.reading._docaligner import (
    DOCALIGNER_MODEL_FILENAME,
    CornerPoints,
    DocAlignerCornerDetector,
)

if TYPE_CHECKING:
    from blitzid.face.detector import FaceDetectorDNN

__all__ = ["DocumentCropper", "QualityReport"]

CheckResult = Literal["pass", "warn", "fail", "n/a"]


class _CornerDetector(Protocol):
    """Minimal interface for a document corner detector."""

    def detect(self, img: np.ndarray) -> CornerPoints | None:
        """Return four corner points, or None when a quad is not found."""
        ...


ID1_ASPECT_RATIO = 1.585
ID3_ASPECT_RATIO = 125 / 88
ASPECT_PASS_TOLERANCE = 0.15
PORTRAIT_ASPECT_PASS_TOLERANCE = 0.05
PORTRAIT_ASPECT_WARN_TOLERANCE = 0.08
ASPECT_WARN_TOLERANCE = 0.35
MIN_CROP_EVIDENCE_STD = 5.0
RESOLUTION_PASS_PX = 600
RESOLUTION_WARN_PX = 400
SHARPNESS_PASS_VAR = 120.0
SHARPNESS_WARN_VAR = 25.0
BRIGHTNESS_MIN = 60.0
BRIGHTNESS_MAX = 200.0
BRIGHTNESS_WARN_MARGIN = 20.0
MIN_DOCUMENT_AREA_FRACTION = 0.08
EDGE_SUPPORT_MIN_FRACTION = 0.5
EDGE_SUPPORT_MAX_DIST_FRACTION = 0.02
EDGE_SUPPORT_MIN_DIST_PX = 2.0
EDGE_SUPPORT_SAMPLES = 32
DETECTION_MAX_SIDE = 1600
MAX_CONTOUR_CANDIDATES = 20_000

_SIDES = frozenset({"front", "back", "unknown"})
_APPROX_EPSILONS = (0.02, 0.04, 0.08)


@dataclass(frozen=True)
class QualityReport:
    """Quality-control verdict for one document crop attempt.

    Attributes:
        quad: Detected document corners ``(x, y)`` clockwise from
            top-left, or None when no document was found.
        width: Warped crop width in pixels (0 when no document).
        height: Warped crop height in pixels (0 when no document).
        side: Reported document side (``"front"``, ``"back"``, or
            ``"unknown"``).
        face_found: Whether a face was detected on the crop. None when
            no detector is available or detection was not run (back
            side).
        checks: Quality checks, each ``"pass"``, ``"warn"``, ``"fail"``,
            or ``"n/a"``.
        verdict: ``"pass"`` (no fail), ``"warn"`` (warns, no fail), or
            ``"reject"`` (any fail).
        metrics: Raw measured values behind the numeric checks.
    """

    quad: tuple[tuple[int, int], ...] | None
    width: int
    height: int
    side: str
    face_found: bool | None
    checks: dict[str, CheckResult]
    verdict: str
    metrics: dict[str, float] = field(default_factory=dict)


def _order_corners(points: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Order every convex quad corner clockwise from top-left."""
    pts = points.reshape(4, 2).astype(np.float64)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cyclic = pts[np.argsort(angles)]
    start = min(
        range(4),
        key=lambda index: (
            float(cyclic[index].sum()),
            float(cyclic[index][1]),
            float(cyclic[index][0]),
        ),
    )
    ordered = np.roll(cyclic, -start, axis=0)
    return tuple((round(x), round(y)) for x, y in ordered)


def _approx_quad(contour: np.ndarray) -> tuple[tuple[int, int], ...] | None:
    """Approximate a contour as a convex quad, or None."""
    perimeter = cv2.arcLength(contour, True)
    for epsilon in _APPROX_EPSILONS:
        approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return _order_corners(approx)
    return None


def _quad_area(quad: tuple[tuple[int, int], ...]) -> float:
    """Shoelace area of a quad."""
    pts = np.asarray(quad, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2.0


def _edge_support(dist: np.ndarray, quad: tuple[tuple[int, int], ...]) -> bool:
    """Whether the quad boundary lies on image edges (edge support).

    *dist* maps every pixel to its distance from the nearest edge.
    Points sampled along the four quad sides count as supported when
    they lie within :data:`EDGE_SUPPORT_MAX_DIST_FRACTION` of the
    quad's average side length (at least
    :data:`EDGE_SUPPORT_MIN_DIST_PX`) from an edge; at least
    :data:`EDGE_SUPPORT_MIN_FRACTION` of the samples must be. A hull
    approximated from a sprawling shape (e.g. a diamond over a plus,
    whose sides cut across empty space) fails this; a photo's slightly
    bowed card outline passes.
    """
    perimeter = sum(
        np.hypot(
            quad[index][0] - quad[(index + 1) % 4][0],
            quad[index][1] - quad[(index + 1) % 4][1],
        )
        for index in range(4)
    )
    tolerance = max(
        EDGE_SUPPORT_MIN_DIST_PX, EDGE_SUPPORT_MAX_DIST_FRACTION * perimeter / 4
    )
    height, width = dist.shape[:2]
    hits = 0
    for index in range(4):
        x1, y1 = quad[index]
        x2, y2 = quad[(index + 1) % 4]
        for sample in range(EDGE_SUPPORT_SAMPLES):
            x = round(x1 + (x2 - x1) * sample / (EDGE_SUPPORT_SAMPLES - 1))
            y = round(y1 + (y2 - y1) * sample / (EDGE_SUPPORT_SAMPLES - 1))
            if 0 <= x < width and 0 <= y < height and dist[y, x] <= tolerance:
                hits += 1
    return hits >= EDGE_SUPPORT_MIN_FRACTION * EDGE_SUPPORT_SAMPLES * 4


def _bounded_work_copy(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Return *img* downscaled to ``DETECTION_MAX_SIDE`` and the factor.

    Detection-side OpenCV passes (Canny, distance transform,
    contrast) then allocate at the bounded size instead of the 40 MP
    input size. The factor is 1.0 when no downscale is needed.
    """
    height, width = img.shape[:2]
    scale = min(1.0, DETECTION_MAX_SIDE / float(max(height, width)))
    if scale >= 1.0:
        return img, 1.0
    work = cv2.resize(
        img,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return work, scale


def _detect_document_quad(img: np.ndarray) -> tuple[tuple[int, int], ...] | None:
    """Find the largest plausible document quad, or None.

    Detection runs on a bounded copy (``DETECTION_MAX_SIDE``) so Canny
    and the float32 distance transform cannot allocate at the full
    40 MP input size. Contours above ``MAX_CONTOUR_CANDIDATES`` fail
    closed instead of turning a noisy image into minutes of Python
    contour work.

    Plausible: convex, covering at least
    :data:`MIN_DOCUMENT_AREA_FRACTION` of the image area, and with
    edge support along its boundary.
    """
    height, width = img.shape[:2]
    work, scale = _bounded_work_copy(img)
    work_h, work_w = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > MAX_CONTOUR_CANDIDATES:
        return None

    min_area = MIN_DOCUMENT_AREA_FRACTION * float(work_h * work_w)
    best: tuple[tuple[int, int], ...] | None = None
    best_area = min_area
    for contour in contours:
        _, _, box_w, box_h = cv2.boundingRect(contour)
        # A quad's corners are contour points, so its area cannot exceed
        # the contour bounding box; skip polygon approximation when it
        # cannot beat the current best.
        if box_w * box_h < best_area:
            continue
        quad = _approx_quad(contour)
        if quad is None:
            continue
        area = _quad_area(quad)
        if area >= best_area and _edge_support(dist, quad):
            best, best_area = quad, area
    if best is None or scale >= 1.0:
        return best
    return tuple(
        (
            max(0, min(round(x / scale), width - 1)),
            max(0, min(round(y / scale), height - 1)),
        )
        for x, y in best
    )


def _quad_dimensions(quad: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    """Return the canonical warp width and height for an ordered quad."""
    tl, tr, br, bl = (np.asarray(point, dtype=np.float64) for point in quad)
    width = max(1, int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = max(1, int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    return width, height


def _warp_quad(img: np.ndarray, quad: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Warp the quad into an axis-aligned crop at its own aspect."""
    width, height = _quad_dimensions(quad)
    src = np.asarray(quad, dtype=np.float32)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, matrix, (width, height))


def _check_aspect_ratio_wh(width: int, height: int) -> CheckResult:
    """Check a crop width/height against the ID-1/ID-3 standards."""
    ratio = width / height
    bases = (ID1_ASPECT_RATIO, ID3_ASPECT_RATIO)
    delta = min(abs(ratio - base) / base for base in bases)
    portrait_delta = min(abs((1.0 / ratio) - base) / base for base in bases)
    if (
        delta <= ASPECT_PASS_TOLERANCE
        or portrait_delta <= PORTRAIT_ASPECT_PASS_TOLERANCE
    ):
        return "pass"
    if (
        delta <= ASPECT_WARN_TOLERANCE
        or portrait_delta <= PORTRAIT_ASPECT_WARN_TOLERANCE
    ):
        return "warn"
    return "fail"


def _check_aspect_ratio(crop: np.ndarray) -> CheckResult:
    """Ratio near ID-1 or ID-3 in either orientation passes."""
    height, width = crop.shape[:2]
    return _check_aspect_ratio_wh(width, height)


def _check_quad_aspect(quad: tuple[tuple[int, int], ...]) -> CheckResult:
    """Aspect check from quad side lengths, without warping the image."""
    width, height = _quad_dimensions(quad)
    return _check_aspect_ratio_wh(width, height)


def _has_document_evidence(img: np.ndarray) -> bool:
    """Cheap contrast gate before loading the DocAligner fallback."""
    work, _scale = _bounded_work_copy(img)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    return float(gray.std()) >= MIN_CROP_EVIDENCE_STD


def _check_resolution(crop: np.ndarray) -> CheckResult:
    """Short side in pixels: >= 600 pass, >= 400 warn, below fail."""
    short_side = min(crop.shape[:2])
    if short_side >= RESOLUTION_PASS_PX:
        return "pass"
    if short_side >= RESOLUTION_WARN_PX:
        return "warn"
    return "fail"


def _check_sharpness(gray: np.ndarray) -> CheckResult:
    """Laplacian variance of the crop: high passes, low fails."""
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if variance >= SHARPNESS_PASS_VAR:
        return "pass"
    if variance >= SHARPNESS_WARN_VAR:
        return "warn"
    return "fail"


def _check_brightness(gray: np.ndarray) -> CheckResult:
    """Mean intensity in bounds passes; the margins warn; outside fails."""
    mean = float(gray.mean())
    if BRIGHTNESS_MIN <= mean <= BRIGHTNESS_MAX:
        return "pass"
    if (
        BRIGHTNESS_MIN - BRIGHTNESS_WARN_MARGIN
        <= mean
        <= BRIGHTNESS_MAX + BRIGHTNESS_WARN_MARGIN
    ):
        return "warn"
    return "fail"


def _check_face_present(
    crop: np.ndarray,
    side: str,
    detector: FaceDetectorDNN | None,
    detector_lock: Lock | None,
) -> tuple[bool | None, CheckResult]:
    """Side-aware face check; never fails a document.

    front: face -> pass, no face -> warn. back: n/a (not expected —
    TD1 MRZ lives on the back; detection is not run). unknown: n/a with
    face_found reported as information only. No detector: n/a and
    face_found None. *detector_lock*, when given, serializes the
    detection call against other users of the same shared detector.
    """
    if detector is None or side == "back":
        return None, "n/a"
    with detector_lock if detector_lock is not None else nullcontext():
        found = bool(detector.detect_face_landmarks(crop))
    if side == "front":
        return found, "pass" if found else "warn"
    return found, "n/a"


def _verdict(checks: dict[str, CheckResult]) -> str:
    """Any fail rejects; otherwise any warn warns; else pass."""
    if "fail" in checks.values():
        return "reject"
    if "warn" in checks.values():
        return "warn"
    return "pass"


def _no_document_report(side: str) -> QualityReport:
    """Report for an image with no plausible document quad."""
    return QualityReport(
        quad=None,
        width=0,
        height=0,
        side=side,
        face_found=None,
        checks={
            "document_found": "fail",
            "aspect_ratio": "n/a",
            "resolution": "n/a",
            "sharpness": "n/a",
            "brightness": "n/a",
            "face_present": "n/a",
        },
        verdict="reject",
    )


class DocumentCropper:
    """Locates an ID document, warps it flat, and quality-checks the crop.

    Args:
        detector: Optional :class:`~blitzid.FaceDetectorDNN` used for the
            side-aware ``face_present`` check. Without it the check
            reports ``"n/a"`` and ``face_found`` is None; detection
            runs on the warped crop (the canonical frame clients save).
        detector_lock: Optional lock serializing the face-detection
            call against other threads sharing the same *detector*
            instance (the API injects its per-engine lock here).
        log_level: Logging level for the cropper's logger.
        deep_fallback: Whether to use the DocAligner FastViT-T8 model when
            the classical pass finds no plausible quad (default True).
            Set False for classical-only behavior.
        model_dir: Where the DocAligner weights live. Defaults to the
            shared models directory.
        allow_downloads: Whether missing DocAligner weights may be
            downloaded.
        deep_detector: Optional corner detector injected for tests or a
            custom model. Used only when *deep_fallback* is True.

    The cropper is safe for concurrent :meth:`crop` and
    :meth:`crop_classical` calls: the face detector is serialized by
    *detector_lock* when supplied, and the DocAligner detector is created
    once under an internal lock.
    """

    def __init__(
        self,
        detector: FaceDetectorDNN | None = None,
        detector_lock: Lock | None = None,
        log_level: int = logging.WARNING,
        deep_fallback: bool = True,
        model_dir: Path | None = None,
        allow_downloads: bool = True,
        deep_detector: _CornerDetector | None = None,
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)
        self._detector = detector
        self._detector_lock = detector_lock
        self._deep_fallback = deep_fallback
        self._deep_detector = deep_detector
        self._deep_lock = Lock()
        self._model_dir = model_dir
        self._allow_downloads = allow_downloads
        self._log_level = log_level

    def crop(
        self, image_input: ImageInput, side: str = "unknown"
    ) -> tuple[np.ndarray | None, QualityReport]:
        """Detect the document, warp it flat, and run quality checks.

        Args:
            image_input: Path, NumPy array (BGR), or PIL Image.
            side: Document side — ``"front"``, ``"back"``, or
                ``"unknown"`` (default); drives the side-aware
                ``face_present`` check.

        Returns:
            ``(crop, report)`` — the perspective-corrected BGR crop
            (None when no document was found) and its
            :class:`QualityReport`.

        Raises:
            ImageError: If the image cannot be loaded or is invalid.
            BlitzIDError: If *side* is not a known side.
            ModelError: If the DocAligner fallback is enabled and its
                weights are missing, cannot be loaded, or inference
                fails.
        """
        return self._crop_with(image_input, side, self._locate_document)

    def crop_classical(
        self, image_input: ImageInput, side: str = "unknown"
    ) -> tuple[np.ndarray | None, QualityReport]:
        """Detect and warp the document using only the classical fast pass.

        Unlike :meth:`crop`, never invokes the DocAligner fallback, so
        no model weights are loaded or used. Callers that apply their
        own quality gate get the same ``(crop, report)`` contract.

        Args:
            image_input: Path, NumPy array (BGR), or PIL Image.
            side: Document side — ``"front"``, ``"back"``, or
                ``"unknown"`` (default).

        Returns:
            ``(crop, report)`` — the perspective-corrected BGR crop
            (None when no plausible quad was found) and its
            :class:`QualityReport`.

        Raises:
            ImageError: If the image cannot be loaded or is invalid.
            BlitzIDError: If *side* is not a known side.
        """
        return self._crop_with(image_input, side, self._locate_classical)

    def _crop_with(
        self,
        image_input: ImageInput,
        side: str,
        locate: Callable[
            [np.ndarray],
            tuple[tuple[tuple[int, int], ...] | None, np.ndarray | None],
        ],
    ) -> tuple[np.ndarray | None, QualityReport]:
        """Load, locate via *locate*, and quality-check one document crop."""
        if side not in _SIDES:
            raise BlitzIDError(f"side must be one of {sorted(_SIDES)}, got {side!r}")
        img = load_image(image_input, self.logger)
        quad, crop = locate(img)
        if quad is None or crop is None:
            self.logger.info("No document quad found")
            return None, _no_document_report(side)
        report = self._quality_report(crop, quad, side)
        self.logger.info(
            "Document cropped: %dx%d, verdict %s",
            report.width,
            report.height,
            report.verdict,
        )
        return crop, report

    @property
    def deep_available(self) -> bool:
        """Whether the DocAligner fallback is ready without loading it."""
        if not self._deep_fallback or self._deep_detector is not None:
            return True
        model_dir = self._model_dir or default_model_dir(create=False)
        return (model_dir / DOCALIGNER_MODEL_FILENAME).exists()

    def _locate_classical(
        self, img: np.ndarray
    ) -> tuple[tuple[tuple[int, int], ...] | None, np.ndarray | None]:
        """Find a plausible document quad with the classical pass only."""
        quad = _detect_document_quad(img)
        if quad is not None and _check_quad_aspect(quad) != "fail":
            return quad, _warp_quad(img, quad)
        return None, None

    def _locate_document(
        self, img: np.ndarray
    ) -> tuple[tuple[tuple[int, int], ...] | None, np.ndarray | None]:
        """Find a plausible document quad, using DocAligner when needed."""
        quad, crop = self._locate_classical(img)
        if quad is not None and crop is not None:
            return quad, crop
        if self._deep_fallback and _has_document_evidence(img):
            deep = self._deep_quad(img)
            if deep is not None:
                self.logger.info("Document quad found by DocAligner")
                return deep
        # A classical quad that failed the aspect gate is not a document;
        # return nothing rather than a crop already known to be implausible.
        return None, None

    def _deep_quad(
        self, img: np.ndarray
    ) -> tuple[tuple[tuple[int, int], ...], np.ndarray] | None:
        """Run DocAligner and return a plausible ordered quad and crop.

        Fractional model corners are rounded into the integral
        :attr:`QualityReport.quad` contract before gates and warping.
        """
        points = self._get_deep_detector().detect(img)
        if points is None:
            return None
        points_array = np.asarray(points, dtype=np.float64)
        if points_array.shape != (4, 2):
            return None
        if not np.all(np.isfinite(points_array)):
            raise ModelError("DocAligner returned non-finite corner points")
        ordered = _order_corners(points_array)
        if len(set(ordered)) != 4:
            return None
        contour = np.asarray(ordered, dtype=np.int32).reshape(-1, 1, 2)
        if not cv2.isContourConvex(contour):
            return None
        image_area = float(img.shape[0] * img.shape[1])
        if _quad_area(ordered) < MIN_DOCUMENT_AREA_FRACTION * image_area:
            return None
        if _check_quad_aspect(ordered) == "fail":
            return None
        try:
            crop = _warp_quad(img, ordered)
        except cv2.error as exc:
            self.logger.warning(
                "DocAligner quad could not be warped (%s)", type(exc).__name__
            )
            return None
        return ordered, crop

    def _get_deep_detector(self) -> _CornerDetector:
        """Return the injected or lazily created DocAligner detector."""
        if self._deep_detector is not None:
            return self._deep_detector
        with self._deep_lock:
            if self._deep_detector is None:
                self._deep_detector = DocAlignerCornerDetector(
                    model_dir=self._model_dir,
                    log_level=self._log_level,
                    allow_downloads=self._allow_downloads,
                )
            return self._deep_detector

    def _quality_report(
        self,
        crop: np.ndarray,
        quad: tuple[tuple[int, int], ...],
        side: str,
    ) -> QualityReport:
        """Build the full QualityReport for a warped crop."""
        face_found, face_check = _check_face_present(
            crop, side, self._detector, self._detector_lock
        )
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        height, width = crop.shape[:2]
        checks: dict[str, CheckResult] = {
            "document_found": "pass",
            "aspect_ratio": _check_aspect_ratio(crop),
            "resolution": _check_resolution(crop),
            "sharpness": _check_sharpness(gray),
            "brightness": _check_brightness(gray),
            "face_present": face_check,
        }
        metrics = {
            "aspect_ratio": round(width / height, 4),
            "resolution": float(min(width, height)),
            "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
            "brightness": round(float(gray.mean()), 2),
        }
        return QualityReport(
            quad=quad,
            width=width,
            height=height,
            side=side,
            face_found=face_found,
            checks=checks,
            verdict=_verdict(checks),
            metrics=metrics,
        )
