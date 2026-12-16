"""FaceDetectorDNN — the YuNet-based face detector.

Runs the OpenCV Zoo YuNet ONNX model through OpenCV's CPU DNN backend,
with an optional LRU result cache, multi-scale detection, NMS + size
filtering, crop extraction, batch processing, and bbox visualization.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from blitzid._image import ImageInput, crop_with_padding, load_image
from blitzid._models import ModelManager, default_model_dir
from blitzid.exceptions import BlitzIDError, ModelError
from blitzid.face._face import (
    DetectionMetrics,
    Face,
    LRUCache,
    as_tuple,
    compute_hash,
    draw_detections,
)
from blitzid.face._yunet import (
    YUNET_MODEL_FILENAME,
    YUNET_MODEL_SHA256,
    YUNET_MODEL_URL,
    create_detector,
    letterbox_image,
    map_yunet_faces,
)

__all__ = ["DetectionMetrics", "Face", "FaceDetectorDNN"]


def _calculate_iou(
    box1: tuple[int, int, int, int],
    box2: tuple[int, int, int, int],
) -> float:
    """Intersection over Union between two (x, y, w, h) boxes."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection = (x_right - x_left) * (y_bottom - y_top)
    union = w1 * h1 + w2 * h2 - intersection
    return intersection / union if union > 0 else 0.0


def _apply_nms(
    faces: list[Face],
    threshold: float,
) -> list[Face]:
    """Non-Maximum Suppression.  Assumes *faces* is sorted by confidence."""
    keep: list[Face] = []
    for face in faces:
        if all(_calculate_iou(face.bbox, k.bbox) <= threshold for k in keep):
            keep.append(face)
    return keep


def _filter_by_size(
    faces: list[Face],
    min_size: tuple[int, int],
) -> list[Face]:
    """Drop faces smaller than *min_size* (w, h)."""
    min_w, min_h = min_size
    return [f for f in faces if f.bbox[2] >= min_w and f.bbox[3] >= min_h]


def _normalize_scales(scales: tuple[float, ...]) -> tuple[float, ...]:
    """Validate, deduplicate, and sort multi-scale factors.

    The values are used exactly as given: passing ``scales=(1.5,)`` runs
    only the 1.5 pass, not a hidden 1.0 pass.
    """
    if not scales or any(not np.isfinite(s) or s < 1.0 for s in scales):
        raise BlitzIDError("scales must be non-empty with finite values >= 1.0")
    return tuple(sorted(set(scales)))


class FaceDetectorDNN:
    """DNN-based face detector.

    Provides detection, extraction, visualization, and batch processing
    with an optional LRU cache. The cache is thread-safe, but the
    underlying OpenCV detector is not reentrant: callers sharing one
    instance across threads must serialize detection calls (the API uses
    ``Engines.detector_lock``).
    """

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        min_face_size: tuple[int, int] = (50, 50),
        nms_threshold: float = 0.3,
        log_level: int = logging.INFO,
        enable_cache: bool = False,
        max_cache_size: int = 100,
        model_dir: Path | None = None,
        multi_scale: bool = False,
        scales: tuple[float, ...] = (1.0, 1.5, 2.0),
        det_size: tuple[int, int] = (640, 640),
        allow_downloads: bool = True,
    ):
        self._validate_parameters(
            confidence_threshold, min_face_size, nms_threshold, max_cache_size, det_size
        )

        if model_dir is None:
            model_dir = default_model_dir()

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        self.model_manager = ModelManager(
            model_dir,
            self.logger,
            allow_downloads=allow_downloads,
            filename=YUNET_MODEL_FILENAME,
            url=YUNET_MODEL_URL,
            sha256=YUNET_MODEL_SHA256,
        )
        self.model_manager.ensure_model_exists()
        self._detector = create_detector(
            self.model_manager.model_path,
            det_size,
            confidence_threshold,
            nms_threshold,
        )
        self.backend = "OpenCV DNN (YuNet)"

        self.confidence_threshold = confidence_threshold
        self.min_face_size = min_face_size
        self.nms_threshold = nms_threshold
        self.multi_scale = bool(multi_scale)
        self.scales = _normalize_scales(scales)
        self.det_size = det_size

        self._cache = LRUCache(max_cache_size) if enable_cache else None

    @classmethod
    def create_fast_detector(
        cls,
        model_dir: Path | None = None,
        log_level: int = logging.WARNING,
    ) -> FaceDetectorDNN:
        """Speed-optimized preset.

        Uses a 480x480 input with a higher confidence floor and an 80 px
        minimum size. Document portraits are large, so the smaller input
        keeps the same faces while dropping marginal detections; caching
        is enabled for repeated inputs.
        """
        return cls(
            confidence_threshold=0.7,
            min_face_size=(80, 80),
            nms_threshold=0.4,
            log_level=log_level,
            enable_cache=True,
            max_cache_size=200,
            model_dir=model_dir,
            det_size=(480, 480),
        )

    @classmethod
    def create_accurate_detector(
        cls,
        model_dir: Path | None = None,
        log_level: int = logging.INFO,
    ) -> FaceDetectorDNN:
        """Accuracy-optimized preset."""
        return cls(
            confidence_threshold=0.3,
            min_face_size=(20, 20),
            nms_threshold=0.2,
            log_level=log_level,
            enable_cache=False,
            model_dir=model_dir,
        )

    @classmethod
    def create_balanced_detector(
        cls,
        model_dir: Path | None = None,
        log_level: int = logging.INFO,
    ) -> FaceDetectorDNN:
        """Balanced speed/accuracy preset."""
        return cls(
            confidence_threshold=0.5,
            min_face_size=(50, 50),
            nms_threshold=0.3,
            log_level=log_level,
            enable_cache=True,
            max_cache_size=100,
            model_dir=model_dir,
        )

    @staticmethod
    def _validate_det_size(det_size: tuple[int, int]) -> None:
        if not isinstance(det_size, tuple) or len(det_size) != 2:
            raise BlitzIDError(f"det_size must be (width, height), got {det_size}")
        if det_size[0] <= 0 or det_size[1] <= 0:
            raise BlitzIDError(f"det_size dimensions must be positive, got {det_size}")
        if det_size[0] % 32 != 0 or det_size[1] % 32 != 0:
            raise BlitzIDError(
                f"det_size dimensions must be multiples of 32, got {det_size}"
            )

    @staticmethod
    def _validate_parameters(
        confidence_threshold: float,
        min_face_size: tuple[int, int],
        nms_threshold: float,
        max_cache_size: int,
        det_size: tuple[int, int],
    ) -> None:
        if not (0.0 <= confidence_threshold <= 1.0):
            raise BlitzIDError(
                f"confidence_threshold must be between 0.0 and 1.0, "
                f"got {confidence_threshold}"
            )
        if not isinstance(min_face_size, tuple) or len(min_face_size) != 2:
            raise BlitzIDError(
                f"min_face_size must be (width, height), got {min_face_size}"
            )
        if min_face_size[0] <= 0 or min_face_size[1] <= 0:
            raise BlitzIDError(
                f"min_face_size dimensions must be positive, got {min_face_size}"
            )
        if not (0.0 <= nms_threshold <= 1.0):
            raise BlitzIDError(
                f"nms_threshold must be between 0.0 and 1.0, got {nms_threshold}"
            )
        if max_cache_size < 0:
            raise BlitzIDError(
                f"max_cache_size must be non-negative, got {max_cache_size}"
            )
        FaceDetectorDNN._validate_det_size(det_size)

    def detect_from_array(self, img: np.ndarray) -> tuple[list[Face], float, bool]:
        """Detect faces in an already-loaded BGR image array.

        Args:
            img: Image array (HWC BGR, ``uint8``).

        Returns:
            ``(faces, processing_time, cache_hit)``. ``processing_time``
            is the real inference time; cache hits return the elapsed
            cache-lookup time so downstream averages stay honest.

        Raises:
            BlitzIDError: If *img* is not an HWC uint8 BGR array.
        """
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise BlitzIDError("detect_from_array requires an HWC uint8 BGR array")
        start = time.perf_counter()
        if self._cache is not None:
            key = compute_hash(img)
            cached = self._cache.get(key)
            if cached is not None:
                self.logger.debug("Cache hit for key: %s...", key[:8])
                return cached, time.perf_counter() - start, True

        faces = self._postprocess(
            self._run_detection_multi_scale(img)
            if self.multi_scale
            else self._run_detection(img)
        )
        elapsed = time.perf_counter() - start

        if self._cache is not None:
            self._cache.put(key, faces)
        return faces, elapsed, False

    def detect_face(
        self, image_input: ImageInput
    ) -> list[tuple[int, int, int, int, float]]:
        """Detect faces.  Returns list of (x, y, w, h, confidence)."""
        return [as_tuple(face) for face in self.detect_face_landmarks(image_input)]

    def detect_face_landmarks(self, image_input: ImageInput) -> list[Face]:
        """Detect faces with landmarks.  Returns list of :class:`Face`."""
        img = load_image(image_input, self.logger)
        faces, _, _ = self.detect_from_array(img)
        self._log_results(faces)
        return faces

    def detect_face_with_metrics(self, image_input: ImageInput) -> DetectionMetrics:
        """Detect faces and return detailed metrics."""
        img = load_image(image_input, self.logger)
        h, w = img.shape[:2]

        faces, processing_time, cache_hit = self.detect_from_array(img)
        self._log_results(faces)

        return DetectionMetrics(
            faces=faces,
            processing_time=processing_time,
            image_size=(w, h),
            backend=self.backend,
            num_faces=len(faces),
            cache_hit=cache_hit,
        )

    def extract_faces(
        self,
        image_input: ImageInput,
        padding: float = 0.2,
    ) -> list[tuple[NDArray[np.uint8], tuple[int, int, int, int], float]]:
        """Detect and extract face images (single load, no double I/O)."""
        if not (0.0 <= padding <= 1.0):
            raise BlitzIDError(f"padding must be between 0.0 and 1.0, got {padding}")

        img = load_image(image_input, self.logger)
        faces, _, _ = self.detect_from_array(img)

        return [
            (
                crop_with_padding(img, face.bbox, padding),
                face.bbox,
                face.confidence,
            )
            for face in faces
        ]

    def visualize_detections(
        self,
        image_input: ImageInput,
        faces: list[tuple[int, int, int, int, float]] | None = None,
        output_path: Path | None = None,
        show_confidence: bool = True,
        color: tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
    ) -> NDArray[np.uint8]:
        """Draw bounding boxes on image (single load, no double I/O)."""
        img = load_image(image_input, self.logger)

        if faces is None:
            detected, _, _ = self.detect_from_array(img)
            faces = [as_tuple(face) for face in detected]

        result = draw_detections(img, faces, show_confidence, color, thickness)

        if output_path:
            try:
                saved = cv2.imwrite(str(output_path), result)
            except cv2.error as exc:
                raise BlitzIDError(
                    f"Could not save visualization ({type(exc).__name__})"
                ) from exc
            if not saved:
                raise BlitzIDError("Could not save visualization")
            self.logger.info("Visualization saved")

        return result

    def detect_faces_batch(
        self,
        image_paths: list[Path | str],
        show_progress: bool = True,
    ) -> dict[str, list[tuple[int, int, int, int, float]]]:
        """Process multiple images in batch.

        Failed images are omitted from the result dict (an empty list
        always means "processed, zero faces").
        """
        results: dict[str, list[tuple[int, int, int, int, float]]] = {}
        total = len(image_paths)

        for idx, path in enumerate(image_paths, 1):
            path = Path(path)
            try:
                faces = self.detect_face(path)
                results[str(path)] = faces
                if show_progress:
                    self.logger.info(
                        "Progress: %d/%d - %d faces",
                        idx,
                        total,
                        len(faces),
                    )
            except BlitzIDError as e:
                self.logger.error(
                    "Error processing image %d/%d (%s)",
                    idx,
                    total,
                    type(e).__name__,
                )

        return results

    def clear_cache(self) -> None:
        """Clear the detection cache."""
        if self._cache is not None:
            self._cache.clear()

    def get_cache_size(self) -> int:
        """Get number of cached results."""
        return self._cache.size() if self._cache is not None else 0

    @property
    def cache_enabled(self) -> bool:
        """Whether result caching is enabled on this detector."""
        return self._cache is not None

    def _run_detection(
        self, img: np.ndarray, det_size: tuple[int, int] | None = None
    ) -> list[Face]:
        """YuNet forward pass at *det_size* (default: the configured size)."""
        h, w = img.shape[:2]
        size = self.det_size if det_size is None else det_size
        letterboxed, scale = letterbox_image(img, size)
        try:
            self._detector.setInputSize(size)
            _, raw_faces = self._detector.detect(letterboxed)
        except cv2.error as exc:
            raise ModelError(f"YuNet inference failed ({type(exc).__name__})") from exc
        faces = None if raw_faces is None else np.asarray(raw_faces, dtype=np.float32)
        return map_yunet_faces(faces, scale, (w, h))

    def _run_detection_multi_scale(self, img: np.ndarray) -> list[Face]:
        """Run detection across multiple scales and map boxes back."""
        orig_h, orig_w = img.shape[:2]
        all_faces: list[Face] = []

        for scale in self.scales:
            if abs(scale - 1.0) < 1e-9:
                scaled = img
                s = 1.0
            else:
                new_w = max(1, round(orig_w * scale))
                new_h = max(1, round(orig_h * scale))
                scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                s = float(scale)

            scaled_det_size = (
                max(32, round(self.det_size[0] * s / 32) * 32),
                max(32, round(self.det_size[1] * s / 32) * 32),
            )
            faces_scaled = self._run_detection(scaled, scaled_det_size)

            if abs(s - 1.0) < 1e-9:
                all_faces.extend(faces_scaled)
                continue

            for face in faces_scaled:
                x, y, bw, bh = face.bbox
                x0 = int(max(0, min(round(x / s), orig_w - 1)))
                y0 = int(max(0, min(round(y / s), orig_h - 1)))
                w0 = int(max(1, min(round(bw / s), orig_w - x0)))
                h0 = int(max(1, min(round(bh / s), orig_h - y0)))
                points = tuple(
                    (
                        min(max(px / s, 0.0), float(orig_w - 1)),
                        min(max(py / s, 0.0), float(orig_h - 1)),
                    )
                    for px, py in face.landmarks
                )
                all_faces.append(
                    Face(
                        bbox=(x0, y0, w0, h0),
                        confidence=face.confidence,
                        landmarks=points,
                    )
                )

        return all_faces

    def _postprocess(self, faces: list[Face]) -> list[Face]:
        """Size filter → sort → NMS."""
        faces = _filter_by_size(faces, self.min_face_size)
        faces = sorted(faces, key=lambda f: f.confidence, reverse=True)
        faces = _apply_nms(faces, self.nms_threshold)
        return faces

    def _log_results(self, faces: list[Face]) -> None:
        if faces:
            self.logger.info("%d face(s) detected", len(faces))
            for idx, face in enumerate(faces, 1):
                x, y, wb, hb = face.bbox
                self.logger.debug(
                    "Face %d: confidence=%.2f | (%d,%d,%dx%d)",
                    idx,
                    face.confidence,
                    x,
                    y,
                    wb,
                    hb,
                )
        else:
            self.logger.info("No faces detected")
