"""Passive face anti-spoofing — live face or a spoof of one?

Wraps the MiniFASNetV2-SE retrained silent-face model (facenox
``best_model_quantized.onnx``) behind the package's engine conventions:
ModelManager-backed weights with a pinned digest, an optional shared
detector, and plain frozen records out. The model is a binary
real/spoof classifier over one 128x128 face crop — a printed photo and
a screen replay both land on the spoof side, so the record carries
``live_score`` and ``spoof_score`` instead of per-attack classes.

The crop and normalization follow the model's reference implementation
exactly: a square patch centered on the face box, expanded 1.5x around
its larger side (reflect-101 padding at image borders), letterbox-free
resize to 128x128, RGB, [0, 1] floats; the two logits are
``[real, spoof]`` — verified against the upstream inference code.

This is an advisory layer against printed photos and screen images. A
video replay of a moving person and deepfake generations are outside
what any model of this size can promise; pair it with the
challenge-response liveness endpoints for the gate that matters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from blitzid._image import ImageInput, load_image
from blitzid._models import SMALL_MODEL_INTRA_OP_THREADS, ModelManager
from blitzid.exceptions import ImageError, ModelError
from blitzid.face._face import Face
from blitzid.face.detector import FaceDetectorDNN

__all__ = ["AntiSpoofReader", "AntiSpoofResult"]

ANTISPOOF_MODEL_FILENAME = "minifasnet_v2_se_int8.onnx"
ANTISPOOF_MODEL_URL = (
    "https://raw.githubusercontent.com/facenox/face-antispoof-onnx/"
    "main/models/best_model_quantized.onnx"
)
ANTISPOOF_MODEL_SHA256 = (
    "fde20585635cae62ed1d41796f76b6f8bc4b92cd91ec1cf0f1bc6485d2d587a9"
)
ANTISPOOF_INPUT_SIZE = (128, 128)
#: Square patch side = max(box width, height) * this factor (upstream
#: training-time expansion; reflect-101 padding covers image borders).
ANTISPOOF_CROP_EXPANSION = 1.5


@dataclass(frozen=True)
class AntiSpoofResult:
    """Spoof scores for one detected face.

    Attributes:
        bbox: The face's ``(x, y, w, h)`` box in image pixels.
        confidence: The detector's score for this face.
        live_score: Softmax score of the real class, in ``[0, 1]``.
        spoof_score: Softmax score of the spoof class (printed photo
            or screen replay), in ``[0, 1]``.
    """

    bbox: tuple[int, int, int, int]
    confidence: float
    live_score: float
    spoof_score: float


def _validate_face_box(
    height: int, width: int, bbox: tuple[int, int, int, int]
) -> None:
    """Reject a face box that is empty or entirely outside the image."""
    x, y, box_w, box_h = bbox
    empty = box_w <= 0 or box_h <= 0
    too_small = height < 2 or width < 2
    outside = x >= width or y >= height or x + box_w <= 0 or y + box_h <= 0
    if empty or too_small or outside:
        raise ImageError("Face box is empty or outside the image")


def _crop_patch(
    img: NDArray[np.uint8], bbox: tuple[int, int, int, int]
) -> NDArray[np.uint8]:
    """Crop a square face patch, 1.5x the larger box side, reflect-padded.

    Follows the upstream preprocessing: the patch is centered on the
    face box, sized ``max(w, h) * ANTISPOOF_CROP_EXPANSION``, and parts
    outside the image are filled with ``BORDER_REFLECT_101`` so the
    model always sees a full square.
    """
    height, width = img.shape[:2]
    _validate_face_box(height, width, bbox)
    x, y, box_w, box_h = bbox
    side = max(box_w, box_h) * ANTISPOOF_CROP_EXPANSION
    center_x, center_y = x + box_w / 2, y + box_h / 2
    left = round(center_x - side / 2)
    top = round(center_y - side / 2)
    size = round(side)

    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(width, left + size), min(height, top + size)
    patch: NDArray[np.uint8] = img[y1:y2, x1:x2]
    if patch.shape[0] != size or patch.shape[1] != size:
        padded = cv2.copyMakeBorder(
            patch,
            y1 - top,
            (top + size) - y2,
            x1 - left,
            (left + size) - x2,
            cv2.BORDER_REFLECT_101,
        )
        patch = np.asarray(padded, dtype=np.uint8)
    return patch


def _softmax_rows(logits: NDArray[np.floating], count: int) -> NDArray[np.float64]:
    """Stable per-row softmax over ``(count, 2)`` real/spoof logits.

    Raises:
        ModelError: If the logits are non-finite or wrongly shaped.
    """
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape != (count, 2):
        raise ModelError(
            f"MiniFASNet produced an unexpected output shape: {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ModelError("MiniFASNet produced non-finite classifier logits")
    shifted = values - values.max(axis=1, keepdims=True)
    scores = np.exp(shifted)
    return scores / scores.sum(axis=1, keepdims=True)


def to_blob(
    img: NDArray[np.uint8], bbox: tuple[int, int, int, int]
) -> NDArray[np.float32]:
    """Build the model's ``(1, 3, 128, 128)`` blob: RGB, [0, 1] floats."""
    patch = _crop_patch(img, bbox)
    try:
        interpolation = (
            cv2.INTER_LANCZOS4
            if patch.shape[0] < ANTISPOOF_INPUT_SIZE[1]
            else cv2.INTER_AREA
        )
        resized = cv2.resize(patch, ANTISPOOF_INPUT_SIZE, interpolation=interpolation)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    except cv2.error as exc:
        raise ImageError(f"Anti-spoof crop failed ({type(exc).__name__})") from exc
    return np.ascontiguousarray(
        np.expand_dims(rgb.transpose(2, 0, 1), axis=0), dtype=np.float32
    )


class AntiSpoofReader:
    """Scores every detected face as a live person or a spoof.

    Args:
        detector: The ``FaceDetectorDNN`` supplying face boxes. An
            internal default is constructed when None.
        model_dir: Where the anti-spoof weights live. Defaults to the
            supplied detector's models directory, else the default one.
        log_level: Logging level for the reader's logger.
        allow_downloads: Whether missing weights may be downloaded.

    Raises:
        BlitzIDError: On a bad parameter or weights that will not load.
    """

    def __init__(
        self,
        detector: FaceDetectorDNN | None = None,
        model_dir: Path | None = None,
        log_level: int = logging.INFO,
        allow_downloads: bool = True,
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)
        self.detector = (
            detector
            if detector is not None
            else FaceDetectorDNN(
                model_dir=model_dir,
                log_level=log_level,
                allow_downloads=allow_downloads,
            )
        )
        if model_dir is None:
            model_dir = self.detector.model_manager.model_dir
        self.model_manager = ModelManager(
            model_dir,
            self.logger,
            allow_downloads=allow_downloads,
            filename=ANTISPOOF_MODEL_FILENAME,
            url=ANTISPOOF_MODEL_URL,
            sha256=ANTISPOOF_MODEL_SHA256,
        )
        self.session = self.model_manager.load_session(
            intra_op_threads=SMALL_MODEL_INTRA_OP_THREADS
        )
        self._input_name = self.session.get_inputs()[0].name

    def read(self, image_input: ImageInput) -> list[AntiSpoofResult]:
        """Score every face in the image.

        Raises:
            ImageError: If the image cannot be loaded.
        """
        img = load_image(image_input, self.logger)
        faces, _, _ = self.detector.detect_from_array(img)
        return self.read_faces(img, faces)

    def read_faces(
        self, img: NDArray[np.uint8], faces: list[Face]
    ) -> list[AntiSpoofResult]:
        """Score already-detected faces of a loaded image.

        Skips detection, so callers that ran the detector once reuse
        its result. All faces are classified in one batched session
        call.

        Args:
            img: BGR image array the faces were detected in.
            faces: Detected faces of that image.
        """
        if not faces:
            return []
        blob = np.concatenate([to_blob(img, face.bbox) for face in faces], axis=0)
        try:
            outputs = self.session.run(None, {self._input_name: blob})[0]
            scores = _softmax_rows(outputs, len(faces))
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(
                f"MiniFASNet inference failed ({type(exc).__name__})"
            ) from exc
        return [
            AntiSpoofResult(
                bbox=face.bbox,
                confidence=face.confidence,
                live_score=round(float(scores[index, 0]), 4),
                spoof_score=round(float(scores[index, 1]), 4),
            )
            for index, face in enumerate(faces)
        ]
