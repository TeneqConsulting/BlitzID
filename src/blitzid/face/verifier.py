"""FaceVerifier — SFace-based 1:1 face verification.

Runs the OpenCV Zoo SFace recognition model through OpenCV's CPU DNN
backend. Detected faces are aligned to the canonical 112x112 template
by their five YuNet landmarks, embedded as L2-normalized vectors, and
compared by cosine similarity against a decision threshold.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from blitzid._image import ImageInput, load_image
from blitzid._models import ModelManager
from blitzid.exceptions import BlitzIDError, FaceVerificationError, ModelError
from blitzid.face._face import Face, VerificationResult
from blitzid.face._sface import (
    SFACE_COSINE_THRESHOLD,
    SFACE_MODEL_FILENAME,
    SFACE_MODEL_SHA256,
    SFACE_MODEL_URL,
    SFACE_TEMPLATE,
    align_face,
    normalize_embedding,
)
from blitzid.face.detector import FaceDetectorDNN

__all__ = ["FaceVerifier", "VerificationResult", "pick_face"]

DEFAULT_THRESHOLD = SFACE_COSINE_THRESHOLD

_BBox = tuple[int, int, int, int]


def _overlap(a: _BBox, b: _BBox) -> int:
    """Intersection area of two ``(x, y, w, h)`` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    return width * height


def _pin_score(face: Face, pinned: _BBox) -> tuple[float, float]:
    """Rank pin coverage, then IoU, without favoring large peripheral faces."""
    intersection = _overlap(face.bbox, pinned)
    if intersection == 0:
        return 0.0, 0.0
    face_area = face.bbox[2] * face.bbox[3]
    pinned_area = pinned[2] * pinned[3]
    union = face_area + pinned_area - intersection
    return intersection / min(face_area, pinned_area), intersection / union


def pick_face(
    faces: Sequence[Face],
    pinned: _BBox | None = None,
    *,
    label: str = "image",
) -> Face:
    """Pick the face to compare: best overlap with a pinned box, else best score.

    Args:
        faces: Detected faces of one image, in any order.
        pinned: Optional ``(x, y, w, h)`` region the caller cares about;
            the face covering the most of it wins (coverage before IoU,
            so a large peripheral face cannot outweigh a contained one).
        label: Name of the image for error messages, e.g. ``"image1"``.

    Returns:
        The selected face.

    Raises:
        FaceVerificationError: When the image holds no usable face, or
            no face overlaps the pinned region.
    """
    if not faces:
        raise FaceVerificationError(f"No face detected in {label}")
    if pinned is None:
        return max(faces, key=lambda f: f.confidence)
    best = max(faces, key=lambda f: _pin_score(f, pinned))
    if _overlap(best.bbox, pinned) <= 0:
        raise FaceVerificationError(f"No face found in the pinned region of {label}")
    return best


def _select_face(faces: list[Face]) -> Face:
    """Pick the highest-confidence face, failing when none was found."""
    return pick_face(faces)


class FaceVerifier:
    """SFace face verifier.

    Compares two faces by embedding them with SFace and measuring
    cosine similarity. Faces come from the YuNet detector (an internal
    default or one the caller supplies).
    """

    def __init__(
        self,
        detector: FaceDetectorDNN | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        log_level: int = logging.INFO,
        model_dir: Path | None = None,
        allow_downloads: bool = True,
    ):
        self._validate_threshold(threshold)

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
        self.backend = "OpenCV DNN (SFace)"

        self.model_manager = ModelManager(
            model_dir,
            self.logger,
            allow_downloads=allow_downloads,
            filename=SFACE_MODEL_FILENAME,
            url=SFACE_MODEL_URL,
            sha256=SFACE_MODEL_SHA256,
        )
        self.model_manager.ensure_model_exists()
        try:
            self._recognizer = cv2.FaceRecognizerSF.create(
                str(self.model_manager.model_path), ""
            )
        except cv2.error as exc:
            raise ModelError(
                f"Failed to load the SFace model ({type(exc).__name__})"
            ) from exc

        self.threshold = threshold

    @staticmethod
    def _validate_threshold(threshold: float) -> None:
        """Fail fast on thresholds outside the cosine-similarity range."""
        if not (-1.0 <= threshold <= 1.0):
            raise BlitzIDError(
                f"threshold must be between -1.0 and 1.0, got {threshold}"
            )

    def embed(
        self,
        image_input: ImageInput,
        face: Face | None = None,
    ) -> NDArray[np.float32]:
        """Embed a face as an L2-normalized SFace vector.

        Args:
            image_input: Image holding the face (path, array, or PIL Image).
            face: A previously detected :class:`Face`; when omitted, the
                highest-confidence face is detected first.

        Returns:
            L2-normalized embedding (``SFACE_EMBEDDING_DIM`` values).

        Raises:
            FaceVerificationError: If no face is detected or landmarks are
                missing.
        """
        img = load_image(image_input, self.logger)
        if face is None:
            faces, _, _ = self.detector.detect_from_array(img)
            face = _select_face(faces)
        return self._embed_face(img, face)

    def verify(
        self,
        image_input1: ImageInput,
        image_input2: ImageInput,
    ) -> VerificationResult:
        """Verify that the two images show the same person.

        Uses the highest-confidence face of each image.

        Args:
            image_input1: First image (path, array, or PIL Image).
            image_input2: Second image (path, array, or PIL Image).

        Returns:
            :class:`VerificationResult` with similarity and verdict.
        """
        start = time.perf_counter()
        embedding1 = self.embed(image_input1)
        embedding2 = self.embed(image_input2)
        return self._compare(embedding1, embedding2, start)

    def verify_faces(
        self,
        image_input1: ImageInput,
        face1: Face,
        image_input2: ImageInput,
        face2: Face,
    ) -> VerificationResult:
        """Verify two already-detected faces.

        Skips detection, so callers that ran the detector once reuse its
        results without re-detecting.

        Args:
            image_input1: Image containing *face1*.
            face1: Detected face from that image.
            image_input2: Image containing *face2*.
            face2: Detected face from that image.

        Returns:
            :class:`VerificationResult` with similarity and verdict.
        """
        start = time.perf_counter()
        img1 = load_image(image_input1, self.logger)
        img2 = load_image(image_input2, self.logger)
        embedding1 = self._embed_face(img1, face1)
        embedding2 = self._embed_face(img2, face2)
        return self._compare(embedding1, embedding2, start)

    @staticmethod
    def similarity(
        embedding1: NDArray[np.float32],
        embedding2: NDArray[np.float32],
    ) -> float:
        """Cosine similarity between two :meth:`embed` outputs.

        Raises:
            FaceVerificationError: If the embeddings differ in length,
                contain non-finite values, or have a zero norm.
        """
        if embedding1.shape != embedding2.shape:
            raise FaceVerificationError(
                f"Embedding shape mismatch: {embedding1.shape} vs {embedding2.shape}"
            )
        if not np.all(np.isfinite(embedding1)) or not np.all(np.isfinite(embedding2)):
            raise FaceVerificationError("Embeddings must contain only finite values")
        norm1 = float(np.linalg.norm(embedding1))
        norm2 = float(np.linalg.norm(embedding2))
        if not (np.isfinite(norm1) and np.isfinite(norm2)) or norm1 <= 0 or norm2 <= 0:
            raise FaceVerificationError("Embeddings must have a finite non-zero norm")
        score = float(np.dot(embedding1, embedding2) / (norm1 * norm2))
        if not np.isfinite(score):
            raise FaceVerificationError("Embedding similarity must be finite")
        return max(-1.0, min(1.0, score))

    def _embed_face(
        self,
        img: np.ndarray,
        face: Face,
    ) -> NDArray[np.float32]:
        """Align and embed one detected face of an already-loaded image."""
        if len(face.landmarks) != len(SFACE_TEMPLATE):
            raise FaceVerificationError(
                f"Face has {len(face.landmarks)} landmarks, "
                f"expected {len(SFACE_TEMPLATE)}; re-detect with "
                "detect_face_landmarks"
            )
        try:
            aligned = align_face(img, face.landmarks)
            raw_feature = self._recognizer.feature(aligned)
        except cv2.error as exc:
            raise ModelError(f"SFace inference failed ({type(exc).__name__})") from exc
        feature = np.asarray(raw_feature, dtype=np.float32)
        return normalize_embedding(feature)

    def _compare(
        self,
        embedding1: NDArray[np.float32],
        embedding2: NDArray[np.float32],
        start: float,
    ) -> VerificationResult:
        """Build the verification result for two embeddings."""
        similarity = self.similarity(embedding1, embedding2)
        return VerificationResult(
            verified=similarity >= self.threshold,
            similarity=similarity,
            threshold=self.threshold,
            processing_time=time.perf_counter() - start,
            backend=self.backend,
        )
