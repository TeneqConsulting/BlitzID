"""Dedicated MRZ line recognizer — the checksum-failure fallback engine.

A small fully convolutional CTC network trained only on the 37 MRZ
characters (``0-9A-Z<``), run with onnxruntime on CPU. The weights come
from the FastMRZ project (Apache-2.0, verified in the 3.1.1 wheel) and
are pinned by digest like every other blitzid model. Preprocessing
mirrors the upstream reference: grayscale, 2-98 percentile contrast
stretch to [0, 1], resize to 32x640, batched NCHW.

This module knows nothing about MRZ layouts or check digits — it turns
image strips into 37-character-alphabet strings with a confidence.
The caller (``MRZReader``) locates candidate strips, and the same
strict ICAO 9303 parser gates the result: a fallback read that does
not validate still raises, nothing is invented.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from blitzid._models import (
    SMALL_MODEL_INTRA_OP_THREADS,
    ModelManager,
    default_model_dir,
)
from blitzid.exceptions import ModelError

__all__ = ["MRZRecognizedLine", "MRZRecognizer"]

MRZREC_MODEL_FILENAME = "mrz_rec.onnx"
MRZREC_MODEL_URL = (
    "https://raw.githubusercontent.com/sivakumar-mahalingam/fastmrz/"
    "main/fastmrz/model/mrz_rec.onnx"
)
MRZREC_MODEL_SHA256 = "a0eb0460d45d30bce02c79d1492c4528ba1b1f9ebcbbcc1f7ccfc3d6edef7318"
#: Every strip is resized to exactly (width, height) before inference.
MRZREC_LINE_SIZE = (640, 32)
#: 37 MRZ characters in the model's label order; index 37 is the CTC blank.
MRZREC_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ<"
MRZREC_BLANK = len(MRZREC_CHARSET)
#: Total output classes: the 37 characters plus the CTC blank.
MRZREC_CLASSES = MRZREC_BLANK + 1


@dataclass(frozen=True)
class MRZRecognizedLine:
    """One recognized MRZ strip.

    Attributes:
        text: Decoded characters over the MRZ alphabet (upper-case
            digits and ``<``), no blanks.
        confidence: Mean per-character CTC probability in ``[0, 1]``,
            0.0 when nothing was decoded.
    """

    text: str
    confidence: float


def _normalize_strip(strip: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Contrast-stretch a grayscale strip to float32 ``[0, 1]``."""
    values = strip.astype(np.float32)
    low, high = np.percentile(values, (2, 98))
    if high - low < 1:
        high = low + 1
    stretched = np.clip((values - low) / (high - low), 0.0, 1.0)
    return np.asarray(stretched, dtype=np.float32)


def _prepare_strip(strip: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Grayscale, resize to the model's 32x640 line shape, normalize."""
    gray: NDArray[np.uint8] = (
        np.asarray(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        if strip.ndim == 3
        else strip
    )
    width, height = MRZREC_LINE_SIZE
    interpolation = (
        cv2.INTER_AREA
        if gray.shape[1] >= width and gray.shape[0] >= height
        else cv2.INTER_CUBIC
    )
    resized: NDArray[np.uint8] = np.asarray(
        cv2.resize(gray, (width, height), interpolation=interpolation),
        dtype=np.uint8,
    )
    return _normalize_strip(resized)


class MRZRecognizer:
    """Recognizes MRZ line strips with the 37-character CTC model.

    The loaded onnxruntime session is safe for concurrent
    :meth:`recognize` calls; construction itself should be serialized
    by the caller. Strips may be BGR or grayscale of any size.

    Args:
        model_dir: Where the weights live. Defaults to the shared
            blitzid models dir.
        log_level: Logging level for the recognizer's logger.
        allow_downloads: Whether missing weights may be downloaded.

    Raises:
        ModelError: If the weights are missing (and downloads are
            disabled) or cannot be loaded.
    """

    def __init__(
        self,
        model_dir: Path | None = None,
        log_level: int = logging.INFO,
        allow_downloads: bool = True,
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)
        self.model_manager = ModelManager(
            model_dir if model_dir is not None else default_model_dir(),
            self.logger,
            allow_downloads=allow_downloads,
            filename=MRZREC_MODEL_FILENAME,
            url=MRZREC_MODEL_URL,
            sha256=MRZREC_MODEL_SHA256,
        )
        self.session = self.model_manager.load_session(
            intra_op_threads=SMALL_MODEL_INTRA_OP_THREADS
        )
        self._input_name = self.session.get_inputs()[0].name
        self._output_name = self.session.get_outputs()[0].name

    def recognize(self, strips: list[NDArray[np.uint8]]) -> list[MRZRecognizedLine]:
        """Recognize grayscale or BGR line strips, one result per strip.

        Args:
            strips: Line-strip images in reading order.

        Returns:
            One :class:`MRZRecognizedLine` per strip, decoded greedily
            over the 37-character MRZ alphabet.

        Raises:
            ModelError: If inference fails or the output shape is invalid.
        """
        if not strips:
            return []
        blob = np.stack([_prepare_strip(strip) for strip in strips])[:, None, :, :]
        try:
            outputs = self.session.run(
                [self._output_name],
                {self._input_name: np.ascontiguousarray(blob, dtype=np.float32)},
            )[0]
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(
                f"MRZ recognizer inference failed ({type(exc).__name__})"
            ) from exc
        logits = np.asarray(outputs)
        _validate_logits(logits, len(strips))
        return [self._decode(logits[index]) for index in range(len(strips))]

    @staticmethod
    def _decode(logits: NDArray[np.floating]) -> MRZRecognizedLine:
        """Greedy CTC decode of one ``(C, 1, T)`` logit stack."""
        classes = logits[:, 0, :]  # (C, T)
        probabilities = _softmax_over_classes(classes)
        best = np.argmax(classes, axis=0)
        steps = int(best.shape[0])
        if steps == 0:  # pragma: no cover - the model always emits T
            return MRZRecognizedLine(text="", confidence=0.0)
        text: list[str] = []
        confidences: list[float] = []
        index = 0
        while index < steps:
            label = int(best[index])
            end = index
            while end + 1 < steps and best[end + 1] == label:
                end += 1
            if label != MRZREC_BLANK:
                text.append(MRZREC_CHARSET[label])
                confidences.append(float(probabilities[label, index : end + 1].max()))
            index = end + 1
        confidence = float(np.mean(confidences)) if confidences else 0.0
        return MRZRecognizedLine(text="".join(text), confidence=confidence)


def _validate_logits(logits: NDArray[np.floating], batch_size: int) -> None:
    """Validate recognizer output against the ``(N, 38, 1, T)`` contract.

    Raises:
        ModelError: If the shape, class count, or non-empty time axis is
            wrong, or if any logit is non-finite.
    """
    if logits.ndim != 4 or logits.shape[0] != batch_size:
        raise ModelError(
            f"MRZ recognizer produced an unexpected output shape: {logits.shape}; "
            f"expected {batch_size} strips — the mrz_rec.onnx weights file may "
            "be wrong or corrupt; re-download the model"
        )
    if logits.shape[1] != MRZREC_CLASSES or logits.shape[3] == 0:
        raise ModelError(
            f"MRZ recognizer produced an unexpected output shape: {logits.shape}; "
            f"expected {MRZREC_CLASSES} classes and a non-empty time axis — the "
            "mrz_rec.onnx weights file may be wrong or corrupt; re-download "
            "the model"
        )
    if not np.all(np.isfinite(logits)):
        raise ModelError(
            "MRZ recognizer produced non-finite logits; the mrz_rec.onnx weights "
            "file may be wrong or corrupt; re-download the model"
        )


def _softmax_over_classes(logits: NDArray[np.floating]) -> NDArray[np.float64]:
    """Per-step softmax over the class axis of ``(C, T)`` logits."""
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - values.max(axis=0, keepdims=True)
    scores = np.exp(shifted)
    return scores / scores.sum(axis=0, keepdims=True)
