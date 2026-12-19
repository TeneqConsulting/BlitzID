"""DocAligner FastViT-T8 document corner detection.

A small ONNX heatmap model that predicts one corner per output channel.
Used as the fallback when the classical edge-based detector cannot find
a plausible document quad. The preprocessing and postprocessing follow
the upstream implementation: resize to 256x256 in BGR, scale to [0, 1],
threshold each heatmap at 0.3, and use the centroid of its largest
connected component.

The weights are Apache 2.0; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from blitzid._models import (
    SMALL_MODEL_INTRA_OP_THREADS,
    ModelManager,
    default_model_dir,
)
from blitzid.exceptions import ModelError

__all__ = ["CornerPoints", "DocAlignerCornerDetector"]

DOCALIGNER_MODEL_FILENAME = "docaligner_fastvit_t8.onnx"
DOCALIGNER_MODEL_URL = (
    "https://github.com/DocsaidLab/DocAligner/releases/download/1.1.1/"
    "fastvit_t8_h_e_bifpn_256_fp32.onnx"
)
DOCALIGNER_MODEL_SHA256 = (
    "950070fd4a46e25d46db7c35d0ed77612d9063f70d4543c7c504f0da6a943a89"
)
DOCALIGNER_INPUT_SIZE = (256, 256)
DOCALIGNER_HEATMAP_THRESHOLD = 0.3
_MAX_HEATMAP_PROCESSING_SIDE = 1024

CornerPoints = tuple[tuple[float, float], ...]


def _preprocess(img: np.ndarray) -> np.ndarray:
    """Build the model's ``(1, 3, 256, 256)`` BGR blob."""
    resized = cv2.resize(img, DOCALIGNER_INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
    blob = resized.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(blob)


def _largest_component_centroid(
    heatmap: np.ndarray, width: int, height: int
) -> tuple[float, float] | None:
    """Return the centroid of the heatmap's largest component, if any.

    The heatmap is evaluated at a bounded working resolution and the
    centroid is mapped back to original-image coordinates. This keeps
    memory and CPU independent of the input size at the API's
    10000x10000 bound.
    """
    if heatmap.ndim != 2 or heatmap.size == 0:
        return None
    scale = min(1.0, _MAX_HEATMAP_PROCESSING_SIDE / float(max(width, height)))
    work_width = max(1, round(width * scale))
    work_height = max(1, round(height * scale))
    resized = cv2.resize(
        heatmap, (work_width, work_height), interpolation=cv2.INTER_LINEAR
    )
    mask = (resized >= DOCALIGNER_HEATMAP_THRESHOLD).astype(np.uint8)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    center_x, center_y = centroids[largest]
    mapped_x = (float(center_x) + 0.5) * width / work_width - 0.5
    mapped_y = (float(center_y) + 0.5) * height / work_height - 0.5
    return (
        min(max(mapped_x, 0.0), float(width - 1)),
        min(max(mapped_y, 0.0), float(height - 1)),
    )


def _points_from_heatmaps(
    heatmaps: np.ndarray, width: int, height: int
) -> CornerPoints | None:
    """Extract four corner points from a ``(4, H, W)`` heatmap stack."""
    if not np.isfinite(heatmaps).all():
        raise ModelError("DocAligner produced non-finite corner heatmaps")
    points: list[tuple[float, float]] = []
    for index in range(4):
        point = _largest_component_centroid(heatmaps[index], width, height)
        if point is None:
            return None
        points.append(point)
    return tuple(points)


class DocAlignerCornerDetector:
    """Detect document corners with the DocAligner FastViT-T8 ONNX model.

    Args:
        model_dir: Where the weights live. Defaults to the shared
            :func:`~blitzid._models.default_model_dir`.
        log_level: Logging level for the detector's logger.
        allow_downloads: Whether missing weights may be downloaded.

    Raises:
        ModelError: If the weights are missing or cannot be loaded.

    The loaded onnxruntime session is safe for concurrent :meth:`detect`
    calls; construction itself should be serialized by the caller.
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
            filename=DOCALIGNER_MODEL_FILENAME,
            url=DOCALIGNER_MODEL_URL,
            sha256=DOCALIGNER_MODEL_SHA256,
        )
        self.session = self.model_manager.load_session(
            intra_op_threads=SMALL_MODEL_INTRA_OP_THREADS
        )
        self._input_name = self.session.get_inputs()[0].name
        self._output_name = self.session.get_outputs()[0].name

    def detect(self, img: np.ndarray) -> CornerPoints | None:
        """Return four corner points, or None when the model finds none.

        Points are in original-image coordinates and may be fractional.
        The caller is responsible for ordering and plausibility checks.

        Args:
            img: BGR image array to locate the document in.

        Returns:
            Four corner points, or None when any corner heatmap is
            empty.

        Raises:
            ModelError: If inference fails or the output shape is invalid.
        """
        height, width = img.shape[:2]
        try:
            outputs = self.session.run(
                [self._output_name], {self._input_name: _preprocess(img)}
            )
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(
                f"DocAligner inference failed ({type(exc).__name__})"
            ) from exc
        heatmaps = np.asarray(outputs[0])
        if heatmaps.ndim != 4 or heatmaps.shape[0] != 1 or heatmaps.shape[1] < 4:
            raise ModelError(
                "DocAligner returned an unexpected heatmap shape: "
                f"{tuple(heatmaps.shape)}"
            )
        return _points_from_heatmaps(heatmaps[0], width, height)
