"""RapidOCRReader — OCR text reading for ID documents.

Runs RapidOCR (PP-OCR-derived ONNX models) on a CPU session. OpenVINO
is a core dependency and the same ONNX files run on OpenVINO's CPU
plugin by default, roughly twice as fast as onnxruntime on the audit
host; onnxruntime remains selectable explicitly. RapidOCR and OpenVINO
are required dependencies of blitzid.
"""

from __future__ import annotations

import importlib.util
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from blitzid._image import ImageInput, load_image
from blitzid._models import default_intra_op_threads, default_model_dir
from blitzid.exceptions import BlitzIDError, ModelError

if TYPE_CHECKING:
    from rapidocr import RapidOCR

__all__ = ["OCRText", "RapidOCRReader"]

OCREngine = Literal["auto", "onnxruntime", "openvino"]
OCRModelType = Literal["small", "medium"]
_ENGINES = frozenset({"auto", "onnxruntime", "openvino"})
_MODEL_TYPES = frozenset({"small", "medium"})


def _openvino_available() -> bool:
    """Whether OpenVINO is importable in this environment."""
    return importlib.util.find_spec("openvino") is not None


@dataclass(frozen=True)
class OCRText:
    """One recognized text line.

    Attributes:
        bbox: Axis-aligned (x, y, w, h) box in image pixels.
        text: Recognized text.
        confidence: Recognition score in [0, 1].
    """

    bbox: tuple[int, int, int, int]
    text: str
    confidence: float


def _polygon_to_xywh(polygon: np.ndarray) -> tuple[int, int, int, int]:
    """Convert a (4, 2) corner polygon to an axis-aligned (x, y, w, h) box."""
    x = round(float(polygon[:, 0].min()))
    y = round(float(polygon[:, 1].min()))
    w = round(float(polygon[:, 0].max())) - x
    h = round(float(polygon[:, 1].max())) - y
    return x, y, w, h


def _to_ocr_texts(
    boxes: np.ndarray | None,
    txts: tuple[str, ...] | None,
    scores: tuple[float, ...] | None,
) -> list[OCRText]:
    """Convert RapidOCR output into OCRText records.

    Args:
        boxes: (N, 4, 2) corner polygons, or None when nothing was found.
        txts: Recognized strings, or None.
        scores: Recognition scores, or None.

    Returns:
        OCRText records sorted by confidence, descending.
    """
    if boxes is None or txts is None or scores is None:
        return []

    try:
        records = [
            OCRText(bbox=_polygon_to_xywh(box), text=text, confidence=float(score))
            for box, text, score in zip(boxes, txts, scores, strict=True)
        ]
    except (ValueError, TypeError, IndexError) as e:
        raise ModelError(
            f"RapidOCR returned mismatched pipeline lengths ({type(e).__name__})"
        ) from e
    if any(
        not math.isfinite(record.confidence) or not 0.0 <= record.confidence <= 1.0
        for record in records
    ):
        raise ModelError("RapidOCR produced an invalid confidence score")
    return sorted(records, key=lambda record: record.confidence, reverse=True)


class RapidOCRReader:
    """OCR text reader backed by RapidOCR on CPU.

    PP-OCR ONNX models download on first use into
    ``user_cache_dir("blitzid")/models/rapidocr``.

    Args:
        model_dir: Directory for the OCR model weights. Defaults to the
            blitzid models dir (``BLITZID_MODELS_DIR`` or the platformdirs
            cache).
        log_level: Logging level for the reader's logger.
        engine: ``"auto"`` uses OpenVINO (core dependency);
            ``"onnxruntime"`` forces the onnxruntime provider and
            ``"openvino"`` is an explicit alias for the default backend.
        model_type: PP-OCRv6 model size. ``"small"`` is the fast default;
            ``"medium"`` is slower and slightly more accurate.

    Raises:
        BlitzIDError: If the rapidocr/OpenVINO dependencies are unavailable
            or the arguments are invalid.
        ModelError: If the OCR engine cannot be initialized.
    """

    def __init__(
        self,
        model_dir: Path | None = None,
        log_level: int = logging.INFO,
        engine: OCREngine = "auto",
        model_type: OCRModelType = "small",
    ) -> None:
        if engine not in _ENGINES:
            raise BlitzIDError(
                f"engine must be one of {sorted(_ENGINES)}, got {engine!r}"
            )
        if model_type not in _MODEL_TYPES:
            raise BlitzIDError(
                f"model_type must be one of {sorted(_MODEL_TYPES)}, got {model_type!r}"
            )
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        if model_dir is None:
            model_dir = default_model_dir("rapidocr")
        self.model_dir = Path(model_dir)

        self.backend: Literal["onnxruntime", "openvino"] = self._resolve_backend(engine)
        self.engine: RapidOCR = self._create_engine(model_type)

    def _resolve_backend(self, engine: OCREngine) -> Literal["onnxruntime", "openvino"]:
        """Resolve auto/onnxruntime/openvino to the concrete CPU backend."""
        if engine == "onnxruntime":
            return "onnxruntime"
        if not _openvino_available():
            raise BlitzIDError(
                "OpenVINO is a core dependency for OCR but cannot be "
                "imported; reinstall blitzid or pass engine='onnxruntime'"
            )
        return "openvino"

    def read(self, image_input: ImageInput) -> list[OCRText]:
        """Read text lines from an image.

        Args:
            image_input: Path, NumPy array (BGR), or PIL Image.

        Returns:
            OCRText records sorted by confidence, descending. No text
            found yields an empty list.

        Raises:
            ImageError: If the image cannot be loaded or is invalid.
            ModelError: If the engine returns a partial pipeline result
                (e.g. detection-only) instead of a full OCR result.
        """
        from rapidocr.utils.output import RapidOCROutput

        img = load_image(image_input, self.logger)
        try:
            result = self.engine(img)
        except Exception as exc:
            raise ModelError(
                f"RapidOCR inference failed ({type(exc).__name__})"
            ) from exc
        if not isinstance(result, RapidOCROutput):
            raise ModelError(
                f"RapidOCR returned a {type(result).__name__} (partial "
                "pipeline result) instead of a full OCR result."
            )
        texts = _to_ocr_texts(result.boxes, result.txts, result.scores)
        self.logger.info("%d text line(s) read", len(texts))
        return texts

    def _create_engine(self, model_type: OCRModelType) -> RapidOCR:
        """Build the RapidOCR engine with the selected backend and model size."""
        try:
            from rapidocr import EngineType, ModelType, RapidOCR
        except ImportError as e:
            raise BlitzIDError(
                "rapidocr is a required dependency but is not installed; "
                "reinstall blitzid"
            ) from e

        self.logger.info(
            "Initializing RapidOCR (model dir: %s, backend: %s, model: %s)",
            self.model_dir,
            self.backend,
            model_type,
        )
        threads = default_intra_op_threads()
        selected_model = ModelType.MEDIUM if model_type == "medium" else ModelType.SMALL
        params: dict[str, object] = {
            "Global.model_root_dir": str(self.model_dir),
            "Det.model_type": selected_model,
            "Rec.model_type": selected_model,
        }
        if self.backend == "openvino":
            params.update(
                {
                    "Det.engine_type": EngineType.OPENVINO,
                    "Rec.engine_type": EngineType.OPENVINO,
                    "Cls.engine_type": EngineType.OPENVINO,
                    "EngineConfig.openvino.inference_num_threads": threads,
                }
            )
        else:
            params.update(
                {
                    "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                }
            )
        try:
            return RapidOCR(params=params)
        except Exception as e:
            raise ModelError(
                f"Failed to initialize RapidOCR ({type(e).__name__})"
            ) from e
