"""RapidOCRReader — OCR text reading for ID documents.

Runs RapidOCR (PP-OCR-derived ONNX models) on a CPU session. OpenVINO
is a core dependency and the same ONNX files run on OpenVINO's CPU
plugin by default, roughly twice as fast as onnxruntime on the audit
host; onnxruntime remains selectable explicitly. RapidOCR and OpenVINO
are required dependencies of blitzid.

Every RapidOCR model file this reader runs is verified against a
blitzid-pinned SHA-256 digest after download, so a tampered or
unexpected weight set fails closed instead of running (RapidOCR's own
manifest check guards its downloader; this is the independent pin).

A read that comes back weak — too few lines or a low mean recognition
confidence — is retried once with the ``fallback_model_type`` engine
(PP-OCRv6 medium by default: about +1 pp card-text accuracy at ~2.4x
latency), and the stronger of the two results is returned. Callers
that prefer a hard latency bound can pass
``fallback_model_type=None``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from blitzid._image import ImageInput, load_image
from blitzid._models import (
    DEFAULT_INTRA_OP_THREADS,
    default_intra_op_threads,
    default_model_dir,
)
from blitzid.exceptions import BlitzIDError, ModelError

if TYPE_CHECKING:
    from rapidocr import RapidOCR

__all__ = ["OCRText", "RapidOCRReader"]

OCREngine = Literal["auto", "onnxruntime", "openvino"]
OCRModelType = Literal["small", "medium"]
OCRPrecision = Literal["f32", "bf16"]
OCRDetLimitType = Literal["min", "max"]
_ENGINES = frozenset({"auto", "onnxruntime", "openvino"})
_MODEL_TYPES = frozenset({"small", "medium"})
_PRECISIONS = frozenset({"f32", "bf16"})
_DET_LIMIT_TYPES = frozenset({"min", "max"})

#: blitzid-pinned digests for every RapidOCR ONNX file a reader may
#: download (values from RapidOCR 3.10.1's own manifest, verified
#: against the files in the cache on 2026-12-17). A mismatch fails the
#: reader instead of running unverified weights.
_PINNED_SHA256: dict[str, str] = {
    "PP-OCRv6_det_small.onnx": (
        "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"
    ),
    "PP-OCRv6_rec_small.onnx": (
        "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"
    ),
    "PP-OCRv6_det_medium.onnx": (
        "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2"
    ),
    "PP-OCRv6_rec_medium.onnx": (
        "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b"
    ),
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx": (
        "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"
    ),
}

#: A primary read is retried with the fallback engine when it holds
#: fewer lines than this or its mean recognition confidence is below
#: this (PP-OCR scores clean ID text well above 0.9).
ESCALATION_MIN_LINES = 2
ESCALATION_MEAN_CONFIDENCE = 0.75


def _openvino_available() -> bool:
    """Whether OpenVINO is importable in this environment."""
    return importlib.util.find_spec("openvino") is not None


def _sha256_of(path: Path) -> str:
    """SHA-256 hex digest of *path*, streaming in bounded chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(64 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_pinned_models(model_dir: Path, model_type: OCRModelType) -> None:
    """Fail when a downloaded RapidOCR weight does not match its pin.

    Verified files: the selected size's detection and recognition
    models plus the shared direction classifier. Raises before any
    inference runs, so tampered or unexpected weights never execute.
    """
    pinned = (
        (
            f"PP-OCRv6_det_{model_type}.onnx",
            _PINNED_SHA256[f"PP-OCRv6_det_{model_type}.onnx"],
        ),
        (
            f"PP-OCRv6_rec_{model_type}.onnx",
            _PINNED_SHA256[f"PP-OCRv6_rec_{model_type}.onnx"],
        ),
        (
            "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
            _PINNED_SHA256["ch_ppocr_mobile_v2.0_cls_mobile.onnx"],
        ),
    )
    for name, expected in pinned:
        path = model_dir / name
        if not path.exists():
            raise ModelError(f"RapidOCR model file is missing: {name}")
        actual = _sha256_of(path)
        if actual != expected:
            raise ModelError(
                f"RapidOCR model {name} failed digest verification: expected "
                f"{expected}, got {actual}"
            )


def _ensure_pinned_models(
    engine: RapidOCR, model_dir: Path, logger: logging.Logger
) -> None:
    """Fetch the RapidOCR weights this engine will run into *model_dir*.

    RapidOCR resolves and downloads its weights lazily on first
    inference, so a cold cache would fail the digest pin before any
    file existed. Pull the detection, classification, and recognition
    weights eagerly through RapidOCR's own downloader (which applies
    its manifest digests) using the engine's resolved task config, so
    the files on disk are exactly the ones inference would fetch.
    """
    from rapidocr.inference_engine.base import FileInfo
    from rapidocr.utils.download_models import download_task

    cfg = engine.cfg
    for section in (cfg.Det, cfg.Cls, cfg.Rec):
        task = section.task_type
        try:
            download_task(
                model_dir,
                FileInfo(
                    engine_type=section.engine_type,
                    ocr_version=section.ocr_version,
                    task_type=task,
                    lang_type=section.lang_type,
                    model_type=section.model_type,
                ),
            )
        except Exception as e:
            raise ModelError(
                f"Failed to download RapidOCR {getattr(task, 'value', task)} "
                f"weights ({type(e).__name__})"
            ) from e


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
    txts: Sequence[str] | None,
    scores: Sequence[float] | None,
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


def _mean_confidence(texts: list[OCRText]) -> float:
    """Mean recognition confidence, 0.0 when nothing was read."""
    if not texts:
        return 0.0
    return float(np.mean([record.confidence for record in texts]))


def _validate_det_limit(
    det_limit_side_len: int, det_limit_type: OCRDetLimitType
) -> None:
    """Validate the opt-in PP-OCR detection scaling options.

    Raises:
        BlitzIDError: If *det_limit_side_len* is not a positive integer or
            *det_limit_type* is not ``"min"`` or ``"max"``.
    """
    if (
        not isinstance(det_limit_side_len, int)
        or isinstance(det_limit_side_len, bool)
        or det_limit_side_len <= 0
    ):
        raise BlitzIDError(
            f"det_limit_side_len must be a positive integer, got {det_limit_side_len!r}"
        )
    if det_limit_type not in _DET_LIMIT_TYPES:
        raise BlitzIDError(
            "det_limit_type must be one of "
            f"{sorted(_DET_LIMIT_TYPES)}, got {det_limit_type!r}"
        )


class RapidOCRReader:
    """OCR text reader backed by RapidOCR on CPU.

    PP-OCR ONNX models download at reader construction into
    ``user_cache_dir("blitzid")/models/rapidocr`` and are verified
    against blitzid-pinned digests before the reader accepts them.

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
        use_angle_classifier: Keep the 180-degree text-direction
            classifier in the pipeline (the quality default). Pass False
            only when inputs are guaranteed upright (e.g. a canonical
            crop from ``DocumentCropper``); skipping it saves a few
            percent of OCR latency with no accuracy change on upright
            text.
        inference_precision: OpenVINO CPU precision hint. ``"f32"`` is
            the safe default everywhere; ``"bf16"`` can cut OCR latency
            ~30% but only on CPUs with native AVX-512-BF16 (Sapphire
            Rapids or newer) — emulated bf16 on older CPUs can be
            slower, so benchmark before enabling.
        det_limit_side_len: PP-OCR detection scaling limit in pixels
            (default 736). Opt-in knob, not changed from RapidOCR's
            default; pass e.g. 960 with ``det_limit_type="max"`` to
            downscale large photos instead of upscaling small ones.
        det_limit_type: Detection scaling mode, ``"min"`` (default:
            scale so the shorter side reaches *det_limit_side_len*) or
            ``"max"`` (scale so the longer side fits it). ``"max"``
            with 960/640 can be faster on CPU for large photos.
        intra_op_threads: Cap on OpenVINO/onnxruntime intra-op threads
            per reader, further bounded by the host's usable CPUs
            (default ``DEFAULT_INTRA_OP_THREADS``).
        fallback_model_type: Retry a weak read with this engine and
            return the stronger result (default ``"medium"``). ``None``
            disables escalation for a hard latency bound. A fallback
            equal to *model_type* is treated as ``None``.

    Raises:
        BlitzIDError: If the rapidocr/OpenVINO dependencies are unavailable
            or the arguments are invalid.
        ModelError: If the OCR engine cannot be initialized or a
            downloaded weight fails digest verification.
    """

    def __init__(
        self,
        model_dir: Path | None = None,
        log_level: int = logging.INFO,
        engine: OCREngine = "auto",
        model_type: OCRModelType = "small",
        use_angle_classifier: bool = True,
        inference_precision: OCRPrecision = "f32",
        det_limit_side_len: int = 736,
        det_limit_type: OCRDetLimitType = "min",
        intra_op_threads: int = DEFAULT_INTRA_OP_THREADS,
        fallback_model_type: OCRModelType | None = "medium",
    ) -> None:
        if engine not in _ENGINES:
            raise BlitzIDError(
                f"engine must be one of {sorted(_ENGINES)}, got {engine!r}"
            )
        if model_type not in _MODEL_TYPES:
            raise BlitzIDError(
                f"model_type must be one of {sorted(_MODEL_TYPES)}, got {model_type!r}"
            )
        if inference_precision not in _PRECISIONS:
            raise BlitzIDError(
                "inference_precision must be one of "
                f"{sorted(_PRECISIONS)}, got {inference_precision!r}"
            )
        _validate_det_limit(det_limit_side_len, det_limit_type)
        if fallback_model_type is not None and fallback_model_type not in _MODEL_TYPES:
            raise BlitzIDError(
                "fallback_model_type must be one of "
                f"{sorted(_MODEL_TYPES)} or None, got {fallback_model_type!r}"
            )
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        if model_dir is None:
            model_dir = default_model_dir("rapidocr")
        self.model_dir = Path(model_dir)

        self.use_angle_classifier = use_angle_classifier
        self.inference_precision = inference_precision
        self.det_limit_side_len = det_limit_side_len
        self.det_limit_type = det_limit_type
        self.intra_op_threads = intra_op_threads
        self.fallback_model_type: OCRModelType | None = fallback_model_type
        if fallback_model_type == model_type:
            self.fallback_model_type = None

        self.backend: Literal["onnxruntime", "openvino"] = self._resolve_backend(engine)
        self.model_type = model_type
        self.engine: RapidOCR = self._create_engine(model_type)
        _verify_pinned_models(self.model_dir, model_type)
        self._fallback_engine: RapidOCR | None = None
        self._fallback_failed = False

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

        A weak result (few lines or low mean confidence) is retried
        once with the fallback engine when one is configured, and the
        stronger result is returned.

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
        img = load_image(image_input, self.logger)
        texts = self._read_with(self.engine, img)
        if self._needs_escalation(texts):
            fallback = self._fallback_reader()
            if fallback is not None:
                self.logger.info(
                    "weak OCR result (%d line(s), mean confidence %.3f); "
                    "retrying with %s models",
                    len(texts),
                    _mean_confidence(texts),
                    self.fallback_model_type,
                )
                fallback_texts = self._read_with(fallback, img)
                if self._prefer(fallback_texts, texts):
                    self.logger.info(
                        "adopted %s OCR result (%d line(s), mean confidence %.3f)",
                        self.fallback_model_type,
                        len(fallback_texts),
                        _mean_confidence(fallback_texts),
                    )
                    texts = fallback_texts
        self.logger.info("%d text line(s) read", len(texts))
        return texts

    def _read_with(self, engine: RapidOCR, img: np.ndarray) -> list[OCRText]:
        """Run one OCR engine over a loaded image."""
        from rapidocr.utils.output import RapidOCROutput

        try:
            result = engine(img)
        except Exception as exc:
            raise ModelError(
                f"RapidOCR inference failed ({type(exc).__name__})"
            ) from exc
        if not isinstance(result, RapidOCROutput):
            raise ModelError(
                f"RapidOCR returned a {type(result).__name__} (partial "
                "pipeline result) instead of a full OCR result."
            )
        return _to_ocr_texts(result.boxes, result.txts, result.scores)

    @staticmethod
    def _needs_escalation(texts: list[OCRText]) -> bool:
        """Whether a primary read is weak enough to retry with the fallback."""
        return (
            len(texts) < ESCALATION_MIN_LINES
            or _mean_confidence(texts) < ESCALATION_MEAN_CONFIDENCE
        )

    @staticmethod
    def _prefer(new: list[OCRText], old: list[OCRText]) -> bool:
        """Whether the fallback result is strictly stronger than the primary."""
        return len(new) > len(old) or (
            len(new) == len(old) and _mean_confidence(new) > _mean_confidence(old)
        )

    def _fallback_reader(self) -> RapidOCR | None:
        """Lazily build the fallback engine; None when disabled or failed.

        Construction failures are logged once and remembered — a broken
        escalation path degrades to the primary result instead of
        failing every read.
        """
        if self.fallback_model_type is None or self._fallback_failed:
            return None
        if self._fallback_engine is None:
            try:
                self._fallback_engine = self._create_engine(self.fallback_model_type)
                _verify_pinned_models(self.model_dir, self.fallback_model_type)
            except (BlitzIDError, ModelError) as exc:
                self._fallback_failed = True
                self.logger.warning(
                    "OCR fallback engine unavailable: %s", type(exc).__name__
                )
                return None
        return self._fallback_engine

    def _create_engine(self, model_type: OCRModelType) -> RapidOCR:
        """Build the RapidOCR engine with the selected backend and model size.

        The weights the engine would fetch lazily on first inference are
        downloaded here instead, so the caller's digest pin sees them
        before any inference runs.
        """
        try:
            from rapidocr import EngineType, ModelType, RapidOCR
        except ImportError as e:
            raise BlitzIDError(
                "rapidocr is a required dependency but is not installed; "
                "reinstall blitzid"
            ) from e

        self.logger.info(
            "Initializing RapidOCR (model dir: %s, backend: %s, model: %s, "
            "cls: %s, precision: %s)",
            self.model_dir,
            self.backend,
            model_type,
            self.use_angle_classifier,
            self.inference_precision,
        )
        threads = default_intra_op_threads(self.intra_op_threads)
        selected_model = ModelType.MEDIUM if model_type == "medium" else ModelType.SMALL
        params: dict[str, object] = {
            "Global.model_root_dir": str(self.model_dir),
            "Det.model_type": selected_model,
            "Det.limit_side_len": self.det_limit_side_len,
            "Det.limit_type": self.det_limit_type,
            "Rec.model_type": selected_model,
            "Global.use_cls": self.use_angle_classifier,
        }
        if self.backend == "openvino":
            params.update(
                {
                    "Det.engine_type": EngineType.OPENVINO,
                    "Rec.engine_type": EngineType.OPENVINO,
                    "Cls.engine_type": EngineType.OPENVINO,
                    "EngineConfig.openvino.inference_num_threads": threads,
                    "EngineConfig.openvino.inference_precision_hint": (
                        self.inference_precision
                    ),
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
            engine = RapidOCR(params=params)
        except Exception as e:
            raise ModelError(
                f"Failed to initialize RapidOCR ({type(e).__name__})"
            ) from e
        _ensure_pinned_models(engine, self.model_dir, self.logger)
        return engine
