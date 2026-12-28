"""Engine singleton construction and OCR warm-up for the API.

Lives outside the app factory so route wiring and engine runtime stay
separately testable. Engine singletons start at lifespan startup (not
per request), guarded by per-engine locks, with the face detector's LRU
cache disabled — uploads are unique images, so the cache gives no hits
and its non-thread-safe ``OrderedDict`` LRU would be a data race.

Startup is synchronous and blocks the lifespan before serving: OpenVINO
compiles its CPU graphs per input shape, so the warm-up passes four
synthetic OCR shapes to pay that one-time cost before the first real
request. Deployments should budget for this cold start (the Compose
health check's start period covers it); warm-up cost scales with
``BLITZID_API_OCR_CONCURRENCY`` because each independent reader is
warmed separately.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from queue import Queue
from threading import BoundedSemaphore
from typing import cast

import cv2
import numpy as np

from blitzid._image import ImageInput
from blitzid._models import default_intra_op_threads
from blitzid.api._analyze import _MAX_BRANCH_WORKERS, Engines
from blitzid.api._config import ApiConfig, OCRModelType
from blitzid.exceptions import BlitzIDError
from blitzid.face._antispoof import AntiSpoofReader
from blitzid.face._attributes import FaceAttributeReader
from blitzid.face.detector import FaceDetectorDNN
from blitzid.face.verifier import FaceVerifier
from blitzid.reading.barcode import BarcodeReader
from blitzid.reading.mrz import MRZReader
from blitzid.reading.ocr import OCRText, RapidOCRReader
from blitzid.reading.structurize import StructuredOCRReader

_LOG = logging.getLogger(__name__)

#: Synthetic canvas shapes (height, width) warmed at startup: the small
#: landscape canvas, a canonical ID crop (856x540), a wide bottom-zone
#: MRZ strip (40% of a 1280x960 capture), and a tall full-page portrait
#: (A4 at ~150 dpi). OpenVINO compiles CPU graphs per input shape.
_WARMUP_SHAPES: tuple[tuple[int, int], ...] = (
    (160, 480),
    (540, 856),
    (384, 1280),
    (1754, 1240),
)


def _synthetic_ocr_canvas(height: int, width: int) -> np.ndarray:
    """Draw a white synthetic canvas with two black text lines."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    scale = max(1.0, min(height, width) / 250.0)
    thickness = max(2, round(scale * 2))
    for text, fraction in (("WARMUP 123", 0.35), ("SPECIMEN 456", 0.70)):
        cv2.putText(
            canvas,
            text,
            (16, max(20, round(height * fraction))),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def _warm_ocr_engine(
    ocr_reader: RapidOCRReader,
    shapes: tuple[tuple[int, int], ...] = ((160, 480),),
) -> None:
    """Run one synthetic text read per shape so compilation happens at startup.

    OpenVINO compiles its CPU graphs per input shape on the first
    inference, not at reader construction; without a warm-up the first
    OCR job pays that one-time cost for each shape it uses. Startup
    passes the small, canonical-crop, MRZ-strip, and full-page shapes.
    A failure on one shape is logged without its text, the remaining
    shapes still run, and the engine stays in place for normal
    per-request error reporting.
    """
    for height, width in shapes:
        try:
            ocr_reader.read(_synthetic_ocr_canvas(height, width))
        except BlitzIDError as e:
            _LOG.warning(
                "ocr warm-up failed for %dx%d: %s",
                height,
                width,
                type(e).__name__,
            )


class _PooledOCRReader:
    """Thread-safe facade over independent RapidOCR reader instances.

    Each underlying reader serves at most one call at a time, so a
    single shared reader is still serialized when MRZ and OCR paths run
    together. ``Engines.ocr_lock`` admits up to one pass per reader.
    """

    def __init__(self, readers: list[RapidOCRReader]) -> None:
        self._available: Queue[RapidOCRReader] = Queue()
        for reader in readers:
            self._available.put(reader)

    def read(self, image_input: ImageInput) -> list[OCRText]:
        reader = self._available.get()
        try:
            return reader.read(image_input)
        finally:
            self._available.put(reader)


def _ocr_reader_count(config: ApiConfig) -> int:
    """Independent OCR readers to build, capped by worker concurrency."""
    return max(1, min(config.ocr_concurrency, max(1, config.max_concurrent)))


def _branch_worker_budget(config: ApiConfig) -> int:
    """Section-branch pool size that keeps branch parallelism in budget.

    Each of ``max_concurrent`` worker jobs may spawn branch threads; a
    per-job budget of ``effective_cv_threads / max_concurrent`` keeps
    branch concurrency near the effective OpenCV thread pool instead of
    multiplying to ``max_concurrent * branches``. The effective count
    honors CPU affinity/cgroup limits like the ``cv2.setNumThreads`` cap.
    """
    effective_threads = default_intra_op_threads(config.cv_threads)
    workers = max(1, config.max_concurrent)
    return max(1, min(_MAX_BRANCH_WORKERS, effective_threads // workers))


def _build_ocr_readers(config: ApiConfig) -> list[RapidOCRReader]:
    """Build the configured OCR reader pool; degrade to none on failure."""
    count = _ocr_reader_count(config)
    reader_threads = max(1, default_intra_op_threads(config.cv_threads) // count)
    readers: list[RapidOCRReader] = []
    for index in range(count):
        try:
            reader = RapidOCRReader(
                log_level=logging.WARNING,
                engine=config.ocr_engine,
                model_type=config.ocr_model_type,
                use_angle_classifier=config.ocr_use_angle_classifier,
                inference_precision=config.ocr_inference_precision,
                det_limit_side_len=config.ocr_det_limit_side_len,
                det_limit_type=config.ocr_det_limit_type,
                intra_op_threads=reader_threads,
                fallback_model_type=(
                    None
                    if config.ocr_fallback_model_type == "none"
                    else cast(OCRModelType, config.ocr_fallback_model_type)
                ),
            )
        except BlitzIDError as e:
            if not readers:
                _LOG.warning("ocr/mrz engines unavailable: %s", e)
            else:
                _LOG.warning(
                    "additional OCR reader %d/%d unavailable: %s",
                    index + 1,
                    count,
                    type(e).__name__,
                )
            break
        _warm_ocr_engine(reader, _WARMUP_SHAPES)
        readers.append(reader)
    return readers


def _try_engine[Engine](name: str, factory: Callable[[], Engine]) -> Engine | None:
    """Build an optional engine, logging when it is unavailable."""
    try:
        return factory()
    except BlitzIDError as e:
        _LOG.warning("%s engine unavailable: %s", name, e)
        return None


def _build_face_engines() -> tuple[
    FaceDetectorDNN | None,
    FaceVerifier | None,
    FaceAttributeReader | None,
    AntiSpoofReader | None,
]:
    detector = _try_engine(
        "face", lambda: FaceDetectorDNN(log_level=logging.WARNING, enable_cache=False)
    )
    if detector is None:
        return None, None, None, None
    return (
        detector,
        _try_engine(
            "verification",
            lambda: FaceVerifier(detector=detector, log_level=logging.WARNING),
        ),
        _try_engine(
            "attribute",
            lambda: FaceAttributeReader(detector=detector, log_level=logging.WARNING),
        ),
        _try_engine(
            "antispoof",
            lambda: AntiSpoofReader(detector=detector, log_level=logging.WARNING),
        ),
    )


def _build_ocr_engines(
    config: ApiConfig,
) -> tuple[RapidOCRReader | None, MRZReader | None, int]:
    readers = _build_ocr_readers(config)
    if not readers:
        return None, None, 0
    ocr_reader = cast(RapidOCRReader, _PooledOCRReader(readers))
    mrz_reader = _try_engine(
        "ocr/mrz",
        lambda: MRZReader(reader=ocr_reader, log_level=logging.WARNING),
    )
    return ocr_reader, mrz_reader, len(readers)


def _build_structured_reader() -> StructuredOCRReader | None:
    try:
        importlib.import_module("pydantic_ai")
        return StructuredOCRReader(log_level=logging.WARNING)
    except (ImportError, BlitzIDError) as e:
        _LOG.warning("structured engine unavailable: %s", e)
        return None


def _build_engines(config: ApiConfig) -> Engines:
    """Start the engine singletons; unavailable engines degrade to None."""
    detector, verifier, attribute_reader, antispoof_reader = _build_face_engines()
    ocr_reader, mrz_reader, ocr_workers = _build_ocr_engines(config)
    barcode_reader = _try_engine(
        "barcode", lambda: BarcodeReader(log_level=logging.WARNING)
    )
    return Engines(
        detector=detector,
        ocr_reader=ocr_reader,
        mrz_reader=mrz_reader,
        barcode_reader=barcode_reader,
        verifier=verifier,
        structured_reader=_build_structured_reader(),
        attribute_reader=attribute_reader,
        antispoof_reader=antispoof_reader,
        ocr_lock=BoundedSemaphore(ocr_workers or 1),
        branch_workers=_branch_worker_budget(config),
        ocr_workers=ocr_workers,
        structured_lock=BoundedSemaphore(max(1, config.llm_concurrency)),
    )
