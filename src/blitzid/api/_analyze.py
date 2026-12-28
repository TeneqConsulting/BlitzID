"""Analysis dispatch for /analyze jobs: decode, run, build sections.

Sections of one job share a small thread-safe memo, so detection, OCR,
and the LLM each run at most once per image no matter how many types are
requested: ``attributes`` and ``antispoof`` classify the ``face``
section's detections, and ``mrz`` parses the ``ocr`` section's text
lines. Structured and consistency reads try a quality-gated classical
document crop before falling back to full-page OCR. Independent section
branches (face, text reading, barcode, forensics) run concurrently on a
bounded thread pool. An MRZ job that requests no full-OCR section uses
:meth:`MRZReader.read`, which runs the bottom-zone fast path and falls
back to the full image only when the zone holds no valid MRZ.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from threading import BoundedSemaphore, Lock
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from blitzid._image import crop_with_padding, preflight_encoded_image
from blitzid.api._pdf import is_pdf_bytes, iter_pdf_pages
from blitzid.api._upload import decode_image_bytes, dims_within_bounds, encode_jpeg_b64
from blitzid.exceptions import BlitzIDError, ModelError
from blitzid.face._antispoof import AntiSpoofReader
from blitzid.face._attributes import FaceAttributeReader, FaceAttributes
from blitzid.face._face import Face
from blitzid.face.detector import FaceDetectorDNN
from blitzid.face.verifier import FaceVerifier
from blitzid.reading.barcode import BarcodeReader, BarcodeRecord
from blitzid.reading.consistency import cross_check, document_photo
from blitzid.reading.document import DocumentCropper, QualityReport
from blitzid.reading.forensics import analyze_forensics
from blitzid.reading.mrz import MRZReader, MRZRecord, printed_lines
from blitzid.reading.ocr import OCRText, RapidOCRReader
from blitzid.reading.structurize import StructuredOCR, StructuredOCRReader

FACE_CROP_PADDING = 0.2
#: Section types that need every OCR line, not just the MRZ code strip.
_FULL_OCR_TYPES = frozenset({"ocr", "structured", "consistency"})
#: Section groups that can run concurrently without sharing mutable work.
_SECTION_BRANCHES: tuple[tuple[str, ...], ...] = (
    ("face", "attributes", "antispoof"),
    ("ocr", "mrz", "structured", "consistency"),
    ("barcode",),
    ("forensics",),
)
_MAX_BRANCH_WORKERS = len(_SECTION_BRANCHES)
_BRANCH_INDEX: Mapping[str, int] = MappingProxyType(
    {
        analysis_type: index
        for index, branch in enumerate(_SECTION_BRANCHES)
        for analysis_type in branch
    }
)
_LOG = logging.getLogger(__name__)


def _classical_cropper() -> DocumentCropper:
    """Build the model-free classical cropper used for reading pre-crops."""
    return DocumentCropper(deep_fallback=False, log_level=logging.WARNING)


@dataclass
class Engines:
    """Shared analysis engine singletons with one lock per engine.

    The locks serialize access to the engines that are not thread-safe:
    ``detector_lock`` guards the one YuNet ``FaceDetectorDNN`` instance
    (every detection, including those behind the attribute, anti-spoof,
    verification, and document-crop paths), ``verifier_lock`` the SFace
    recognizer's OpenCV DNN network, ``ocr_lock`` the RapidOCR reader
    pool (its one text pass per job feeds the OCR, MRZ, and structured
    sections; the MRZ reader's OCR-backed passes also run through the
    pool; the MRZ reader locks its own lazy fallback construction), and
    ``structured_lock`` bounds concurrent LLM extractions — the reader
    builds a fresh HTTP client per call, so reads are thread-safe and
    the bound protects a small LLM endpoint rather than the reader
    (sized by ``BLITZID_API_LLM_CONCURRENCY``). ``ocr_workers`` is the
    number of independent OCR readers backing ``ocr_lock`` (sized by
    ``BLITZID_API_OCR_CONCURRENCY`` and the worker count). The FastFace
    and MiniFASNet passes are plain onnxruntime sessions, which are
    thread-safe, so they run outside any lock, and the zxing-cpp
    barcode decode is a stateless per-call function. ``cropper``
    defaults to a classical-only :class:`DocumentCropper` (no
    DocAligner fallback, no model weights); pass None to disable
    crop-first reading. Its classical pass is model-free and safe to
    call concurrently. ``branch_workers`` caps the per-job section
    branch pool so concurrent jobs cannot multiply CPU parallelism past
    the process's thread budget. Fields are None when an engine is
    unavailable (missing ``ocr`` or missing zxing-cpp, missing weights,
    missing LLM configuration).
    """

    detector: FaceDetectorDNN | None
    ocr_reader: RapidOCRReader | None
    mrz_reader: MRZReader | None
    barcode_reader: BarcodeReader | None = None
    verifier: FaceVerifier | None = None
    structured_reader: StructuredOCRReader | None = None
    attribute_reader: FaceAttributeReader | None = None
    antispoof_reader: AntiSpoofReader | None = None
    cropper: DocumentCropper | None = field(default_factory=_classical_cropper)
    detector_lock: Lock = field(default_factory=Lock)
    verifier_lock: Lock = field(default_factory=Lock)
    ocr_lock: BoundedSemaphore = field(default_factory=lambda: BoundedSemaphore(1))
    structured_lock: BoundedSemaphore = field(
        default_factory=lambda: BoundedSemaphore(1)
    )
    branch_workers: int = _MAX_BRANCH_WORKERS
    ocr_workers: int = 1


def _check_deadline(deadline: float | None) -> None:
    """Raise when a job has exceeded its wall-clock budget."""
    if deadline is not None and time.monotonic() > deadline:
        raise BlitzIDError("analysis deadline exceeded")


def run_job(
    image: bytes,
    types: list[str],
    engines: Engines,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run the requested analyses and build the result dict.

    Per-section failures (``BlitzIDError`` subclasses) are captured as
    section errors; other sections still return. A per-job memo shares
    detection, OCR, and LLM results between sections that need them.
    PDF bytes are rasterized per page and each page runs through the
    same path. When *deadline* (a ``time.monotonic`` value) has passed,
    the job fails with ``analysis deadline exceeded`` instead of
    grinding on.

    Returns:
        For image bytes, ``{"state": "done", "<type>": <section>, ...}``;
        for PDF bytes, ``{"state": "done", "pages": [{"page": n,
        "<type>": <section>, ...}, ...]}``. Duplicates deduped, one
        section per requested type per image or page.
    """
    if is_pdf_bytes(image):
        return _run_pdf_job(image, types, engines, deadline)
    try:
        _check_deadline(deadline)
        preflight_encoded_image(image)
        img = decode_image_bytes(image)
        if img is None or not dims_within_bounds(img):
            return {"state": "failed", "error": "stored image bytes failed validation"}
        sections = _run_sections(img, types, engines, deadline, encoded=image)
        _check_deadline(deadline)
        return {"state": "done", **sections}
    except BlitzIDError as e:
        return {"state": "failed", "error": str(e)}


def _run_pdf_job(
    image: bytes,
    types: list[str],
    engines: Engines,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Rasterize a PDF page-by-page and release each page after analysis."""
    pages = iter_pdf_pages(image)
    result: list[dict[str, Any]] = []
    try:
        for number, page in enumerate(pages, start=1):
            _check_deadline(deadline)
            sections = _run_sections(page, types, engines, deadline)
            _check_deadline(deadline)
            result.append({"page": number, **sections})
    except BlitzIDError as e:
        return {"state": "failed", "error": str(e)}
    finally:
        pages.close()
    return {"state": "done", "pages": result}


def _run_sections(
    img: np.ndarray,
    types: list[str],
    engines: Engines,
    deadline: float | None = None,
    encoded: bytes | None = None,
) -> dict[str, Any]:
    """Build one image's sections, one entry per requested type.

    Independent section branches run concurrently on a bounded thread
    pool; each section still captures its own ``BlitzIDError`` and the
    result keeps the requested type order. *encoded* carries the upload
    bytes for metadata hints; PDF pages have no per-page encoded source.
    """
    ordered = list(dict.fromkeys(types))
    memo = _JobMemo(
        encoded_image=encoded,
        full_ocr_required=any(
            analysis_type in _FULL_OCR_TYPES for analysis_type in ordered
        ),
        full_page_ocr="ocr" in ordered,
    )
    groups: list[list[str]] = [[] for _ in _SECTION_BRANCHES]
    for analysis_type in ordered:
        groups[_BRANCH_INDEX[analysis_type]].append(analysis_type)
    active = [group for group in groups if group]
    if len(active) <= 1:
        sections: dict[str, Any] = (
            _run_branch(active[0], img, engines, memo, deadline) if active else {}
        )
    else:
        sections = _run_branches(active, img, engines, memo, deadline)
    return {analysis_type: sections[analysis_type] for analysis_type in ordered}


def _run_section(
    analysis_type: str, img: np.ndarray, engines: Engines, memo: _JobMemo
) -> dict[str, Any]:
    """Run one analysis, capturing BlitzIDError as a section error."""
    start = time.perf_counter()
    try:
        body = _SECTION_RUNNERS[analysis_type](img, engines, memo)
    except BlitzIDError as e:
        body = {"error": str(e)}
    body["processing_time_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return body


def _run_branch(
    types: list[str],
    img: np.ndarray,
    engines: Engines,
    memo: _JobMemo,
    deadline: float | None,
) -> dict[str, dict[str, Any]]:
    """Run one branch's sections sequentially, preserving section errors."""
    sections: dict[str, dict[str, Any]] = {}
    for analysis_type in types:
        _check_deadline(deadline)
        sections[analysis_type] = _run_section(analysis_type, img, engines, memo)
    return sections


def _run_branches(
    groups: list[list[str]],
    img: np.ndarray,
    engines: Engines,
    memo: _JobMemo,
    deadline: float | None,
) -> dict[str, dict[str, Any]]:
    """Run section branches concurrently on a bounded thread pool.

    The pool is capped by ``engines.branch_workers`` so that several
    concurrent jobs cannot multiply branch parallelism past the
    process's CPU budget (see ``_build_engines``).
    """
    sections: dict[str, dict[str, Any]] = {}
    errors: list[Exception] = []
    with ThreadPoolExecutor(
        max_workers=min(len(groups), engines.branch_workers, _MAX_BRANCH_WORKERS),
        thread_name_prefix="blitzid-analysis",
    ) as executor:
        futures = [
            executor.submit(_run_branch, group, img, engines, memo, deadline)
            for group in groups
        ]
        for future in futures:
            try:
                sections.update(future.result())
            except Exception as error:
                errors.append(error)
    if errors:
        raise errors[0]
    return sections


class _JobMemo:
    """Thread-safe per-job cache with single-flight shared loads.

    Concurrent branches share detection, crop, OCR, and LLM results; each
    key's loader runs at most once and a ``BlitzIDError`` is cached and
    re-raised to later callers. Other failures propagate unchanged. The
    value store is deliberately heterogeneous (``dict[str, Any]``): each
    key carries its own payload type, with type safety at ``resolve[T]``.
    """

    def __init__(self, **initial: Any) -> None:
        self._lock = Lock()
        self._values: dict[str, Any] = dict(initial)
        self._pending: dict[str, Future[object]] = {}

    def get(self, key: str, default: Any = None) -> Any:
        """Return an already-stored value or *default*."""
        with self._lock:
            return self._values.get(key, default)

    def resolve[T](self, key: str, load: Callable[[], T]) -> T:
        """Return the shared value for *key*, computing it once.

        Waiters re-raise a failed owner's outcome; a cached
        ``BlitzIDError`` is re-raised on later calls too.
        """
        with self._lock:
            if key in self._values:
                return cast(T, self._unwrap(key))
            pending = self._pending.get(key)
            if pending is None:
                pending = Future()
                self._pending[key] = pending
                owner = True
            else:
                owner = False
        if owner:
            return self._load(key, load, pending)
        result = pending.result()
        if isinstance(result, BaseException):
            raise result
        return cast(T, result)

    def _load[T](self, key: str, load: Callable[[], T], pending: Future[object]) -> T:
        """Run the owning load for *key* and publish its outcome.

        ``BaseException`` is caught, published to the pending future so
        single-flight waiters unblock and see the failure instead of
        hanging, then re-raised to the owner; only ``BlitzIDError`` is
        cached for later callers.
        """
        try:
            value = load()
        except BaseException as exc:
            with self._lock:
                if isinstance(exc, BlitzIDError):
                    self._values[key] = exc
                self._pending.pop(key, None)
            pending.set_result(exc)
            raise
        with self._lock:
            self._values[key] = value
            self._pending.pop(key, None)
        pending.set_result(value)
        return value

    def _unwrap(self, key: str) -> object:
        """Return a cached value, re-raising a cached failure."""
        value: object = self._values[key]
        if isinstance(value, BaseException):
            raise value
        return value


def _face_item(img: np.ndarray, face: Face) -> dict[str, Any]:
    """Build one face result item (bbox, confidence, landmarks, crop)."""
    crop = crop_with_padding(img, face.bbox, FACE_CROP_PADDING)
    return {
        "bbox": list(face.bbox),
        "confidence": face.confidence,
        "landmarks": [[x, y] for x, y in face.landmarks],
        "crop_base64": encode_jpeg_b64(crop),
    }


def _read_faces(img: np.ndarray, engines: Engines, memo: _JobMemo) -> list[Face]:
    """Detect the image's faces (shared between sections)."""
    detector = engines.detector
    if detector is None:
        raise ModelError("face engine unavailable (YuNet weights not loaded)")

    def _load() -> list[Face]:
        with engines.detector_lock:
            return detector.detect_face_landmarks(img)

    return memo.resolve("faces", _load)


def _crop_usable(crop: np.ndarray | None, report: QualityReport) -> bool:
    """Accept a crop only when it has a quad and no failing check."""
    return (
        crop is not None
        and report.quad is not None
        and report.checks.get("document_found") == "pass"
        and report.verdict in {"pass", "warn"}
    )


def _read_document_crop(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> np.ndarray | None:
    """Run the classical crop once per job; None when no usable crop."""

    def _load() -> np.ndarray | None:
        cropper = engines.cropper
        if cropper is None:
            return None
        try:
            crop, report = cropper.crop_classical(img)
        except BlitzIDError as exc:
            _LOG.warning(
                "classical document crop failed (%s); falling back to full-page OCR",
                type(exc).__name__,
            )
            return None
        return crop if _crop_usable(crop, report) else None

    return memo.resolve("document_crop", _load)


def _read_reading_texts(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> tuple[list[OCRText], np.ndarray]:
    """Read text lines for the structured and consistency sections.

    Uses a quality-gated classical document crop when available and
    falls back to full-page OCR; an ``ocr`` section's full-page pass is
    shared directly instead of cropping.

    Returns:
        The OCR lines and the image they were read from, so downstream
        parsing uses the crop's coordinate space when the lines came
        from a crop and the original frame otherwise.
    """
    reader = engines.ocr_reader
    if reader is None:
        raise ModelError("ocr analysis requires the initialized RapidOCR engine")

    if memo.get("full_page_ocr", False):
        return _read_texts(img, engines, memo), img

    def _load() -> tuple[list[OCRText], np.ndarray]:
        crop = _read_document_crop(img, engines, memo)
        if crop is None:
            return _read_texts(img, engines, memo), img
        with engines.ocr_lock:
            return reader.read(crop), crop

    return memo.resolve("reading_texts", _load)


def _read_texts(img: np.ndarray, engines: Engines, memo: _JobMemo) -> list[OCRText]:
    """Read the image's text lines (shared between sections)."""
    reader = engines.ocr_reader
    if reader is None:
        raise ModelError("ocr analysis requires the initialized RapidOCR engine")

    def _load() -> list[OCRText]:
        with engines.ocr_lock:
            return reader.read(img)

    return memo.resolve("texts", _load)


def _read_attributes(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> list[FaceAttributes]:
    """Predict attributes for the image's faces (shared between sections)."""
    reader = engines.attribute_reader
    if reader is None:
        raise ModelError(
            "attributes analysis requires the YuNet detector and FastFace weights"
        )

    def _load() -> list[FaceAttributes]:
        return reader.read_faces(img, _read_faces(img, engines, memo))

    return memo.resolve("attributes", _load)


def _read_mrz(img: np.ndarray, engines: Engines, memo: _JobMemo) -> MRZRecord:
    """Parse the MRZ, reusing shared OCR only when full OCR is needed."""
    reader = engines.mrz_reader
    if reader is None:
        raise ModelError("mrz analysis requires the initialized RapidOCR engine")

    def _load() -> MRZRecord:
        if memo.get("full_ocr_required", False):
            texts, source = _read_reading_texts(img, engines, memo)
            return reader.parse(texts, img=source)
        return reader.read(img)

    return memo.resolve("mrz", _load)


def _read_barcode(img: np.ndarray, engines: Engines, memo: _JobMemo) -> BarcodeRecord:
    """Decode the PDF417/AAMVA record (shared between sections)."""
    reader = engines.barcode_reader
    if reader is None:
        raise ModelError("barcode analysis requires the initialized zxing-cpp engine")

    def _load() -> BarcodeRecord:
        return reader.read(img)

    return memo.resolve("barcode", _load)


def _read_structured(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> StructuredOCR:
    """Read text lines, then rebuild a typed record via the LLM."""
    reader = engines.structured_reader
    if reader is None or engines.ocr_reader is None:
        raise ModelError(
            "structured analysis requires the initialized OCR and LLM engines "
            "(BLITZID_LLM_* config)"
        )

    def _load() -> StructuredOCR:
        texts, _source = _read_reading_texts(img, engines, memo)
        with engines.structured_lock:
            return reader.read(printed_lines(texts))

    return memo.resolve("structured", _load)


def _run_face(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the face section."""
    faces = _read_faces(img, engines, memo)
    return {"faces": [_face_item(img, face) for face in faces]}


def _run_attributes(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> dict[str, Any]:
    """Build the attributes section (age group and gender per face)."""
    attributes = _read_attributes(img, engines, memo)
    return {"faces": [asdict(item) for item in attributes]}


def _run_antispoof(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the antispoof section (live/paper/screen scores per face)."""
    reader = engines.antispoof_reader
    if reader is None:
        raise ModelError(
            "antispoof analysis requires the YuNet detector and MiniFASNet weights"
        )
    scores = reader.read_faces(img, _read_faces(img, engines, memo))
    return {"faces": [asdict(item) for item in scores]}


def _run_ocr(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the ocr section."""
    texts = _read_texts(img, engines, memo)
    return {
        "lines": [
            {
                "bbox": list(text.bbox),
                "text": text.text,
                "confidence": text.confidence,
            }
            for text in texts
        ]
    }


def _run_mrz(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the mrz section."""
    return {"record": asdict(_read_mrz(img, engines, memo))}


def _run_barcode(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the barcode section."""
    return {"record": _read_barcode(img, engines, memo).to_dict()}


def _run_structured(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> dict[str, Any]:
    """Build the structured section."""
    return {"record": _read_structured(img, engines, memo).model_dump(mode="json")}


def _run_forensics(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the advisory classical tamper-signal section."""
    report = analyze_forensics(img, encoded_bytes=memo.get("encoded_image"))
    return asdict(report)


def _run_consistency(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> dict[str, Any]:
    """Cross-check the printed fields and photo against the document data.

    A document's trustworthy copy is its code strip (MRZ) or its
    PDF417 barcode; a US/Canadian license back carries the barcode and
    no MRZ, so a failed MRZ parse is tolerated when the barcode engine
    is available and the barcode decodes — the report then carries the
    barcode rows. When neither copy is readable the original error
    surfaces.
    """
    if engines.structured_reader is None or engines.ocr_reader is None:
        raise ModelError(
            "consistency analysis requires the initialized OCR and LLM "
            "engines (BLITZID_LLM_* config) plus the MRZ or barcode engine"
        )
    mrz, barcode = _read_code_copies(img, engines, memo)
    photo = None
    if engines.attribute_reader is not None:
        photo = document_photo(_read_attributes(img, engines, memo))
    report = cross_check(
        _read_structured(img, engines, memo),
        mrz=mrz,
        photo=photo,
        barcode=barcode,
    )
    return asdict(report)


def _read_code_copies(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> tuple[MRZRecord | None, BarcodeRecord | None]:
    """Read the MRZ and barcode copies, failing when neither is readable.

    A failed MRZ parse is tolerated when the barcode engine is
    available and the barcode decodes; when neither copy is usable the
    precise MRZ error surfaces, else the generic requirement.
    """
    mrz: MRZRecord | None = None
    mrz_error: BlitzIDError | None = None
    if engines.mrz_reader is not None:
        try:
            mrz = _read_mrz(img, engines, memo)
        except BlitzIDError as error:
            mrz_error = error
    barcode: BarcodeRecord | None = None
    if engines.barcode_reader is not None:
        try:
            barcode = _read_barcode(img, engines, memo)
        except BlitzIDError:
            barcode = None
    if mrz is None and barcode is None:
        if mrz_error is not None:
            raise mrz_error
        raise ModelError("consistency analysis requires a readable MRZ or barcode")
    return mrz, barcode


_SECTION_RUNNERS: Mapping[
    str, Callable[[np.ndarray, Engines, _JobMemo], dict[str, Any]]
] = MappingProxyType(
    {
        "face": _run_face,
        "attributes": _run_attributes,
        "antispoof": _run_antispoof,
        "ocr": _run_ocr,
        "mrz": _run_mrz,
        "barcode": _run_barcode,
        "structured": _run_structured,
        "consistency": _run_consistency,
        "forensics": _run_forensics,
    }
)
