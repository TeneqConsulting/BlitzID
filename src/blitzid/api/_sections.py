"""Per-section analysis runners and the shared per-job memo.

Independent section branches share detection, OCR, and LLM results
through a thread-safe memo; each runner returns a plain dict that the
API response model validates.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import asdict
from datetime import date
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from blitzid._dates import parse_mrz_date
from blitzid._image import crop_with_padding
from blitzid.api._upload import encode_jpeg_b64
from blitzid.exceptions import (
    BlitzIDError,
    ModelError,
    MRZError,
)
from blitzid.face._attributes import FaceAttributes
from blitzid.face._face import Face
from blitzid.reading.barcode import BarcodeRecord
from blitzid.reading.consistency import cross_check, document_photo
from blitzid.reading.document import QualityReport
from blitzid.reading.forensics import analyze_forensics
from blitzid.reading.mrz import MRZRecord, printed_lines
from blitzid.reading.ocr import OCRText
from blitzid.reading.structurize import StructuredOCR

if TYPE_CHECKING:
    from blitzid.api._analyze import Engines

_LOG = logging.getLogger(__name__)
FACE_CROP_PADDING = 0.2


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


def _face_item(
    img: np.ndarray, face: Face, index: int, include_crop: bool
) -> dict[str, Any]:
    """Build one face result item (bbox, confidence, landmarks, optional crop)."""
    return {
        "index": index,
        "bbox": list(face.bbox),
        "confidence": face.confidence,
        "landmarks": [[x, y] for x, y in face.landmarks],
        "crop_base64": (
            encode_jpeg_b64(crop_with_padding(img, face.bbox, FACE_CROP_PADDING))
            if include_crop
            else None
        ),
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

    if cast(bool, memo.get("full_page_ocr")):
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
        if cast(bool, memo.get("full_ocr_required")):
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
    include_crop = cast(bool, memo.get("include_crops"))
    return {
        "faces": [
            _face_item(img, face, index, include_crop)
            for index, face in enumerate(faces)
        ]
    }


def _api_sex(gender: str) -> str:
    """Map the model's display label to the API's M/F/X vocabulary."""
    if gender == "Male":
        return "M"
    if gender == "Female":
        return "F"
    raise ModelError(f"unexpected face attribute label: {gender!r}")


def _run_attributes(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> dict[str, Any]:
    """Build the attributes section (age group and sex per face)."""
    attributes = _read_attributes(img, engines, memo)
    faces: list[dict[str, Any]] = []
    for index, item in enumerate(attributes):
        body = asdict(item)
        body.pop("gender", None)
        body["index"] = index
        body["sex"] = _api_sex(item.gender)
        faces.append(body)
    return {"faces": faces}


def _run_antispoof(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the antispoof section (one live score per face)."""
    reader = engines.antispoof_reader
    if reader is None:
        raise ModelError(
            "antispoof analysis requires the YuNet detector and MiniFASNet weights"
        )
    scores = reader.read_faces(img, _read_faces(img, engines, memo))
    return {
        "faces": [
            {
                "index": index,
                "bbox": list(item.bbox),
                "confidence": item.confidence,
                "live_score": item.live_score,
            }
            for index, item in enumerate(scores)
        ]
    }


def _reading_order(texts: list[OCRText]) -> list[OCRText]:
    """Sort OCR lines top-to-bottom, left-to-right within a row.

    Lines whose vertical centers sit within half a line height of the
    row center are treated as one row, tolerating OCR y-jitter.
    """
    ordered = sorted(
        texts, key=lambda text: (text.bbox[1] + text.bbox[3] / 2, text.bbox[0])
    )
    rows: list[list[OCRText]] = []
    row_center = 0.0
    for text in ordered:
        _, y, _, height = text.bbox
        center = y + height / 2
        if not rows or center - row_center > 0.5 * height:
            rows.append([text])
            row_center = center
        else:
            rows[-1].append(text)
    return [line for row in rows for line in sorted(row, key=lambda text: text.bbox[0])]


def _run_ocr(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the ocr section in reading order."""
    texts = _reading_order(_read_texts(img, engines, memo))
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
    """Build the mrz section with ISO dates and any advisory warning."""
    record = _read_mrz(img, engines, memo)
    body = asdict(record)
    today = date.today()
    for name, expiry in (("birth_date", False), ("expiry_date", True)):
        raw = getattr(record, name)
        parsed = parse_mrz_date(raw, expiry=expiry, today=today)
        if parsed is None:
            raise MRZError(f"MRZ {name} is not a valid date: {raw!r}")
        body[name] = parsed.isoformat()
    return {"record": body}


def _run_barcode(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the simplified barcode section."""
    body = _read_barcode(img, engines, memo).to_dict()
    body["issuer_id"] = body.pop("jurisdiction")
    body["middle_name"] = body["middle_name"] or None
    del body["symbology"]
    del body["extra_tags"]
    return {"record": body}


def _run_structured(
    img: np.ndarray, engines: Engines, memo: _JobMemo
) -> dict[str, Any]:
    """Build the structured section with keyed fields and null confidence."""
    record = _read_structured(img, engines, memo).model_dump(mode="json")
    raw_text: str = record["raw_text"]
    fields = {
        item["name"]: {
            "value": item["value"],
            "confidence": item["confidence"],
        }
        for item in record["fields"]
    }
    body: dict[str, Any] = {
        "document_type": record["document_type"],
        "fields": fields,
        "empty": not raw_text and not fields,
    }
    if cast(bool, memo.get("include_raw_text")):
        body["raw_text"] = raw_text
    return {"record": body}


def _run_forensics(img: np.ndarray, engines: Engines, memo: _JobMemo) -> dict[str, Any]:
    """Build the advisory classical tamper-signal section."""
    has_source = memo.get("encoded_image") is not None
    report = asdict(analyze_forensics(img, encoded_bytes=memo.get("encoded_image")))
    del report["advisory"]
    del report["analyzed_width"]
    del report["analyzed_height"]
    if has_source:
        del report["metadata"]["flagged"]
    else:
        report["metadata"] = None
    return report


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
    cross = cross_check(
        _read_structured(img, engines, memo),
        mrz=mrz,
        photo=photo,
        barcode=barcode,
    )
    body = asdict(cross)
    all_rows = (
        body["comparisons"] + body["photo_comparisons"] + body["barcode_comparisons"]
    )
    body["summary"] = {
        "matched": sum(row["verdict"] == "match" for row in all_rows),
        "partial": sum(row["verdict"] == "partial" for row in all_rows),
        "mismatched": sum(row["verdict"] == "mismatch" for row in all_rows),
        "unavailable": sum(row["verdict"] == "unavailable" for row in all_rows),
    }
    return body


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
