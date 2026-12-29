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
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import BoundedSemaphore, Lock
from types import MappingProxyType
from typing import Any

import numpy as np

from blitzid._image import preflight_encoded_image
from blitzid.api._pdf import is_pdf_bytes, iter_pdf_pages, pdf_page_count
from blitzid.api._sections import _SECTION_RUNNERS, _JobMemo
from blitzid.api._upload import decode_image_bytes, dims_within_bounds
from blitzid.exceptions import (
    BarcodeError,
    BlitzIDError,
    FaceVerificationError,
    ImageError,
    ModelError,
    MRZError,
)
from blitzid.face._antispoof import AntiSpoofReader
from blitzid.face._attributes import FaceAttributeReader
from blitzid.face.detector import FaceDetectorDNN
from blitzid.face.verifier import FaceVerifier
from blitzid.reading.barcode import BarcodeReader
from blitzid.reading.document import DocumentCropper
from blitzid.reading.mrz import MRZReader
from blitzid.reading.ocr import RapidOCRReader
from blitzid.reading.structurize import StructuredOCRReader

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
        raise _DeadlineExceeded("analysis deadline exceeded")


def _job_input(
    types: list[str], kind: str, page_count: int | None = None
) -> dict[str, Any]:
    return {
        "kind": kind,
        "types": list(dict.fromkeys(types)),
        "page_count": page_count,
    }


class _DeadlineExceeded(BlitzIDError):
    """A job ran past its wall-clock budget."""


def run_job(
    image: bytes,
    types: list[str],
    engines: Engines,
    deadline: float | None = None,
    *,
    include_crops: bool = True,
    include_raw_text: bool = False,
) -> dict[str, Any]:
    """Run the requested analyses and build the result dict.

    Per-section failures (including unexpected exceptions) are captured
    as structured section errors; other sections still return. A per-job
    memo shares detection, OCR, and LLM results between sections that
    need them. PDF bytes are rasterized per page and each page runs
    through the same path.

    Returns:
        For image bytes, ``{"state": "done", "input": {...},
        "<type>": <section>, ...}``; for PDF bytes, ``{"state": "done",
        "input": {...}, "pages": [...]}``. A job whose requested sections
        all failed has ``state: "failed"`` with the section results kept.
    """
    if is_pdf_bytes(image):
        return _run_pdf_job(
            image,
            types,
            engines,
            deadline,
            include_crops=include_crops,
            include_raw_text=include_raw_text,
        )
    input_meta = _job_input(types, "image")
    try:
        _check_deadline(deadline)
        try:
            preflight_encoded_image(image)
            img = decode_image_bytes(image)
        except ImageError:
            img = None
        if img is None or not dims_within_bounds(img):
            return {
                "state": "failed",
                "error": "stored image bytes failed validation",
                "error_code": "stored_image_invalid",
                "input": input_meta,
            }
        sections = _run_sections(
            img,
            types,
            engines,
            deadline,
            encoded=image,
            include_crops=include_crops,
            include_raw_text=include_raw_text,
        )
        _check_deadline(deadline)
        if _all_sections_failed(sections.values()):
            return {
                "state": "failed",
                "error": "all requested analysis sections failed",
                "error_code": "analysis_failed",
                "input": input_meta,
                **sections,
            }
        return {"state": "done", "input": input_meta, **sections}
    except _DeadlineExceeded as e:
        return {
            "state": "failed",
            "error": str(e),
            "error_code": "deadline_exceeded",
            "input": input_meta,
        }
    except BlitzIDError as e:
        return {
            "state": "failed",
            "error": str(e),
            "error_code": "analysis_failed",
            "input": input_meta,
        }
    except Exception as e:
        return {
            "state": "failed",
            "error": f"internal error ({type(e).__name__})",
            "error_code": "internal_error",
            "input": input_meta,
        }


def _run_pdf_job(
    image: bytes,
    types: list[str],
    engines: Engines,
    deadline: float | None = None,
    *,
    include_crops: bool = True,
    include_raw_text: bool = False,
) -> dict[str, Any]:
    """Rasterize a PDF page-by-page and release each page after analysis."""
    pages = iter_pdf_pages(image)
    result: list[dict[str, Any]] = []
    try:
        for page in pages:
            number = len(result) + 1
            _check_deadline(deadline)
            sections = _run_sections(
                page,
                types,
                engines,
                deadline,
                include_crops=include_crops,
                include_raw_text=include_raw_text,
            )
            _check_deadline(deadline)
            result.append({"page": number, **sections})
    except _DeadlineExceeded as e:
        return _pdf_failure(image, types, result, str(e), "deadline_exceeded")
    except BlitzIDError as e:
        return _pdf_failure(image, types, result, str(e), "pdf_failed")
    except Exception as e:
        return _pdf_failure(
            image,
            types,
            result,
            f"internal error ({type(e).__name__})",
            "internal_error",
        )
    finally:
        pages.close()
    if _all_sections_failed(
        section for page in result for key, section in page.items() if key != "page"
    ):
        return {
            "state": "failed",
            "error": "all requested analysis sections failed",
            "error_code": "analysis_failed",
            "input": _job_input(types, "pdf", len(result)),
            "pages": result,
        }
    return {
        "state": "done",
        "input": _job_input(types, "pdf", len(result)),
        "pages": result,
    }


def _all_sections_failed(sections: Iterable[Mapping[str, Any]]) -> bool:
    """Whether there were requested sections and every one errored."""
    seen = False
    for section in sections:
        seen = True
        if section.get("status") != "error":
            return False
    return seen


def _pdf_failure(
    image: bytes,
    types: list[str],
    pages: list[dict[str, Any]],
    error: str,
    error_code: str,
) -> dict[str, Any]:
    """Build a failed PDF result, keeping the pages that completed.

    ``page_count`` stays unknown (``None``) when the PDF itself cannot
    be counted; ``failed_page`` is the 1-based page that failed or the
    next one to process.
    """
    page_count: int | None = None
    try:
        page_count = pdf_page_count(image)
    except BlitzIDError:
        page_count = None
    return {
        "state": "failed",
        "error": error,
        "error_code": error_code,
        "input": _job_input(types, "pdf", page_count),
        "failed_page": len(pages) + 1,
        "pages": pages,
    }


def _run_sections(
    img: np.ndarray,
    types: list[str],
    engines: Engines,
    deadline: float | None = None,
    encoded: bytes | None = None,
    *,
    include_crops: bool = True,
    include_raw_text: bool = False,
) -> dict[str, Any]:
    """Build one image's sections, one entry per requested type.

    Independent section branches run concurrently on a bounded thread
    pool; each section captures its own failure and the result keeps
    the requested type order. *encoded* carries the upload bytes for
    metadata hints; PDF pages have no per-page encoded source.
    """
    ordered = list(dict.fromkeys(types))
    memo = _JobMemo(
        encoded_image=encoded,
        full_ocr_required=any(
            analysis_type in _FULL_OCR_TYPES for analysis_type in ordered
        ),
        full_page_ocr="ocr" in ordered,
        include_crops=include_crops,
        include_raw_text=include_raw_text,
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


def _section_error(exc: Exception) -> dict[str, Any]:
    """Build a structured, sanitized section failure."""
    if isinstance(exc, MRZError):
        code = "mrz_error"
    elif isinstance(exc, BarcodeError):
        code = "barcode_error"
    elif isinstance(exc, FaceVerificationError):
        code = "face_verification_error"
    elif isinstance(exc, ModelError):
        code = "model_error"
    elif isinstance(exc, ImageError):
        code = "image_error"
    elif isinstance(exc, BlitzIDError):
        code = "analysis_error"
    else:
        code = "internal_error"
        return {"code": code, "message": f"internal error ({type(exc).__name__})"}
    return {"code": code, "message": str(exc)}


def _run_section(
    analysis_type: str, img: np.ndarray, engines: Engines, memo: _JobMemo
) -> dict[str, Any]:
    """Run one analysis, capturing any failure as a structured section error."""
    start = time.perf_counter()
    try:
        body = _SECTION_RUNNERS[analysis_type](img, engines, memo)
        body["status"] = "ok"
    except Exception as exc:
        _LOG.warning("section %s failed: %s", analysis_type, type(exc).__name__)
        body = {"status": "error", "error": _section_error(exc)}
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
