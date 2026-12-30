"""Request parsing, engine gating, and error builders for API handlers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import redis
from fastapi import HTTPException, Request

from blitzid._image import crop_with_padding
from blitzid.api._analyze import Engines
from blitzid.api._auth import SaasError
from blitzid.api._errors import api_error
from blitzid.api._jobs import QueueFullError, RedisJobStore
from blitzid.api._schemas import ComparedFace, CropCheck, ErrorResponse, FaceRef
from blitzid.api._sections import FACE_CROP_PADDING
from blitzid.api._upload import encode_jpeg_b64
from blitzid.face._face import Face
from blitzid.reading.document import (
    BRIGHTNESS_MAX,
    BRIGHTNESS_MIN,
    RESOLUTION_PASS_PX,
    RESOLUTION_WARN_PX,
    SHARPNESS_PASS_VAR,
    SHARPNESS_WARN_VAR,
    QualityReport,
)

_LOG = logging.getLogger(__name__)

_AUTH_RESPONSES: Mapping[int | str, dict[str, Any]] = MappingProxyType(
    {
        401: {
            "model": ErrorResponse,
            "description": "The API key is missing, invalid, revoked, or expired.",
        },
        403: {
            "model": ErrorResponse,
            "description": "The API key has no active plan.",
        },
        429: {
            "model": ErrorResponse,
            "description": (
                "Rate, authentication, or monthly quota limit reached; slow "
                "down and wait for `Retry-After`."
            ),
            "headers": {
                "Retry-After": {
                    "description": "Seconds to wait before retrying.",
                    "schema": {"type": "string"},
                }
            },
        },
        503: {
            "model": ErrorResponse,
            "description": (
                "The authentication, job, or challenge service is unavailable; "
                "wait for `Retry-After` before retrying."
            ),
            "headers": {
                "Retry-After": {
                    "description": "Seconds to wait before retrying.",
                    "schema": {"type": "string"},
                }
            },
        },
    }
)

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _parse_bool_field(value: str | None, field: str, *, default: bool) -> bool:
    """Parse an optional boolean form field."""
    if value is None or not value.strip():
        return default
    lowered = value.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise api_error(
        422,
        "validation_error",
        f"{field} must be a boolean (true/false)",
        details={"field": field},
    )


def _parse_types(values: list[str]) -> list[str]:
    """Parse the ``types`` form field: repeated and/or comma-separated."""
    flat = [value.strip() for entry in values for value in entry.split(",")]
    types = [value for value in flat if value]
    if not types:
        raise api_error(
            422,
            "validation_error",
            f"at least one analysis type is required: {', '.join(_ENGINE_CHECKS)}",
            details={"field": "types"},
        )
    unknown = sorted(set(types) - _ENGINE_CHECKS.keys())
    if unknown:
        names = ", ".join(unknown)
        raise api_error(
            422,
            "validation_error",
            f"unknown analysis type(s): {names}",
            details={"field": "types", "unknown": unknown},
        )
    return list(dict.fromkeys(types))


def _parse_float_field(value: str | None, field: str) -> float | None:
    """Parse an optional numeric form field (None when omitted)."""
    if value is None:
        return None
    try:
        return float(value)
    except ValueError as e:
        raise api_error(
            422,
            "validation_error",
            f"{field} must be a number",
            details={"field": field},
        ) from e


def _parse_bbox(value: str | None, field: str) -> tuple[int, int, int, int] | None:
    """Parse an optional ``x,y,w,h`` form field (None when omitted).

    Raises:
        HTTPException: ``422`` for a malformed or degenerate box.
    """
    if value is None or not value.strip():
        return None
    try:
        x, y, w, h = (int(part) for part in value.split(","))
    except ValueError as e:
        raise api_error(
            422,
            "validation_error",
            f"{field} must be 'x,y,w,h' integers",
            details={"field": field},
        ) from e
    if w <= 0 or h <= 0:
        raise api_error(
            422,
            "validation_error",
            f"{field} width and height must be positive",
            details={"field": field},
        )
    return (x, y, w, h)


def _face_crop(img: np.ndarray, face: Face, *, include_crop: bool) -> str | None:
    """Encode one optional face thumbnail."""
    if not include_crop:
        return None
    return encode_jpeg_b64(crop_with_padding(img, face.bbox, FACE_CROP_PADDING))


def _face_evidence(
    img: np.ndarray, selected: Face, faces: list[Face], *, include_crop: bool
) -> ComparedFace:
    """Build the /verify evidence for one compared face."""
    selected_index = next(index for index, face in enumerate(faces) if face is selected)
    return ComparedFace(
        index=selected_index,
        bbox=list(selected.bbox),
        confidence=selected.confidence,
        crop_base64=_face_crop(img, selected, include_crop=include_crop),
        alternatives=[
            FaceRef(
                index=index,
                bbox=list(face.bbox),
                confidence=face.confidence,
                crop_base64=_face_crop(img, face, include_crop=include_crop),
            )
            for index, face in enumerate(faces)
            if face is not selected
        ],
    )


def _crop_reason(name: str, status: str, found: bool | None) -> str | None:
    """Actionable reason for a non-passing crop check."""
    if status in {"pass", "n/a"}:
        return None
    reasons = {
        "document_found": "document boundary not found",
        "aspect_ratio": "aspect ratio outside the ID-1/ID-3 range",
        "brightness": (
            f"mean brightness outside the pass range [{BRIGHTNESS_MIN:g}, "
            f"{BRIGHTNESS_MAX:g}]"
        ),
        "face_present": "no face detected on the front side",
    }
    if name == "resolution":
        short_bound = RESOLUTION_WARN_PX if status == "fail" else RESOLUTION_PASS_PX
        return f"short side below {short_bound} px"
    if name == "sharpness":
        sharp_bound = SHARPNESS_WARN_VAR if status == "fail" else SHARPNESS_PASS_VAR
        return f"Laplacian variance below {sharp_bound:g}"
    if name == "face_present" and found is True:
        return None
    return reasons.get(name, "check did not pass")


def _crop_checks(report: QualityReport) -> dict[str, CropCheck]:
    """Map domain check verdicts to typed checks with measured values."""
    thresholds = {
        "resolution": float(RESOLUTION_PASS_PX),
        "sharpness": float(SHARPNESS_PASS_VAR),
    }
    checks: dict[str, CropCheck] = {}
    for name, status in report.checks.items():
        found = report.face_found if name == "face_present" else None
        checks[name] = CropCheck(
            status=status,
            value=report.metrics.get(name),
            threshold=thresholds.get(name),
            found=found,
            reason=_crop_reason(name, status, found),
        )
    return checks


_ENGINE_CHECKS: Mapping[str, Callable[[Engines], bool]] = MappingProxyType(
    {
        "face": lambda engines: engines.detector is None,
        "attributes": lambda engines: engines.attribute_reader is None,
        "antispoof": lambda engines: engines.antispoof_reader is None,
        "ocr": lambda engines: engines.ocr_reader is None,
        "mrz": lambda engines: engines.mrz_reader is None,
        "barcode": lambda engines: engines.barcode_reader is None,
        "structured": lambda engines: (
            engines.structured_reader is None or engines.ocr_reader is None
        ),
        "consistency": lambda engines: (
            engines.structured_reader is None
            or engines.ocr_reader is None
            or (engines.mrz_reader is None and engines.barcode_reader is None)
        ),
        "forensics": lambda engines: False,
    }
)

_ENGINE_HINTS: Mapping[str, str] = MappingProxyType(
    {
        "face": "YuNet weights",
        "attributes": "YuNet and FastFace weights",
        "antispoof": "YuNet and MiniFASNet weights",
        "ocr": "RapidOCR engine",
        "mrz": "RapidOCR engine",
        "barcode": "zxing-cpp engine",
        "structured": "RapidOCR engine and BLITZID_LLM_* config",
        "consistency": (
            "RapidOCR engine, BLITZID_LLM_* config, and MRZ or barcode engine"
        ),
        "forensics": "no engine required",
    }
)


def _engine_unavailable(
    request: Request, message: str, unavailable: list[str] | None = None
) -> HTTPException:
    """Build the 400 for a missing engine with a stable error code."""
    request.state.activity_code = "engine_unavailable"
    return api_error(
        400,
        "engine_unavailable",
        message,
        details={"unavailable": unavailable} if unavailable else None,
    )


def _ensure_engines(types: list[str], engines: Engines, request: Request) -> None:
    """Reject analyses whose engine is unavailable (missing weights/zxing)."""
    unavailable = sorted(
        type_name for type_name in types if _ENGINE_CHECKS[type_name](engines)
    )
    if unavailable:
        missing = "; ".join(f"{name} ({_ENGINE_HINTS[name]})" for name in unavailable)
        raise _engine_unavailable(
            request, f"analysis engine(s) unavailable: {missing}", unavailable
        )


def _submit_safely(
    store: RedisJobStore,
    job_id: str,
    image: bytes,
    types: list[str],
    org: str | None,
    *,
    include_crops: bool = True,
    include_raw_text: bool = False,
) -> None:
    """Submit a job, mapping store failures to 503 + Retry-After."""
    try:
        store.submit(
            job_id,
            image,
            types,
            org,
            include_crops=include_crops,
            include_raw_text=include_raw_text,
        )
    except QueueFullError as e:
        raise api_error(503, "queue_full", str(e), headers={"Retry-After": "1"}) from e
    except redis.RedisError as e:
        _LOG.warning("job store unavailable: %s", type(e).__name__)
        raise api_error(
            503,
            "store_unavailable",
            "job store unavailable; retry shortly",
            headers={"Retry-After": "1"},
        ) from e


def _authenticated(resolver: Any, authorization: str | None) -> bool:
    """Whether a valid API key backs this request (quota- and rate-free).

    Reuses the full authentication path (cache, lookup, digest,
    revocation, entitlement) without charging quota, rate budget, or
    recording usage, so health details stay free for a valid key while
    the endpoint stays anonymous for load balancers.
    """
    if resolver is None:
        return False
    try:
        resolver.authenticate_and_enforce(
            authorization, charge_quota=False, charge_rate=False
        )
    except SaasError:
        return False
    return True
