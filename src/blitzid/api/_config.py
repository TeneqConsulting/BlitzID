"""API env-knob configuration, resolved once per app creation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, cast

OCREngine = Literal["auto", "onnxruntime", "openvino"]
OCRModelType = Literal["small", "medium"]
OCRPrecision = Literal["f32", "bf16"]
OCRDetLimitType = Literal["min", "max"]
_OCRRFALLBACK_TYPES = frozenset({"small", "medium", "none"})
_OCR_ENGINES = frozenset({"auto", "onnxruntime", "openvino"})
_OCR_MODEL_TYPES = frozenset({"small", "medium"})
_OCR_PRECISIONS = frozenset({"f32", "bf16"})
_OCR_DET_LIMIT_TYPES = frozenset({"min", "max"})


def _env_choice(name: str, default: str, allowed: frozenset[str]) -> str:
    """Read a lower-cased environment choice, failing fast when invalid."""
    value = os.environ.get(name, default).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return value


#: Default cap on cache-miss key lookups per minute, shared across all
#: tenants. Protects Postgres from key-spray floods; sized above the
#: miss rate of legitimate keys (each misses at most once per its 60 s
#: cache TTL) so a flood cannot crowd valid keys out of authentication.
DEFAULT_LOOKUP_LIMIT_PER_MINUTE = 1200


#: Health response model flags accepted by
#: ``BLITZID_API_HEALTH_REQUIRE_ENGINES``.
HEALTH_MODEL_NAMES = frozenset(
    {
        "face",
        "verify",
        "attributes",
        "antispoof",
        "ocr",
        "mrz",
        "barcode",
        "structured",
    }
)


def _env_model_names(name: str) -> frozenset[str]:
    """Read a comma-separated list of health model flags from the env."""
    raw = os.environ.get(name, "")
    names = frozenset(part.strip().lower() for part in raw.split(",") if part.strip())
    unknown = names - HEALTH_MODEL_NAMES
    if unknown:
        raise ValueError(f"{name} has unknown engine names: {sorted(unknown)}")
    return names


@dataclass(frozen=True)
class ApiConfig:
    """API env-knob configuration, resolved once per app creation."""

    redis_url: str
    max_upload_bytes: int
    ttl_seconds: int
    max_queued: int
    max_concurrent: int
    lease_seconds: int
    max_ingest_concurrency: int = 2
    job_timeout_seconds: int = 300
    saas_database_url: str = ""
    auth_required: bool = False
    crop_allow_downloads: bool = False
    auth_lookup_limit_per_minute: int = DEFAULT_LOOKUP_LIMIT_PER_MINUTE
    health_require_engines: frozenset[str] = frozenset()
    cv_threads: int = 8
    ocr_engine: OCREngine = "auto"
    ocr_model_type: OCRModelType = "small"
    ocr_fallback_model_type: str = "medium"
    ocr_use_angle_classifier: bool = True
    ocr_inference_precision: OCRPrecision = "f32"
    ocr_det_limit_side_len: int = 736
    ocr_det_limit_type: OCRDetLimitType = "min"

    @classmethod
    def from_env(cls) -> ApiConfig:
        """Read the ``BLITZID_API_*`` knobs with their defaults.

        ``BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE`` overrides the
        shared per-minute cap on cache-miss key lookups — raise it for
        tenant counts whose legitimate misses no longer fit the default.
        ``BLITZID_OCR_DET_LIMIT_SIDE_LEN`` (default 736) and
        ``BLITZID_OCR_DET_LIMIT_TYPE`` (``"min"`` default or ``"max"``)
        tune PP-OCR detection scaling; ``"max"`` with a larger side limit
        can speed up CPU OCR on large photos.
        """
        return cls(
            redis_url=os.environ.get(
                "BLITZID_API_REDIS_URL", "redis://localhost:6379/0"
            ),
            max_upload_bytes=int(os.environ.get("BLITZID_API_MAX_UPLOAD_MB", "20"))
            * 1024
            * 1024,
            ttl_seconds=int(os.environ.get("BLITZID_API_JOB_TTL_SECONDS", "900")),
            max_queued=int(os.environ.get("BLITZID_API_MAX_QUEUED_JOBS", "50")),
            max_concurrent=int(os.environ.get("BLITZID_API_MAX_CONCURRENT_JOBS", "2")),
            lease_seconds=int(os.environ.get("BLITZID_API_JOB_LEASE_SECONDS", "120")),
            max_ingest_concurrency=max(
                1,
                int(os.environ.get("BLITZID_API_MAX_INGEST_CONCURRENCY", "2")),
            ),
            job_timeout_seconds=max(
                1,
                int(os.environ.get("BLITZID_API_JOB_TIMEOUT_SECONDS", "300")),
            ),
            saas_database_url=os.environ.get("BLITZID_SAAS_DATABASE_URL", ""),
            auth_required=os.environ.get("BLITZID_API_AUTH_REQUIRED", "0").lower()
            in {"1", "true", "yes", "on"},
            crop_allow_downloads=os.environ.get(
                "BLITZID_API_CROP_ALLOW_DOWNLOADS", "0"
            ).lower()
            in {"1", "true", "yes", "on"},
            auth_lookup_limit_per_minute=int(
                os.environ.get(
                    "BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE",
                    str(DEFAULT_LOOKUP_LIMIT_PER_MINUTE),
                )
            ),
            health_require_engines=_env_model_names(
                "BLITZID_API_HEALTH_REQUIRE_ENGINES"
            ),
            cv_threads=max(
                1,
                int(os.environ.get("BLITZID_API_CV_THREADS", "8")),
            ),
            ocr_engine=cast(
                OCREngine,
                _env_choice("BLITZID_OCR_ENGINE", "auto", _OCR_ENGINES),
            ),
            ocr_model_type=cast(
                OCRModelType,
                _env_choice("BLITZID_OCR_MODEL_TYPE", "small", _OCR_MODEL_TYPES),
            ),
            ocr_fallback_model_type=_env_choice(
                "BLITZID_OCR_FALLBACK_MODEL_TYPE", "medium", _OCRRFALLBACK_TYPES
            ),
            ocr_use_angle_classifier=os.environ.get(
                "BLITZID_OCR_USE_ANGLE_CLASSIFIER", "1"
            ).lower()
            not in {"0", "false", "no", "off"},
            ocr_inference_precision=cast(
                OCRPrecision,
                _env_choice("BLITZID_OCR_PRECISION", "f32", _OCR_PRECISIONS),
            ),
            ocr_det_limit_side_len=max(
                1,
                int(os.environ.get("BLITZID_OCR_DET_LIMIT_SIDE_LEN", "736")),
            ),
            ocr_det_limit_type=cast(
                OCRDetLimitType,
                _env_choice("BLITZID_OCR_DET_LIMIT_TYPE", "min", _OCR_DET_LIMIT_TYPES),
            ),
        )
