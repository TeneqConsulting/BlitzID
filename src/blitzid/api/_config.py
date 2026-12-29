"""API env-knob configuration, resolved once per app creation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, cast

from blitzid.api._cors import parse_cors_origins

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


def _env_positive(name: str, default: str) -> int:
    """Read a positive integer knob, clamping non-positive values to 1."""
    return max(1, int(os.environ.get(name, default)))


#: Shared per-minute cap on cache-miss key lookups. Protects Postgres
#: from key-spray floods; sized above the miss rate of legitimate keys
#: (each misses at most once per its 60 s cache TTL) so a flood cannot
#: crowd valid keys out of authentication.
DEFAULT_LOOKUP_LIMIT_PER_MINUTE = 1200


#: Default cap on unclaimed stored results in Redis (``0`` = unlimited).
#: Bounds result memory independently of the queue cap, since claim-once
#: results can outlive the queue window.
DEFAULT_MAX_STORED_RESULTS = 200


#: Default concurrent LLM extractions per process. The structured reader
#: builds a fresh HTTP client per call, so reads are thread-safe; the cap
#: protects a small self-hosted LLM endpoint from fan-in. Matches the
#: default two analysis workers on an 8 vCPU host.
DEFAULT_LLM_CONCURRENCY = 2


#: Default independent OCR readers per process. An OCR pass holds one
#: reader; a small pool lets OCR-bound jobs overlap while keeping model
#: memory bounded. With the default four-thread budget each reader runs
#: two intra-op threads.
DEFAULT_OCR_CONCURRENCY = 2

#: Default OpenCV/branch/OCR thread budget. Four threads leave CPU
#: headroom for the web app, Postgres, and Redis on an 8 vCPU host while
#: keeping small DNN/resize kernels from oversubscribing large hosts.
DEFAULT_CV_THREADS = 4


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
        "consistency",
        "forensics",
        "crop",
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
    body_timeout_seconds: int = 30
    job_timeout_seconds: int = 300
    saas_database_url: str = ""
    auth_required: bool = False
    crop_allow_downloads: bool = False
    auth_lookup_limit_per_minute: int = DEFAULT_LOOKUP_LIMIT_PER_MINUTE
    health_require_engines: frozenset[str] = frozenset()
    cv_threads: int = DEFAULT_CV_THREADS
    max_stored_results: int = DEFAULT_MAX_STORED_RESULTS
    max_queued_per_org: int = 0
    llm_concurrency: int = DEFAULT_LLM_CONCURRENCY
    ocr_concurrency: int = DEFAULT_OCR_CONCURRENCY
    cors_origins: frozenset[str] = frozenset()
    build_revision: str | None = None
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
        ``BLITZID_API_MAX_STORED_RESULTS`` caps unclaimed stored results
        (``0`` disables the cap); ``BLITZID_API_MAX_QUEUED_PER_ORG``
        caps one organization's queued jobs (``0`` disables it);
        ``BLITZID_API_LLM_CONCURRENCY`` bounds concurrent LLM calls;
        ``BLITZID_API_OCR_CONCURRENCY`` bounds independent OCR readers
        (bounded by the worker count). Numeric knobs are clamped to
        their minimums instead of failing late at runtime.
        """
        return cls(
            redis_url=os.environ.get(
                "BLITZID_API_REDIS_URL", "redis://localhost:6379/0"
            ),
            max_upload_bytes=_env_positive("BLITZID_API_MAX_UPLOAD_MB", "20")
            * 1024
            * 1024,
            ttl_seconds=_env_positive("BLITZID_API_JOB_TTL_SECONDS", "900"),
            max_queued=_env_positive("BLITZID_API_MAX_QUEUED_JOBS", "50"),
            max_concurrent=_env_positive("BLITZID_API_MAX_CONCURRENT_JOBS", "2"),
            lease_seconds=_env_positive("BLITZID_API_JOB_LEASE_SECONDS", "120"),
            max_ingest_concurrency=_env_positive(
                "BLITZID_API_MAX_INGEST_CONCURRENCY", "2"
            ),
            body_timeout_seconds=_env_positive(
                "BLITZID_API_BODY_TIMEOUT_SECONDS", "30"
            ),
            job_timeout_seconds=_env_positive("BLITZID_API_JOB_TIMEOUT_SECONDS", "300"),
            saas_database_url=os.environ.get("BLITZID_SAAS_DATABASE_URL", ""),
            auth_required=os.environ.get("BLITZID_API_AUTH_REQUIRED", "0").lower()
            in {"1", "true", "yes", "on"},
            crop_allow_downloads=os.environ.get(
                "BLITZID_API_CROP_ALLOW_DOWNLOADS", "0"
            ).lower()
            in {"1", "true", "yes", "on"},
            auth_lookup_limit_per_minute=_env_positive(
                "BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE",
                str(DEFAULT_LOOKUP_LIMIT_PER_MINUTE),
            ),
            health_require_engines=_env_model_names(
                "BLITZID_API_HEALTH_REQUIRE_ENGINES"
            ),
            cv_threads=_env_positive("BLITZID_API_CV_THREADS", str(DEFAULT_CV_THREADS)),
            max_stored_results=max(
                0,
                int(
                    os.environ.get(
                        "BLITZID_API_MAX_STORED_RESULTS",
                        str(DEFAULT_MAX_STORED_RESULTS),
                    )
                ),
            ),
            max_queued_per_org=max(
                0,
                int(os.environ.get("BLITZID_API_MAX_QUEUED_PER_ORG", "0")),
            ),
            llm_concurrency=_env_positive(
                "BLITZID_API_LLM_CONCURRENCY", str(DEFAULT_LLM_CONCURRENCY)
            ),
            ocr_concurrency=_env_positive(
                "BLITZID_API_OCR_CONCURRENCY", str(DEFAULT_OCR_CONCURRENCY)
            ),
            cors_origins=parse_cors_origins(
                os.environ.get("BLITZID_API_CORS_ORIGINS", "")
            ),
            build_revision=os.environ.get("BLITZID_BUILD_REVISION") or None,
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
            ocr_det_limit_side_len=_env_positive(
                "BLITZID_OCR_DET_LIMIT_SIDE_LEN", "736"
            ),
            ocr_det_limit_type=cast(
                OCRDetLimitType,
                _env_choice("BLITZID_OCR_DET_LIMIT_TYPE", "min", _OCR_DET_LIMIT_TYPES),
            ),
        )
