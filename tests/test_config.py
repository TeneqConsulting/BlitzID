"""Tests for ApiConfig env parsing: new knobs, clamping, fail-fast choices."""

from __future__ import annotations

import pytest

from blitzid.api._config import ApiConfig


def _config(monkeypatch: pytest.MonkeyPatch, **env: str) -> ApiConfig:
    for key in (
        "BLITZID_API_REDIS_URL",
        "BLITZID_API_MAX_UPLOAD_MB",
        "BLITZID_API_JOB_TTL_SECONDS",
        "BLITZID_API_MAX_QUEUED_JOBS",
        "BLITZID_API_MAX_CONCURRENT_JOBS",
        "BLITZID_API_JOB_LEASE_SECONDS",
        "BLITZID_API_MAX_INGEST_CONCURRENCY",
        "BLITZID_API_BODY_TIMEOUT_SECONDS",
        "BLITZID_API_JOB_TIMEOUT_SECONDS",
        "BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE",
        "BLITZID_API_CV_THREADS",
        "BLITZID_API_MAX_STORED_RESULTS",
        "BLITZID_API_MAX_QUEUED_PER_ORG",
        "BLITZID_API_LLM_CONCURRENCY",
        "BLITZID_API_OCR_CONCURRENCY",
        "BLITZID_API_CORS_ORIGINS",
        "BLITZID_BUILD_REVISION",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return ApiConfig.from_env()


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("ttl_seconds", 900),
        ("max_queued", 50),
        ("max_concurrent", 2),
        ("lease_seconds", 120),
        ("body_timeout_seconds", 30),
        ("max_stored_results", 200),
        ("max_queued_per_org", 0),
        ("cv_threads", 4),
        ("llm_concurrency", 2),
        ("ocr_concurrency", 2),
        ("cors_origins", frozenset()),
        ("build_revision", None),
    ],
)
def test_defaults_are_unchanged(
    monkeypatch: pytest.MonkeyPatch, field: str, expected: object
) -> None:
    config = _config(monkeypatch)
    assert getattr(config, field) == expected


def test_non_positive_knobs_are_clamped(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(
        monkeypatch,
        BLITZID_API_MAX_UPLOAD_MB="0",
        BLITZID_API_JOB_TTL_SECONDS="-1",
        BLITZID_API_MAX_QUEUED_JOBS="0",
        BLITZID_API_MAX_CONCURRENT_JOBS="0",
        BLITZID_API_JOB_LEASE_SECONDS="0",
        BLITZID_API_BODY_TIMEOUT_SECONDS="0",
        BLITZID_API_LLM_CONCURRENCY="0",
        BLITZID_API_OCR_CONCURRENCY="0",
        BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE="0",
        BLITZID_API_CV_THREADS="-3",
    )
    expected = {
        "max_upload_bytes": 1024 * 1024,
        "ttl_seconds": 1,
        "max_queued": 1,
        "max_concurrent": 1,
        "lease_seconds": 1,
        "body_timeout_seconds": 1,
        "llm_concurrency": 1,
        "ocr_concurrency": 1,
        "auth_lookup_limit_per_minute": 1,
        "cv_threads": 1,
    }
    for field, value in expected.items():
        assert getattr(config, field) == value


def test_stored_results_cap_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch, BLITZID_API_MAX_STORED_RESULTS="0")
    assert config.max_stored_results == 0


def test_cors_and_revision_are_read_into_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        monkeypatch,
        BLITZID_API_CORS_ORIGINS="https://a.example/, https://B.Example",
        BLITZID_BUILD_REVISION="abc123",
    )
    assert config.cors_origins == {"https://a.example", "https://b.example"}
    assert config.build_revision == "abc123"


def test_invalid_choice_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="BLITZID_OCR_ENGINE"):
        _config(monkeypatch, BLITZID_OCR_ENGINE="quantum")


def test_health_engine_names_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="unknown engine names"):
        _config(monkeypatch, BLITZID_API_HEALTH_REQUIRE_ENGINES="telepathy")


def test_new_knobs_exist_on_the_config() -> None:
    fields = ApiConfig.__dataclass_fields__
    assert "cors_origins" in fields
    assert "build_revision" in fields
    assert "max_stored_results" in fields
    assert "max_queued_per_org" in fields
    assert "llm_concurrency" in fields
    assert "ocr_concurrency" in fields
