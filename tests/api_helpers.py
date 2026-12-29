"""Shared client, submit, poll, and decode helpers for API tests."""

from __future__ import annotations

import base64
import time
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

import fakeredis
from api_fakes import MemoryJobStore, _stub_engines, _tiny_image_bytes
from fastapi.testclient import TestClient

from blitzid.api._analyze import Engines
from blitzid.api._app import create_app
from blitzid.api._config import ApiConfig
from blitzid.api._jobs import (
    RedisJobStore,
)
from blitzid.api._liveness import ChallengeStore

_API = "/v1"


def _without_timing(section: dict[str, Any]) -> dict[str, Any]:
    """Drop the non-deterministic processing_time_ms from a section body."""
    return {key: value for key, value in section.items() if key != "processing_time_ms"}


def _assert_face_sections(body: dict[str, Any]) -> None:
    """Assert the face-branch sections carry the stub results."""
    assert body["face"]["faces"][0]["bbox"] == [10, 10, 60, 60]
    assert body["attributes"]["faces"][0]["age"] == "30-39"
    assert body["attributes"]["faces"][0]["sex"] == "M"
    assert body["antispoof"]["faces"][0]["live_score"] == pytest.approx(0.93)


def _assert_reading_sections(body: dict[str, Any]) -> None:
    """Assert the OCR-branch sections carry the stub results."""
    assert body["ocr"]["lines"] == [
        {"bbox": [0, 0, 20, 8], "text": "ID", "confidence": pytest.approx(0.91)}
    ]
    assert body["mrz"]["record"]["surname"] == "SPECIMEN"
    assert body["barcode"]["record"]["license_number"] == "123456789"
    assert body["structured"]["record"]["fields"]["surname"]["value"] == "SPECIMEN"
    assert body["consistency"]["consistent"] is True


def _assert_full_analyze_sections(body: dict[str, Any]) -> None:
    """Assert the stub-backed full analyze result is populated exactly."""
    _assert_face_sections(body)
    _assert_reading_sections(body)
    assert (body["forensics"]["width"], body["forensics"]["height"]) == (80, 60)
    for section in (
        "face",
        "attributes",
        "antispoof",
        "ocr",
        "mrz",
        "barcode",
        "structured",
        "consistency",
        "forensics",
    ):
        assert "error" not in body[section]


class _RecordingAuth:
    """Auth stub recording its close on a shared list."""

    def __init__(self, closed: list[str]) -> None:
        self._closed = closed

    def close(self) -> None:
        self._closed.append("auth")


class _RecordingActivity:
    """Activity sink stub recording its close on a shared list."""

    def __init__(self, closed: list[str]) -> None:
        self._closed = closed

    def close(self) -> None:
        self._closed.append("activity")

    def record_request(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def record_analysis(self, *_args: Any, **_kwargs: Any) -> None:
        pass


def _challenge_store() -> ChallengeStore:
    """A fakeredis-backed challenge store (no Redis server)."""
    return ChallengeStore(fakeredis.FakeRedis(decode_responses=True))


def _client(
    store: MemoryJobStore | RedisJobStore | None = None,
    engines: Engines | None = None,
    config: ApiConfig | None = None,
) -> TestClient:
    app = create_app(
        store=store,
        engines=engines if engines is not None else _stub_engines(),
        challenges=_challenge_store(),
        config=config,
    )
    return TestClient(app)


def _env_client(
    monkeypatch: pytest.MonkeyPatch,
    store: MemoryJobStore | RedisJobStore | None = None,
    engines: Engines | None = None,
    **env: str,
) -> TestClient:
    """Build a TestClient with BLITZID_API_* env knobs set for its lifespan.

    ``from_env`` clamps ``MAX_CONCURRENT_JOBS`` to at least one worker
    (a zero-worker replica silently starves its queue), so an explicit
    ``"0"`` is applied on the dataclass to run the store with no local
    workers.
    """
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    config = ApiConfig.from_env()
    if env.get("BLITZID_API_MAX_CONCURRENT_JOBS") == "0":
        config = replace(config, max_concurrent=0)
    return _client(store, engines, config)


def _submit(
    client: TestClient,
    types: str | list[str] = "face",
    data: bytes | None = None,
    fields: dict[str, str] | None = None,
) -> Any:
    form: dict[str, Any] = {"types": types}
    if fields:
        form.update(fields)
    return client.post(
        f"{_API}/analyze",
        files={
            "image": (
                "doc.png",
                _tiny_image_bytes() if data is None else data,
                "image/png",
            )
        },
        data=form,
    )


def _poll_done(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"{_API}/jobs/{job_id}")
        assert response.status_code == 200
        body = response.json()
        if body.get("status") in ("done", "failed"):
            return body
        time.sleep(0.02)
    pytest.fail("job did not complete in time")


def _decode_base64_jpeg(data: str) -> np.ndarray:
    img = cv2.imdecode(
        np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR
    )
    assert img is not None
    return img
