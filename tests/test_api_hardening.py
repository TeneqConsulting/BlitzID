"""API response-hardening and error-edge tests."""

from __future__ import annotations

from typing import Any

import cv2
import pytest

pytest.importorskip("fastapi")

from api_fakes import (
    MemoryJobStore,
    _stub_engines,
)
from api_helpers import (
    _API,
    _client,
    _env_client,
    _RecordingActivity,
    _RecordingAuth,
    _submit,
)
from fastapi.testclient import TestClient

from blitzid._models import default_intra_op_threads
from blitzid.api._app import create_app
from blitzid.api._workers import (
    Workers,
)


class TestResponseHardening:
    @pytest.fixture
    def closed_resources(self) -> list[str]:
        return []

    @pytest.fixture
    def recording_auth(
        self,
        monkeypatch: pytest.MonkeyPatch,
        closed_resources: list[str],
    ) -> None:
        monkeypatch.setattr(
            "blitzid.api._app.build_api_auth",
            lambda *_args, **_kwargs: _RecordingAuth(closed_resources),
        )
        monkeypatch.setenv("BLITZID_API_AUTH_REQUIRED", "1")

    @pytest.fixture
    def recording_activity(
        self,
        monkeypatch: pytest.MonkeyPatch,
        closed_resources: list[str],
    ) -> None:
        monkeypatch.setattr(
            "blitzid.api._app.build_activity_sink",
            lambda _url: _RecordingActivity(closed_resources),
        )

    def test_responses_are_no_store_and_nosniff(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            responses = [
                client.get(f"{_API}/health"),
                client.get(f"{_API}/jobs/doesnotexist"),
                client.post(f"{_API}/analyze"),
            ]
        for response in responses:
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["x-content-type-options"] == "nosniff"

    def test_body_limit_rejection_carries_privacy_headers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        big = b"x" * (2 * 1024 * 1024)
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            BLITZID_API_MAX_UPLOAD_MB="1",
        ) as client:
            response = _submit(client, data=big)
        assert response.status_code == 413
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"

    def test_api_cv_threads_are_pinned_and_restored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = cv2.getNumThreads()
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            BLITZID_API_CV_THREADS="3",
        ) as client:
            assert cv2.getNumThreads() == default_intra_op_threads(3)
            assert client.get(f"{_API}/health").status_code == 200
        assert cv2.getNumThreads() == before

    def test_unhandled_500_carries_privacy_headers(self) -> None:
        app = create_app(store=MemoryJobStore(), engines=_stub_engines())

        @app.get("/boom")
        def boom() -> None:
            raise RuntimeError("boom")

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/boom")
        assert response.status_code == 500
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"

    def test_lifespan_start_failure_restores_cv_threads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = cv2.getNumThreads()

        def fail_start(self: Workers) -> None:
            raise RuntimeError("worker start failed")

        monkeypatch.setattr("blitzid.api._app.Workers.start", fail_start)
        app = create_app(store=MemoryJobStore(), engines=_stub_engines())
        with (
            pytest.raises(RuntimeError, match="worker start failed"),
            TestClient(app),
        ):
            pass
        assert cv2.getNumThreads() == before

    def test_lifespan_cropper_failure_closes_api_auth(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recording_auth: None,
        closed_resources: list[str],
    ) -> None:
        def fail_cropper(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("cropper init failed")

        monkeypatch.setattr("blitzid.api._app.DocumentCropper", fail_cropper)
        with (
            pytest.raises(RuntimeError, match="cropper init failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert closed_resources == ["auth"]

    def test_lifespan_activity_failure_closes_api_auth(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recording_auth: None,
        closed_resources: list[str],
    ) -> None:
        def fail_activity(_url: str) -> Any:
            raise RuntimeError("activity sink failed")

        monkeypatch.setattr("blitzid.api._app.build_activity_sink", fail_activity)
        with (
            pytest.raises(RuntimeError, match="activity sink failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert closed_resources == ["auth"]

    def test_lifespan_start_failure_closes_auth_and_activity(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recording_auth: None,
        recording_activity: None,
        closed_resources: list[str],
    ) -> None:
        before = cv2.getNumThreads()

        def fail_start(self: Workers) -> None:
            raise RuntimeError("worker start failed")

        monkeypatch.setattr("blitzid.api._app.Workers.start", fail_start)
        with (
            pytest.raises(RuntimeError, match="worker start failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert cv2.getNumThreads() == before
        assert sorted(closed_resources) == ["activity", "auth"]

    def test_lifespan_workers_failure_closes_auth_and_activity(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recording_auth: None,
        recording_activity: None,
        closed_resources: list[str],
    ) -> None:
        def fail_workers(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("workers init failed")

        monkeypatch.setattr("blitzid.api._app.Workers", fail_workers)
        with (
            pytest.raises(RuntimeError, match="workers init failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert sorted(closed_resources) == ["activity", "auth"]

    def test_lifespan_partial_start_stops_started_threads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created: list[Workers] = []

        def partial_start(workers: Workers) -> None:
            created.append(workers)
            workers._threads[0].start()
            raise RuntimeError("partial start failed")

        monkeypatch.setattr("blitzid.api._app.Workers.start", partial_start)
        monkeypatch.setenv("BLITZID_API_MAX_CONCURRENT_JOBS", "1")
        with (
            pytest.raises(RuntimeError, match="partial start failed"),
            _client(store=MemoryJobStore()),
        ):
            pass
        assert created
        assert not created[0]._threads[0].is_alive()

    def test_malformed_job_id_is_404_without_a_store_lookup(self) -> None:
        class _RecordingStore(MemoryJobStore):
            def get(self, job_id: str, org: str | None = None) -> tuple[str, Any]:
                raise AssertionError("malformed job ids must not query the store")

        with _client(store=_RecordingStore()) as client:
            response = client.get(f"{_API}/jobs/not-a-valid-job-id")
        assert response.status_code == 404
