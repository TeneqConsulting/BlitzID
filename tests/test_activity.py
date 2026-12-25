"""Dashboard activity metrics: classification, recording, retention."""

from __future__ import annotations

import importlib
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient
from test_api import (
    MemoryJobStore,
    _BrokenStore,
    _stub_engines,
    _tiny_image_bytes,
)
from test_api_auth import KEY_A, KEY_B, VALID_KEY, FakeAuth, OrgFakeAuth

from blitzid.api._activity import (
    ANALYTICS_RETENTION_DAYS,
    PostgresActivitySink,
    classify_analysis,
    classify_response,
)
from blitzid.api._app import create_app
from blitzid.api._auth import SaasError
from blitzid.api._config import ApiConfig
from blitzid.api._liveness import ChallengeStore
from blitzid.api._workers import Workers


class FakeSink:
    """ActivitySink fake capturing recorded events."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, str, bool]] = []
        self.analyses: list[tuple[str, str, str]] = []

    def record_request(
        self,
        day: date,
        org_id: str,
        route_template: str,
        category: str,
        accepted_202: bool,
    ) -> None:
        self.requests.append((org_id, route_template, category, accepted_202))

    def record_analysis(
        self,
        day: date,
        org_id: str,
        route_template: str,
        outcome: str,
    ) -> None:
        self.analyses.append((org_id, route_template, outcome))


class ExplodingSink(FakeSink):
    """ActivitySink fake failing every write."""

    def record_request(
        self,
        day: date,
        org_id: str,
        route_template: str,
        category: str,
        accepted_202: bool,
    ) -> None:
        raise RuntimeError("metrics backend down")

    def record_analysis(
        self,
        day: date,
        org_id: str,
        route_template: str,
        outcome: str,
    ) -> None:
        raise RuntimeError("metrics backend down")


@contextmanager
def _activity_client(
    sink: FakeSink,
    auth: Any = None,
    auth_required: bool = True,
    engines: Any = None,
) -> Iterator[TestClient]:
    app = create_app(
        store=MemoryJobStore(),
        engines=engines if engines is not None else _stub_engines(),
        activity=sink,
        challenges=ChallengeStore(fakeredis.FakeRedis(decode_responses=True)),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.config = replace(app.state.config, auth_required=auth_required)
        app.state.api_auth = auth if auth is not None else FakeAuth()
        yield client


def _upload(client: TestClient, types: str = "face") -> Any:
    return client.post(
        "/v1/analyze",
        files={"image": ("doc.png", _tiny_image_bytes(), "image/png")},
        data={"types": types},
        headers={"Authorization": VALID_KEY},
    )


def _worker_config() -> ApiConfig:
    return ApiConfig(
        redis_url="redis://localhost:6379/0",
        max_upload_bytes=20 * 1024 * 1024,
        ttl_seconds=900,
        max_queued=50,
        max_concurrent=0,
        lease_seconds=120,
    )


class TestClassification:
    @pytest.mark.parametrize(
        ("status", "code", "expected"),
        [
            (200, None, "success_2xx"),
            (201, None, "success_2xx"),
            (202, None, "success_2xx"),
            (400, None, "invalid_input"),
            (413, None, "invalid_input"),
            (415, None, "invalid_input"),
            (422, None, "invalid_input"),
            (429, "rate_limited", "rate_limited"),
            (429, "auth_rate_limited", "rate_limited"),
            (429, "quota_exceeded", "quota_limited"),
            (429, None, "other"),
            (500, None, "service_error_5xx"),
            (503, None, "service_error_5xx"),
            (503, "rate_limit_unavailable", "service_error_5xx"),
            (503, "auth_unavailable", "service_error_5xx"),
            (400, "engine_unavailable", "other"),
            (401, "invalid_api_key", "other"),
            (403, "plan_required", "other"),
            (404, None, "other"),
            (410, None, "other"),
        ],
    )
    def test_status_and_known_codes_map_to_one_category(
        self, status: int, code: str | None, expected: str
    ) -> None:
        assert classify_response(status, code) == expected

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            ({"state": "failed", "error": "boom"}, "failed"),
            ({"state": "done", "face": {"faces": []}}, "completed"),
            ({"state": "done"}, "failed"),
            (
                {"state": "done", "face": {"faces": []}, "mrz": {"error": "no mrz"}},
                "partial",
            ),
            (
                {"state": "done", "mrz": {"error": "x"}, "ocr": {"error": "y"}},
                "failed",
            ),
            ({"state": "done", "consistency": {"verdict": "mismatch"}}, "completed"),
            ({"state": "done", "face": {"error": "malformed section"}}, "failed"),
            (
                {
                    "state": "done",
                    "pages": [
                        {"page": 1, "mrz": {"record": {}}},
                        {"page": 2, "mrz": {"record": {}}},
                    ],
                },
                "completed",
            ),
            (
                {
                    "state": "done",
                    "pages": [
                        {"page": 1, "mrz": {"record": {}}},
                        {"page": 2, "mrz": {"error": "x"}},
                    ],
                },
                "partial",
            ),
            (
                {
                    "state": "done",
                    "pages": [{"page": 1, "mrz": {"error": "x"}}],
                },
                "failed",
            ),
            ({"state": "done", "pages": []}, "failed"),
        ],
    )
    def test_terminal_job_results_map_to_one_outcome(
        self, result: dict[str, Any], expected: str
    ) -> None:
        assert classify_analysis(result) == expected


class TestRequestRecording:
    def test_successful_request_is_recorded_for_its_organization(self) -> None:
        sink = FakeSink()
        with _activity_client(sink) as client:
            response = client.post(
                "/v1/liveness/challenge", headers={"Authorization": VALID_KEY}
            )
        assert response.status_code == 200
        assert sink.requests == [
            ("org-test", "/v1/liveness/challenge", "success_2xx", False)
        ]

    def test_accepted_submission_is_recorded_as_accepted_202(self) -> None:
        sink = FakeSink()
        with _activity_client(sink) as client:
            response = _upload(client)
        assert response.status_code == 202
        assert sink.requests == [("org-test", "/v1/analyze", "success_2xx", True)]

    def test_invalid_input_is_recorded(self) -> None:
        sink = FakeSink()
        with _activity_client(sink) as client:
            response = _upload(client, types="lipsum")
        assert response.status_code == 422
        assert sink.requests == [("org-test", "/v1/analyze", "invalid_input", False)]

    def test_chunked_oversized_body_is_recorded_as_invalid_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_API_MAX_UPLOAD_MB", "1")
        sink = FakeSink()

        def chunks() -> Iterator[bytes]:
            yield b"x" * (3 * 1024 * 1024)

        with _activity_client(sink) as client:
            response = client.post(
                "/v1/analyze",
                content=chunks(),
                headers={
                    "Authorization": VALID_KEY,
                    "Content-Type": "multipart/form-data; boundary=b",
                },
            )
        assert response.status_code == 413
        assert sink.requests == [("org-test", "/v1/analyze", "invalid_input", False)]

    @pytest.mark.parametrize(
        ("code", "category"),
        [("rate_limited", "rate_limited"), ("quota_exceeded", "quota_limited")],
    )
    def test_rate_and_quota_hits_use_the_error_code(
        self, code: str, category: str
    ) -> None:
        sink = FakeSink()
        auth = FakeAuth(SaasError(429, code, "slow down", org_id="org-test"))
        with _activity_client(sink, auth=auth) as client:
            response = _upload(client)
        assert response.status_code == 429
        assert sink.requests == [("org-test", "/v1/analyze", category, False)]

    def test_unauthenticated_requests_are_never_attributed(self) -> None:
        sink = FakeSink()
        with _activity_client(sink) as client:
            response = client.post(
                "/v1/analyze",
                headers={"Authorization": "Bearer blz_live_unknown1." + "s" * 43},
            )
        assert response.status_code == 401
        assert sink.requests == []

    def test_job_polls_and_health_checks_are_excluded(self) -> None:
        sink = FakeSink()
        with _activity_client(sink) as client:
            assert client.get("/v1/health").status_code == 200
            poll = client.get("/v1/jobs/some-job", headers={"Authorization": VALID_KEY})
            assert poll.status_code in {200, 404, 410}
        assert sink.requests == []

    def test_self_hosted_requests_record_nothing(self) -> None:
        sink = FakeSink()
        with _activity_client(sink, auth_required=False) as client:
            response = client.post("/v1/liveness/challenge")
        assert response.status_code == 200
        assert sink.requests == []

    def test_missing_engine_is_not_counted_as_invalid_input(self) -> None:
        sink = FakeSink()
        engines = replace(_stub_engines(), verifier=None)
        with _activity_client(sink, engines=engines) as client:
            response = client.post(
                "/v1/verify",
                files={
                    "image1": ("a.png", _tiny_image_bytes(), "image/png"),
                    "image2": ("b.png", _tiny_image_bytes(), "image/png"),
                },
                headers={"Authorization": VALID_KEY},
            )
        assert response.status_code == 400
        assert sink.requests == [("org-test", "/v1/verify", "other", False)]

    def test_service_errors_are_recorded(self) -> None:
        sink = FakeSink()
        app = create_app(store=_BrokenStore(), engines=_stub_engines(), activity=sink)
        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.config = replace(app.state.config, auth_required=True)
            app.state.api_auth = FakeAuth()
            response = _upload(client)
        assert response.status_code == 503
        assert sink.requests == [
            ("org-test", "/v1/analyze", "service_error_5xx", False)
        ]

    def test_unhandled_failures_are_recorded_as_service_errors(self) -> None:
        sink = FakeSink()
        engines = _stub_engines(faces=RuntimeError())
        with _activity_client(sink, engines=engines) as client:
            response = client.post(
                "/v1/verify",
                files={
                    "image1": ("a.png", _tiny_image_bytes(), "image/png"),
                    "image2": ("b.png", _tiny_image_bytes(), "image/png"),
                },
                headers={"Authorization": VALID_KEY},
            )
        assert response.status_code == 500
        assert sink.requests == [("org-test", "/v1/verify", "service_error_5xx", False)]

    def test_metrics_failure_does_not_fail_the_request(self) -> None:
        with _activity_client(ExplodingSink()) as client:
            response = client.post(
                "/v1/liveness/challenge", headers={"Authorization": VALID_KEY}
            )
        assert response.status_code == 200

    def test_requests_are_recorded_under_their_own_organization(self) -> None:
        sink = FakeSink()
        app = create_app(store=MemoryJobStore(), engines=_stub_engines(), activity=sink)
        with TestClient(app) as client:
            app.state.config = replace(app.state.config, auth_required=True)
            app.state.api_auth = OrgFakeAuth()
            client.post("/v1/liveness/challenge", headers={"Authorization": KEY_A})
            client.post("/v1/liveness/challenge", headers={"Authorization": KEY_B})
        assert [entry[0] for entry in sink.requests] == ["org-a", "org-b"]


class TestAnalysisRecording:
    def test_outcome_is_counted_once_when_the_result_is_recorded(self) -> None:
        sink = FakeSink()
        store = MemoryJobStore()
        workers = Workers(store, _stub_engines(), _worker_config(), sink)
        store.submit("job", _tiny_image_bytes(), ["face"], "org-a")
        claimed = store.claim()
        assert claimed is not None and claimed.org == "org-a"
        workers._execute(claimed)
        snapshot = store.get("job", "org-a")
        assert snapshot.status == "done"
        store.get("job", "org-a")
        assert sink.analyses == [("org-a", "/v1/analyze", "completed")]

    def test_retried_job_is_counted_once_when_its_result_is_recorded(self) -> None:
        sink = FakeSink()
        store = MemoryJobStore(lease_seconds=1)
        workers = Workers(store, _stub_engines(), _worker_config(), sink)
        store.submit("job", _tiny_image_bytes(), ["face"], "org-a")
        first = store.claim()
        assert first is not None
        store._claims["job"] = (first.token, time.monotonic() - 1.0)
        assert store.sweep() == 1
        workers._execute(first)
        assert sink.analyses == []
        second = store.claim()
        assert second is not None
        workers._execute(second)
        assert sink.analyses == [("org-a", "/v1/analyze", "completed")]

    def test_jobs_without_an_organization_are_not_attributed(self) -> None:
        sink = FakeSink()
        store = MemoryJobStore()
        workers = Workers(store, _stub_engines(), _worker_config(), sink)
        store.submit("job", _tiny_image_bytes(), ["face"])
        claimed = store.claim()
        assert claimed is not None and claimed.org is None
        workers._execute(claimed)
        assert sink.analyses == []

    def test_each_organization_counts_its_own_jobs(self) -> None:
        sink = FakeSink()
        store = MemoryJobStore()
        workers = Workers(store, _stub_engines(), _worker_config(), sink)
        store.submit("job-a", _tiny_image_bytes(), ["face"], "org-a")
        store.submit("job-b", _tiny_image_bytes(), ["face"], "org-b")
        for _ in range(2):
            claimed = store.claim()
            assert claimed is not None
            workers._execute(claimed)
        assert sorted(sink.analyses) == [
            ("org-a", "/v1/analyze", "completed"),
            ("org-b", "/v1/analyze", "completed"),
        ]

    def test_analysis_metric_failure_does_not_lose_the_result(self) -> None:
        store = MemoryJobStore()
        workers = Workers(store, _stub_engines(), _worker_config(), ExplodingSink())
        store.submit("job", _tiny_image_bytes(), ["face"], "org-a")
        claimed = store.claim()
        assert claimed is not None
        workers._execute(claimed)
        assert store.get("job", "org-a").status == "done"


class FakeCursor:
    """psycopg cursor stand-in logging executed statements."""

    def __init__(self, pool: FakePool) -> None:
        self._pool = pool
        self.rowcount = 2

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self._pool.log.append((" ".join(sql.split()), params))
        if self._pool.fail_all:
            raise RuntimeError("database down")
        if sql.lstrip().startswith("DELETE") and self._pool.fail_deletes:
            self._pool.fail_deletes -= 1
            raise RuntimeError("database down")


class FakeConnection:
    def __init__(self, pool: FakePool) -> None:
        self._pool = pool

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def cursor(self) -> FakeCursor:
        return FakeCursor(self._pool)


class FakePool:
    """ConnectionPool stand-in capturing SQL and simulating failures."""

    def __init__(self, fail_deletes: int = 0, fail_all: bool = False) -> None:
        self.log: list[tuple[str, tuple[Any, ...]]] = []
        self.fail_deletes = fail_deletes
        self.fail_all = fail_all

    def connection(self) -> FakeConnection:
        return FakeConnection(self)

    def close(self) -> None:
        pass


def _fake_sink(pool: FakePool) -> PostgresActivitySink:
    sink = object.__new__(PostgresActivitySink)
    sink._pool = pool
    sink._purge_lock = threading.Lock()
    sink._purged_on = None
    return sink


class TestRetention:
    def test_documented_retention_window_is_90_days(self) -> None:
        assert ANALYTICS_RETENTION_DAYS == 90

    def test_purge_deletes_rows_older_than_the_retention_window(self) -> None:
        pool = FakePool()
        sink = _fake_sink(pool)
        today = date(2026, 12, 7)
        assert sink.purge_expired(today) == 4
        cutoff = today - timedelta(days=ANALYTICS_RETENTION_DAYS)
        deletes = [entry for entry in pool.log if entry[0].startswith("DELETE")]
        assert deletes == [
            ("DELETE FROM api_request_daily WHERE day < %s", (cutoff,)),
            ("DELETE FROM analysis_outcome_daily WHERE day < %s", (cutoff,)),
        ]

    def test_purge_retries_after_a_failure_then_throttles(self) -> None:
        pool = FakePool(fail_deletes=1)
        sink = _fake_sink(pool)
        day = date(2026, 12, 7)
        sink.record_request(day, "org-1", "/v1/analyze", "success_2xx", False)
        sink.record_request(day, "org-1", "/v1/analyze", "success_2xx", False)
        deletes = [entry for entry in pool.log if entry[0].startswith("DELETE")]
        assert len(deletes) == 3
        sink.record_request(day, "org-1", "/v1/analyze", "success_2xx", False)
        deletes = [entry for entry in pool.log if entry[0].startswith("DELETE")]
        assert len(deletes) == 3


class TestSinkConstruction:
    def test_pool_receives_the_database_url_and_bounded_timeouts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The pool must get a real conninfo string and short timeouts.

        Guards the unparseable ``str(conninfo_to_dict(...))`` conninfo
        regression, which no fake-pool test can see.
        """
        created: dict[str, Any] = {}

        class _Pool:
            def __init__(self, conninfo: Any, **options: Any) -> None:
                created["conninfo"] = conninfo
                created["options"] = options

            def open(self, wait: bool = True) -> None:
                created["open_wait"] = wait

            def close(self) -> None:
                pass

        def fake_import(name: str) -> Any:
            if name == "psycopg_pool":
                return SimpleNamespace(ConnectionPool=_Pool)
            return SimpleNamespace(dict_row=object())

        monkeypatch.setattr(importlib, "import_module", fake_import)
        sink = PostgresActivitySink("postgresql://user:pass@localhost:5432/blitzid")
        sink.close()
        assert created["conninfo"] == "postgresql://user:pass@localhost:5432/blitzid"
        assert created["options"]["timeout"] == 2
        assert created["options"]["max_size"] == 4
        assert created["options"]["open"] is False
        assert created["open_wait"] is False
        connect_options = created["options"]["kwargs"]
        assert connect_options["connect_timeout"] == 2
        assert connect_options["options"] == "-c statement_timeout=5000"
        assert set(connect_options) == {
            "row_factory",
            "application_name",
            "connect_timeout",
            "options",
        }


class TestAggregateWrites:
    def test_record_request_upserts_the_category_counters(self) -> None:
        pool = FakePool()
        sink = _fake_sink(pool)
        sink.record_request(
            date(2026, 12, 7), "org-1", "/v1/analyze", "success_2xx", True
        )
        sql, params = pool.log[0]
        assert sql.startswith("INSERT INTO api_request_daily")
        assert "ON CONFLICT (org_id, day, route_template) DO UPDATE SET" in sql
        assert params == (
            "org-1",
            date(2026, 12, 7),
            "/v1/analyze",
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
        )

    def test_record_analysis_upserts_the_outcome_counter(self) -> None:
        pool = FakePool()
        sink = _fake_sink(pool)
        sink.record_analysis(date(2026, 12, 7), "org-1", "/v1/analyze", "partial")
        sql, params = pool.log[0]
        assert sql.startswith("INSERT INTO analysis_outcome_daily")
        assert params == (
            "org-1",
            date(2026, 12, 7),
            "/v1/analyze",
            0,
            1,
            0,
            0,
            1,
            0,
        )

    def test_write_failures_are_swallowed(self) -> None:
        sink = _fake_sink(FakePool(fail_all=True))
        sink.record_request(
            date(2026, 12, 7), "org-1", "/v1/analyze", "success_2xx", False
        )
        sink.record_analysis(date(2026, 12, 7), "org-1", "/v1/analyze", "completed")
