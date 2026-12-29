"""Hosted key lookup, cache, and OrmAuth tenancy tests (no Postgres)."""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from types import ModuleType
from typing import Any

import pytest
import redis
from api_auth_support import (
    KEY_A,
    KEY_A_ROTATED,
    KEY_B,
    OrgFakeAuth,
    _finish_job,
    _org_client,
    _poll_job,
    _submit_job,
    auth_client,
)
from api_fakes import MemoryJobStore, _stub_engines, _tiny_image_bytes
from fastapi.testclient import TestClient

from blitzid.api._app import create_app
from blitzid.api._auth import PostgresApiAuth, build_api_auth

__all__ = ["auth_client"]


def test_same_org_rotated_key_reads_the_result() -> None:
    app = create_app(store=MemoryJobStore(), engines=_stub_engines())
    with TestClient(app) as client:
        app.state.config = replace(app.state.config, auth_required=True)
        app.state.api_auth = OrgFakeAuth()
        job_id = _submit_job(client, KEY_A)
        deadline = time.monotonic() + 5.0
        while True:
            response = _poll_job(client, KEY_A_ROTATED, job_id)
            assert response.status_code == 200
            body = response.json()
            if body.get("status") in ("done", "failed"):
                break
            assert time.monotonic() < deadline, "job did not complete in time"
            time.sleep(0.02)
        assert body["status"] == "done"
        assert "face" in body


def test_owner_still_sees_the_result_on_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        _finish_job(client, job_id)
        assert _poll_job(client, KEY_A, job_id).status_code == 200
        assert _poll_job(client, KEY_A, job_id).status_code == 200
        assert _poll_job(client, KEY_A_ROTATED, job_id).status_code == 200


def test_other_org_gets_404_without_consuming_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        _finish_job(client, job_id)
        intruder = _poll_job(client, KEY_B, job_id)
        unknown = _poll_job(client, KEY_B, "does-not-exist")
        assert intruder.status_code == 404
        assert intruder.json() == unknown.json()
        assert _poll_job(client, KEY_A, job_id).json() == {
            "status": "done",
            "face": {"status": "ok", "faces": []},
        }


def test_other_org_cannot_see_the_job_while_it_is_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        assert _poll_job(client, KEY_B, job_id).status_code == 404
        assert _poll_job(client, KEY_A, job_id).json() == {"status": "queued"}


def test_other_org_cannot_see_the_job_while_it_is_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        assert client.app.state.store.claim() is not None
        assert _poll_job(client, KEY_B, job_id).status_code == 404
        assert _poll_job(client, KEY_A, job_id).json() == {"status": "running"}


def test_other_org_cannot_see_the_job_after_it_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        job_id = _submit_job(client, KEY_A)
        _finish_job(client, job_id)
        assert _poll_job(client, KEY_A, job_id).status_code == 200
        assert _poll_job(client, KEY_A, job_id).status_code == 200
        assert _poll_job(client, KEY_B, job_id).status_code == 404
        assert (
            _poll_job(client, KEY_B, job_id).json()
            == _poll_job(client, KEY_B, "does-not-exist").json()
        )


def test_legacy_job_without_an_owner_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        store = client.app.state.store
        store.submit("legacy-job", _tiny_image_bytes(), ["face"])
        claimed = store.claim()
        assert claimed is not None
        store.write_result(claimed.job_id, claimed.token, {"state": "done"})
        assert _poll_job(client, KEY_A, "legacy-job").status_code == 404
        assert store.get("legacy-job").status == "done"


def test_organization_comes_from_the_key_not_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _org_client(monkeypatch) as client:
        response = client.post(
            "/v1/analyze",
            files={"image": ("doc.png", _tiny_image_bytes(), "image/png")},
            data={"types": "face", "org": "org-b"},
            headers={"Authorization": KEY_A, "X-Organization": "org-b"},
        )
        assert response.status_code == 202
        _finish_job(client, response.json()["job_id"])
        assert _poll_job(client, KEY_B, response.json()["job_id"]).status_code == 404
        assert _poll_job(client, KEY_A, response.json()["job_id"]).json() == {
            "status": "done",
            "face": {"status": "ok", "faces": []},
        }


def test_health_with_missing_auth_resolver_is_degraded(
    auth_client: TestClient,
) -> None:
    auth_client.app.state.api_auth = None
    response = auth_client.get("/v1/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_auth_pool_bounds_statements(monkeypatch: pytest.MonkeyPatch) -> None:
    """The auth pool sets a statement and connect timeout like the
    activity pool, so a slow aggregate cannot hold a slot forever."""
    captured: dict[str, Any] = {}

    class _RecordingPool:
        def __init__(self, database_url: str, **kwargs: Any) -> None:
            captured["database_url"] = database_url
            captured["kwargs"] = kwargs

        def open(self, wait: bool = False) -> None:
            return None

        def connection(self) -> Any:
            raise redis.RedisError("no database in unit tests")

        def close(self) -> None:
            return None

    rows_module = ModuleType("psycopg.rows")
    rows_module.dict_row = object()
    psycopg_module = ModuleType("psycopg")
    psycopg_module.Error = type("Error", (Exception,), {})
    psycopg_module.rows = rows_module
    pool_module = ModuleType("psycopg_pool")
    pool_module.ConnectionPool = _RecordingPool
    monkeypatch.setitem(sys.modules, "psycopg", psycopg_module)
    monkeypatch.setitem(sys.modules, "psycopg.rows", rows_module)
    monkeypatch.setitem(sys.modules, "psycopg_pool", pool_module)

    build_api_auth("postgresql://db/test", "redis://localhost:6379/0")
    # psycopg_pool forwards its own ``kwargs`` argument to connections.
    connection_kwargs = captured["kwargs"]["kwargs"]
    assert connection_kwargs["options"] == "-c statement_timeout=5000"
    assert connection_kwargs["connect_timeout"] == 2
    assert captured["kwargs"]["max_size"] == 4


def test_record_usage_isolates_a_failing_endpoint_write() -> None:
    events: list[tuple[str, str]] = []

    class _Tx:
        def __init__(self, conn: _Connection) -> None:
            self.conn = conn

        def __enter__(self) -> _Tx:
            return self

        def __exit__(self, exc_type: Any, exc: Any, _tb: Any) -> bool:
            query = self.conn.last_query
            events.append(("rollback" if exc_type else "commit", query))
            return False

    class _Cursor:
        def __init__(self, conn: _Connection) -> None:
            self.conn = conn

        def __enter__(self) -> _Cursor:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, query: str, params: tuple[Any, ...] | None = None) -> None:
            self.conn.last_query = query
            if "usage_endpoint_daily" in query:
                raise RuntimeError("endpoint write failed")

    class _Connection:
        def __init__(self) -> None:
            self.last_query = ""

        def __enter__(self) -> _Connection:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def cursor(self) -> _Cursor:
            return _Cursor(self)

        def transaction(self) -> _Tx:
            return _Tx(self)

    class _Pool:
        def __init__(self) -> None:
            self.conn = _Connection()

        def connection(self) -> _Connection:
            return self.conn

    auth = object.__new__(PostgresApiAuth)
    auth._pool = _Pool()
    record = {"org_id": "org-a", "key_id": "key-a"}
    auth.record_usage(record, datetime.now(UTC), endpoint="/v1/analyze")
    committed = [q for status, q in events if status == "commit"]
    assert any("usage_daily" in query for query in committed)
    assert any("api_keys" in query for query in committed)
    assert any(
        status == "rollback" and "usage_endpoint_daily" in q for status, q in events
    )
