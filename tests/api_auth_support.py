"""Shared fake auth resolvers, pools, and helpers for auth tests."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import fakeredis
import pytest
import redis
from api_fakes import MemoryJobStore, _stub_engines, _tiny_image_bytes
from fastapi.testclient import TestClient

from blitzid.api import _auth
from blitzid.api._app import create_app
from blitzid.api._auth import SaasError
from blitzid.api._config import ApiConfig
from blitzid.api._liveness import ChallengeStore

VALID_KEY = "Bearer blz_live_abcdefgh." + "s" * 43
KEY_A = "Bearer blz_live_keyaaaa." + "s" * 43
KEY_A_ROTATED = "Bearer blz_live_keyaaaa." + "t" * 43
KEY_B = "Bearer blz_live_keybbbb." + "s" * 43


class FakeAuth:
    def __init__(self, error: SaasError | None = None, ready: bool = True) -> None:
        self.error = error
        self.ready_value = ready
        self.charge_flags: list[bool] = []
        self.rate_flags: list[bool] = []

    def authenticate_and_enforce(
        self,
        authorization: str | None,
        charge_quota: bool = True,
        charge_rate: bool = True,
    ) -> tuple[dict[str, Any], datetime, None]:
        self.charge_flags.append(charge_quota)
        self.rate_flags.append(charge_rate)
        if self.error is not None:
            raise self.error
        if authorization != VALID_KEY:
            raise SaasError(401, "invalid_api_key", "Invalid API key.")
        return (
            {"key_id": "key-id", "org_id": "org-test"},
            datetime(2027, 1, 1, tzinfo=UTC),
            None,
        )

    def record_usage(
        self, record: dict[str, Any], now: datetime, endpoint: str = ""
    ) -> None:
        pass

    def ready(self) -> bool:
        return self.ready_value


def _challenge_store() -> ChallengeStore:
    """A fakeredis-backed challenge store (no Redis server)."""
    return ChallengeStore(fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def auth_client() -> Any:
    app = create_app(
        store=MemoryJobStore(),
        engines=_stub_engines(),
        challenges=_challenge_store(),
    )
    with TestClient(app) as client:
        app.state.config = replace(app.state.config, auth_required=True)
        app.state.api_auth = FakeAuth()
        yield client


class UsageFakeAuth(FakeAuth):
    def __init__(self) -> None:
        super().__init__()
        self.recorded: list[tuple[dict[str, Any], datetime, str]] = []

    def authenticate_and_enforce(
        self,
        authorization: str | None,
        charge_quota: bool = True,
        charge_rate: bool = True,
    ) -> tuple[dict[str, Any], datetime, None]:
        self.charge_flags.append(charge_quota)
        self.rate_flags.append(charge_rate)
        return (
            {"key_id": "key_id", "org_id": "org-test"},
            datetime(2027, 1, 1, tzinfo=UTC),
            None,
        )

    def record_usage(
        self, record: dict[str, Any], now: datetime, endpoint: str = ""
    ) -> None:
        self.recorded.append((record, now, endpoint))


class _CrashingIncrRedis:
    """Delegates to Redis but drops the link after a direct INCR."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def incr(self, name: str) -> int:
        self._inner.incr(name)
        raise redis.ConnectionError("connection lost")


def _record(prefix: str) -> dict[str, Any]:
    return {
        "key_id": f"key-{prefix}",
        "org_id": f"org-{prefix}",
        "prefix": prefix,
        "secret_hash": _auth._hash_secret("s" * 43),
        "revoked_at": None,
        "expires_at": None,
        "plan": "free",
        "subscription_status": "free",
        "current_period_end": None,
        "cancel_at": None,
        "grace_until": None,
        "plan_changed_at": None,
        "usage_base": 0,
    }


class _FakeCursor:
    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, _query: str) -> None:
        return None

    def fetchall(self) -> list[tuple[str]]:
        return [("livepref",)]


class _FakeConnection:
    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor()


class _FakePool:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error

    def connection(self) -> _FakeConnection:
        if self._error is not None:
            raise self._error
        return _FakeConnection()


def _load_web_module(name: str) -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "web" / "app" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"web_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class OrgFakeAuth:
    """Fake resolver binding whole keys to organizations."""

    _ORG_BY_KEY: ClassVar[dict[str, str]] = {
        KEY_A: "org-a",
        KEY_A_ROTATED: "org-a",
        KEY_B: "org-b",
    }

    def authenticate_and_enforce(
        self,
        authorization: str | None,
        charge_quota: bool = True,
        charge_rate: bool = True,
    ) -> tuple[dict[str, Any], datetime, None]:
        org = self._ORG_BY_KEY.get(authorization or "")
        if org is None:
            raise SaasError(401, "invalid_api_key", "Invalid API key.")
        return (
            {"key_id": "key-id", "org_id": org},
            datetime(2027, 1, 1, tzinfo=UTC),
            None,
        )

    def record_usage(
        self, record: dict[str, Any], now: datetime, endpoint: str = ""
    ) -> None:
        pass

    def ready(self) -> bool:
        return True


@contextmanager
def _org_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Auth-enabled client with workers disabled for deterministic jobs."""
    monkeypatch.delenv("BLITZID_API_MAX_CONCURRENT_JOBS", raising=False)
    config = replace(ApiConfig.from_env(), max_concurrent=0)
    app = create_app(store=MemoryJobStore(), engines=_stub_engines(), config=config)
    with TestClient(app) as client:
        app.state.config = replace(app.state.config, auth_required=True)
        app.state.api_auth = OrgFakeAuth()
        yield client


def _submit_job(client: TestClient, key: str) -> str:
    response = client.post(
        "/v1/analyze",
        files={"image": ("doc.png", _tiny_image_bytes(), "image/png")},
        data={"types": "face"},
        headers={"Authorization": key},
    )
    assert response.status_code == 202
    return response.json()["job_id"]


def _poll_job(client: TestClient, key: str, job_id: str) -> Any:
    return client.get(f"/v1/jobs/{job_id}", headers={"Authorization": key})


def _finish_job(client: TestClient, job_id: str) -> None:
    """Run the queued job to a stored result without any client read."""
    store = client.app.state.store
    claimed = store.claim()
    assert claimed is not None and claimed.job_id == job_id
    store.write_result(
        claimed.job_id,
        claimed.token,
        {"state": "done", "face": {"status": "ok", "faces": []}},
    )
