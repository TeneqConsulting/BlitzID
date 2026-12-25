"""Key-cache regressions: prefix registration and reveal hygiene."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import fakeredis
import pytest
import redis

from app.cache import KeyCache


class _TestRedis(fakeredis.FakeRedis):
    def __init__(
        self,
        *,
        fail_sadd: bool = False,
        fail_srem: bool = False,
        fail_ping: bool = False,
        fail_smembers: bool = False,
        fail_pipeline: bool = False,
    ) -> None:
        super().__init__(decode_responses=True)
        self.fail_sadd = fail_sadd
        self.fail_srem = fail_srem
        self.fail_ping = fail_ping
        self.fail_smembers = fail_smembers
        self.fail_pipeline = fail_pipeline

    def sadd(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_sadd:
            raise redis.RedisError("sadd failed")
        return super().sadd(*args, **kwargs)

    def srem(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_srem:
            raise redis.RedisError("srem failed")
        return super().srem(*args, **kwargs)

    def ping(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_ping:
            raise redis.RedisError("ping failed")
        return super().ping(*args, **kwargs)

    def smembers(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_smembers:
            raise redis.RedisError("smembers failed")
        return super().smembers(*args, **kwargs)

    def pipeline(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_pipeline:
            raise redis.RedisError("pipeline failed")
        return super().pipeline(*args, **kwargs)


def test_register_prefix_reports_success() -> None:
    client = _TestRedis()
    cache = KeyCache(client)
    assert cache.register_prefix("abc12345") is True
    assert client.sismember("keyprefixes", "abc12345")


def test_unregister_prefix_reports_success() -> None:
    client = _TestRedis()
    client.sadd("keyprefixes", "abc12345")
    cache = KeyCache(client)
    assert cache.unregister_prefix("abc12345") is True
    assert not client.sismember("keyprefixes", "abc12345")


def test_register_prefix_reports_failure_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache = KeyCache(_TestRedis(fail_sadd=True))
    with caplog.at_level(logging.WARNING):
        assert cache.register_prefix("abc12345") is False
    assert "key prefix registration failed" in caplog.text


def test_unregister_prefix_reports_failure_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache = KeyCache(_TestRedis(fail_srem=True))
    with caplog.at_level(logging.WARNING):
        assert cache.unregister_prefix("abc12345") is False
    assert "key prefix unregistration failed" in caplog.text


@pytest.mark.parametrize(
    ("client_factory", "expected"),
    [
        pytest.param(lambda: _TestRedis(), True, id="available"),
        pytest.param(lambda: _TestRedis(fail_ping=True), False, id="redis-error"),
        pytest.param(lambda: None, False, id="no-client"),
    ],
)
def test_ping_reports_redis_availability(
    client_factory: Callable[[], _TestRedis | None], expected: bool
) -> None:
    assert KeyCache(client_factory()).ping() is expected


def test_pop_reveal_prunes_expired_local_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1000.0
    monkeypatch.setattr("app.cache.time.monotonic", lambda: now)
    cache = KeyCache(None)
    token = cache.store_reveal({"org_id": "org-a", "plaintext": "secret"}, ttl=5)
    now = 1006.0
    assert cache.pop_reveal("missing-token") is None
    assert cache.pop_reveal(token) is None


def test_delete_org_reveals_clears_local_entries_for_org() -> None:
    cache = KeyCache(None)
    token_a = cache.store_reveal({"org_id": "org-a", "plaintext": "secret-a"})
    token_b = cache.store_reveal({"org_id": "org-b", "plaintext": "secret-b"})
    cache.delete_org_reveals("org-a")
    assert cache.pop_reveal(token_a) is None
    assert cache.pop_reveal(token_b) == {
        "org_id": "org-b",
        "plaintext": "secret-b",
    }


def test_delete_org_reveals_clears_redis_entries_for_org() -> None:
    client = _TestRedis()
    cache = KeyCache(client)
    token_a = cache.store_reveal({"org_id": "org-a", "plaintext": "secret-a"})
    token_b = cache.store_reveal({"org_id": "org-b", "plaintext": "secret-b"})
    cache.delete_org_reveals("org-a")
    assert client.exists(f"keyreveal:{token_a}") == 0
    assert client.exists("orgreveals:org-a") == 0
    assert client.exists(f"keyreveal:{token_b}") == 1
    assert client.exists("orgreveals:org-b") == 1
    assert cache.pop_reveal(token_b) == {
        "org_id": "org-b",
        "plaintext": "secret-b",
    }


def test_delete_org_reveals_logs_and_continues_on_redis_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache = KeyCache(_TestRedis(fail_pipeline=True, fail_smembers=True))
    token_a = cache.store_reveal({"org_id": "org-a", "plaintext": "secret-a"})
    token_b = cache.store_reveal({"org_id": "org-b", "plaintext": "secret-b"})
    with caplog.at_level(logging.WARNING):
        cache.delete_org_reveals("org-a")
    assert "key reveal cleanup failed" in caplog.text
    assert cache.pop_reveal(token_a) is None
    assert cache.pop_reveal(token_b) == {
        "org_id": "org-b",
        "plaintext": "secret-b",
    }
