"""Tests for the web request body size limit (S1)."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.body_limit import BodySizeLimitMiddleware


def _app(limit: int, seen: list[int] | None = None) -> FastAPI:
    app = FastAPI()
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=limit)

    @app.post("/echo")
    async def echo(request: Request) -> dict[str, int]:
        if seen is not None:
            seen.append(1)
        return {"bytes": len(await request.body())}

    return app


def test_declared_oversized_body_rejected_before_the_handler() -> None:
    seen: list[int] = []
    response = TestClient(_app(1024, seen)).post("/echo", content=b"x" * 4096)
    assert response.status_code == 413
    assert seen == []


def test_chunked_oversized_body_aborted_while_streaming() -> None:
    def chunks() -> Iterator[bytes]:
        for _ in range(8):
            yield b"x" * 512

    response = TestClient(_app(1024)).post("/echo", content=chunks())
    assert response.status_code == 413


def test_small_body_passes_through() -> None:
    response = TestClient(_app(1024)).post("/echo", content=b"x" * 16)
    assert response.status_code == 200
    assert response.json() == {"bytes": 16}
