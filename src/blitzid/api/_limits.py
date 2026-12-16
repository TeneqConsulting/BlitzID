"""Pre-parse request body limits.

The upload routes parse bounded multipart bodies in memory inside a
dependency, but this outer middleware rejects known-oversized bodies
from ``Content-Length`` before any parsing starts and counts streamed
bytes for chunked requests, protecting every route from oversized
bodies.
"""

from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from blitzid.api._routes import LIVENESS_SESSION_ROUTE, VERIFY_ROUTE

#: Multipart boundaries/headers/footer add a small amount over file bytes.
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024
_DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class _BodyTooLarge(Exception):
    """Internal signal raised from the counting receive wrapper."""


def _file_count_for_path(path: str) -> int:
    """Upload file slots the route parses; keeps the body budget per route.

    A route added with more file parts must be listed here or its
    uploads are rejected above the per-file budget mid-stream.
    """
    if path == VERIFY_ROUTE:
        return 2
    if path == LIVENESS_SESSION_ROUTE:
        return 3
    return 1


class BodySizeLimitMiddleware:
    """Reject a request body that cannot fit the route's file budget."""

    def __init__(self, app: ASGIApp, default_limit: int = _DEFAULT_MAX_UPLOAD_BYTES):
        self.app = app
        self.default_limit = default_limit

    def _limit(self, scope: Scope) -> int:
        app = scope.get("app")
        config = getattr(getattr(app, "state", None), "config", None)
        max_upload = getattr(config, "max_upload_bytes", None) or self.default_limit
        files = _file_count_for_path(scope.get("path", ""))
        file_budget = max_upload * files
        return file_budget + min(_MULTIPART_OVERHEAD_BYTES, file_budget)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self._limit(scope)
        headers = dict(scope.get("headers", []))
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                length = None
            if length is not None and length > limit:
                await self._reject(scope, receive, send, limit)
                return

        received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _BodyTooLarge:
            if response_started:
                raise
            await self._reject(scope, receive, send, limit)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        response = JSONResponse(
            {
                "detail": (
                    "request body exceeds the upload limit "
                    f"({limit // (1024 * 1024)} MB)"
                )
            },
            status_code=413,
        )
        await response(scope, receive, send)
