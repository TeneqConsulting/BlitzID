"""Reject request bodies over a fixed cap before anything buffers them.

The Stripe webhook is unauthenticated until its signature is verified,
so an unbounded body must never reach ``await request.body()``. This
mirrors the API's ``blitzid.api._limits.BodySizeLimitMiddleware`` (the
web package does not depend on the API package, so the small guard is
duplicated here): declared lengths are rejected up front and chunked
streams are counted and aborted mid-transfer.
"""

from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

#: Largest accepted request body. The biggest legitimate web payloads
#: are small JSON forms and Stripe webhook events (typically a few KB),
#: so one megabyte leaves generous headroom.
MAX_REQUEST_BODY_BYTES = 1024 * 1024


class _BodyTooLarge(Exception):
    """Raised mid-stream once the byte count passes the cap."""


class BodySizeLimitMiddleware:
    """Reject requests whose body cannot fit :data:`MAX_REQUEST_BODY_BYTES`."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                length = None
            if length is not None and length > self.max_bytes:
                await self._reject(scope, receive, send)
                return

        received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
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
            await self._reject(scope, receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            {"detail": "request body exceeds the size limit"},
            status_code=413,
        )
        await response(scope, receive, send)
