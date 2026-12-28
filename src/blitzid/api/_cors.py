"""Narrow CORS support for browser-direct API calls.

Browser origins are opt-in through ``BLITZID_API_CORS_ORIGINS`` (a
comma-separated list). Requests without an ``Origin`` header — every
server-to-server call — pass through untouched.
"""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import SplitResult, urlsplit

from starlette.datastructures import Headers
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_ALLOWED_METHODS = "GET, POST, OPTIONS"
_ALLOWED_HEADERS = "Authorization, Content-Type"
_PREFLIGHT_MAX_AGE = "600"


def _netloc(parsed: SplitResult) -> str:
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    port = parsed.port
    default_port = (scheme == "http" and port == 80) or (
        scheme == "https" and port == 443
    )
    if port is None or default_port:
        return host
    return f"{host}:{port}"


def normalize_origin(raw: str) -> str:
    """Canonicalize one origin: lowercase, no trailing slash/default port."""
    origin = raw.strip().rstrip("/")
    if not origin or origin == "*":
        return origin
    parsed = urlsplit(origin)
    if not (parsed.scheme and parsed.netloc):
        return origin
    return f"{parsed.scheme.lower()}://{_netloc(parsed)}"


def _origin_key(raw: str) -> str | None:
    try:
        return normalize_origin(raw)
    except ValueError:
        return None


def parse_cors_origins(raw: str) -> frozenset[str]:
    """Split ``BLITZID_API_CORS_ORIGINS`` into normalized origin strings.

    Scheme and host are lowercased and default ports stripped because
    browser origins omit them; a mismatch would otherwise silently never
    match. ``*`` allows every browser origin.
    """
    return frozenset(
        origin for part in raw.split(",") if (origin := normalize_origin(part))
    )


def _with_cors_headers(message: Message, origin: str) -> Message:
    """Return a response-start message carrying the CORS origin headers."""
    headers = list(message.get("headers", []))
    headers.append((b"access-control-allow-origin", origin.encode("ascii")))
    if not any(
        name.lower() == b"vary" and b"origin" in value.lower()
        for name, value in headers
    ):
        headers.append((b"vary", b"Origin"))
    return {**message, "headers": headers}


def cors_headers_for(
    origin: str | None, allowed_origins: Iterable[str]
) -> dict[str, str]:
    """Response headers that authorize *origin*, or an empty mapping.

    Used by the CORS middleware and by responses emitted outside the
    middleware stack (the unhandled-error handler), so both grant the
    same origins through the same check.
    """
    if origin is None:
        return {}
    allowed = frozenset(allowed_origins)
    if "*" in allowed:
        return {"Access-Control-Allow-Origin": "*", "Vary": "Origin"}
    key = _origin_key(origin)
    if key is None or key not in allowed:
        return {}
    return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}


class ApiCorsMiddleware:
    """Allow the configured web origins to call the API from a browser.

    Holds only immutable state after construction, so one instance is safe
    to share across concurrent requests.
    """

    def __init__(self, app: ASGIApp, allowed_origins: Iterable[str] = ()) -> None:
        self._app = app
        self._allowed = frozenset(
            origin
            for item in allowed_origins
            if (origin := _origin_key(item)) is not None
        )
        self._allow_any = "*" in self._allowed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        origin_key = _origin_key(origin) if origin is not None else None
        if (
            origin is None
            or origin_key is None
            or (not self._allow_any and origin_key not in self._allowed)
        ):
            await self._app(scope, receive, send)
            return
        allow_origin = "*" if self._allow_any else origin
        if scope["method"] == "OPTIONS" and headers.get(
            "access-control-request-method"
        ):
            response = Response(
                status_code=204,
                headers={
                    "Access-Control-Allow-Origin": allow_origin,
                    "Access-Control-Allow-Methods": _ALLOWED_METHODS,
                    "Access-Control-Allow-Headers": _ALLOWED_HEADERS,
                    "Access-Control-Max-Age": _PREFLIGHT_MAX_AGE,
                    "Vary": "Origin",
                },
            )
            await response(scope, receive, send)
            return

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                message = _with_cors_headers(message, allow_origin)
            await send(message)

        await self._app(scope, receive, send_wrapper)
