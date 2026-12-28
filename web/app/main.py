"""FastAPI entrypoint for the BlitzID website and hosted dashboard."""

from __future__ import annotations

import secrets
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

import redis
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app import auth
from app.billing import BillingGateway, NullBilling
from app.billing_stripe import StripeBilling
from app.body_limit import BodySizeLimitMiddleware
from app.cache import KeyCache
from app.config import STATIC_DIR, Settings
from app.db import Database
from app.routes import account, dashboard, docs, pages, playground, webhooks
from app.routes import auth as auth_routes
from app.routes import billing as billing_routes
from app.templating import render_page


# Avatar images come from the OAuth providers' CDNs; inline styles cover the
# template-bound chart bars and the docs bundle's injected theme CSS.
# Browser-direct playground calls need the API origin in connect-src.
def _csp(settings: Settings) -> str:
    parsed = urlsplit(settings.api_public_url)
    api_origin = (
        f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else ""
    )
    connect_src = "'self'" + (f" {api_origin}" if api_origin else "")
    return (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob: https://avatars.githubusercontent.com "
        "https://*.googleusercontent.com; "
        "media-src 'self' blob:; "
        "font-src 'self'; "
        f"connect-src {connect_src}; "
        "form-action 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "object-src 'none'"
    )


#: Values a copied example file or careless deployment might leave in
#: place; none of them may sign production session cookies.
_PLACEHOLDER_SECRETS = frozenset(
    {"change-me", "changeme", "secret", "password", "blitzid", "session-secret"}
)

#: Session cookies carry the user id, org id, and CSRF state, so the
#: signing secret must have real entropy (``openssl rand -hex 32``).
_MIN_SESSION_SECRET_LENGTH = 32


def _set_security_headers(request: Request, response: Response) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault(
        "Content-Security-Policy", _csp(request.app.state.settings)
    )
    if request.url.path.startswith(("/login", "/dashboard", "/billing", "/auth")):
        response.headers["Cache-Control"] = "no-store"
    elif request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"


def _validate_production_settings(resolved: Settings) -> None:
    if resolved.environment != "production":
        return
    secret = resolved.session_secret
    if not secret:
        raise RuntimeError("SESSION_SECRET must be set in production")
    cleaned = secret.strip()
    if (
        not cleaned
        or cleaned.lower() in _PLACEHOLDER_SECRETS
        or len(cleaned) < _MIN_SESSION_SECRET_LENGTH
    ):
        raise RuntimeError(
            "SESSION_SECRET must be a strong random value in production "
            "(generate one with: openssl rand -hex 32)"
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the site with optional settings (tests inject their own)."""
    resolved = settings or Settings.from_env()
    _validate_production_settings(resolved)
    app = FastAPI(
        title="BlitzID website",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = resolved

    database = Database(resolved.database_url)
    if (
        resolved.database_url.startswith("sqlite")
        and resolved.environment != "production"
    ):
        database.create_all()
    app.state.db = database

    app.state.oauth_providers = auth.build_providers(resolved)
    billing: BillingGateway = (
        StripeBilling(resolved) if resolved.stripe_secret_key else NullBilling()
    )
    app.state.billing = billing

    try:
        redis_client: redis.Redis | None = redis.Redis.from_url(
            resolved.redis_url,
            decode_responses=True,
            socket_timeout=2,
            socket_connect_timeout=2,
        )
    except (ValueError, redis.RedisError):
        redis_client = None
    app.state.key_cache = KeyCache(redis_client)

    app.add_middleware(
        SessionMiddleware,
        # Development without SESSION_SECRET signs with a per-process
        # random key: sessions vanish on restart, which is fine locally.
        secret_key=resolved.session_secret or secrets.token_urlsafe(32),
        session_cookie="blitzid_session",
        max_age=7 * 24 * 60 * 60,
        same_site="lax",
        https_only=resolved.secure_cookies,
    )
    # Reject unbounded bodies (the Stripe webhook is unauthenticated
    # until the signature check) before anything buffers them.
    app.add_middleware(BodySizeLimitMiddleware)
    app.include_router(pages.router)
    app.include_router(docs.router)
    app.include_router(auth_routes.router)
    app.include_router(dashboard.router)
    app.include_router(account.router)
    app.include_router(playground.router)
    app.include_router(billing_routes.router)
    app.include_router(webhooks.router)

    @app.middleware("http")
    async def _security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        _set_security_headers(request, response)
        return response

    @app.exception_handler(auth.NotAuthenticated)
    async def _not_authenticated(
        request: Request, exc: auth.NotAuthenticated
    ) -> RedirectResponse:
        return RedirectResponse("/login", status_code=303)

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> RedirectResponse:
        return RedirectResponse("/static/favicon.svg", status_code=308)

    @app.get("/robots.txt", response_class=PlainTextResponse, include_in_schema=False)
    def robots() -> str:
        return "User-agent: *\nDisallow: /dashboard\nDisallow: /billing\n"

    @app.exception_handler(404)
    def _not_found(request: Request, exc: Exception) -> HTMLResponse:
        return render_page(
            request,
            "error.html",
            "404",
            status=404,
            message="Page not found",
            status_code=404,
        )

    @app.exception_handler(Exception)
    async def _server_error(request: Request, exc: Exception) -> HTMLResponse:
        response = render_page(
            request,
            "error.html",
            "500",
            status=500,
            message="Something went wrong",
            lead="The request failed on our side. Try again in a moment.",
            status_code=500,
        )
        _set_security_headers(request, response)
        return response

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


app = create_app()
