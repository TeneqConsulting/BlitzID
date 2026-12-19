"""Public pages: landing, pricing, login, legal, and health."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from app import auth
from app.plans import PUBLIC_PLANS
from app.templating import render_page

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def landing(request: Request) -> HTMLResponse:
    """The one-page marketing site."""
    return render_page(request, "landing.html", "home", plans=PUBLIC_PLANS)


@router.get("/pricing")
def pricing() -> RedirectResponse:
    """Pricing lives in the landing page for now."""
    return RedirectResponse("/#pricing", status_code=307)


@router.get("/login", response_class=HTMLResponse)
def login(request: Request) -> Response:
    """Sign-in choices; signed-in users go straight to the dashboard."""
    plan = request.query_params.get("plan")
    intent = plan if plan in auth.PAID_PLAN_INTENTS else None
    if auth.is_signed_in(request):
        target = (
            f"/dashboard?plans=1&plan={intent}#plan-options" if intent else "/dashboard"
        )
        return RedirectResponse(target, status_code=303)
    return render_page(
        request,
        "login.html",
        "login",
        signed_in=False,
        providers=request.app.state.oauth_providers,
        error=request.query_params.get("error"),
        plan_intent=intent,
        terms_version=auth.TERMS_VERSION,
        terms_updated=auth.TERMS_UPDATED,
    )


@router.get("/privacy", response_class=HTMLResponse)
def privacy(request: Request) -> HTMLResponse:
    """Published privacy notice."""
    return render_page(request, "privacy.html", "privacy")


@router.get("/terms", response_class=HTMLResponse)
def terms(request: Request) -> HTMLResponse:
    """Published terms of service."""
    return render_page(
        request,
        "terms.html",
        "terms",
        terms_version=auth.TERMS_VERSION,
        terms_updated=auth.TERMS_UPDATED,
    )


@router.get("/account-deleted", response_class=HTMLResponse)
def account_deleted(request: Request) -> HTMLResponse:
    """Post-deletion confirmation; holds no account data."""
    return render_page(request, "account_deleted.html", "account-deleted")


@router.get("/healthz")
def healthz(request: Request) -> dict[str, str]:
    """Liveness for the container and reverse proxy."""
    settings = request.app.state.settings
    return {
        "status": "ok",
        "service": "web",
        "version": settings.version,
        "environment": settings.environment,
    }
