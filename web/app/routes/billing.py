"""Stripe Checkout, subscription changes, and the Customer Portal."""

from __future__ import annotations

import logging
import secrets
from datetime import timedelta
from typing import Annotated
from urllib.parse import urlsplit

import stripe
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse, Response
from sqlalchemy.exc import InvalidRequestError
from sqlalchemy.orm import Session

from app import auth
from app.billing import (
    BillingError,
    BillingUnavailable,
    assign_plan,
    can_cancel_plan,
    can_checkout,
    can_switch_plan,
    downgrade_to_free,
    local_billing_enabled,
)
from app.db import get_db
from app.entitlement import subscription_over
from app.models import aware_utc, utcnow
from app.plans import SELF_SERVE_PLANS
from app.templating import render_page

_LOG = logging.getLogger(__name__)

router = APIRouter()

#: Stripe destinations the handoff page may navigate to. Keep this an
#: exact host allowlist: form-action 'self' blocks a form POST from
#: following a redirect to another origin, so we hand off from our own
#: page via meta refresh/link instead of weakening the CSP.
_BILLING_REDIRECT_HOSTS = frozenset({"checkout.stripe.com", "billing.stripe.com"})
_SESSION_HANDOFF = "billing_handoff"


def _validated_billing_url(url: str) -> str | None:
    """Return *url* only when it is an HTTPS URL on a Stripe billing host."""
    if not isinstance(url, str) or not url or len(url) > 2048:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if parsed.scheme != "https" or parsed.hostname not in _BILLING_REDIRECT_HOSTS:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if not parsed.path.startswith("/"):
        return None
    return url


def _redirect_to_billing(request: Request, url: str) -> RedirectResponse:
    """Hand a validated Stripe URL to the same-origin handoff page."""
    destination = _validated_billing_url(url)
    if destination is None:
        _LOG.warning("Refusing billing redirect to an unapproved destination")
        return RedirectResponse("/dashboard?error=redirect", status_code=303)
    token = secrets.token_urlsafe(24)
    request.session[_SESSION_HANDOFF] = {"token": token, "url": destination}
    return RedirectResponse(f"/billing/handoff?token={token}", status_code=303)


@router.get("/billing/handoff", response_class=Response)
def billing_handoff(request: Request, token: str = "") -> Response:
    """Same-origin interstitial that continues to a validated Stripe URL."""
    handoff = request.session.get(_SESSION_HANDOFF)
    if not isinstance(handoff, dict):
        return RedirectResponse("/dashboard?error=redirect", status_code=303)
    expected = handoff.get("token")
    if (
        not isinstance(expected, str)
        or not expected
        or not token
        or not secrets.compare_digest(expected, token)
    ):
        return RedirectResponse("/dashboard?error=redirect", status_code=303)
    request.session.pop(_SESSION_HANDOFF, None)
    destination = _validated_billing_url(str(handoff.get("url", "")))
    if destination is None:
        return RedirectResponse("/dashboard?error=redirect", status_code=303)
    return render_page(
        request,
        "billing_handoff.html",
        "dashboard",
        signed_in=auth.is_signed_in(request),
        destination=destination,
    )


@router.get("/billing")
def billing_page(
    request: Request, db: Annotated[Session, Depends(get_db)]
) -> RedirectResponse:
    """Keep old bookmarks and outstanding Stripe return URLs working."""
    auth.current_session(request, db)
    query = request.url.query
    return RedirectResponse(
        f"/dashboard?{query}" if query else "/dashboard", status_code=303
    )


@router.post("/billing/checkout")
def start_checkout(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    plan: Annotated[str, Form()] = "",
    csrf_token: Annotated[str, Form()] = "",
) -> RedirectResponse:
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    if plan not in SELF_SERVE_PLANS:
        return RedirectResponse("/dashboard?error=choose-plan", status_code=303)
    try:
        db.refresh(ctx.org, with_for_update=True)
    except InvalidRequestError:
        return RedirectResponse("/dashboard?error=already", status_code=303)
    if not can_checkout(ctx.org):
        return RedirectResponse("/dashboard?error=already", status_code=303)
    gateway = request.app.state.billing
    settings = request.app.state.settings
    if local_billing_enabled(ctx.org, gateway, settings):
        # Re-purchasing the plan the org is already stored on after its paid
        # period ended must reopen the quota budget (can_checkout only
        # allows this state when the subscription was already over).
        reactivating = subscription_over(
            ctx.org.subscription_status, aware_utc(ctx.org.cancel_at), utcnow()
        )
        assign_plan(db, ctx.org, plan, force=reactivating)
        ctx.org.subscription_status = "active"
        ctx.org.current_period_end = utcnow() + timedelta(days=30)
        ctx.org.cancel_at = None
        db.commit()
        request.app.state.key_cache.invalidate_org(str(ctx.org.id))
        return RedirectResponse("/dashboard?checkout=local", status_code=303)
    try:
        customer_id = ctx.org.stripe_customer_id
        if customer_id:
            open_url = gateway.find_open_checkout(customer_id, str(ctx.org.id), plan)
            if open_url:
                db.commit()
                return _redirect_to_billing(request, open_url)
            if gateway.has_live_subscription(customer_id):
                db.commit()
                return RedirectResponse("/dashboard?error=already", status_code=303)
        else:
            customer_id = gateway.ensure_customer(
                str(ctx.org.id), ctx.user.email, ctx.user.name
            )
            ctx.org.stripe_customer_id = customer_id
            db.flush()
        url = gateway.create_checkout(
            customer_id,
            plan,
            str(ctx.org.id),
            f"{settings.app_base_url}/dashboard?checkout=success",
            f"{settings.app_base_url}/dashboard?checkout=cancelled",
        )
        db.commit()
    except (BillingUnavailable, BillingError, stripe.StripeError):
        if ctx.org.stripe_customer_id:
            db.commit()
        else:
            db.rollback()
        _LOG.exception("Checkout failed")
        return RedirectResponse("/dashboard?error=checkout", status_code=303)
    return _redirect_to_billing(request, url)


@router.post("/billing/change-plan")
def change_plan(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    plan: Annotated[str, Form()] = "",
    csrf_token: Annotated[str, Form()] = "",
) -> RedirectResponse:
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    gateway = request.app.state.billing
    settings = request.app.state.settings
    if not can_switch_plan(ctx.org, gateway, settings):
        return RedirectResponse("/dashboard?error=change-unavailable", status_code=303)
    if plan not in SELF_SERVE_PLANS or plan == ctx.org.plan:
        return RedirectResponse(
            "/dashboard?plans=1&error=choose-other", status_code=303
        )

    customer_id = ctx.org.stripe_customer_id
    if not customer_id:
        # can_switch_plan allows this only for local, non-production accounts.
        assign_plan(db, ctx.org, plan)
        db.commit()
        request.app.state.key_cache.invalidate_org(str(ctx.org.id))
        return RedirectResponse("/dashboard?checkout=local-change", status_code=303)

    try:
        url = gateway.create_plan_change(
            customer_id,
            ctx.org.plan,
            plan,
            f"{settings.app_base_url}/dashboard",
        )
    except (BillingUnavailable, BillingError, stripe.StripeError):
        _LOG.exception("Plan change session failed")
        return RedirectResponse("/dashboard?plans=1&error=change-plan", status_code=303)
    return _redirect_to_billing(request, url)


@router.post("/billing/cancel")
def cancel_plan(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    csrf_token: Annotated[str, Form()] = "",
    confirm_preview: Annotated[bool, Form()] = False,
) -> RedirectResponse:
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    gateway = request.app.state.billing
    settings = request.app.state.settings
    if not can_cancel_plan(ctx.org, gateway, settings):
        return RedirectResponse("/dashboard?error=cancel-unavailable", status_code=303)

    customer_id = ctx.org.stripe_customer_id
    if not customer_id:
        # Only a local, non-production preview can take this branch.
        if not confirm_preview:
            return RedirectResponse("/dashboard?cancel=1#cancel-plan", status_code=303)
        downgrade_to_free(db, ctx.org)
        db.commit()
        request.app.state.key_cache.invalidate_org(str(ctx.org.id))
        return RedirectResponse("/dashboard?billing=preview-canceled", status_code=303)

    try:
        url = gateway.create_cancellation(
            customer_id, f"{settings.app_base_url}/dashboard"
        )
    except (BillingUnavailable, BillingError, stripe.StripeError):
        _LOG.exception("Cancellation session failed")
        return RedirectResponse("/dashboard?error=cancel-plan", status_code=303)
    return _redirect_to_billing(request, url)


@router.post("/billing/portal")
def open_portal(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    csrf_token: Annotated[str, Form()] = "",
) -> RedirectResponse:
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    if not ctx.org.stripe_customer_id:
        return RedirectResponse("/dashboard?error=portal", status_code=303)
    try:
        url = request.app.state.billing.create_portal(
            ctx.org.stripe_customer_id,
            f"{request.app.state.settings.app_base_url}/dashboard?billing=portal",
        )
    except (BillingUnavailable, BillingError, stripe.StripeError):
        _LOG.exception("Portal failed")
        return RedirectResponse("/dashboard?error=portal", status_code=303)
    return _redirect_to_billing(request, url)
