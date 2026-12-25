"""Dashboard: monthly usage, API keys, and subscription management."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from typing import Annotated, Any

import stripe
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app import audit, auth
from app.activity import build_activity_summary
from app.billing import (
    ACTIVE_SUBSCRIPTION_STATUSES,
    CHECKOUT_BLOCKING_STATUSES,
    BillingError,
    BillingUnavailable,
    can_cancel_plan,
    can_checkout,
    can_manage_billing,
    can_switch_plan,
    is_entitled,
    local_billing_enabled,
)
from app.cache import KeyCache
from app.db import get_db
from app.entitlement import budget_since, budget_used, effective_plan
from app.keys import (
    expiry_label,
    generate_api_key,
    is_active,
    key_status,
)
from app.models import (
    AnalysisOutcomeDaily,
    ApiKey,
    ApiRequestDaily,
    AuditLog,
    Identity,
    Membership,
    Organization,
    UsageDaily,
    UsageEndpointDaily,
    User,
    aware_utc,
    utcnow,
)
from app.plans import FREE_PLAN, SELF_SERVE_PLANS, Plan, limits_for
from app.templating import render_page

router = APIRouter()

_LOG = logging.getLogger(__name__)

_ERRORS = {
    "plan": "Choose an active plan before creating or using API keys.",
    "keylimit": (
        "You've reached your plan's key limit. Revoke an unused key, wait "
        "for a rotating old key to expire (its exact UTC expiry is shown "
        "under API keys), or choose a plan with a higher limit."
    ),
    "notfound": "That API key no longer exists.",
    "choose-plan": "Choose a paid plan to continue.",
    "already": "You already have a subscription. See Current plan for your options.",
    "checkout": "Checkout could not be started. Try again or contact support.",
    "portal": "Stripe billing could not be opened. Try again or contact support.",
    "redirect": "Could not open Stripe securely. Try again or contact support.",
    "choose-other": "Choose a different plan to continue.",
    "change-plan": "Could not start the plan change. Try again or contact support.",
    "change-unavailable": "Plan switching is not available for this subscription.",
    "cancel-plan": "Could not open Stripe cancellation. Try Manage billing.",
    "cancel-unavailable": "Cancellation isn't available for this plan.",
    "delete-billing": (
        "Cancel your plan before deleting your account (Current plan → Cancel "
        "plan), then try again. If cancellation is still syncing, refresh "
        "after Stripe confirms it."
    ),
    "delete-enterprise": (
        "Contact support to close your Enterprise plan before deleting your account."
    ),
    "delete-members": (
        "You are the only owner of an organization with other members. "
        "Transfer ownership to another member or remove the other members "
        "first, then try again."
    ),
    "delete-stripe": (
        "Stripe billing could not be canceled. Nothing was deleted — try "
        "again in a moment, update the payment method/cancellation in Manage "
        "billing, or contact support."
    ),
    "inactive": "Revoked, expired, or already rotating keys cannot be rotated.",
    "keycache": (
        "Could not register the new API key right now. Nothing was changed — "
        "try again in a moment."
    ),
    "revoke": "Confirm key revocation from the API keys section.",
    "reveal": (
        "That one-time key display expired or was already viewed. "
        "If you did not save the key, rotate it to get a new secret. If rotation "
        "is blocked, wait for the old key to expire or revoke it after switching "
        "clients."
    ),
}

_CHECKOUT_NOTICES = {
    "local": ("Plan activated locally. No payment was taken.", "ok"),
    "local-change": ("Plan changed locally. No payment was taken.", "ok"),
    "cancelled": ("Checkout was cancelled; no charge was made.", ""),
}


def _query_plan(query: Mapping[str, str]) -> str | None:
    """Return a valid self-serve plan named in the query string."""
    for key in ("plan", "target"):
        value = query.get(key)
        if value in SELF_SERVE_PLANS:
            return value
    return None


def _awaiting_checkout(query: Mapping[str, str], context: dict[str, Any]) -> bool:
    """True while a successful checkout return awaits Stripe's webhook."""
    return query.get("checkout") == "success" and (
        not context["entitled"] or context["plan_name"] == FREE_PLAN
    )


def _plan_sync_confirmed(query: Mapping[str, str], context: dict[str, Any]) -> bool:
    """True when a plan-change return target matches the stored plan."""
    if query.get("billing") != "plan-syncing":
        return False
    target = _query_plan(query)
    return (
        target is not None
        and context["plan_name"] == target
        and context["org"].plan == target
        and not context["cancellation_ended"]
    )


def _billing_pending_flag(
    query: Mapping[str, str], context: dict[str, Any], awaiting_checkout: bool
) -> bool:
    """True while a Stripe change is still syncing, hiding duplicate actions."""
    if awaiting_checkout:
        return True
    if query.get("billing") == "plan-syncing":
        return not _plan_sync_confirmed(query, context)
    return (
        query.get("billing") == "cancellation"
        and bool(context["can_cancel_plan"])
        and not context["local_billing"]
    )


def _dashboard_flags(
    query: Mapping[str, str], context: dict[str, Any]
) -> dict[str, Any]:
    """Derive the one-shot dashboard view flags from the query string."""
    awaiting_checkout = _awaiting_checkout(query, context)
    billing_pending = _billing_pending_flag(query, context, awaiting_checkout)
    can_compare = bool(context["can_switch_plan"] or context["can_checkout"])
    comparing_plans = (
        query.get("plans") == "1"
        and can_compare
        and not awaiting_checkout
        and not billing_pending
    )
    selected_plan = _query_plan(query) if comparing_plans else None
    if selected_plan == context["plan_name"]:
        selected_plan = None
    confirming_preview = (
        bool(context["can_cancel_plan"])
        and bool(context["local_billing"])
        and query.get("cancel") == "1"
        and not billing_pending
    )
    return {
        "awaiting_checkout": awaiting_checkout,
        "plan_sync_confirmed": _plan_sync_confirmed(query, context),
        "selected_plan": selected_plan,
        "billing_pending": billing_pending,
        "confirming_preview_cancellation": confirming_preview,
        "confirming_account_deletion": query.get("delete") == "1",
        "comparing_plans": comparing_plans,
    }


def _billing_result_notice(
    query: Mapping[str, str], context: dict[str, Any]
) -> tuple[str, str]:
    """Notice and tone for a checkout or billing return."""
    checkout = query.get("checkout")
    if checkout == "success":
        if not context["awaiting_checkout"]:
            return "Your plan is active.", "ok"
        return "Stripe is confirming your subscription. Refresh in a moment.", "warning"
    return _billing_query_notice(query, context) or _CHECKOUT_NOTICES.get(
        checkout or "", ("", "")
    )


def _plan_syncing_notice(
    query: Mapping[str, str], context: dict[str, Any]
) -> tuple[str, str]:
    """Notice for a return from Stripe Checkout plan switching."""
    target = _query_plan(query)
    label = target.capitalize() if target else "your new plan"
    if context.get("plan_sync_confirmed"):
        return f"Stripe confirmed your plan is now {label}.", "ok"
    return (
        f"Stripe has not reported {label} as active yet. If Stripe scheduled "
        "the change, your current plan stays active until the date shown in Stripe. "
        "Refresh the status before starting another change.",
        "warning",
    )


def _cancellation_notice(context: dict[str, Any]) -> tuple[str, str] | None:
    """Notice for a return from Stripe cancellation or preview cancel."""
    if context["cancellation_ended"]:
        return (
            "Stripe confirmed your plan ended. You're now on the Free plan.",
            "ok",
        )
    if context["cancel_at"] is not None:
        end = context["cancel_at"].strftime("%b %d, %Y at %H:%M UTC")
        return (
            "Stripe confirmed your cancellation. Your plan ends "
            f"{end} and then returns to Free-plan limits.",
            "warning",
        )
    if context["can_cancel_plan"] and not context["local_billing"]:
        return (
            "Stripe is syncing your cancellation. Refresh in a moment.",
            "warning",
        )
    return None


def _billing_query_notice(
    query: Mapping[str, str], context: dict[str, Any]
) -> tuple[str, str] | None:
    """Notice for a billing return query parameter, if any."""
    billing = query.get("billing")
    if billing == "plan-syncing":
        return _plan_syncing_notice(query, context)
    if billing == "cancellation":
        return _cancellation_notice(context)
    if billing == "portal":
        return (
            "Returned from Stripe. Recent billing changes may take a moment to appear.",
            "",
        )
    if (
        billing == "preview-canceled"
        and context["local_billing"]
        and context["org"].plan == FREE_PLAN
    ):
        return "Preview plan canceled. You're on the Free plan.", "ok"
    return None


def _dashboard_notice(
    query: Mapping[str, str], context: dict[str, Any]
) -> tuple[str, str]:
    """Return the dashboard notice and tone for a checkout or billing result."""
    if query.get("notice") == "key-revoked":
        return "API key revoked. Requests using it now fail.", "ok"
    return _billing_result_notice(query, context)


def _usage_series(db: Session, org_id: uuid.UUID, today: date) -> list[int]:
    """Daily request counts for the current UTC month; missing days are 0."""
    month_start = today.replace(day=1)
    rows = db.execute(
        select(UsageDaily.day, func.sum(UsageDaily.requests))
        .where(UsageDaily.org_id == org_id, UsageDaily.day.between(month_start, today))
        .group_by(UsageDaily.day)
    )
    counts = {day: int(total or 0) for day, total in rows}
    span = (today - month_start).days + 1
    return [
        counts.get(month_start + timedelta(days=offset), 0) for offset in range(span)
    ]


def _endpoint_usage(
    db: Session, org_id: uuid.UUID, today: date
) -> list[dict[str, Any]]:
    """Month-to-date request counts per endpoint, busiest first."""
    rows = db.execute(
        select(UsageEndpointDaily.endpoint, func.sum(UsageEndpointDaily.requests))
        .where(
            UsageEndpointDaily.org_id == org_id,
            UsageEndpointDaily.day >= today.replace(day=1),
            UsageEndpointDaily.day <= today,
        )
        .group_by(UsageEndpointDaily.endpoint)
        .order_by(func.sum(UsageEndpointDaily.requests).desc())
    )
    return [
        {"endpoint": endpoint, "requests": int(total or 0)} for endpoint, total in rows
    ]


def _at_key_limit(
    db: Session,
    org_id: uuid.UUID,
    limits: Plan | None,
    exclude: uuid.UUID | None = None,
) -> bool:
    """Whether active keys already fill the plan's key slot budget."""
    if limits is None or limits.max_keys is None:
        return False
    active = sum(
        1
        for key in db.scalars(select(ApiKey).where(ApiKey.org_id == org_id))
        if key.id != exclude and is_active(key, utcnow())
    )
    return active >= limits.max_keys


def _effective_limits(org: Organization, now: datetime) -> Plan | None:
    """Plan limits for the plan the organization is served on at ``now``."""
    effective = effective_plan(
        org.plan, org.subscription_status, aware_utc(org.cancel_at), now
    )
    return limits_for(effective)


def _rotation_blocked(
    db: Session,
    org_id: uuid.UUID,
    exclude: uuid.UUID,
    limits: Plan | None,
) -> bool:
    """Whether a key rotation would exceed permanent or rotating key slots."""
    if limits is None or limits.max_keys is None:
        return False
    now = utcnow()
    active = [
        key
        for key in db.scalars(select(ApiKey).where(ApiKey.org_id == org_id))
        if key.id != exclude and is_active(key, now)
    ]
    permanent = sum(1 for key in active if aware_utc(key.expires_at) is None)
    rotating = len(active) - permanent
    return permanent >= limits.max_keys or rotating >= limits.max_keys


def _rotation_links(
    db: Session, org_id: uuid.UUID
) -> tuple[dict[str, str], dict[str, str]]:
    """Map old/new key prefixes recorded by key.rotated audit events."""
    old_to_new: dict[str, str] = {}
    new_to_old: dict[str, str] = {}
    rows = db.scalars(
        select(AuditLog)
        .where(AuditLog.org_id == org_id, AuditLog.action == "key.rotated")
        .order_by(AuditLog.created_at)
    )
    for entry in rows:
        meta = entry.event_metadata if isinstance(entry.event_metadata, dict) else {}
        old_prefix = meta.get("old_prefix")
        new_prefix = meta.get("new_prefix")
        if isinstance(old_prefix, str) and isinstance(new_prefix, str):
            old_to_new[old_prefix] = new_prefix
            new_to_old[new_prefix] = old_prefix
    return old_to_new, new_to_old


def _key_rows(
    keys: list[ApiKey],
    now: datetime,
    entitled: bool,
    old_to_new: Mapping[str, str],
    new_to_old: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Build per-key view rows, marking suspended, old, and replacement keys."""
    rows: list[dict[str, Any]] = []
    for key in keys:
        status = key_status(key, now)
        if not entitled and status in {"Active", "Rotating"}:
            status = "Suspended"
        expires_at = aware_utc(key.expires_at)
        role = None
        replaced_by = old_to_new.get(key.prefix)
        replaces = new_to_old.get(key.prefix)
        if expires_at is not None:
            role = "Old key"
        elif replaces is not None:
            role = "Replacement"
        rows.append(
            {
                "key": key,
                "status": status,
                "active": is_active(key, now),
                "rotating": expires_at is not None,
                "expires_at": expires_at,
                "expiry_label": expiry_label(expires_at, now) if expires_at else None,
                "last_used": aware_utc(key.last_used_at),
                "created_at": aware_utc(key.created_at),
                "role": role,
                "replaced_by": replaced_by,
                "replaces": replaces,
            }
        )
    return rows


def _key_counts(rows: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Return (active, permanent, rotating) key counts."""
    active = sum(1 for row in rows if row["active"])
    rotating = sum(1 for row in rows if row["active"] and row["rotating"])
    return active, active - rotating, rotating


def _usage_window(
    org: Organization,
    usage_series: list[int],
    usage_days: list[date],
    limits: Plan | None,
    now: datetime,
    cancel_at: datetime | None,
) -> dict[str, Any]:
    """Compute the current budget window, quota usage, and reset date."""
    since = budget_since(aware_utc(org.plan_changed_at), cancel_at, now)
    month_start = now.date().replace(day=1)
    budget_reset = (month_start + timedelta(days=32)).replace(day=1)
    budget_start = max(since if since != date.min else month_start, month_start)
    if budget_start > now.date():
        budget_start = now.date()
    month_total = sum(usage_series)
    after_window = sum(
        count
        for day, count in zip(usage_days, usage_series, strict=True)
        if day >= since
    )
    used = budget_used(
        month_total,
        after_window,
        org.usage_base,
        aware_utc(org.plan_changed_at),
        since,
        now,
    )
    quota = limits.request_quota if limits else 0
    percent = min(100, round(used * 100 / quota)) if quota else 0
    return {
        "used": used,
        "quota": quota,
        "month_total": month_total,
        "budget_start": budget_start,
        "budget_reset": budget_reset,
        "percent": percent,
    }


def _key_context(
    db: Session,
    org_id: uuid.UUID,
    keys: list[ApiKey],
    now: datetime,
    entitled: bool,
) -> dict[str, Any]:
    """Build active/inactive key rows, rotation roles, and key-slot context."""
    old_to_new, new_to_old = _rotation_links(db, org_id)
    rows = _key_rows(keys, now, entitled, old_to_new, new_to_old)
    active_rows = [row for row in rows if row["active"]]
    inactive_rows = [row for row in rows if not row["active"]]
    active_keys, permanent_keys, rotating_keys = _key_counts(rows)
    return {
        "keys": rows,
        "active_key_rows": active_rows,
        "inactive_key_rows": inactive_rows,
        "active_keys": active_keys,
        "permanent_keys": permanent_keys,
        "rotating_keys": rotating_keys,
    }


def _subscription_window(org: Organization, now: datetime) -> dict[str, Any]:
    """Grace-period state for a past-due subscription."""
    grace_until = aware_utc(org.grace_until)
    return {
        "grace_until": grace_until,
        "grace_active": (
            org.subscription_status == "past_due"
            and grace_until is not None
            and grace_until > now
        ),
    }


def _dashboard_context(
    request: Request, db: Session, ctx: auth.SessionContext, **extra: Any
) -> dict[str, Any]:
    now = utcnow()
    keys = list(
        db.scalars(
            select(ApiKey)
            .where(ApiKey.org_id == ctx.org.id)
            .order_by(ApiKey.created_at.desc())
        )
    )
    org = ctx.org
    settings = request.app.state.settings
    gateway = request.app.state.billing
    cancel_at = aware_utc(org.cancel_at)
    effective = effective_plan(org.plan, org.subscription_status, cancel_at, now)
    limits = limits_for(effective)
    usage_series = _usage_series(db, org.id, now.date())
    endpoint_usage = _endpoint_usage(db, org.id, now.date())
    activity = build_activity_summary(db, org.id, now.date())
    usage_days = [
        now.date().replace(day=1) + timedelta(days=offset)
        for offset in range(len(usage_series))
    ]
    entitled = is_entitled(org, now)
    usage = _usage_window(org, usage_series, usage_days, limits, now, cancel_at)
    key_ctx = _key_context(db, org.id, keys, now, entitled)
    subscription = _subscription_window(org, now)
    return {
        "org": org,
        "user": ctx.user,
        "entitled": entitled,
        "month_label": now.strftime("%B %Y"),
        "subscription_active": (
            org.subscription_status in ACTIVE_SUBSCRIPTION_STATUSES
            or org.plan == FREE_PLAN
        ),
        "plan_name": effective,
        "plan_action_label": (
            "Upgrade plan" if effective == FREE_PLAN else "Change plan"
        ),
        "limits": limits,
        "plans": SELF_SERVE_PLANS,
        "can_checkout": can_checkout(org, now),
        "can_switch_plan": can_switch_plan(org, gateway, settings),
        "can_manage_billing": can_manage_billing(org, gateway),
        "can_cancel_plan": can_cancel_plan(org, gateway, settings),
        "local_billing": local_billing_enabled(org, gateway, settings),
        "cancel_at": cancel_at,
        "cancellation_ended": cancel_at is not None and cancel_at <= now,
        **subscription,
        **usage,
        "endpoint_usage": endpoint_usage,
        "activity": activity,
        **key_ctx,
        "period_end": aware_utc(org.current_period_end),
        **extra,
    }


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard_page(
    request: Request, db: Annotated[Session, Depends(get_db)]
) -> HTMLResponse:
    ctx = auth.current_session(request, db)
    query = request.query_params
    error_code = query.get("error") or ""
    context = _dashboard_context(
        request, db, ctx, error_message=_ERRORS.get(error_code), error_code=error_code
    )
    context.update(_dashboard_flags(query, context))
    notice, tone = _dashboard_notice(query, context)
    context.update(notice=notice, notice_tone=tone, alert_at=query.get("at") or "")
    revoke_id = query.get("revoke") or ""
    context["key_to_revoke"] = next(
        (
            row["key"]
            for row in context["keys"]
            if str(row["key"].id) == revoke_id and row["active"]
        ),
        None,
    )
    return render_page(
        request, "dashboard.html", "dashboard", signed_in=True, **context
    )


@router.post("/dashboard/keys")
def create_key(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    name: Annotated[str, Form()] = "",
    csrf_token: Annotated[str, Form()] = "",
) -> Response:
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    if not is_entitled(ctx.org):
        return RedirectResponse("/dashboard?error=plan&at=keys#keys", status_code=303)
    db.refresh(ctx.org, with_for_update=True)
    if _at_key_limit(db, ctx.org.id, _effective_limits(ctx.org, utcnow())):
        return RedirectResponse(
            "/dashboard?error=keylimit&at=keys#keys", status_code=303
        )
    generated = generate_api_key()
    key = ApiKey(
        org_id=ctx.org.id,
        name=(name.strip()[:100] or "Default"),
        prefix=generated.prefix,
        secret_hash=generated.secret_hash,
        created_by=ctx.user.id,
    )
    db.add(key)
    db.flush()
    audit.record(
        db,
        org_id=ctx.org.id,
        actor_user_id=ctx.user.id,
        action="key.created",
        target_type="api_key",
        target_id=key.id,
        metadata={"name": key.name},
    )
    # The API's unknown-prefix filter must know this key is real.
    if not request.app.state.key_cache.register_prefix(generated.prefix):
        db.rollback()
        return RedirectResponse(
            "/dashboard?error=keycache&at=keys#keys", status_code=303
        )
    db.commit()
    token = request.app.state.key_cache.store_reveal(
        {
            "org_id": str(ctx.org.id),
            "plaintext": generated.full,
            "name": key.name,
            "rotated": False,
        }
    )
    return RedirectResponse(f"/dashboard/keys/revealed?token={token}", status_code=303)


@router.get("/dashboard/keys/revealed", response_class=HTMLResponse)
def reveal_key(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    token: str = "",
) -> Response:
    """Show a newly created or rotated API key exactly once."""
    ctx = auth.current_session(request, db)
    payload = request.app.state.key_cache.pop_reveal(token)
    if (
        payload is None
        or payload.get("org_id") != str(ctx.org.id)
        or not isinstance(payload.get("plaintext"), str)
        or not isinstance(payload.get("name"), str)
    ):
        return RedirectResponse("/dashboard?error=reveal&at=keys#keys", status_code=303)
    return render_page(
        request,
        "key_created.html",
        "dashboard",
        signed_in=True,
        plaintext=payload["plaintext"],
        created_name=payload["name"],
        rotated=bool(payload.get("rotated")),
    )


@router.post("/dashboard/keys/{key_id}/revoke")
def revoke_key(
    key_id: uuid.UUID,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    csrf_token: Annotated[str, Form()] = "",
    confirm: Annotated[str, Form()] = "",
) -> Response:
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    if confirm != "revoke":
        return RedirectResponse("/dashboard?error=revoke&at=keys#keys", status_code=303)
    key = db.get(ApiKey, key_id)
    if key is None or key.org_id != ctx.org.id:
        return RedirectResponse(
            "/dashboard?error=notfound&at=keys#keys", status_code=303
        )
    if key.revoked_at is None:
        key.revoked_at = utcnow()
        audit.record(
            db,
            org_id=ctx.org.id,
            actor_user_id=ctx.user.id,
            action="key.revoked",
            target_type="api_key",
            target_id=key.id,
            metadata={"prefix": key.prefix},
        )
        db.commit()
        request.app.state.key_cache.invalidate_key(str(ctx.org.id), key.prefix)
        request.app.state.key_cache.unregister_prefix(key.prefix)
    return RedirectResponse(
        "/dashboard?notice=key-revoked&at=keys#keys", status_code=303
    )


@router.post("/dashboard/keys/{key_id}/rotate")
def rotate_key(
    key_id: uuid.UUID,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    csrf_token: Annotated[str, Form()] = "",
) -> Response:
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    db.refresh(ctx.org, with_for_update=True)
    now = utcnow()
    if not is_entitled(ctx.org, now):
        return RedirectResponse("/dashboard?error=plan&at=keys#keys", status_code=303)
    old = db.scalar(
        select(ApiKey)
        .where(ApiKey.id == key_id, ApiKey.org_id == ctx.org.id)
        .with_for_update()
    )
    if old is None:
        return RedirectResponse(
            "/dashboard?error=notfound&at=keys#keys", status_code=303
        )
    if not is_active(old, now) or old.expires_at is not None:
        return RedirectResponse(
            "/dashboard?error=inactive&at=keys#keys", status_code=303
        )
    if _rotation_blocked(db, ctx.org.id, old.id, _effective_limits(ctx.org, now)):
        return RedirectResponse(
            "/dashboard?error=keylimit&at=keys#keys", status_code=303
        )
    generated = generate_api_key()
    old.expires_at = now + timedelta(hours=24)
    new = ApiKey(
        org_id=ctx.org.id,
        name=old.name,
        prefix=generated.prefix,
        secret_hash=generated.secret_hash,
        created_by=ctx.user.id,
    )
    db.add(new)
    db.flush()
    audit.record(
        db,
        org_id=ctx.org.id,
        actor_user_id=ctx.user.id,
        action="key.rotated",
        target_type="api_key",
        target_id=new.id,
        metadata={"old_prefix": old.prefix, "new_prefix": new.prefix},
    )
    if not request.app.state.key_cache.register_prefix(generated.prefix):
        db.rollback()
        return RedirectResponse(
            "/dashboard?error=keycache&at=keys#keys", status_code=303
        )
    db.commit()
    request.app.state.key_cache.invalidate_key(str(ctx.org.id), old.prefix)
    token = request.app.state.key_cache.store_reveal(
        {
            "org_id": str(ctx.org.id),
            "plaintext": generated.full,
            "name": new.name,
            "rotated": True,
        }
    )
    return RedirectResponse(f"/dashboard/keys/revealed?token={token}", status_code=303)


def _iso(value: Any) -> str | None:
    """ISO timestamp for export rows (SQLite hands some back naive)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        normalized = aware_utc(value)
        return normalized.isoformat() if normalized is not None else None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def _export_row(item: Any) -> dict[str, Any]:
    """Serialize one model row for the account export."""
    exported: dict[str, Any] = {}
    for attr in item.__mapper__.column_attrs:
        value = getattr(item, attr.key)
        if isinstance(value, uuid.UUID):
            exported[attr.key] = str(value)
        elif hasattr(value, "isoformat"):
            exported[attr.key] = _iso(value)
        else:
            exported[attr.key] = value
    return exported


def _account_export(db: Session, ctx: auth.SessionContext) -> dict[str, Any]:
    """Everything the account stores (Privacy Notice, section 11).

    Key secrets are one-way hashes and are never included; the export
    carries names, prefixes, and timestamps only.
    """
    user = ctx.user
    memberships = list(
        db.scalars(
            select(Membership)
            .where(Membership.user_id == user.id)
            .order_by(Membership.created_at)
        )
    )
    org_ids = [m.org_id for m in memberships]
    orgs = list(
        db.scalars(
            select(Organization)
            .where(Organization.id.in_(org_ids))
            .order_by(Organization.created_at)
        )
    )
    keys = list(
        db.scalars(
            select(ApiKey).where(ApiKey.org_id.in_(org_ids)).order_by(ApiKey.created_at)
        )
    )

    def rows(model: Any, order: Any) -> list[dict[str, Any]]:
        statement = select(model).where(model.org_id.in_(org_ids)).order_by(order)
        return [_export_row(item) for item in db.scalars(statement)]

    return {
        "format": "blitzid-account-export",
        "version": 1,
        "generated_at": _iso(utcnow()),
        "note": (
            "API key secrets are stored only as one-way hashes and are never "
            "included in this export."
        ),
        "user": {
            "id": str(user.id),
            "email": user.email,
            "name": user.name,
            "avatar_url": user.avatar_url,
            "created_at": _iso(user.created_at),
            "terms_accepted_at": _iso(user.terms_accepted_at),
            "terms_version": user.terms_version,
        },
        "identities": [
            {
                "provider": identity.provider,
                "provider_subject": identity.provider_subject,
                "created_at": _iso(identity.created_at),
            }
            for identity in db.scalars(
                select(Identity)
                .where(Identity.user_id == user.id)
                .order_by(Identity.created_at)
            )
        ],
        "organizations": [
            {
                "id": str(org.id),
                "name": org.name,
                "plan": org.plan,
                "subscription_status": org.subscription_status,
                "stripe_customer_id": org.stripe_customer_id,
                "stripe_subscription_id": org.stripe_subscription_id,
                "current_period_end": _iso(org.current_period_end),
                "cancel_at": _iso(org.cancel_at),
                "grace_until": _iso(org.grace_until),
                "plan_changed_at": _iso(org.plan_changed_at),
                "usage_base": org.usage_base,
                "created_at": _iso(org.created_at),
            }
            for org in orgs
        ],
        "memberships": [
            {
                "org_id": str(membership.org_id),
                "role": membership.role,
                "created_at": _iso(membership.created_at),
            }
            for membership in memberships
        ],
        "api_keys": [
            {
                "id": str(key.id),
                "org_id": str(key.org_id),
                "name": key.name,
                "prefix": key.prefix,
                "created_by": str(key.created_by),
                "created_at": _iso(key.created_at),
                "last_used_at": _iso(key.last_used_at),
                "expires_at": _iso(key.expires_at),
                "revoked_at": _iso(key.revoked_at),
            }
            for key in keys
        ],
        "usage_daily": rows(UsageDaily, UsageDaily.day),
        "usage_endpoint_daily": rows(UsageEndpointDaily, UsageEndpointDaily.day),
        "request_activity_daily": rows(ApiRequestDaily, ApiRequestDaily.day),
        "analysis_outcome_daily": rows(AnalysisOutcomeDaily, AnalysisOutcomeDaily.day),
        "audit_events": rows(AuditLog, AuditLog.created_at),
    }


@router.get("/dashboard/export")
def export_account(
    request: Request, db: Annotated[Session, Depends(get_db)]
) -> Response:
    """Download everything the account stores as JSON (Privacy Notice §11)."""
    ctx = auth.current_session(request, db)
    payload = _account_export(db, ctx)
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": 'attachment; filename="blitzid-account-export.json"',
        },
    )


def _plan_deletion(db: Session, user: User) -> tuple[set[uuid.UUID], str | None]:
    """Classify the user's organizations for account deletion.

    Returns the ids of organizations to delete (the user is the only
    member) and the first blocker preventing deletion, if any: an active
    plan that is not already scheduled to end, or sole ownership of an
    organization that has other members.
    """
    sole_org_ids: set[uuid.UUID] = set()
    memberships = list(
        db.scalars(select(Membership).where(Membership.user_id == user.id))
    )
    for membership in memberships:
        others = db.scalar(
            select(func.count())
            .select_from(Membership)
            .where(
                Membership.org_id == membership.org_id,
                Membership.user_id != user.id,
            )
        )
        if not others:
            org = db.get(Organization, membership.org_id)
            if org is None:
                continue
            if (
                org.subscription_status in CHECKOUT_BLOCKING_STATUSES
                and org.cancel_at is None
            ):
                if org.plan == "enterprise":
                    return set(), "delete-enterprise"
                return set(), "delete-billing"
            sole_org_ids.add(org.id)
            continue
        owners = db.scalar(
            select(func.count())
            .select_from(Membership)
            .where(
                Membership.org_id == membership.org_id,
                Membership.role == "owner",
            )
        )
        if membership.role == "owner" and owners == 1:
            return set(), "delete-members"
    return sole_org_ids, None


def _delete_organization_data(db: Session, org_id: uuid.UUID) -> list[str]:
    """Remove one organization's keys, usage, audit rows, and the org."""
    prefixes = list(db.scalars(select(ApiKey.prefix).where(ApiKey.org_id == org_id)))
    for model in (
        UsageDaily,
        UsageEndpointDaily,
        ApiRequestDaily,
        AnalysisOutcomeDaily,
        AuditLog,
    ):
        db.execute(delete(model).where(model.org_id == org_id))
    db.execute(delete(ApiKey).where(ApiKey.org_id == org_id))
    db.execute(delete(Membership).where(Membership.org_id == org_id))
    org = db.get(Organization, org_id)
    if org is not None:
        db.delete(org)
    return prefixes


def _delete_organizations(
    db: Session, org_ids: set[uuid.UUID]
) -> dict[uuid.UUID, list[str]]:
    """Delete each organization and return the removed key prefixes per org."""
    return {org_id: _delete_organization_data(db, org_id) for org_id in org_ids}


def _cleanup_deleted_org_cache(
    key_cache: KeyCache, deleted: dict[uuid.UUID, list[str]]
) -> None:
    """Best-effort clear cache and reveal entries after a committed deletion."""
    for org_id, prefixes in deleted.items():
        for prefix in prefixes:
            key_cache.invalidate_key(str(org_id), prefix)
            key_cache.unregister_prefix(prefix)
        key_cache.delete_org_reveals(str(org_id))


def _leave_shared_organization(db: Session, user: User, org_id: uuid.UUID) -> None:
    """Remove the user's stake in an organization that outlives them.

    ``api_keys.created_by`` cascades on user deletion, so keys the user
    created in a shared organization move to a remaining member first.
    """
    successor = db.scalar(
        select(Membership.user_id)
        .where(Membership.org_id == org_id, Membership.user_id != user.id)
        .order_by((Membership.role == "owner").desc())
    )
    if successor is not None:
        db.execute(
            update(ApiKey)
            .where(ApiKey.org_id == org_id, ApiKey.created_by == user.id)
            .values(created_by=successor)
        )


@router.post("/dashboard/delete")
def delete_account(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    csrf_token: Annotated[str, Form()] = "",
) -> Response:
    """Delete the signed-in user's account and everything scoped to it.

    Organizations where the user is the only member are deleted with their
    keys, usage, and audit rows; memberships in shared organizations are
    removed but the organization survives. Billing records stay where the
    Privacy Notice (section 4.4) says they must.
    """
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    user = ctx.user
    sole_org_ids, blocker = _plan_deletion(db, user)
    if blocker is not None:
        return RedirectResponse(
            f"/dashboard?error={blocker}&at=account#account", status_code=303
        )
    # Nothing may remain billable in Stripe once the rows that identify
    # the customer are gone: cancel live subscriptions and open checkouts
    # for every organization about to be deleted, before deleting
    # anything. Stripe side effects cannot be rolled back, but both
    # cancellation and deletion are idempotent, so a failure after an
    # earlier organization was canceled is resolved by retrying.
    for org_id in sole_org_ids:
        org = db.get(Organization, org_id)
        if org is None or not org.stripe_customer_id:
            continue
        try:
            request.app.state.billing.cancel_customer_billing(org.stripe_customer_id)
        except (BillingUnavailable, BillingError, stripe.StripeError):
            _LOG.exception("Stripe billing cleanup failed for organization %s", org_id)
            db.rollback()
            return RedirectResponse(
                "/dashboard?error=delete-stripe&at=account#account", status_code=303
            )
    deleted = _delete_organizations(db, sole_org_ids)
    memberships = list(
        db.scalars(select(Membership).where(Membership.user_id == user.id))
    )
    for membership in memberships:
        if membership.org_id not in sole_org_ids:
            _leave_shared_organization(db, user, membership.org_id)
            db.delete(membership)
    db.execute(delete(Identity).where(Identity.user_id == user.id))
    db.delete(user)
    db.commit()
    _cleanup_deleted_org_cache(request.app.state.key_cache, deleted)
    request.session.clear()
    return RedirectResponse("/account-deleted", status_code=303)
