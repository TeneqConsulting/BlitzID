"""Playground: guided identity checks with a free, auto-minted API key."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, time, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, InvalidRequestError
from sqlalchemy.orm import Session

from app import audit, auth
from app.db import get_db
from app.keys import generate_api_key
from app.models import (
    ApiKey,
    AuditLog,
    Organization,
    utcnow,
)
from app.templating import render_page

router = APIRouter()

PLAYGROUND_ORG_NAME = "Playground"
PLAYGROUND_KEY_NAME = "Playground"
PLAYGROUND_DAILY_RUN_LIMIT = 20
PLAYGROUND_KEY_TTL = timedelta(hours=1)


def playground_org_id(user_id: uuid.UUID) -> uuid.UUID:
    """Deterministic hidden organization id owned by one playground user."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"blitzid:playground:{user_id}")


def _get_or_create_playground_org(db: Session, user_id: uuid.UUID) -> Organization:
    """Return the user's hidden playground org, creating it race-safely."""
    org_id = playground_org_id(user_id)
    org = db.get(Organization, org_id)
    if org is not None:
        return org
    org = Organization(
        id=org_id,
        name=PLAYGROUND_ORG_NAME,
        # The playground plan carries a bounded quota and rate limit, but no
        # Stripe subscription; treat it as always entitled like Free.
        plan="playground",
        subscription_status="free",
    )
    db.add(org)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        existing = db.get(Organization, org_id)
        if existing is None:
            raise
        return existing
    return org


def _runs_today(
    db: Session, org_id: uuid.UUID, user_id: uuid.UUID, now: datetime
) -> int:
    """Count today's playground keys minted by one user (UTC day)."""
    day_start = datetime.combine(now.date(), time.min, tzinfo=UTC)
    count = db.scalar(
        select(func.count())
        .select_from(AuditLog)
        .where(
            AuditLog.org_id == org_id,
            AuditLog.actor_user_id == user_id,
            AuditLog.action == "key.created",
            AuditLog.created_at >= day_start,
        )
    )
    return int(count or 0)


@router.get("/dashboard/playground", response_class=HTMLResponse)
def playground_page(
    request: Request, db: Annotated[Session, Depends(get_db)]
) -> HTMLResponse:
    """Render the guided-capture playground for a signed-in user."""
    auth.current_session(request, db)
    settings = request.app.state.settings
    return render_page(
        request,
        "playground.html",
        "playground",
        signed_in=True,
        api_base_url=settings.api_public_url.rstrip("/"),
    )


@router.post("/dashboard/playground/key")
def mint_playground_key(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    csrf_token: Annotated[str, Form()] = "",
) -> Response:
    """Mint a one-hour playground key once per run within the daily limit."""
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    user_id = ctx.user.id
    # The user row serializes minting against account deletion, which
    # takes the same lock before planning: deletion cannot commit between
    # the session lookup and the organization/key writes.
    try:
        db.refresh(ctx.user, with_for_update=True)
    except InvalidRequestError:
        db.rollback()
        return JSONResponse(
            status_code=503,
            content={
                "error": "account_deleted",
                "message": (
                    "Your account was just deleted. "
                    "Sign in again to use the playground."
                ),
            },
        )
    now = utcnow()
    org = _get_or_create_playground_org(db, user_id)
    db.refresh(org, with_for_update=True)
    used = _runs_today(db, org.id, user_id, now)
    if used >= PLAYGROUND_DAILY_RUN_LIMIT:
        return JSONResponse(
            status_code=429,
            content={
                "error": "run_limit",
                "message": (
                    f"You've used all {PLAYGROUND_DAILY_RUN_LIMIT} playground runs "
                    "for today. Try again tomorrow."
                ),
            },
        )
    generated = generate_api_key()
    expires_at = now + PLAYGROUND_KEY_TTL
    key = ApiKey(
        org_id=org.id,
        name=PLAYGROUND_KEY_NAME,
        prefix=generated.prefix,
        secret_hash=generated.secret_hash,
        created_by=user_id,
        expires_at=expires_at,
    )
    db.add(key)
    db.flush()
    audit.record(
        db,
        org_id=org.id,
        actor_user_id=user_id,
        action="key.created",
        target_type="api_key",
        target_id=key.id,
        metadata={"name": key.name, "playground": True},
    )
    if not request.app.state.key_cache.register_prefix(generated.prefix):
        db.rollback()
        return JSONResponse(
            status_code=503,
            content={
                "error": "keycache",
                "message": (
                    "Could not create a playground key. "
                    "Nothing was changed; try again in a moment."
                ),
            },
        )
    db.commit()
    settings = request.app.state.settings
    return JSONResponse(
        {
            "api_key": generated.full,
            "api_base_url": settings.api_public_url.rstrip("/"),
            "expires_at": expires_at.isoformat(),
            "runs_remaining": PLAYGROUND_DAILY_RUN_LIMIT - used - 1,
            "daily_limit": PLAYGROUND_DAILY_RUN_LIMIT,
        }
    )
