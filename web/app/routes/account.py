"""Account data export and deletion routes."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Annotated, Any

import stripe
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse, Response
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import InvalidRequestError
from sqlalchemy.orm import Session

from app import auth
from app.billing import (
    CHECKOUT_BLOCKING_STATUSES,
    BillingError,
    BillingUnavailable,
)
from app.cache import KeyCache
from app.db import get_db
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
from app.routes.playground import playground_org_id

router = APIRouter()

_LOG = logging.getLogger(__name__)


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
    """Everything the account stores, including identity and billing data.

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
    playground_id = playground_org_id(user.id)
    if playground_id not in org_ids:
        org_ids.append(playground_id)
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
    """Download everything the account stores as JSON."""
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
    playground = db.get(Organization, playground_org_id(user.id))
    if playground is not None:
        sole_org_ids.add(playground.id)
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
    removed but the organization survives. Billing records are retained
    so they remain exportable after deletion.
    """
    ctx = auth.current_session(request, db)
    auth.check_csrf(request, csrf_token)
    user = ctx.user
    # Lock the user row first: playground mints take the same lock before
    # creating the hidden organization, so a first-time mint cannot race
    # the delete. Organization locks then cover key mints in existing orgs.
    try:
        db.refresh(user, with_for_update=True)
    except InvalidRequestError:
        db.rollback()
        return RedirectResponse("/account-deleted", status_code=303)
    membership_org_ids = select(Membership.org_id).where(Membership.user_id == user.id)
    db.scalars(
        select(Organization)
        .where(
            or_(
                Organization.id.in_(membership_org_ids),
                Organization.id == playground_org_id(user.id),
            )
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    ).all()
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
