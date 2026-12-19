"""Dashboard API-activity aggregates for the last-7-days panel.

Reads the bounded daily aggregate tables and derives the panel's
totals, shares, week-over-week deltas, per-day
series, and callouts. Read-only: collection rules and retention live
with the schema.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import date, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import AnalysisOutcomeDaily, ApiRequestDaily, UsageDaily

ACTIVITY_WINDOW_DAYS = 7

_REQUEST_COUNTERS = (
    "success_2xx",
    "accepted_202",
    "invalid_input",
    "rate_limited",
    "quota_limited",
    "service_error_5xx",
    "other",
)


def _share(count: int, total: int) -> float | None:
    """Percentage that count is of total, or None without a denominator."""
    return round(count * 100 / total, 1) if total else None


def _requests_denominator(counts: Mapping[str, int]) -> int:
    """Denominator for shares: every category except the 202 subset."""
    return sum(counts[name] for name in _REQUEST_COUNTERS if name != "accepted_202")


def _percent_change(current: int, previous: int) -> float | None:
    """Signed percent change from previous to current, or None."""
    return round((current - previous) * 100 / previous, 1) if previous else None


def _collection_start(db: Session, org_id: uuid.UUID) -> date | None:
    """Earliest retained aggregate day for the organization."""
    days: list[date] = []
    for model in (ApiRequestDaily, AnalysisOutcomeDaily):
        value = db.scalar(select(func.min(model.day)).where(model.org_id == org_id))
        if value is not None:
            days.append(value)
    return min(days) if days else None


def _fetch_window(
    db: Session, org_id: uuid.UUID, start: date, end: date
) -> tuple[list[ApiRequestDaily], list[AnalysisOutcomeDaily]]:
    """Stored aggregate rows for one organization and day range."""
    requests = list(
        db.scalars(
            select(ApiRequestDaily).where(
                ApiRequestDaily.org_id == org_id,
                ApiRequestDaily.day.between(start, end),
            )
        )
    )
    analyses = list(
        db.scalars(
            select(AnalysisOutcomeDaily).where(
                AnalysisOutcomeDaily.org_id == org_id,
                AnalysisOutcomeDaily.day.between(start, end),
            )
        )
    )
    return requests, analyses


def _request_totals(rows: list[ApiRequestDaily]) -> dict[str, int]:
    """Per-category sums across request rows."""
    return {name: sum(getattr(row, name) for row in rows) for name in _REQUEST_COUNTERS}


def _analysis_totals(rows: list[AnalysisOutcomeDaily]) -> dict[str, int]:
    """Per-outcome sums across analysis rows."""
    names = ("completed", "partial", "failed")
    return {name: sum(getattr(row, name) for row in rows) for name in names}


def _row_total(row: ApiRequestDaily) -> int:
    """Request count for one row (the 202 subset excluded)."""
    return (
        row.success_2xx
        + row.invalid_input
        + row.rate_limited
        + row.quota_limited
        + row.service_error_5xx
        + row.other
    )


def _daily_series(
    rows: list[ApiRequestDaily],
    window_start: date,
    collection_start: date | None,
) -> list[dict[str, Any]]:
    """Per-day request totals; pre-collection days stay empty, not zero."""
    totals: dict[date, int] = {}
    for row in rows:
        totals[row.day] = totals.get(row.day, 0) + _row_total(row)
    series: list[dict[str, Any]] = []
    for offset in range(ACTIVITY_WINDOW_DAYS):
        day = window_start + timedelta(days=offset)
        covered = collection_start is not None and day >= collection_start
        series.append({"date": day, "count": totals.get(day, 0) if covered else None})
    return series


def _window_totals(
    db: Session, org_id: uuid.UUID, start: date, end: date
) -> dict[str, int]:
    """Request and job totals for an arbitrary day range."""
    requests, analyses = _fetch_window(db, org_id, start, end)
    counts = _request_totals(requests)
    return {
        "requests": _requests_denominator(counts),
        "service_error_5xx": counts["service_error_5xx"],
        "jobs": sum(_analysis_totals(analyses).values()),
    }


def _delta_chips(
    counts: Mapping[str, int],
    requests_total: int,
    analyses_total: int,
    previous: Mapping[str, int],
) -> list[dict[str, str]]:
    """Week-over-week chips; empty without a previous-window baseline."""
    if not previous["requests"] and not previous["jobs"]:
        return []
    chips: list[dict[str, str]] = []
    requests_delta = _percent_change(requests_total, previous["requests"])
    if requests_delta is not None:
        chips.append(
            {"label": "Requests", "text": f"{requests_delta:+.1f}%", "tone": "neutral"}
        )
    service_error_pct = _share(counts["service_error_5xx"], requests_total)
    previous_pct = _share(previous["service_error_5xx"], previous["requests"])
    if service_error_pct is not None and previous_pct is not None:
        change = round(service_error_pct - previous_pct, 1)
        chips.append(
            {
                "label": "Service errors",
                "text": f"{change:+.1f} pp",
                "tone": "bad" if change > 0 else "neutral",
            }
        )
    jobs_delta = _percent_change(analyses_total, previous["jobs"])
    if jobs_delta is not None:
        chips.append(
            {"label": "Jobs finished", "text": f"{jobs_delta:+.1f}%", "tone": "neutral"}
        )
    return chips


def _analysis_daily(
    rows: list[AnalysisOutcomeDaily],
    window_start: date,
    collection_start: date | None,
) -> list[dict[str, Any]]:
    """Per-day job outcomes; pre-collection days stay uncovered, not zero."""
    per_day: dict[date, dict[str, int]] = {}
    for row in rows:
        counts = per_day.setdefault(
            row.day, {"completed": 0, "partial": 0, "failed": 0}
        )
        counts["completed"] += row.completed
        counts["partial"] += row.partial
        counts["failed"] += row.failed
    series: list[dict[str, Any]] = []
    for offset in range(ACTIVITY_WINDOW_DAYS):
        day = window_start + timedelta(days=offset)
        covered = collection_start is not None and day >= collection_start
        daily = per_day.get(day) if covered else None
        outcome = daily or {"completed": 0, "partial": 0, "failed": 0}
        series.append(
            {
                "date": day,
                "covered": covered,
                "total": sum(outcome.values()),
                **outcome,
            }
        )
    return series


def _backlog(db: Session, org_id: uuid.UUID) -> int:
    """Retained all-time accepted minus finished jobs (separate from the window)."""
    accepted_all = db.scalar(
        select(func.sum(ApiRequestDaily.accepted_202)).where(
            ApiRequestDaily.org_id == org_id
        )
    )
    finished_all = db.scalar(
        select(
            func.sum(
                AnalysisOutcomeDaily.completed
                + AnalysisOutcomeDaily.partial
                + AnalysisOutcomeDaily.failed
            )
        ).where(AnalysisOutcomeDaily.org_id == org_id)
    )
    accepted = int(accepted_all or 0)
    finished = int(finished_all or 0)
    return max(0, accepted - finished)


def _callouts(
    counts: Mapping[str, int],
    requests_total: int,
    previous: Mapping[str, int],
) -> dict[str, Any]:
    """Bounded rules turning counts into actionable notes."""
    service_error_pct = _share(counts["service_error_5xx"], requests_total)
    previous_pct = _share(previous["service_error_5xx"], previous["requests"])
    elevated = service_error_pct is not None and (
        service_error_pct >= 2.0
        or (
            previous["requests"] >= 20
            and previous_pct is not None
            and service_error_pct >= 0.5
            and service_error_pct >= 2 * previous_pct
        )
    )
    return {
        "service_errors": elevated,
        "service_error_pct": service_error_pct,
        "rate_limited": counts["rate_limited"],
        "quota_limited": counts["quota_limited"],
    }


def build_activity_summary(
    db: Session, org_id: uuid.UUID, today: date
) -> dict[str, Any]:
    """Aggregate the dashboard's API activity panel (last 7 UTC days).

    Sums only stored daily aggregates, scoped to the organization:
    days before its collection start are gaps (never backfilled zeros),
    and an organization with no rows gets the "No data yet" state. The
    previous 7 days supply the delta chips and callout baselines.

    Args:
        db: Open database session.
        org_id: Organization whose aggregates to read.
        today: Current UTC date; the window ends on it.

    Returns:
        Panel context with totals, shares, request and analysis rows,
        daily series, week-over-week deltas, and callouts.
        ``collection_start`` is None when the
        organization has no retained rows.
    """
    window_start = today - timedelta(days=ACTIVITY_WINDOW_DAYS - 1)
    requests, analyses = _fetch_window(db, org_id, window_start, today)
    previous = _window_totals(
        db,
        org_id,
        window_start - timedelta(days=ACTIVITY_WINDOW_DAYS),
        window_start - timedelta(days=1),
    )
    collection_start = _collection_start(db, org_id)
    counts = _request_totals(requests)
    requests_total = _requests_denominator(counts)
    job_counts = _analysis_totals(analyses)
    analyses_total = sum(job_counts.values())
    request_rows = [
        {"label": label, "count": counts[name]}
        for name, label in (
            ("success_2xx", "Successful responses (2xx)"),
            ("invalid_input", "Invalid input"),
            ("rate_limited", "Rate-limit hits"),
            ("quota_limited", "Quota-limit hits"),
            ("service_error_5xx", "Service errors (5xx)"),
            ("other", "Other responses"),
        )
        if counts[name]
    ]
    daily = _daily_series(requests, window_start, collection_start)
    analysis_daily = _analysis_daily(analyses, window_start, collection_start)
    metered = dict(
        db.execute(
            select(UsageDaily.day, func.sum(UsageDaily.requests))
            .where(
                UsageDaily.org_id == org_id, UsageDaily.day.between(window_start, today)
            )
            .group_by(UsageDaily.day)
        ).all()
    )
    for day, outcomes in zip(daily, analysis_daily, strict=True):
        day["metered"] = metered.get(day["date"], 0)
        day["outcomes"] = outcomes
    return {
        "collection_start": collection_start,
        "requests_total": requests_total,
        "success_count": counts["success_2xx"],
        "success_share": _share(counts["success_2xx"], requests_total),
        "error_share": _share(counts["service_error_5xx"], requests_total),
        "request_rows": request_rows,
        "analyses_total": analyses_total,
        "metered_total": sum(metered.values()),
        "analysis_rows": [
            {"label": name.capitalize(), "count": count, "outcome": name}
            for name, count in job_counts.items()
        ],
        "analysis_daily": analysis_daily,
        "deltas": _delta_chips(counts, requests_total, analyses_total, previous),
        "backlog": _backlog(db, org_id),
        "accepted_submissions": counts["accepted_202"],
        "callouts": _callouts(counts, requests_total, previous),
        "daily": daily,
        "peak": max(
            1,
            max(
                max(day["count"] or 0, day["metered"], day["outcomes"]["total"])
                for day in daily
            ),
        ),
    }
