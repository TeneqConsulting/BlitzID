"""Activity dashboard and aggregation tests."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from saas_support import (
    _activate,
    _api_key_groups,
    _assert_activity_breakdown,
    _assert_activity_footnote,
    _assert_activity_health,
    _assert_activity_outcomes,
    _org_id,
    _seed_analysis_day,
    _seed_request_day,
    app,
)
from sqlalchemy import select

from app.config import Settings
from app.main import create_app
from app.models import (
    AnalysisOutcomeDaily,
    ApiKey,
    ApiRequestDaily,
    Organization,
    UsageDaily,
    utcnow,
)
from app.plans import limits_for

__all__ = ["app"]


def test_dashboard_activity_shows_no_data_without_aggregates(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    dashboard = client.get("/dashboard").text
    assert 'id="activity-title">API activity</h2>' in dashboard
    assert "Last 7 days (UTC)" in dashboard
    assert "No data yet" in dashboard
    assert 'href="/docs">Open the quickstart</a>' in dashboard
    assert 'class="activity-days"' not in dashboard
    assert "Accepted submissions" not in dashboard


def test_dashboard_activity_shows_counts_percentages_and_labels(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(
        app,
        org_id,
        today,
        success_2xx=11,
        accepted_202=3,
        invalid_input=2,
        rate_limited=1,
        quota_limited=1,
        service_error_5xx=2,
        other=1,
    )
    _seed_analysis_day(app, org_id, today, completed=5, partial=1, failed=1)
    dashboard = client.get("/dashboard").text
    assert "No data yet" not in dashboard
    _assert_activity_health(dashboard)
    _assert_activity_outcomes(dashboard)
    _assert_activity_breakdown(dashboard)
    _assert_activity_footnote(dashboard, today)


def test_dashboard_activity_aggregates_days_and_routes_in_the_window(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(
        app, org_id, today - timedelta(days=6), route="/v1/analyze", success_2xx=4
    )
    _seed_request_day(
        app,
        org_id,
        today - timedelta(days=1),
        route="/v1/verify",
        success_2xx=6,
        service_error_5xx=2,
    )
    _seed_request_day(app, org_id, today - timedelta(days=8), success_2xx=100, other=7)
    _seed_analysis_day(app, org_id, today - timedelta(days=6), completed=1)
    _seed_analysis_day(app, org_id, today - timedelta(days=30), completed=99)
    dashboard = client.get("/dashboard").text
    assert "<strong>83.3%</strong> 10 of 12" in dashboard
    assert re.search(r"Jobs finished</dt>\s*<dd [^>]+><strong>1</strong>", dashboard)
    start = today - timedelta(days=30)
    assert f'<time datetime="{start.isoformat()}">{start:%b %d, %Y}</time>' in dashboard
    assert "Other responses" not in dashboard


def test_dashboard_activity_is_scoped_to_the_organization(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(app, org_id, today, success_2xx=5, accepted_202=2)
    _seed_analysis_day(app, org_id, today, completed=2)
    with app.state.db.session_factory() as db:
        other = Organization(name="Other Co")
        db.add(other)
        db.commit()
        other_id = other.id
    _seed_request_day(app, other_id, today, success_2xx=999999, accepted_202=999999)
    _seed_analysis_day(app, other_id, today, completed=999999)
    dashboard = client.get("/dashboard").text
    assert "<strong>100.0%</strong> 5 of 5" in dashboard
    assert re.search(r"Jobs finished</dt>\s*<dd [^>]+><strong>2</strong>", dashboard)
    assert "999,999" not in dashboard


def test_dashboard_activity_does_not_backfill_days_before_collection(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(app, org_id, today - timedelta(days=1), success_2xx=3)
    dashboard = client.get("/dashboard").text
    start = today - timedelta(days=1)
    assert f'<time datetime="{start.isoformat()}">{start:%b %d, %Y}</time>' in dashboard
    assert dashboard.count("activity-day--gap") == 5
    assert 'class="activity-day activity-day--today"' in dashboard
    assert "Dashes mark days before collection." in dashboard
    assert "No analyses finished in this period." in dashboard
    assert "No data yet" not in dashboard


@pytest.mark.parametrize("analysis_only", [False, True])
def test_dashboard_activity_omits_request_rates_without_requests_in_window(
    app: Any,
    client: TestClient,
    analysis_only: bool,
    sign_in: Callable[[TestClient], None],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(app, org_id, today - timedelta(days=8), success_2xx=42)
    if analysis_only:
        _seed_analysis_day(app, org_id, today, completed=1)
    dashboard = client.get("/dashboard").text
    assert "Successful responses (2xx)" not in dashboard
    assert "Request breakdown" not in dashboard
    if analysis_only:
        assert 'class="activity-days"' in dashboard
        assert 'title="1 completed"' in dashboard
    else:
        assert 'class="activity-days"' not in dashboard
        assert "No activity in the last 7 days" in dashboard


def test_dashboard_activity_shows_deltas_against_the_previous_window(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(app, org_id, today - timedelta(days=11), success_2xx=20)
    _seed_analysis_day(app, org_id, today - timedelta(days=11), completed=4)
    _seed_request_day(app, org_id, today, success_2xx=30, service_error_5xx=2)
    _seed_analysis_day(app, org_id, today, completed=8)
    dashboard = client.get("/dashboard").text
    assert "vs previous 7 days" in dashboard
    assert "Requests <b>+60.0%</b>" in dashboard
    assert "Jobs finished <b>+100.0%</b>" in dashboard
    assert 'class="delta-chip delta-chip--bad"' in dashboard
    assert "+6.2 pp" in dashboard


def test_dashboard_activity_hides_deltas_without_a_baseline(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    _seed_request_day(app, org_id, utcnow().date(), success_2xx=5)
    dashboard = client.get("/dashboard").text
    assert "vs previous 7 days" not in dashboard
    assert "delta-chip" not in dashboard


def test_dashboard_activity_shows_accepted_and_in_flight_separately(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(
        app, org_id, today - timedelta(days=30), success_2xx=5, accepted_202=5
    )
    _seed_request_day(app, org_id, today, success_2xx=10, accepted_202=10)
    _seed_analysis_day(app, org_id, today, completed=6, partial=1)
    dashboard = client.get("/dashboard").text
    assert "10 accepted submissions (202)" in dashboard
    assert "submissions accepted &rarr;" not in dashboard
    assert "8 in flight" in dashboard


def test_dashboard_activity_callouts_flag_limits_and_service_errors(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    _seed_request_day(
        app,
        org_id,
        utcnow().date(),
        success_2xx=10,
        service_error_5xx=3,
        rate_limited=2,
        quota_limited=1,
    )
    dashboard = client.get("/dashboard").text
    assert "Service errors elevated (18.8% of requests)" in dashboard
    assert "Rate-limit hits: 2. Space out requests." in dashboard
    assert 'Quota-limit hits: 1. See <a href="#usage-title">' in dashboard


def test_dashboard_activity_callouts_flag_doubled_error_rate(
    app: Any, client: TestClient, sign_in: Callable[[TestClient], None]
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    org_id = _org_id(app)
    today = utcnow().date()
    _seed_request_day(
        app, org_id, today - timedelta(days=11), success_2xx=200, service_error_5xx=1
    )
    _seed_request_day(app, org_id, today, success_2xx=99, service_error_5xx=1)
    dashboard = client.get("/dashboard").text
    assert "Service errors elevated" in dashboard


def test_dashboard_shows_actual_usage_without_projection(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="starter")
    token = csrf_token(client)
    client.post("/dashboard/keys", data={"name": "Prod", "csrf_token": token})
    org_id = _org_id(app)
    today = utcnow().date()
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        for offset in range(3):
            db.add(
                UsageDaily(
                    org_id=key.org_id,
                    api_key_id=key.id,
                    day=today - timedelta(days=offset),
                    requests=100,
                )
            )
        db.commit()
    _seed_request_day(app, org_id, today, success_2xx=3)
    dashboard = client.get("/dashboard").text
    starter = limits_for("starter")
    assert starter is not None
    quota = starter.request_quota
    assert quota is not None
    assert (
        "Metered requests are the successful calls that count toward your quota"
        in dashboard
    )
    assert "On pace for" not in dashboard
    assert f"/ {quota:,} requests" in dashboard
    assert "Activity counts failed and limited requests too" in dashboard


def test_activity_schema_collects_no_request_detail() -> None:
    assert {column.name for column in ApiRequestDaily.__table__.columns} == {
        "org_id",
        "day",
        "route_template",
        "success_2xx",
        "accepted_202",
        "invalid_input",
        "rate_limited",
        "quota_limited",
        "service_error_5xx",
        "other",
    }
    assert {column.name for column in AnalysisOutcomeDaily.__table__.columns} == {
        "org_id",
        "day",
        "route_template",
        "completed",
        "partial",
        "failed",
    }


def test_rotating_multiple_keys_allowed_at_plan_limit(
    app: Any,
    client: TestClient,
    sign_in: Callable[[TestClient], None],
    csrf_token: Callable[[TestClient], str],
) -> None:
    sign_in(client)
    _activate(app, plan="pro")
    token = csrf_token(client)
    for index in range(5):
        created = client.post(
            "/dashboard/keys",
            data={"name": f"Key {index}", "csrf_token": token},
        )
        assert created.status_code == 200
    permanent, rotating = _api_key_groups(app)
    assert len(permanent) == 5 and len(rotating) == 0
    for key in permanent:
        rotated = client.post(
            f"/dashboard/keys/{key.id}/rotate", data={"csrf_token": token}
        )
        assert rotated.status_code == 200 and "Key rotated" in rotated.text
    permanent, rotating = _api_key_groups(app)
    assert len(permanent) == 5 and len(rotating) == 5
    for key, error in ((permanent[0], "keylimit"), (rotating[0], "inactive")):
        rejected = client.post(
            f"/dashboard/keys/{key.id}/rotate",
            data={"csrf_token": token},
            follow_redirects=False,
        )
        assert rejected.status_code == 303
        assert rejected.headers["location"] == (
            f"/dashboard?error={error}&at=keys#keys"
        )


@pytest.mark.parametrize(
    "secret",
    ["", "change-me", "changeme", "short-secret", " " * 40, "a" * 31 + " "],
)
def test_production_startup_rejects_weak_session_secrets(
    schema_file: Any, secret: str
) -> None:
    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        create_app(
            Settings(
                openapi_path=schema_file,
                environment="production",
                database_url="sqlite+pysqlite:///:memory:",
                session_secret=secret,
            )
        )


def test_production_startup_accepts_a_generated_session_secret(
    schema_file: Any,
) -> None:
    assert (
        create_app(
            Settings(
                openapi_path=schema_file,
                environment="production",
                database_url="sqlite+pysqlite:///:memory:",
                session_secret="a" * 64,
            )
        )
        is not None
    )
