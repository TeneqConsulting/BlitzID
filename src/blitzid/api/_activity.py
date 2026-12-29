"""Dashboard activity metrics: bounded daily aggregates per organization.

The dashboard's "API activity" panel is fed by two daily aggregate
tables owned by the website schema: ``api_request_daily`` (request
outcomes per organization, day, and route template) and
``analysis_outcome_daily`` (terminal job outcomes per organization,
day, and route template). Quota accounting (``usage_daily``,
``usage_endpoint_daily``) is separate and untouched.

Collection whitelist: date, organization id, route template, and
bounded outcome counts. Request bodies, OCR text, images, IPs, raw
URLs, tokens, job ids, and exception text are never collected — errors
are folded into a fixed category at request time and only the category
is stored.

Attribution rules: only requests authenticated for an organization are
recorded; unauthenticated requests are never attributed to an
organization. Job polls (``/v1/jobs/{job_id}``) and health checks
(``/v1/health``) are excluded from the request metrics. Analysis
outcomes are counted once per terminal job when the worker records the
result, never when a client polls.

Records are retained for :data:`ANALYTICS_RETENTION_DAYS` days and
older rows are purged at write time (at most once per UTC day, retried
on the next write after a failure). Recording is fire-and-forget:
failures are logged and the event dropped — writes are never retried,
because aggregate counters cannot be de-duplicated.

Thread safety: ``PostgresActivitySink`` shares no mutable state beyond
the connection pool and a lock-guarded purge day, so it may be called
from request threads and worker threads concurrently.
"""

from __future__ import annotations

import importlib
import logging
import threading
from collections.abc import Iterator, Mapping
from datetime import UTC, date, datetime, timedelta
from types import MappingProxyType
from typing import Any, Literal, Protocol

from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from blitzid.api._limits import BodyTooLarge
from blitzid.api._routes import ANALYTICS_EXCLUDED_ROUTES
from blitzid.exceptions import BlitzIDError

_LOG = logging.getLogger(__name__)

ANALYTICS_RETENTION_DAYS = 90

RequestCategory = Literal[
    "success_2xx",
    "invalid_input",
    "rate_limited",
    "quota_limited",
    "service_error_5xx",
    "other",
]
AnalysisOutcome = Literal["completed", "partial", "failed"]

_REQUEST_COUNTERS: tuple[str, ...] = (
    "success_2xx",
    "accepted_202",
    "invalid_input",
    "rate_limited",
    "quota_limited",
    "service_error_5xx",
    "other",
)
_ANALYSIS_COUNTERS: tuple[str, ...] = ("completed", "partial", "failed")

_ERROR_CODE_CATEGORIES: Mapping[str, RequestCategory] = MappingProxyType(
    {
        "rate_limited": "rate_limited",
        "auth_rate_limited": "rate_limited",
        "quota_exceeded": "quota_limited",
        "engine_unavailable": "other",
    }
)
_INVALID_INPUT_STATUSES = frozenset({400, 413, 415, 422})


def classify_response(status_code: int, error_code: str | None) -> RequestCategory:
    """Map one HTTP response to a bounded outcome category.

    Known error codes win where the status alone is ambiguous: 429
    splits into rate-limit vs quota-limit hits, and the 400 used for an
    unavailable engine is not invalid input. An uncategorized 429 falls
    to ``other`` rather than guessing.

    Args:
        status_code: Final HTTP status of the response.
        error_code: Structured ``SaasError`` code when one is known.

    Returns:
        The outcome category to count the request under.
    """
    if 200 <= status_code < 300:
        return "success_2xx"
    category = _ERROR_CODE_CATEGORIES.get(error_code or "")
    if category is not None:
        return category
    if status_code in _INVALID_INPUT_STATUSES:
        return "invalid_input"
    if 500 <= status_code < 600:
        return "service_error_5xx"
    return "other"


def _page_sections(page: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    for key, value in page.items():
        if key in (
            "state",
            "pages",
            "page",
            "error",
            "error_code",
            "input",
            "failed_page",
            "expires_at",
            "processing_time_ms",
        ):
            continue
        yield value if isinstance(value, Mapping) else {"error": "malformed section"}


def _iter_sections(result: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Yield every analysis section of a job, flattening PDF pages."""
    pages = result.get("pages")
    if isinstance(pages, list):
        for page in pages:
            if isinstance(page, Mapping):
                yield from _page_sections(page)
    else:
        yield from _page_sections(result)


def classify_analysis(result: Mapping[str, Any]) -> AnalysisOutcome:
    """Map one terminal job result to completed, partial, or failed.

    A section succeeded unless it carries an ``error`` key; a correctly
    returned business result (a "no match" consistency row, a rejected
    document check, zero detected faces) is a success, not a processing
    error. Multi-page PDF results pool every page's sections: all must
    succeed for ``completed``, some for ``partial``, and a failed job or
    a pool with no success is ``failed``.

    Args:
        result: The result dict the worker stored for the job.

    Returns:
        The outcome to count the terminal job under, once.
    """
    if result.get("state") == "failed":
        return "failed"
    total = succeeded = 0
    for section in _iter_sections(result):
        total += 1
        succeeded += "error" not in section
    if succeeded == 0:
        return "failed"
    return "completed" if succeeded == total else "partial"


class ActivitySink(Protocol):
    """Records bounded daily activity aggregates.

    Implementations must be thread-safe. Recording is fire-and-forget:
    callers catch and log failures, and writes are never retried
    because aggregate counters cannot be de-duplicated.
    """

    def record_request(
        self,
        day: date,
        org_id: str,
        route_template: str,
        category: RequestCategory,
        accepted_202: bool,
    ) -> None:
        """Count one authenticated request outcome for one day."""

    def record_analysis(
        self,
        day: date,
        org_id: str,
        route_template: str,
        outcome: AnalysisOutcome,
    ) -> None:
        """Count one terminal job outcome for one day."""


class PostgresActivitySink:
    """Postgres-backed daily aggregates for the dashboard activity panel.

    Separate from quota accounting: it writes only the two analytics
    tables and never touches ``usage_daily``/``usage_endpoint_daily``.
    """

    def __init__(self, database_url: str) -> None:
        try:
            rows = importlib.import_module("psycopg.rows")
            pool = importlib.import_module("psycopg_pool")
        except ImportError as e:
            raise BlitzIDError(
                "activity metrics require psycopg[binary] and psycopg-pool; "
                "install the blitzid `api` extra"
            ) from e

        self._pool = pool.ConnectionPool(
            database_url,
            min_size=1,
            max_size=4,
            timeout=2,
            kwargs={
                "row_factory": rows.dict_row,
                "application_name": "blitzid-activity",
                "connect_timeout": 2,
                "options": "-c statement_timeout=5000",
            },
            open=False,
        )
        self._pool.open(wait=False)
        self._purge_lock = threading.Lock()
        self._purged_on: date | None = None

    def record_request(
        self,
        day: date,
        org_id: str,
        route_template: str,
        category: RequestCategory,
        accepted_202: bool,
    ) -> None:
        """Count one authenticated request outcome for one UTC day.

        A 202 success also increments the accepted-submissions subset.
        Failures are logged and the event dropped — never retried.
        """
        increments = [int(name == category) for name in _REQUEST_COUNTERS]
        if accepted_202:
            increments[_REQUEST_COUNTERS.index("accepted_202")] += 1
        self._upsert(_INSERT_REQUEST, (org_id, day, route_template[:120]), increments)
        self._maybe_purge()

    def record_analysis(
        self,
        day: date,
        org_id: str,
        route_template: str,
        outcome: AnalysisOutcome,
    ) -> None:
        """Count one terminal job outcome for one UTC day.

        Failures are logged and the event dropped — never retried.
        """
        increments = [int(name == outcome) for name in _ANALYSIS_COUNTERS]
        self._upsert(_INSERT_ANALYSIS, (org_id, day, route_template[:120]), increments)
        self._maybe_purge()

    def purge_expired(self, today: date) -> int:
        """Delete aggregate rows older than the retention window.

        Args:
            today: Current UTC date.

        Returns:
            The number of deleted rows.
        """
        cutoff = today - timedelta(days=ANALYTICS_RETENTION_DAYS)
        deleted = 0
        # Table names come from the fixed tuple above, not from input;
        # the date is a bound parameter.
        with self._pool.connection() as conn, conn.cursor() as cur:
            for table in ("api_request_daily", "analysis_outcome_daily"):
                cur.execute(
                    f"DELETE FROM {table} WHERE day < %s",  # nosec B608
                    (cutoff,),
                )
                deleted += max(0, cur.rowcount or 0)
        return deleted

    def close(self) -> None:
        """Close the connection pool."""
        self._pool.close()

    def _upsert(
        self,
        sql: str,
        key: tuple[Any, ...],
        increments: list[int],
    ) -> None:
        try:
            with self._pool.connection() as conn, conn.cursor() as cur:
                cur.execute(sql, (*key, *increments, *increments))
        except Exception as e:
            _LOG.warning("activity metric dropped: %s", e)

    def _maybe_purge(self) -> None:
        today = datetime.now(UTC).date()
        with self._purge_lock:
            if self._purged_on == today:
                return
            try:
                self.purge_expired(today)
            except Exception as e:
                _LOG.warning("activity retention purge failed: %s", e)
                return
            self._purged_on = today


_INSERT_REQUEST = """
    INSERT INTO api_request_daily (
        org_id, day, route_template,
        success_2xx, accepted_202, invalid_input, rate_limited,
        quota_limited, service_error_5xx, other
    )
    VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (org_id, day, route_template) DO UPDATE SET
        success_2xx = api_request_daily.success_2xx + %s,
        accepted_202 = api_request_daily.accepted_202 + %s,
        invalid_input = api_request_daily.invalid_input + %s,
        rate_limited = api_request_daily.rate_limited + %s,
        quota_limited = api_request_daily.quota_limited + %s,
        service_error_5xx = api_request_daily.service_error_5xx + %s,
        other = api_request_daily.other + %s
"""

_INSERT_ANALYSIS = """
    INSERT INTO analysis_outcome_daily (
        org_id, day, route_template, completed, partial, failed
    )
    VALUES (%s::uuid, %s, %s, %s, %s, %s)
    ON CONFLICT (org_id, day, route_template) DO UPDATE SET
        completed = analysis_outcome_daily.completed + %s,
        partial = analysis_outcome_daily.partial + %s,
        failed = analysis_outcome_daily.failed + %s
"""


def build_activity_sink(database_url: str) -> PostgresActivitySink:
    """Build the hosted activity sink, requiring a SaaS database.

    Args:
        database_url: The ``BLITZID_SAAS_DATABASE_URL`` value.

    Returns:
        The Postgres-backed sink.

    Raises:
        BlitzIDError: ``database_url`` is empty.
    """
    if not database_url:
        raise BlitzIDError("BLITZID_SAAS_DATABASE_URL is required for activity metrics")
    return PostgresActivitySink(database_url)


def _record_activity(scope: Mapping[str, Any], status: int) -> None:
    state = scope.get("state") or {}
    org = state.get("activity_org")
    app = scope.get("app")
    sink = getattr(getattr(app, "state", None), "activity", None)
    route_template = getattr(scope.get("route"), "path", "")
    if sink is None or not org or not route_template:
        return
    if route_template in ANALYTICS_EXCLUDED_ROUTES:
        return
    category = classify_response(status, state.get("activity_code"))
    sink.record_request(
        day=datetime.now(UTC).date(),
        org_id=str(org),
        route_template=route_template,
        category=category,
        accepted_202=status == 202 and category == "success_2xx",
    )


def _record_metering(scope: Mapping[str, Any], status: int) -> None:
    """Complete successful quota reservations and release failed ones."""
    state = scope.get("state") or {}
    metering = state.get("metering")
    if not metering:
        return
    resolver, record, now, endpoint, reservation = metering
    if 200 <= status < 300:
        try:
            resolver.record_usage(record, now, endpoint)
        except Exception as e:
            _LOG.warning("usage recording dropped: %s", type(e).__name__)
        if reservation:
            resolver.complete_quota_reservation(record, now, reservation)
    elif reservation:
        resolver.release_quota_reservation(record, now, reservation)


class ActivityMiddleware:
    """Pure-ASGI middleware recording request outcomes and metering usage.

    Request metrics and usage/quota charges run after the response and
    never raise into the request path: a metrics failure is logged and
    dropped. Successful metered responses complete their atomic quota
    reservation; failed validation and server errors release it instead.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        status = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self._app(scope, receive, send_wrapper)
        except BodyTooLarge:
            await self._record(scope, 413)
            raise
        except Exception:
            await self._record(scope, 500)
            raise
        await self._record(scope, status)

    async def _record(self, scope: Scope, status: int) -> None:
        try:
            await run_in_threadpool(_record_activity, scope, status)
        except Exception as e:
            _LOG.warning("activity metric dropped: %s", e)
        try:
            await run_in_threadpool(_record_metering, scope, status)
        except Exception as e:
            _LOG.warning("usage metering dropped: %s", type(e).__name__)
