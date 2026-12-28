"""Chromium regressions for the Stripe handoff and responsive dashboard flows."""

from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from app.models import (
    AnalysisOutcomeDaily,
    ApiKey,
    ApiRequestDaily,
    Organization,
    UsageDaily,
    utcnow,
)

__all__ = ["live_app"]

from browser_support import (
    CHROMEDRIVER,
    CHROMIUM,
    OPENSSL,
    _assert_docs_layouts,
    _assert_first_key_flow,
    _assert_key_layout_widths,
    _assert_landing_layouts,
    _hero_scan_state,
    _new_browser,
    _prepare_long_name_key,
    _rotate_and_revoke_through_ui,
    _wait_for_hero_scan_settled,
    _wait_for_hero_scan_started,
    _wait_for_page_timers,
    live_app,
)

pytestmark = pytest.mark.skipif(
    not CHROMIUM or not CHROMEDRIVER or not OPENSSL,
    reason="Chromium, chromedriver, and openssl are required for browser regressions",
)


def test_chromium_follows_stripe_checkout_handoff(
    live_app: Any, tmp_path: Path
) -> None:
    _app, server, stripe, cookie, _client = live_app
    browser = _new_browser(tmp_path)
    try:
        browser.navigate(f"{server.base}/login")
        browser.add_cookie("blitzid_session", cookie, server.base)
        browser.navigate(f"{server.base}/dashboard?plans=1&plan=pro")
        assert "Pro selected." in browser.execute("return document.body.innerText")
        browser.click(
            "xpath",
            "//form[@action='/billing/checkout']//input[@value='pro']/ancestor::form//button",
            js_fallback=True,
        )
        final = browser.wait_url(
            lambda url: url.startswith(
                f"https://checkout.stripe.com:{stripe.port}/session"
            )
        )
        assert final == f"https://checkout.stripe.com:{stripe.port}/session"
        assert browser.title() == "Stripe Fixture"
        assert stripe.paths[0] == "/session"
    finally:
        browser.quit()


def test_chromium_responsive_key_docs_and_landing_flows(
    live_app: Any, tmp_path: Path
) -> None:
    app, server, _stripe, cookie, _client = live_app
    browser = _new_browser(tmp_path)
    widths = (320, 390, 521, 768, 1440)
    try:
        _assert_first_key_flow(browser, server.base, cookie, widths)
        _prepare_long_name_key(app)
        _assert_key_layout_widths(browser, server.base, widths)
        _rotate_and_revoke_through_ui(browser, server.base, app)
        _assert_docs_layouts(browser, server.base, widths)
        _assert_landing_layouts(browser, server.base, widths)
    finally:
        browser.quit()


def test_chromium_hero_scan_runs_once_and_replays_on_return(
    live_app: Any, tmp_path: Path
) -> None:
    _app, server, _stripe, _cookie, _client = live_app
    settled = {"scanning": False, "syncing": False, "lit": True}
    browser = _new_browser(tmp_path)
    try:
        browser.set_window(1440, 900)
        browser.navigate(f"{server.base}/")
        browser.execute(
            "document.querySelector('.demo').scrollIntoView({block: 'center'});"
        )
        _wait_for_hero_scan_settled(browser)
        browser.click("css selector", "#tab-request")
        browser.click("css selector", "#tab-result")
        _wait_for_hero_scan_started(browser)
        _wait_for_hero_scan_settled(browser)
        browser.click("css selector", "#tab-result")
        _wait_for_page_timers(browser, 400)
        assert _hero_scan_state(browser) == settled
        # A re-scheduled sweep would restart inside this window.
        _wait_for_page_timers(browser, 3200)
        assert _hero_scan_state(browser) == settled
    finally:
        browser.quit()


def test_chromium_unified_activity_chart(live_app: Any, tmp_path: Path) -> None:
    app, server, _stripe, cookie, client = live_app
    page = client.get("/dashboard")
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
    assert csrf is not None
    client.post("/dashboard/keys", data={"name": "Test", "csrf_token": csrf[1]})
    with app.state.db.session_factory() as db:
        key = db.scalars(select(ApiKey)).one()
        day = utcnow().date()
        record = {"org_id": key.org_id, "day": day, "route_template": "/v1/analyze"}
        db.add_all(
            [
                ApiRequestDaily(
                    **record, success_2xx=3, invalid_input=1, accepted_202=3
                ),
                AnalysisOutcomeDaily(**record, completed=1, partial=1, failed=1),
                UsageDaily(org_id=key.org_id, day=day, api_key_id=key.id, requests=2),
            ]
        )
        db.commit()
    browser = _new_browser(tmp_path)
    try:
        browser.navigate(f"{server.base}/login")
        browser.add_cookie("blitzid_session", cookie, server.base)
        for width in (320, 390, 768, 1440):
            browser.set_window(width, 900)
            browser.navigate(f"{server.base}/dashboard")
            metrics = browser.execute(
                """
                const chart = document.querySelector('.activity-days');
                const plot = chart.querySelector(
                  '.activity-day--today .activity-day__plot'
                );
                const bars = [...plot.children];
                const mobile = getComputedStyle(plot).flexDirection === 'column';
                const axis = mobile ? 'width' : 'height';
                const size = e => e.getBoundingClientRect()[axis];
                return {
                  chartCount: document.querySelectorAll(
                    '.activity-days, .usage-chart'
                  ).length,
                  days: chart.children.length,
                  sizes: bars.map(e => size(e) / size(bars[0])),
                  outcomes: bars[2].children.length,
                  overflow: document.documentElement.scrollWidth - innerWidth,
                };
                """
            )
            assert metrics["chartCount"] == 1
            assert metrics["days"] == 7
            assert metrics["sizes"] == pytest.approx([1, 0.5, 0.75], abs=0.02)
            assert metrics["outcomes"] == 3
            assert metrics["overflow"] <= 1
        browser.click("css selector", ".activity-outcomes-details summary")
        assert browser.execute(
            "return !!document.querySelector('.activity-outcomes-details[open]')"
        )
    finally:
        browser.quit()


def test_chromium_follows_portal_switch_and_cancel_handoffs(
    live_app: Any, tmp_path: Path
) -> None:
    app, server, stripe, cookie, _client = live_app
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        assert org is not None
        org.plan = "starter"
        org.subscription_status = "active"
        org.stripe_customer_id = "cus_browser"
        org.plan_changed_at = utcnow()
        org.current_period_end = utcnow() + timedelta(days=20)
        db.commit()
    browser = _new_browser(tmp_path)
    try:
        browser.set_window(1440, 1800)
        browser.navigate(f"{server.base}/login")
        browser.add_cookie("blitzid_session", cookie, server.base)

        browser.navigate(f"{server.base}/dashboard")
        browser.click(
            "xpath", "//button[normalize-space()='Manage billing']", js_fallback=True
        )
        assert (
            browser.wait_url(
                lambda url: url.startswith(
                    f"https://billing.stripe.com:{stripe.port}/portal"
                )
            )
            == f"https://billing.stripe.com:{stripe.port}/portal"
        )
        assert browser.title() == "Stripe Fixture"

        browser.navigate(f"{server.base}/dashboard?plans=1")
        browser.click(
            "xpath", "//button[normalize-space()='Switch to Pro']", js_fallback=True
        )
        assert (
            browser.wait_url(
                lambda url: url.startswith(
                    f"https://billing.stripe.com:{stripe.port}/portal/plan"
                )
            )
            == f"https://billing.stripe.com:{stripe.port}/portal/plan"
        )

        browser.navigate(f"{server.base}/dashboard")
        browser.click(
            "xpath", "//button[normalize-space()='Cancel plan']", js_fallback=True
        )
        assert (
            browser.wait_url(
                lambda url: url.startswith(
                    f"https://billing.stripe.com:{stripe.port}/portal/cancel"
                )
            )
            == f"https://billing.stripe.com:{stripe.port}/portal/cancel"
        )
    finally:
        browser.quit()
