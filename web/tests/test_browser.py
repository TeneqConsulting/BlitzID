"""Chromium regressions for the Stripe handoff and responsive dashboard flows."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import fakeredis
import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import auth
from app.cache import KeyCache
from app.config import Settings
from app.keys import expiry_label
from app.main import create_app
from app.models import (
    AnalysisOutcomeDaily,
    ApiKey,
    ApiRequestDaily,
    Organization,
    UsageDaily,
    utcnow,
)

CHROMIUM = shutil.which("chromium") or shutil.which("chromium-browser")
CHROMEDRIVER = shutil.which("chromedriver")
OPENSSL = shutil.which("openssl")

pytestmark = pytest.mark.skipif(
    not CHROMIUM or not CHROMEDRIVER or not OPENSSL,
    reason="Chromium, chromedriver, and openssl are required for browser regressions",
)


class FakeProvider:
    name = "google"

    async def authorize_redirect(self, request: Any) -> Any:
        from fastapi.responses import RedirectResponse

        return RedirectResponse("/fake-oauth", status_code=303)

    async def fetch_profile(self, request: Any) -> auth.OAuthProfile:
        return auth.OAuthProfile(
            provider="google",
            subject="sub-browser",
            email="browser@example.com",
            email_verified=True,
            name="Browser Tester",
            avatar_url=None,
        )


class FakeBilling:
    def __init__(self, checkout_url: str, portal_url: str) -> None:
        self.checkout_url = checkout_url
        self.portal_url = portal_url

    def ensure_customer(self, org_id: str, email: str, name: str | None) -> str:
        return "cus_browser"

    def find_open_checkout(self, customer_id: str, org_id: str, plan: str) -> None:
        return None

    def has_live_subscription(self, customer_id: str) -> bool:
        return False

    def create_checkout(
        self,
        customer_id: str,
        plan: str,
        org_id: str,
        success_url: str,
        cancel_url: str,
    ) -> str:
        return self.checkout_url

    def create_portal(self, customer_id: str, return_url: str) -> str:
        return self.portal_url

    def create_plan_change(
        self, customer_id: str, current_plan: str, plan: str, return_url: str
    ) -> str:
        return f"{self.portal_url}/plan"

    def create_cancellation(self, customer_id: str, return_url: str) -> str:
        return f"{self.portal_url}/cancel"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _LiveServer:
    def __init__(self, app: Any, port: int | None = None) -> None:
        self.port = port or _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self.thread = threading.Thread(
            target=lambda: asyncio.run(self.server.serve()), daemon=True
        )

    def start(self) -> None:
        self.thread.start()
        deadline = time.time() + 10
        while time.time() < deadline:
            if self.server.started:
                try:
                    with socket.create_connection(("127.0.0.1", self.port), 0.2):
                        return
                except OSError:
                    pass
            time.sleep(0.05)
        raise AssertionError("live web server did not start")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


class _StripeFixture:
    def __init__(self, tmp_path: Path) -> None:
        self.paths: list[str] = []
        cert = tmp_path / "cert.pem"
        key = tmp_path / "key.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-days",
                "1",
                "-nodes",
                "-subj",
                "/CN=checkout.stripe.com",
            ],
            check=True,
            capture_output=True,
        )
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                fixture.paths.append(self.path)
                body = b"<!doctype html><title>Stripe Fixture</title><h1>Stripe</h1>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.httpd.server_address[1])
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=str(cert), keyfile=str(key))
        self.httpd.socket = context.wrap_socket(self.httpd.socket, server_side=True)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class Browser:
    def __init__(self, tmp_path: Path) -> None:
        self.port = _free_port()
        self.process = subprocess.Popen(
            [
                CHROMEDRIVER or "chromedriver",
                f"--port={self.port}",
                "--log-path=" + str(tmp_path / "chromedriver.log"),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{self.port}", timeout=30)
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                if self.http.get("/status").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        else:
            raise AssertionError("chromedriver did not start")
        response = self.http.post(
            "/session",
            json={
                "capabilities": {
                    "alwaysMatch": {
                        "browserName": "chrome",
                        "goog:chromeOptions": {
                            "binary": CHROMIUM,
                            "args": [
                                "--headless=new",
                                "--no-sandbox",
                                "--disable-gpu",
                                "--disable-dev-shm-usage",
                                "--ignore-certificate-errors",
                                "--host-resolver-rules=MAP checkout.stripe.com "
                                "127.0.0.1, MAP billing.stripe.com 127.0.0.1",
                            ],
                        },
                    }
                }
            },
        )
        response.raise_for_status()
        self.session = response.json()["value"]["sessionId"]

    def _cmd(self, method: str, path: str, payload: Any = None) -> Any:
        response = self.http.request(
            method,
            f"/session/{self.session}{path}",
            json=payload,
        )
        if response.status_code >= 400:
            raise AssertionError(
                f"{method} {path}: {response.status_code} {response.text}"
            )
        data = response.json()
        return data.get("value")

    def quit(self) -> None:
        try:
            self.http.delete(f"/session/{self.session}")
        finally:
            self.http.close()
            self.process.terminate()
            self.process.wait(timeout=5)

    def add_cookie(self, name: str, value: str, base: str) -> None:
        self._cmd(
            "POST",
            "/cookie",
            {"cookie": {"name": name, "value": value, "url": base}},
        )

    def navigate(self, url: str) -> None:
        self._cmd("POST", "/url", {"url": url})

    def current_url(self) -> str:
        return str(self._cmd("GET", "/url"))

    def title(self) -> str:
        return str(self._cmd("GET", "/title"))

    def set_window(self, width: int, height: int) -> None:
        self._cmd(
            "POST", "/window/rect", {"width": width, "height": height, "x": 0, "y": 0}
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.execute("return window.innerWidth") == width:
                return
            time.sleep(0.05)
        raise AssertionError(f"Chromium viewport did not resize to {width}px")

    def execute(self, script: str, *args: Any) -> Any:
        return self._cmd(
            "POST", "/execute/sync", {"script": script, "args": list(args)}
        )

    def find(self, using: str, value: str) -> str:
        element = self._cmd("POST", "/element", {"using": using, "value": value})
        return str(element["element-6066-11e4-a52e-4f735466cecf"])

    def click(self, using: str, value: str, *, js_fallback: bool = False) -> None:
        element = self.find(using, value)
        self._cmd(
            "POST",
            "/execute/sync",
            {
                "script": (
                    "arguments[0].scrollIntoView({"
                    "block: 'center', inline: 'center', behavior: 'instant'"
                    "});"
                ),
                "args": [{"element-6066-11e4-a52e-4f735466cecf": element}],
            },
        )
        element = self.find(using, value)
        try:
            self._cmd("POST", f"/element/{element}/click", {})
        except AssertionError:
            if not js_fallback:
                raise
            self._cmd(
                "POST",
                "/execute/sync",
                {
                    "script": "arguments[0].click();",
                    "args": [{"element-6066-11e4-a52e-4f735466cecf": element}],
                },
            )

    def wait_url(self, predicate: Callable[[str], bool], timeout: float = 10) -> str:
        deadline = time.time() + timeout
        last = ""
        while time.time() < deadline:
            try:
                last = self.current_url()
                if predicate(last):
                    return last
            except AssertionError:
                pass
            time.sleep(0.1)
        raise AssertionError(f"timed out waiting for URL; last={last!r}")


@pytest.fixture
def live_app(tmp_path: Path) -> Any:
    settings_path = tmp_path / "openapi.json"
    settings_path.write_text(
        json.dumps(
            {
                "openapi": "3.1.0",
                "info": {"title": "BlitzID API", "version": "9.9.9"},
                "paths": {},
            }
        ),
        encoding="utf-8",
    )
    stripe = _StripeFixture(tmp_path)
    # Reserve a port first so app_base_url matches the live server.
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    app = create_app(
        Settings(
            openapi_path=settings_path,
            database_url=f"sqlite+pysqlite:///{tmp_path / 'web.db'}",
            session_secret="browser-test-session-secret",
            app_base_url=base,
            environment="test",
            version="9.9.9",
        )
    )
    app.state.oauth_providers = {"google": FakeProvider()}
    app.state.billing = FakeBilling(
        f"https://checkout.stripe.com:{stripe.port}/session",
        f"https://billing.stripe.com:{stripe.port}/portal",
    )
    app.state.key_cache = KeyCache(fakeredis.FakeRedis(decode_responses=True))
    server = _LiveServer(app, port=port)
    server.start()
    client = TestClient(app)
    login_start = client.get("/auth/login/google", follow_redirects=False)
    assert login_start.status_code == 303
    callback = client.get(
        "/auth/callback/google?code=x&state=y", follow_redirects=False
    )
    assert callback.status_code == 303
    cookie = client.cookies.get("blitzid_session")
    assert cookie
    try:
        yield app, server, stripe, cookie, client
    finally:
        server.stop()
        stripe.stop()


def _new_browser(tmp_path: Path) -> Browser:
    return Browser(tmp_path)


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


def _login_browser(browser: Browser, base: str, cookie: str) -> None:
    browser.navigate(f"{base}/login")
    browser.add_cookie("blitzid_session", cookie, base)


def _assert_reveal_widths(browser: Browser, widths: tuple[int, ...]) -> None:
    for width in widths:
        browser.set_window(width, 844)
        metrics = browser.execute(
            """
            const keyEl = document.querySelector('#new-key');
            const key = keyEl ? keyEl.textContent.trim() : '';
            const quickEl = document.querySelector('#reveal-quickstart-code');
            const quickstart = quickEl ? quickEl.textContent : '';
            const copy = document.querySelector('[data-copy="reveal-quickstart-code"]');
            const style = getComputedStyle(copy);
            const background = getComputedStyle(quickEl.parentElement).backgroundColor;
            const luminance = (color) => color.match(/[0-9]+/g).slice(0, 3)
              .map((x) => Number(x) / 255)
              .map((x) => x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)
              .reduce((y, x, i) => y + x * [0.2126, 0.7152, 0.0722][i], 0);
            const contrast = (a, b) => {
              const values = [luminance(a), luminance(b)].sort((x, y) => y - x);
              return (values[0] + 0.05) / (values[1] + 0.05);
            };
            const copyHelp = 'Copy button not working?';
            return {
              overflow: document.documentElement.scrollWidth - window.innerWidth,
              keyInQuickstart: key.length > 0 && quickstart.includes(key),
              hasCopyHelp: document.body.innerText.includes(copyHelp),
              copyTextContrast: contrast(style.color, background),
              copyBorderContrast: contrast(style.borderTopColor, background),
              copyOverlapsCode: copy.getBoundingClientRect().bottom >
                quickEl.getBoundingClientRect().top + 1,
              innerWidth: window.innerWidth,
            };
            """
        )
        assert metrics["innerWidth"] == width
        assert metrics["overflow"] <= 1
        assert metrics["keyInQuickstart"] is False
        assert metrics["hasCopyHelp"] is True
        assert metrics["copyTextContrast"] >= 4.5
        assert metrics["copyBorderContrast"] >= 3
        assert metrics["copyOverlapsCode"] is False


def _assert_first_key_flow(
    browser: Browser, base: str, cookie: str, widths: tuple[int, ...]
) -> None:
    _login_browser(browser, base, cookie)
    browser.set_window(390, 844)
    browser.navigate(f"{base}/dashboard")
    viewport = browser.execute(
        """
        const button = [...document.querySelectorAll('button')]
          .find((b) => b.textContent.trim() === 'Create API key');
        if (!button) return null;
        const rect = button.getBoundingClientRect();
        return {
          top: rect.top,
          bottom: rect.bottom,
          height: window.innerHeight,
          overflow: document.documentElement.scrollWidth - window.innerWidth,
        };
        """
    )
    assert viewport is not None
    assert viewport["top"] >= 0 and viewport["bottom"] <= viewport["height"]
    assert viewport["overflow"] <= 1
    browser.click("css selector", '.dashboard-nav a[href="#keys"]')
    browser.wait_url(
        lambda url: (
            url.endswith("#keys")
            and browser.execute("return document.activeElement.id") == "keys"
        )
    )
    assert (
        browser.execute(
            "return document.querySelector('.dashboard-nav [aria-current]').hash"
        )
        == "#keys"
    )
    browser.click("xpath", "//button[normalize-space()='Create API key']")
    browser.wait_url(lambda url: "/dashboard/keys/revealed" in url)
    _assert_reveal_widths(browser, widths)


def _prepare_long_name_key(app: Any) -> None:
    long_name = "Production key " + "for the " * 18
    with app.state.db.session_factory() as db:
        org = db.scalars(select(Organization)).one()
        key = db.scalars(select(ApiKey)).one()
        assert org is not None and key is not None
        org.plan = "pro"
        org.subscription_status = "active"
        org.stripe_customer_id = "cus_browser"
        org.plan_changed_at = utcnow()
        key.name = long_name
        db.commit()


def _assert_key_layout_widths(
    browser: Browser, base: str, widths: tuple[int, ...]
) -> None:
    for width in widths:
        browser.set_window(width, 900)
        browser.navigate(f"{base}/dashboard#keys")
        layout = browser.execute(
            """
            const buttons = [...document.querySelectorAll('a.button, button')]
              .filter((el) => ['Rotate', 'Revoke'].includes(el.textContent.trim()))
              .map((el) => {
                const rect = el.getBoundingClientRect();
                return {
                  text: el.textContent.trim(),
                  left: rect.left,
                  right: rect.right,
                  width: rect.width,
                  height: rect.height,
                };
              });
            return {
              innerWidth: window.innerWidth,
              overflow: document.documentElement.scrollWidth - window.innerWidth,
              buttons,
            };
            """
        )
        assert layout["innerWidth"] == width
        assert layout["overflow"] <= 1
        labels = {button["text"] for button in layout["buttons"]}
        assert {"Rotate", "Revoke"} <= labels
        for button in layout["buttons"]:
            assert button["left"] >= 0
            assert button["right"] <= width + 0.5
            assert button["width"] > 0 and button["height"] > 0


def _wait_for_text(browser: Browser, text: str, timeout: float = 5) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if text in browser.execute("return document.body.innerText"):
            return True
        time.sleep(0.1)
    return False


def _rotated_expiry_label(app: Any) -> str:
    with app.state.db.session_factory() as db:
        keys = list(db.scalars(select(ApiKey)))
    old = next((key for key in keys if key.expires_at is not None), None)
    assert old is not None and old.expires_at is not None
    return expiry_label(old.expires_at, utcnow())


def _rotate_and_revoke_through_ui(browser: Browser, base: str, app: Any) -> None:
    browser.set_window(521, 900)
    browser.navigate(f"{base}/dashboard#keys")
    browser.execute("window.confirm = () => true;")
    browser.click("xpath", "//button[normalize-space()='Rotate']")
    browser.wait_url(lambda url: "/dashboard/keys/revealed" in url)
    browser.navigate(f"{base}/dashboard#keys")
    rotated_text = browser.execute("return document.body.innerText")
    assert "OLD KEY" in rotated_text and "REPLACEMENT" in rotated_text
    assert f"Expires {_rotated_expiry_label(app)}" in rotated_text
    browser.click("xpath", "(//a[contains(@href, '/dashboard?revoke=')])[1]")
    browser.wait_url(lambda url: "/dashboard?revoke=" in url)
    browser.click("xpath", "//button[normalize-space()='Revoke key']")
    browser.wait_url(lambda url: "key-revoked" in url or url.endswith("/dashboard"))
    assert _wait_for_text(browser, "Inactive keys (1)")


def _assert_docs_layouts(browser: Browser, base: str, widths: tuple[int, ...]) -> None:
    for width in widths:
        browser.set_window(width, 900)
        browser.navigate(f"{base}/docs")
        docs_layout = browser.execute(
            """
            return {
              innerWidth: window.innerWidth,
              overflow: document.documentElement.scrollWidth - window.innerWidth,
              hasSiteHeader: Boolean(document.querySelector('.site-header')),
              hasReference: Boolean(document.querySelector('#api-reference-root')),
            };
            """
        )
        assert docs_layout["innerWidth"] == width
        assert docs_layout["overflow"] <= 1
        assert not docs_layout["hasSiteHeader"]
        assert docs_layout["hasReference"]


def _landing_layout_metrics(browser: Browser, base: str, width: int) -> dict[str, Any]:
    browser.set_window(width, 900)
    browser.navigate(f"{base}/")
    return cast(
        dict[str, Any],
        browser.execute(
            """
        const json = document.querySelector('.demo__json').getBoundingClientRect();
        const doc = document.querySelector('.demo__doc').getBoundingClientRect();
        const label = document.querySelector('.demo__label');
        const result = document.querySelector('#tab-result');
        const request = document.querySelector('#tab-request');
        const resultBackground = getComputedStyle(result).backgroundColor;
        request.click();
        return {
          innerWidth: window.innerWidth,
          overflow: document.documentElement.scrollWidth - window.innerWidth,
          jsonTop: json.top,
          docTop: doc.top,
          labelClipped: label.scrollWidth > label.clientWidth,
          pricingColumns: getComputedStyle(document.querySelector('.pricing-grid'))
            .gridTemplateColumns.split(' ').length,
          selectedTabChangesColor: getComputedStyle(request).backgroundColor ===
            resultBackground && getComputedStyle(result).backgroundColor !==
            resultBackground,
        };
        """
        ),
    )


def _expected_pricing_columns(width: int) -> int:
    if width <= 600:
        return 1
    if width <= 980:
        return 2
    return 4


def _assert_landing_viewport(landing: dict[str, Any], width: int) -> None:
    assert landing["innerWidth"] == width
    assert landing["overflow"] <= 1
    assert not landing["labelClipped"]
    assert landing["selectedTabChangesColor"]
    assert landing["pricingColumns"] == _expected_pricing_columns(width)


def _assert_landing_stack(landing: dict[str, Any], width: int) -> None:
    if width <= 600:
        assert landing["jsonTop"] < landing["docTop"]
    if width == 390:
        assert landing["docTop"] < 844


def _assert_landing_copy_visible(browser: Browser) -> None:
    text = browser.execute("return document.body.innerText.replace(/\\s+/g, ' ')")
    assert "Start with 100 free requests a month" in text
    assert "All plans include every analysis. No card required." in text
    assert "Need a custom Enterprise plan?" in text
    assert "Enterprise: contact sales" not in text


def _assert_landing_layouts(
    browser: Browser, base: str, widths: tuple[int, ...]
) -> None:
    for width in widths:
        landing = _landing_layout_metrics(browser, base, width)
        _assert_landing_viewport(landing, width)
        _assert_landing_stack(landing, width)
        _assert_landing_copy_visible(browser)


def _hero_scan_state(browser: Browser) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        browser.execute(
            """
        const cls = (sel, name) =>
          document.querySelector(sel).classList.contains(name);
        return {
          scanning: cls('.demo__doc', 'is-scanning'),
          syncing: cls('.demo', 'is-syncing'),
          lit: [...document.querySelectorAll('.demo__line')].every((line) =>
            line.classList.contains('is-lit')
          ),
        };
        """
        ),
    )


def _wait_for_hero_scan_started(browser: Browser, timeout: float = 8) -> None:
    deadline = time.time() + timeout
    state = _hero_scan_state(browser)
    while time.time() < deadline:
        state = _hero_scan_state(browser)
        if state["scanning"]:
            return
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for the hero scan to start; {state!r}")


def _wait_for_hero_scan_settled(browser: Browser, timeout: float = 8) -> None:
    deadline = time.time() + timeout
    state = _hero_scan_state(browser)
    while time.time() < deadline:
        state = _hero_scan_state(browser)
        if state == {"scanning": False, "syncing": False, "lit": True}:
            return
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for the hero scan to finish; {state!r}")


def _wait_for_page_timers(browser: Browser, delay_ms: int) -> None:
    """Block page time so pending ``setTimeout`` callbacks fire before the next read."""
    script = f"return new Promise((ok) => setTimeout(() => ok('done'), {delay_ms}));"
    assert browser.execute(script) == "done"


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
