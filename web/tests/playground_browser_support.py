"""Stub API, live Playground server, and helpers for browser tests."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from browser_support import (
    Browser,
    FakeProvider,
    _free_port,
    _LiveServer,
)
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from starlette.middleware.cors import CORSMiddleware

from app.cache import KeyCache
from app.config import Settings
from app.main import create_app
from app.models import ApiKey, Organization

WIDTHS = (320, 390, 521, 768, 1440)
SELFIE_IMAGE = (
    Path(__file__).resolve().parents[1] / "app" / "static" / "passport-specimen.webp"
)


@dataclass
class StubApi:
    challenge_action: str = "turn_head"
    liveness_status: int = 0
    liveness_detail: str = ""
    analyze_status: int = 0
    analyze_detail: str = ""
    verify_status: int = 0
    verify_detail: str = ""
    job_status: str = "done"
    pending_polls: int = 0
    poll_errors: list[int] = field(default_factory=list)
    liveness_live: bool = True
    verify_verified: bool = True
    challenge_count: int = 0
    job_count: int = 0
    requests: list[dict[str, Any]] = field(default_factory=list)

    def reset_scenario(self) -> None:
        self.challenge_action = "turn_head"
        self.liveness_status = 0
        self.liveness_detail = ""
        self.analyze_status = 0
        self.analyze_detail = ""
        self.verify_status = 0
        self.verify_detail = ""
        self.job_status = "done"
        self.pending_polls = 0
        self.poll_errors.clear()
        self.liveness_live = True
        self.verify_verified = True
        self.challenge_count = 0
        self.job_count = 0
        self.requests.clear()

    def recorded(self, path: str) -> list[dict[str, Any]]:
        return [request for request in self.requests if request["path"] == path]


def _create_stub_app(stub: StubApi, web_origin: str) -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[web_origin],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    def _authorized(request: Request) -> bool:
        header = request.headers.get("authorization", "")
        return header.startswith("Bearer blz_live_")

    def _error(status: int, message: str, code: str) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": code, "message": message}},
            status_code=status,
        )

    @app.post("/v1/liveness/challenge")
    async def challenge(request: Request) -> JSONResponse:
        auth_header = request.headers.get("authorization", "")
        record: dict[str, Any] = {
            "path": "/v1/liveness/challenge",
            "authorization": auth_header,
        }
        stub.requests.append(record)
        if not _authorized(request):
            return _error(401, "Missing bearer key", "invalid_api_key")
        stub.challenge_count += 1
        return JSONResponse(
            {
                "challenge_id": f"challenge-{stub.challenge_count}",
                "action": stub.challenge_action,
                "expires_in_seconds": 120,
            }
        )

    @app.post("/v1/liveness/session")
    async def liveness_session(request: Request) -> JSONResponse:
        form = await request.form()
        record = {
            "path": "/v1/liveness/session",
            "authorization": request.headers.get("authorization", ""),
            "challenge_id": form.get("challenge_id"),
            "frames": [
                getattr(form.get(f"frame{index}"), "filename", None)
                for index in (1, 2, 3)
            ],
        }
        stub.requests.append(record)
        if not _authorized(request):
            return _error(401, "Missing bearer key", "invalid_api_key")
        if stub.liveness_status:
            return _error(
                stub.liveness_status,
                stub.liveness_detail or "liveness rejected",
                "liveness_rejected",
            )
        return JSONResponse(
            {
                "live": stub.liveness_live,
                "action": stub.challenge_action,
                "nose_shift": 6.2,
                "mouth_ratio_change": 0.11,
                "size_ratio": 1.02,
                "processing_time_ms": 14.5,
            }
        )

    @app.post("/v1/analyze")
    async def analyze(request: Request) -> JSONResponse:
        form = await request.form()
        image = form.get("image")
        record = {
            "path": "/v1/analyze",
            "authorization": request.headers.get("authorization", ""),
            "filename": getattr(image, "filename", None),
            "types": form.get("types"),
        }
        stub.requests.append(record)
        if not _authorized(request):
            return _error(401, "Missing bearer key", "invalid_api_key")
        if stub.analyze_status:
            return _error(
                stub.analyze_status,
                stub.analyze_detail or "analyze rejected",
                "analyze_rejected",
            )
        stub.job_count += 1
        job_id = f"job-{stub.job_count}"
        return JSONResponse(
            {
                "job_id": job_id,
                "status_path": f"/v1/jobs/{job_id}",
            },
            status_code=202,
        )

    @app.get("/v1/jobs/{job_id}")
    async def poll_job(job_id: str, request: Request) -> JSONResponse:
        stub.requests.append(
            {
                "path": f"/v1/jobs/{job_id}",
                "authorization": request.headers.get("authorization", ""),
            }
        )
        if not _authorized(request):
            return _error(401, "Missing bearer key", "invalid_api_key")
        if stub.poll_errors:
            return _error(
                stub.poll_errors.pop(0),
                "temporary failure",
                "service_unavailable",
            )
        if stub.job_status == "failed":
            return JSONResponse(
                {
                    "status": "failed",
                    "error": {
                        "code": "stored_image_invalid",
                        "message": "stored image bytes failed validation",
                    },
                }
            )
        if stub.pending_polls > 0:
            stub.pending_polls -= 1
            return JSONResponse({"status": "running"})
        return JSONResponse(
            {
                "status": "done",
                "input": {"kind": "image", "types": ["mrz", "ocr"]},
                "mrz": {
                    "status": "ok",
                    "record": {
                        "mrz_type": "TD3",
                        "surname": "ERIKSSON",
                        "given_names": "ANNA MARIA",
                    },
                    "processing_time_ms": 12.4,
                },
                "ocr": {
                    "status": "ok",
                    "lines": [{"text": "ERIKSSON", "confidence": 0.99}],
                    "processing_time_ms": 18.1,
                },
            }
        )

    @app.post("/v1/verify")
    async def verify(request: Request) -> JSONResponse:
        form = await request.form()
        image1 = form.get("image1")
        image2 = form.get("image2")
        stub.requests.append(
            {
                "path": "/v1/verify",
                "authorization": request.headers.get("authorization", ""),
                "image1": getattr(image1, "filename", None),
                "image2": getattr(image2, "filename", None),
            }
        )
        if not _authorized(request):
            return _error(401, "Missing bearer key", "invalid_api_key")
        if stub.verify_status:
            return _error(
                stub.verify_status,
                stub.verify_detail or "verify rejected",
                "verify_rejected",
            )
        return JSONResponse(
            {
                "verified": stub.verify_verified,
                "similarity": 0.81,
                "threshold": 0.363,
                "faces": {
                    "image1": {"bbox": [49, 94, 85, 114], "confidence": 0.98},
                    "image2": {"bbox": [120, 140, 90, 100], "confidence": 0.97},
                },
                "processing_time_ms": 21.0,
            }
        )

    return app


@dataclass
class LivePlayground:
    app: Any
    web: _LiveServer
    stub: StubApi
    stub_server: _LiveServer
    cookie: str


@pytest.fixture
def live_playground(tmp_path: Path) -> Any:
    schema = tmp_path / "openapi.json"
    schema.write_text(
        json.dumps(
            {
                "openapi": "3.1.0",
                "info": {"title": "BlitzID API", "version": "9.9.9"},
                "paths": {},
            }
        ),
        encoding="utf-8",
    )
    web_port = _free_port()
    web_base = f"http://127.0.0.1:{web_port}"
    stub_port = _free_port()
    stub_base = f"http://127.0.0.1:{stub_port}"
    stub = StubApi()
    stub_server = _LiveServer(_create_stub_app(stub, web_base), port=stub_port)
    stub_server.start()
    app = create_app(
        Settings(
            openapi_path=schema,
            database_url=f"sqlite+pysqlite:///{tmp_path / 'web.db'}",
            session_secret="playground-browser-session-secret",
            app_base_url=web_base,
            api_public_url=stub_base,
            environment="test",
            version="9.9.9",
        )
    )
    app.state.oauth_providers = {"google": FakeProvider()}
    app.state.key_cache = KeyCache(fakeredis.FakeRedis(decode_responses=True))
    web = _LiveServer(app, port=web_port)
    web.start()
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
        yield LivePlayground(
            app=app, web=web, stub=stub, stub_server=stub_server, cookie=cookie
        )
    finally:
        web.stop()
        stub_server.stop()


def _wait_value(
    browser: Browser,
    script: str,
    predicate: Any,
    *,
    timeout: float = 12.0,
    label: str = "condition",
) -> Any:
    deadline = time.time() + timeout
    last: Any = None
    while time.time() < deadline:
        try:
            last = browser.execute(script)
        except AssertionError:
            last = None
        if predicate(last):
            return last
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {label}; last={last!r}")


def _visible_script(selector: str) -> str:
    return (
        "const el = document.querySelector("
        + json.dumps(selector)
        + "); if (!el) return false; const style = getComputedStyle(el);"
        " return !el.hidden && style.display !== 'none' &&"
        " style.visibility !== 'hidden' && el.getClientRects().length > 0;"
    )


def _wait_visible(browser: Browser, selector: str, timeout: float = 10.0) -> None:
    _wait_value(
        browser,
        _visible_script(selector),
        bool,
        timeout=timeout,
        label=f"visible {selector}",
    )


def _layout_metrics(browser: Browser) -> dict[str, Any]:
    metrics: dict[str, Any] = browser.execute(
        r"""
        const sources = document.querySelector('.pg-sources');
        const source = document.querySelector('.pg-source');
        const sticky = document.querySelector('.pg-sticky');
        const stickyButton = document.querySelector('#pg-start-sticky');
        const upload = document.querySelector('#pg-upload');
        const ready = document.querySelector('#pg-ready');
        const stickyRect = stickyButton.getBoundingClientRect();
        return {
          overflow: document.documentElement.scrollWidth - window.innerWidth,
          innerWidth: window.innerWidth,
          readyVisible: !ready.hidden,
          sourcesDisplay: getComputedStyle(sources).display,
          sourceColumnCount: getComputedStyle(sources).gridTemplateColumns
            .split(/\s+/).filter(Boolean).length,
          sourceMinWidth: getComputedStyle(source).minWidth,
          sourceImageFit: getComputedStyle(
            document.querySelector('.pg-source img')
          ).objectFit,
          stickyDisplay: getComputedStyle(sticky).display,
          stickyPosition: getComputedStyle(sticky).position,
          stickyButtonBottom: stickyRect.bottom,
          stickyButtonTop: stickyRect.top,
          stickyButtonHeight: stickyRect.height,
          stickyFitsViewport: stickyRect.bottom <= window.innerHeight + 1 &&
            stickyRect.top >= -1,
          capture: upload.getAttribute('capture'),
          accept: upload.getAttribute('accept'),
          imagesLoaded: [...document.querySelectorAll('.pg-source img')]
            .map((img) => img.complete && img.naturalWidth > 0),
        };
        """
    )
    return metrics


def _assert_ready_metrics(metrics: dict[str, Any], width: int) -> None:
    assert metrics["innerWidth"] == width
    assert metrics["overflow"] <= 1, metrics
    assert metrics["readyVisible"] is True
    assert metrics["capture"] is None
    assert metrics["accept"] == "image/*,application/pdf"
    assert all(metrics["imagesLoaded"]), metrics
    assert metrics["sourceImageFit"] == "contain"
    assert metrics["stickyPosition"] == "sticky"


def _assert_ready_responsiveness(metrics: dict[str, Any], width: int) -> None:
    expected_columns = 2 if width <= 720 or 901 <= width <= 1100 else 4
    assert metrics["sourcesDisplay"] == "grid", metrics
    assert metrics["sourceColumnCount"] == expected_columns, metrics
    if width <= 560:
        assert metrics["stickyDisplay"] != "none", metrics
        assert metrics["stickyFitsViewport"], metrics
        assert metrics["sourceMinWidth"] == "0px", metrics
    else:
        assert metrics["stickyDisplay"] == "none", metrics


def _assert_ready_layouts(browser: Browser) -> None:
    for width in WIDTHS:
        browser.set_window(width, 900)
        metrics = _layout_metrics(browser)
        _assert_ready_metrics(metrics, width)
        _assert_ready_responsiveness(metrics, width)


def _assert_default_analyses(browser: Browser) -> None:
    defaults = browser.execute(
        "return [...document.querySelectorAll('input[name=\"pg-type\"]:checked')]"
        ".map((input) => input.value);"
    )
    assert defaults == ["ocr", "mrz"]
    assert (
        browser.execute("return document.querySelector('#pg-type-verify').checked;")
        is False
    )
    assert (
        browser.execute("return document.querySelector('#pg-type-liveness').checked;")
        is False
    )


def _select_source(browser: Browser, value: str) -> None:
    browser.click("css selector", f"#pg-source-{value}")
    _wait_value(
        browser,
        f"return document.querySelector('#pg-source-{value}').checked === true;",
        bool,
        label=f"source {value} selected",
    )


def _set_check(browser: Browser, value: str, checked: bool) -> None:
    browser.execute(
        "const input = document.querySelector(arguments[0]);"
        " if (input.checked !== arguments[1]) { input.click(); }",
        f"#pg-type-{value}",
        checked,
    )
    _wait_value(
        browser,
        f"return document.querySelector('#pg-type-{value}').checked;",
        lambda actual, expected=checked: actual is expected,
        label=f"analysis {value} checked={checked}",
    )


def _click_start(browser: Browser) -> None:
    visible = browser.execute(
        "return getComputedStyle(document.querySelector('#pg-start'))"
        ".display !== 'none';"
    )
    if visible:
        browser.click("css selector", "#pg-start")
    else:
        browser.click("css selector", "#pg-start-sticky")


def _start_label(browser: Browser) -> str:
    text = browser.execute("return document.querySelector('#pg-start').textContent;")
    return str(text)


def _wait_step(browser: Browser, name: str) -> None:
    _wait_visible(browser, f'.pg-step[data-step="{name}"]')


def _run_full_camera_flow(
    browser: Browser,
    live_playground: LivePlayground,
    *,
    check_verify: bool = True,
    check_liveness: bool = True,
    skip_back: bool = False,
) -> None:
    _select_source(browser, "camera")
    if check_verify:
        _set_check(browser, "verify", True)
    if check_liveness:
        _set_check(browser, "liveness", True)
    assert _start_label(browser) == "Start guided capture"
    _click_start(browser)
    _wait_step(browser, "front")
    _assert_camera_unavailable(browser, '.pg-step[data-step="front"]')
    browser.send_keys("css selector", "#pg-file-front", str(SELFIE_IMAGE))
    _wait_step(browser, "back")
    if skip_back:
        browser.click("css selector", '[data-skip="back"]')
    else:
        browser.send_keys("css selector", "#pg-file-back", str(SELFIE_IMAGE))
    if check_verify:
        _wait_step(browser, "selfie")
        browser.send_keys("css selector", "#pg-file-selfie", str(SELFIE_IMAGE))
        assert (
            browser.execute("return document.querySelector('#pg-type-verify').checked;")
            is True
        )
    if check_liveness:
        _wait_step(browser, "liveness")
        _wait_liveness_ready(browser, "Turn your head")
        _upload_liveness_frames(browser, SELFIE_IMAGE)
    else:
        _wait_visible(browser, "#pg-running")


def _assert_camera_unavailable(browser: Browser, step_selector: str) -> None:
    script = (
        "const step = document.querySelector("
        + json.dumps(step_selector)
        + "); if (!step) return false;"
        " const empty = step.querySelector('.pg-cam__empty');"
        " const shutter = step.querySelector('.pg-shutter');"
        " return !empty.hidden && shutter.hidden &&"
        " empty.textContent.indexOf('Camera unavailable') !== -1;"
    )
    _wait_value(
        browser,
        script,
        bool,
        label=f"camera unavailable state in {step_selector}",
    )


def _drive_to_liveness(
    browser: Browser,
    page_url: str,
    *,
    source: str = "passport",
    selfie_path: Path = SELFIE_IMAGE,
    expected_action: str = "Turn your head",
) -> None:
    browser.navigate(page_url)
    _wait_visible(browser, "#pg-ready")
    if source != "passport":
        _select_source(browser, source)
    _set_check(browser, "verify", True)
    _set_check(browser, "liveness", True)
    _click_start(browser)
    if source == "camera":
        _wait_step(browser, "front")
        browser.send_keys("css selector", "#pg-file-front", str(selfie_path))
        _wait_step(browser, "back")
        browser.click("css selector", '[data-skip="back"]')
    _wait_step(browser, "selfie")
    browser.send_keys("css selector", "#pg-file-selfie", str(selfie_path))
    _wait_step(browser, "liveness")
    _wait_liveness_ready(browser, expected_action)


def _wait_liveness_ready(browser: Browser, expected_action: str) -> None:
    _wait_value(
        browser,
        "return document.querySelector('#pg-liveness-hint').textContent;",
        lambda text: expected_action in (text or ""),
        label=f"liveness action {expected_action!r}",
    )
    _wait_value(
        browser,
        "return !document.querySelector('#pg-file-liveness').disabled;",
        bool,
        label="liveness capture enabled",
    )


def _upload_liveness_frames(browser: Browser, frame_path: Path) -> None:
    for count in (1, 2, 3):
        browser.send_keys("css selector", "#pg-file-liveness", str(frame_path))
        _wait_value(
            browser,
            "return document.querySelector('#pg-liveness-progress').textContent;",
            lambda text, expected=count: f"{expected} of 3 frames" in (text or ""),
            label=f"liveness frame {count}",
        )


def _browser_for(live: LivePlayground, tmp_path: Path) -> Browser:
    browser = Browser(tmp_path)
    browser.navigate(f"{live.web.base}/login")
    browser.add_cookie("blitzid_session", live.cookie, live.web.base)
    return browser


def _run_sample_to_result(
    browser: Browser,
    page_url: str,
    *,
    source: str = "passport",
) -> None:
    browser.navigate(page_url)
    _wait_visible(browser, "#pg-ready")
    if source != "passport":
        _select_source(browser, source)
    assert _start_label(browser) == "Run check"
    _click_start(browser)
    _wait_visible(browser, "#pg-result", timeout=15)


def _result_snapshot(browser: Browser) -> dict[str, Any]:
    result: dict[str, Any] = browser.execute(
        """
        const json = document.querySelector('#pg-result-json');
        const curl = document.querySelector('#pg-snippet-curl');
        const python = document.querySelector('#pg-snippet-python');
        const jsonDetails = document.querySelector('.pg-json');
        jsonDetails.open = true;
        const copyButtons = [
          ...document.querySelectorAll('#pg-result [data-copy]'),
        ];
        return {
          json: json.textContent,
          curl: curl.textContent,
          python: python.textContent,
          tokKeys: json.querySelectorAll('.tok-key').length,
          tokStrs: json.querySelectorAll('.tok-str').length,
          note: document.querySelector('#pg-result').innerText,
          copyVisible: copyButtons.every((button) => !button.hidden &&
            button.getClientRects().length > 0),
          meta: document.querySelector('#pg-result-meta').textContent,
          summaryTitle: document.querySelector('#pg-summary-title').textContent,
          summaryRows: [...document.querySelectorAll('#pg-summary-list li')]
            .map((li) => li.textContent),
        };
        """
    )
    return result


def _assert_result_json(result: dict[str, Any]) -> None:
    assert '"mrz"' in result["json"]
    assert '"ocr"' in result["json"]
    assert '"verify"' in result["json"]
    assert '"liveness"' in result["json"]
    assert '"back"' in result["json"]
    assert result["tokKeys"] > 0
    assert result["tokStrs"] > 0


def _assert_result_summary(result: dict[str, Any]) -> None:
    assert result["summaryTitle"].startswith("Done in ")
    assert result["summaryTitle"].endswith(" seconds")
    rows = "\n".join(result["summaryRows"])
    assert "Document analyses (ocr, mrz): finished" in rows
    assert "Back side analyses: finished" in rows
    assert "Selfie matches ID photo: matched, similarity 0.81" in rows
    assert "Liveness challenge: passed" in rows


def _assert_result_note(result: dict[str, Any]) -> None:
    assert "Copy what you need" in result["note"]
    assert "Refresh or leave this page and the result is gone" in result["note"]
    assert result["copyVisible"] is True


def _assert_curl_snippet(result: dict[str, Any], *, analyze_calls: int) -> None:
    curl = result["curl"]
    expected = (
        "$BLITZID_API_KEY",
        "/v1/analyze",
        "/v1/verify",
        "/v1/liveness/challenge",
        "/v1/liveness/session",
        "types=ocr,mrz",
        "image1=@",
        "image2=@",
        "CHALLENGE_ID=$(curl",
        "challenge_id=$CHALLENGE_ID",
    )
    for fragment in expected:
        assert fragment in curl
    assert curl.count("/v1/analyze") == analyze_calls


def _assert_python_snippet(result: dict[str, Any]) -> None:
    python = result["python"]
    assert 'os.environ["BLITZID_API_KEY"]' in python
    assert "/v1/analyze" in python
    assert "/v1/verify" in python
    assert "/v1/liveness/challenge" in python
    assert "/v1/liveness/session" in python
    assert 'challenge_id = challenge.json()["challenge_id"]' in python
    assert "ocr, mrz, verify, liveness" in result["meta"]


def _assert_result_rendering(browser: Browser, *, analyze_calls: int = 2) -> None:
    result = _result_snapshot(browser)
    _assert_result_json(result)
    _assert_result_summary(result)
    _assert_result_note(result)
    _assert_curl_snippet(result, analyze_calls=analyze_calls)
    _assert_python_snippet(result)


def _assert_no_overflow(browser: Browser) -> None:
    for width in WIDTHS:
        browser.set_window(width, 900)
        overflow = browser.execute(
            "return document.documentElement.scrollWidth - window.innerWidth;"
        )
        assert overflow <= 1


def _assert_analyze_and_verify_requests(stub: StubApi) -> None:
    assert len(stub.recorded("/v1/analyze")) == 2
    analyze_types = {record["types"] for record in stub.recorded("/v1/analyze")}
    assert analyze_types == {"ocr,mrz"}
    verify_calls = stub.recorded("/v1/verify")
    assert len(verify_calls) == 1
    assert verify_calls[0]["image1"].endswith("passport-specimen.webp")
    assert verify_calls[0]["image2"].endswith("passport-specimen.webp")


def _assert_liveness_requests(stub: StubApi) -> None:
    sessions = stub.recorded("/v1/liveness/session")
    assert len(sessions) == 1
    assert sessions[0]["challenge_id"] == "challenge-1"
    assert len(sessions[0]["frames"]) == 3
    assert all(sessions[0]["frames"])
    assert len(stub.recorded("/v1/liveness/challenge")) == 1


def _assert_single_playground_key(live_playground: LivePlayground) -> str:
    with live_playground.app.state.db.session_factory() as db:
        org = db.scalars(
            select(Organization).where(Organization.name == "Playground")
        ).one()
        key = db.scalars(select(ApiKey)).one()
        assert key.org_id == org.id
        assert db.scalar(select(func.count()).select_from(ApiKey)) == 1
        return f"Bearer blz_live_{key.prefix}."


def _assert_stub_authorization(stub: StubApi, auth_prefix: str) -> None:
    assert stub.requests
    assert all(
        request["authorization"].startswith(auth_prefix)
        for request in stub.requests
        if request["path"].startswith("/v1/")
    )
