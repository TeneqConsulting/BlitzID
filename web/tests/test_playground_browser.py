"""Hermetic Chromium flow tests for the Playground page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from browser_support import (
    CHROMEDRIVER,
    CHROMIUM,
    Browser,
)

__all__ = ["live_playground"]

from playground_browser_support import (
    SELFIE_IMAGE,
    LivePlayground,
    StubApi,
    _assert_analyze_and_verify_requests,
    _assert_default_analyses,
    _assert_liveness_requests,
    _assert_no_overflow,
    _assert_ready_layouts,
    _assert_result_rendering,
    _assert_single_playground_key,
    _assert_stub_authorization,
    _browser_for,
    _click_start,
    _drive_to_liveness,
    _result_snapshot,
    _run_full_camera_flow,
    _run_sample_to_result,
    _start_label,
    _upload_liveness_frames,
    _wait_liveness_ready,
    _wait_value,
    _wait_visible,
    live_playground,
)

pytestmark = pytest.mark.skipif(
    not CHROMIUM or not CHROMEDRIVER,
    reason="Chromium and chromedriver are required for Playground browser tests",
)


def _assert_quick_run_requests(stub: StubApi) -> None:
    analyze_calls = stub.recorded("/v1/analyze")
    assert len(analyze_calls) == 1
    assert analyze_calls[0]["types"] == "ocr,mrz"
    assert analyze_calls[0]["filename"] == "sample-passport.webp"
    assert stub.recorded("/v1/verify") == []
    assert stub.recorded("/v1/liveness/session") == []


def _assert_quick_run_result(result: dict[str, Any]) -> None:
    assert result["summaryRows"] == ["Document analyses (ocr, mrz): finished"]
    assert "sample-passport.webp" in result["curl"]
    assert result["curl"].count("/v1/analyze") == 1
    assert '"liveness"' not in result["json"]
    assert '"verify"' not in result["json"]


def _assert_empty_analysis_validation(browser: Browser) -> None:
    _wait_visible(browser, "#pg-ready")
    browser.click("css selector", "#pg-analyses summary")
    _wait_value(
        browser,
        "return document.querySelector('#pg-analyses').open;",
        bool,
        label="analyses opened",
    )
    browser.click("css selector", "#pg-type-ocr")
    browser.click("css selector", "#pg-type-mrz")
    _click_start(browser)
    _wait_value(
        browser,
        "return document.querySelector('#pg-ready-error').textContent;",
        lambda text: "Choose at least one analysis" in (text or ""),
        label="empty analysis validation",
    )
    assert (
        browser.execute("return !document.querySelector('#pg-ready').hidden;") is True
    )


def _assert_upload_validation(browser: Browser, tmp_path: Path) -> None:
    _wait_visible(browser, "#pg-ready")
    invalid = tmp_path / "not-an-image.txt"
    invalid.write_text("hello", encoding="utf-8")
    browser.send_keys("css selector", "#pg-upload", str(invalid))
    _wait_value(
        browser,
        "const el = document.querySelector('#pg-upload-error');"
        " return el.hidden ? '' : el.textContent;",
        lambda text: "Choose an image or PDF file" in (text or ""),
        label="invalid upload error",
    )
    oversized = tmp_path / "too-big.png"
    oversized.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * (5 * 1024 * 1024))
    browser.send_keys("css selector", "#pg-upload", str(oversized))
    _wait_value(
        browser,
        "const el = document.querySelector('#pg-upload-error');"
        " return el.hidden ? '' : el.textContent;",
        lambda text: "larger than 5 MB" in (text or ""),
        label="oversized upload error",
    )


def _drive_passport_to_liveness_error(
    browser: Browser,
    page_url: str,
    live_playground: LivePlayground,
    *,
    expected_action: str = "Turn your head",
) -> str:
    _drive_to_liveness(
        browser,
        page_url,
        source="passport",
        selfie_path=SELFIE_IMAGE,
        expected_action=expected_action,
    )
    _upload_liveness_frames(browser, SELFIE_IMAGE)
    _wait_visible(browser, "#pg-liveness-error")
    return str(
        browser.execute(
            "return document.querySelector('#pg-liveness-error').textContent;"
        )
    )


def _assert_liveness_expired_retry(
    browser: Browser,
    live_playground: LivePlayground,
    page_url: str,
) -> None:
    stub = live_playground.stub
    stub.reset_scenario()
    stub.liveness_status = 410
    stub.liveness_detail = "challenge expired or already used"
    error_text = _drive_passport_to_liveness_error(browser, page_url, live_playground)
    assert "expired or was already used" in error_text
    assert "Start a new challenge" in error_text
    _wait_visible(browser, "#pg-liveness-retry")
    stub.liveness_status = 0
    browser.click("css selector", '[data-action="retry-liveness"]')
    _wait_liveness_ready(browser, "Turn your head")
    _wait_value(
        browser,
        "return document.querySelector('#pg-liveness-error').hidden;",
        bool,
        label="liveness error cleared",
    )
    assert len(stub.recorded("/v1/liveness/challenge")) == 2
    assert len(stub.recorded("/v1/liveness/session")) == 1


def _assert_liveness_no_face(
    browser: Browser,
    live_playground: LivePlayground,
    page_url: str,
) -> None:
    stub = live_playground.stub
    stub.reset_scenario()
    stub.liveness_status = 422
    stub.liveness_detail = "no face found in frame 2"
    stub.challenge_action = "move_closer"
    error_text = _drive_passport_to_liveness_error(
        browser,
        page_url,
        live_playground,
        expected_action="Move closer",
    )
    assert "No usable face" in error_text
    assert "Keep your face inside the oval" in error_text
    _wait_visible(browser, "#pg-liveness-retry")


def _assert_failed_result_panel(browser: Browser) -> None:
    assert (
        browser.execute("return document.querySelector('#pg-result-body').hidden;")
        is True
    )
    assert (
        browser.execute("return document.querySelector('#pg-result-chip').textContent;")
        == "failed"
    )


def _assert_failed_job(
    browser: Browser,
    live_playground: LivePlayground,
    page_url: str,
) -> None:
    stub = live_playground.stub
    stub.reset_scenario()
    stub.job_status = "failed"
    _drive_to_liveness(
        browser,
        page_url,
        source="passport",
        selfie_path=SELFIE_IMAGE,
    )
    _upload_liveness_frames(browser, SELFIE_IMAGE)
    _wait_visible(browser, "#pg-result", timeout=15)
    _wait_visible(browser, "#pg-result-error")
    failed_text = browser.execute(
        "return document.querySelector('#pg-result-error').textContent;"
    )
    assert "Could not read the file as an image or PDF" in failed_text
    assert "Try another file or a sample" in failed_text
    _assert_failed_result_panel(browser)
    assert len(stub.recorded("/v1/analyze")) == 1
    assert len(stub.recorded("/v1/verify")) == 0
    assert len(stub.recorded("/v1/liveness/session")) == 1


def _assert_analyze_http_errors(
    browser: Browser,
    live_playground: LivePlayground,
    page_url: str,
) -> None:
    stub = live_playground.stub
    for status, expected in (
        (400, "Could not read the file as an image or PDF"),
        (413, "That file is too large"),
    ):
        stub.reset_scenario()
        stub.analyze_status = status
        stub.analyze_detail = "stub rejected the upload"
        _drive_to_liveness(
            browser,
            page_url,
            source="passport",
            selfie_path=SELFIE_IMAGE,
        )
        _upload_liveness_frames(browser, SELFIE_IMAGE)
        _wait_visible(browser, "#pg-result", timeout=15)
        _wait_visible(browser, "#pg-result-error")
        error_text = browser.execute(
            "return document.querySelector('#pg-result-error').textContent;"
        )
        assert expected in error_text
        _assert_failed_result_panel(browser)
        assert len(stub.recorded("/v1/analyze")) == 1


def test_playground_layout_and_guided_flow(
    live_playground: LivePlayground, tmp_path: Path
) -> None:
    browser = _browser_for(live_playground, tmp_path)
    try:
        page_url = f"{live_playground.web.base}/dashboard/playground"
        browser.navigate(page_url)
        _wait_visible(browser, "#pg-ready")
        _assert_ready_layouts(browser)
        browser.set_window(390, 844)
        _assert_default_analyses(browser)
        assert _start_label(browser) == "Run check"
        live_playground.stub.reset_scenario()
        live_playground.stub.pending_polls = 2
        live_playground.stub.poll_errors = [503]
        _run_full_camera_flow(browser, live_playground)
        _wait_visible(browser, "#pg-running")
        assert "Analyzing" in browser.execute(
            "return document.querySelector('#pg-running').innerText;"
        )
        _wait_visible(browser, "#pg-result", timeout=15)
        _assert_result_rendering(browser)
        _assert_no_overflow(browser)
        stub = live_playground.stub
        _assert_analyze_and_verify_requests(stub)
        _assert_liveness_requests(stub)
        auth_prefix = _assert_single_playground_key(live_playground)
        _assert_stub_authorization(stub, auth_prefix)
    finally:
        browser.quit()


def test_playground_sample_quick_run(
    live_playground: LivePlayground, tmp_path: Path
) -> None:
    browser = _browser_for(live_playground, tmp_path)
    try:
        page_url = f"{live_playground.web.base}/dashboard/playground"
        live_playground.stub.reset_scenario()
        _run_sample_to_result(browser, page_url)
        _assert_quick_run_requests(live_playground.stub)
        _assert_quick_run_result(_result_snapshot(browser))
    finally:
        browser.quit()


def test_playground_failure_states(
    live_playground: LivePlayground, tmp_path: Path
) -> None:
    browser = _browser_for(live_playground, tmp_path)
    page_url = f"{live_playground.web.base}/dashboard/playground"
    try:
        browser.navigate(page_url)
        _assert_empty_analysis_validation(browser)
        browser.navigate(page_url)
        _assert_upload_validation(browser, tmp_path)
        assert live_playground.stub.requests == []
        _assert_liveness_expired_retry(browser, live_playground, page_url)
        _assert_liveness_no_face(browser, live_playground, page_url)
        _assert_failed_job(browser, live_playground, page_url)
        _assert_analyze_http_errors(browser, live_playground, page_url)
    finally:
        browser.quit()


def test_playground_reports_unmatched_results(
    live_playground: LivePlayground, tmp_path: Path
) -> None:
    browser = _browser_for(live_playground, tmp_path)
    try:
        page_url = f"{live_playground.web.base}/dashboard/playground"
        browser.navigate(page_url)
        _wait_visible(browser, "#pg-ready")
        live_playground.stub.reset_scenario()
        live_playground.stub.liveness_live = False
        live_playground.stub.verify_verified = False
        _run_full_camera_flow(browser, live_playground)
        _wait_visible(browser, "#pg-result", timeout=15)
        result = _result_snapshot(browser)
        rows = "\n".join(result["summaryRows"])
        assert "Selfie matches ID photo: not matched" in rows
        assert "Liveness challenge: not passed" in rows
    finally:
        browser.quit()
