"""Execute the documented specimen snippets against a small fake API."""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SPECIMEN = REPO_ROOT / "images" / "td3_passport_specimen.jpg"
API_KEY = "test-key"


class _FakeApi:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.next_job = 0
        self.polls: dict[str, int] = {}
        self.submitted = 0

    def new_job(self) -> str:
        with self.lock:
            self.next_job += 1
            job_id = f"job_{self.next_job}"
            self.polls[job_id] = 0
            self.submitted += 1
            return job_id


def _handler(state: _FakeApi) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: Any) -> None:
            return

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if self.headers.get("Authorization") != f"Bearer {API_KEY}":
                self._send(401, {"detail": {"code": "invalid_api_key"}})
                return False
            return True

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if self.path != "/v1/analyze":
                self._send(404, {"detail": {"code": "not_found"}})
                return
            if not self._authorized():
                return
            if (
                b"td3_passport_specimen" not in body
                and b"JFIF" not in body
                and len(body) < 100
            ):
                self._send(422, {"detail": {"code": "invalid_upload"}})
                return
            job_id = state.new_job()
            self._send(
                202,
                {
                    "job_id": job_id,
                    "status_path": f"/v1/jobs/{job_id}",
                    "expires_in": 900,
                    "poll_after_ms": 250,
                },
            )

        def do_GET(self) -> None:
            if not self._authorized():
                return
            match = re.fullmatch(r"/v1/jobs/(job_\d+)", self.path)
            if not match:
                self._send(404, {"detail": {"code": "not_found"}})
                return
            job_id = match.group(1)
            with state.lock:
                count = state.polls.get(job_id)
                if count is None:
                    self._send(404, {"detail": {"code": "not_found"}})
                    return
                state.polls[job_id] = count + 1
            if count == 0:
                self._send(200, {"job_id": job_id, "status": "running"})
            elif count == 1:
                self._send(
                    200,
                    {
                        "job_id": job_id,
                        "status": "done",
                        "mrz": {"record": {"surname": "ERIKSSON"}},
                    },
                )
            else:
                self._send(410, {"detail": {"code": "result_gone"}})

    return Handler


@pytest.fixture
def fake_api() -> Iterator[tuple[str, _FakeApi]]:
    state = _FakeApi()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", state
    finally:
        server.shutdown()
        server.server_close()


def _snippet(page: str, element_id: str) -> str:
    match = re.search(
        rf'<pre[^>]*id="{re.escape(element_id)}"[^>]*>(.*?)</pre>', page, re.S
    )
    assert match is not None, f"missing {element_id}"
    return html.unescape(re.sub(r"<[^>]+>", "", match.group(1)))


def _assert_saved_done(cwd: Path) -> None:
    result = json.loads((cwd / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "done"
    assert result["mrz"]["record"]["surname"] == "ERIKSSON"


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("bash", "curl", "jq")),
    reason="bash, curl, and jq are required for the documented curl flow",
)
def test_docs_quickstart_curl_flow_submits_polls_and_saves(
    fake_api: tuple[str, _FakeApi], tmp_path: Path
) -> None:
    base_url, state = fake_api
    guide = (REPO_ROOT / "docs" / "integration.md").read_text(encoding="utf-8")
    quickstart = guide.split("## Hosted quickstart\n", 1)[1]
    snippet = quickstart.split("```bash\n", 1)[1].split("\n```", 1)[0]
    script = snippet.replace(
        "https://raw.githubusercontent.com/TeneqConsulting/BlitzID/HEAD/images/td3_passport_specimen.jpg",
        SPECIMEN.as_uri(),
    ).replace("REPLACE_WITH_YOUR_KEY", API_KEY)
    (tmp_path / "flow.sh").write_text(script, encoding="utf-8")
    env = {**os.environ, "BLITZID_API_BASE": base_url}
    completed = subprocess.run(
        ["bash", "flow.sh"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (
        tmp_path / "td3_passport_specimen.jpg"
    ).read_bytes() == SPECIMEN.read_bytes()
    submitted = json.loads((tmp_path / "submitted.json").read_text(encoding="utf-8"))
    assert submitted["status_path"].startswith("/v1/jobs/")
    _assert_saved_done(tmp_path)
    assert state.submitted == 1
    assert max(state.polls.values()) == 2


def test_landing_python_snippet_runs_against_documented_flow(
    client: TestClient, fake_api: tuple[str, _FakeApi], tmp_path: Path
) -> None:
    base_url, state = fake_api
    snippet = _snippet(client.get("/").text, "panel-python")
    (tmp_path / "example.py").write_text(snippet, encoding="utf-8")
    shutil.copyfile(SPECIMEN, tmp_path / "td3_passport_specimen.jpg")
    env = {
        **os.environ,
        "BLITZID_API_BASE": base_url,
        "BLITZID_API_KEY": API_KEY,
    }
    completed = subprocess.run(
        [sys.executable, "example.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    _assert_saved_done(tmp_path)
    assert state.submitted == 1
    assert max(state.polls.values()) == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_landing_node_snippet_runs_against_documented_flow(
    client: TestClient, fake_api: tuple[str, _FakeApi], tmp_path: Path
) -> None:
    base_url, state = fake_api
    snippet = _snippet(client.get("/").text, "panel-js")
    (tmp_path / "example.mjs").write_text(snippet, encoding="utf-8")
    shutil.copyfile(SPECIMEN, tmp_path / "td3_passport_specimen.jpg")
    env = {
        **os.environ,
        "BLITZID_API_BASE": base_url,
        "BLITZID_API_KEY": API_KEY,
    }
    completed = subprocess.run(
        ["node", "example.mjs"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    _assert_saved_done(tmp_path)
    assert state.submitted == 1
    assert max(state.polls.values()) == 2
