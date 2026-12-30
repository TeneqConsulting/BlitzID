"""API validation, health, OpenAPI, ingest-limit, and OCR-config tests."""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Callable
from importlib.metadata import version
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")


from api_fakes import (
    MemoryJobStore,
    _BrokenStore,
    _image_bytes,
    _ocr_text,
    _stub_engines,
    _StubOCRReader,
    _tiny_image_bytes,
)
from api_helpers import (
    _API,
    _client,
    _env_client,
    _poll_done,
    _submit,
)

from blitzid.api._analyze import Engines, run_job
from blitzid.api._config import ApiConfig
from blitzid.exceptions import ImageError


class TestSubmitValidation:
    def test_unknown_type_422(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            assert _submit(client, types="lipsum").status_code == 422

    def test_missing_types_422(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                files={"image": ("d.png", _tiny_image_bytes(), "image/png")},
            )
            assert response.status_code == 422

    def test_missing_image_422(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(f"{_API}/analyze", files={"types": (None, "face")})
            assert response.status_code == 422
            assert response.json()["error"]["details"] == {"field": "image"}

    def test_nine_repeated_types_fields_are_accepted(self) -> None:
        types = [
            "ocr",
            "mrz",
            "barcode",
            "face",
            "attributes",
            "antispoof",
            "structured",
            "consistency",
            "forensics",
        ]
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, types=types)
            assert response.status_code == 202
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "done"

    def test_malformed_multipart_400(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                content=(
                    b"--b\r\nContent-Disposition: form-data\r\n\r\nx\r\n--b--\r\n"
                ),
                headers={"Content-Type": "multipart/form-data; boundary=b"},
            )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_upload"

    def test_unsupported_multipart_charset_400(self) -> None:
        body = (
            b'--b\r\nContent-Disposition: form-data; name="image"; '
            b'filename="\x82\x81\x80"\r\n'
            b"Content-Type: image/png\r\n\r\nabc\r\n--b--\r\n"
        )
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                content=body,
                headers={
                    "Content-Type": (
                        "multipart/form-data; boundary=b; charset=punycode"
                    )
                },
            )
        assert response.status_code == 400
        assert "unsupported multipart charset" in response.json()["error"]["message"]
        assert "use utf-8 or latin-1" in response.json()["error"]["message"]

    @pytest.mark.parametrize(
        "body",
        [
            (
                b'--b\r\nContent-Disposition: form-data; name="types"\r\n\r\n'
                b"\xff\xfe\r\n--b--\r\n"
            ),
            (
                b'--b\r\nContent-Disposition: form-data; name="\xff"\r\n\r\n'
                b"abc\r\n--b--\r\n"
            ),
        ],
        ids=["field-value", "part-name"],
    )
    def test_invalid_utf8_multipart_400(self, body: bytes) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                content=body,
                headers={"Content-Type": "multipart/form-data; boundary=b"},
            )
        assert response.status_code == 400
        assert "not valid utf-8" in response.json()["error"]["message"]

    def test_upload_parse_releases_the_slot_after_parsing(self) -> None:
        """Release the parse permit once the body is parsed.

        The permit is held only while the body streams in — not
        through the yield — so a slow handler cannot head-of-line block
        new upload parses. The second parse proceeds while the first
        dependency is still suspended at its yield.
        """
        from starlette.requests import Request

        from blitzid.api._multipart import parse_upload_form

        semaphore = asyncio.Semaphore(1)
        admission = asyncio.Semaphore(2)
        app = SimpleNamespace(
            state=SimpleNamespace(
                config=SimpleNamespace(
                    max_upload_bytes=1024 * 1024, body_timeout_seconds=30
                ),
                upload_parse_semaphore=semaphore,
                upload_admission_semaphore=admission,
            )
        )
        body = (
            b'--b\r\nContent-Disposition: form-data; name="image"; '
            b'filename="x.png"\r\nContent-Type: image/png\r\n\r\nabc\r\n'
            b"--b--\r\n"
        )

        def make_request() -> Request:
            async def receive() -> dict[str, Any]:
                return {"type": "http.request", "body": body, "more_body": False}

            return Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/analyze",
                    "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
                    "app": app,
                },
                receive,
            )

        async def scenario() -> None:
            first = parse_upload_form(make_request())
            form = await anext(first)
            assert form.require_file("image").data == b"abc"
            assert not semaphore.locked()
            second = parse_upload_form(make_request())
            form2 = await asyncio.wait_for(anext(second), timeout=1.0)
            assert form2.require_file("image").data == b"abc"
            await first.aclose()
            await second.aclose()

        asyncio.run(scenario())

    def test_upload_admission_is_held_through_yield(self) -> None:
        from starlette.requests import Request

        from blitzid.api._multipart import parse_upload_form

        parse_semaphore = asyncio.Semaphore(1)
        admission = asyncio.Semaphore(1)
        app = SimpleNamespace(
            state=SimpleNamespace(
                config=SimpleNamespace(
                    max_upload_bytes=1024 * 1024, body_timeout_seconds=30
                ),
                upload_parse_semaphore=parse_semaphore,
                upload_admission_semaphore=admission,
            )
        )
        body = (
            b'--b\r\nContent-Disposition: form-data; name="image"; '
            b'filename="x.png"\r\nContent-Type: image/png\r\n\r\nabc\r\n'
            b"--b--\r\n"
        )

        def make_request() -> Request:
            async def receive() -> dict[str, Any]:
                return {"type": "http.request", "body": body, "more_body": False}

            return Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/analyze",
                    "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
                    "app": app,
                },
                receive,
            )

        async def scenario() -> None:
            first = parse_upload_form(make_request())
            await anext(first)
            assert not parse_semaphore.locked()
            assert admission.locked()
            second = parse_upload_form(make_request())
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(anext(second), timeout=0.05)
            await first.aclose()
            assert not admission.locked()
            await second.aclose()

        asyncio.run(scenario())

    def test_upload_body_timeout_returns_408(self) -> None:
        from fastapi import HTTPException
        from starlette.requests import Request

        from blitzid.api._multipart import parse_upload_form

        app = SimpleNamespace(
            state=SimpleNamespace(
                config=SimpleNamespace(
                    max_upload_bytes=1024 * 1024, body_timeout_seconds=0.01
                ),
                upload_parse_semaphore=asyncio.Semaphore(1),
                upload_admission_semaphore=asyncio.Semaphore(1),
            )
        )

        async def slow_receive() -> dict[str, Any]:
            await asyncio.sleep(0.05)
            return {"type": "http.request", "body": b"", "more_body": False}

        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/analyze",
                "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
                "app": app,
            },
            slow_receive,
        )

        async def scenario() -> None:
            parser = parse_upload_form(request)
            with pytest.raises(HTTPException, match="timed out") as exc:
                await anext(parser)
            assert exc.value.status_code == 408

        asyncio.run(scenario())

    def test_zero_ingest_concurrency_config_clamps_to_one(self) -> None:
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=20 * 1024 * 1024,
            ttl_seconds=900,
            max_queued=50,
            max_concurrent=1,
            lease_seconds=120,
            max_ingest_concurrency=0,
        )
        with _client(store=MemoryJobStore(), config=config) as client:
            assert _submit(client, types="face").status_code == 202

    def test_oversized_text_field_413(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/analyze",
                files={"image": ("d.png", _tiny_image_bytes(), "image/png")},
                data={"types": "a" * 70_000},
            )
        assert response.status_code == 413
        assert "form field" in response.json()["error"]["message"]

    def test_upload_never_uses_starlette_multipart_parser(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from starlette.formparsers import MultiPartParser

        async def boom(self: MultiPartParser) -> None:
            raise AssertionError("Starlette multipart parser must not run")

        monkeypatch.setattr(MultiPartParser, "parse", boom)
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, types="face")
        assert response.status_code == 202

    def test_analyze_validation_uses_reduced_decode(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(_data: bytes) -> np.ndarray | None:
            raise AssertionError("full decode should not run for a valid upload")

        monkeypatch.setattr("blitzid.api._upload.decode_image_bytes", boom)
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, types="face")
        assert response.status_code == 202
        assert response.json()["status_path"].startswith("/v1/jobs/")

    @pytest.mark.parametrize("data", [b"", b"\x00\x01\x02not-an-image"])
    def test_corrupt_bytes_400(self, data: bytes) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, data=data)
            assert response.status_code == 400

    def test_pdf_bytes_415_on_crop(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = client.post(
                f"{_API}/crop",
                files={"image": ("d.pdf", b"%PDF-1.4 fake", "application/pdf")},
            )
            assert response.status_code == 415
            assert "jpg/png/webp/bmp/tiff" in response.json()["error"]["message"]

    def test_corrupt_pdf_400(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, data=b"%PDF-1.4 fake letter page")
            assert response.status_code == 400

    def test_pdf_pages_job(self, pdf_factory: Callable[..., bytes]) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = _submit(client, types="face,ocr", data=pdf_factory(2))
            assert response.status_code == 202
            result = _poll_done(client, response.json()["job_id"])
            assert result["status"] == "done"
            assert [page["page"] for page in result["pages"]] == [1, 2]
            for page in result["pages"]:
                assert set(page) == {"page", "face", "ocr"}
                assert page["ocr"]["lines"][0]["text"] == "ID"
                assert page["face"]["processing_time_ms"] >= 0

    def test_pdf_partial_page_failure_keeps_completed_pages(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from blitzid.api import _analyze

        def pages(*_args: Any, **_kwargs: Any) -> Any:
            yield np.zeros((100, 100, 3), dtype=np.uint8)
            raise ImageError("page 2 render failed")

        monkeypatch.setattr(_analyze, "iter_pdf_pages", pages)
        result = run_job(b"%PDF-1.4 stub", ["face"], _stub_engines())
        assert result["state"] == "failed"
        assert result["error_code"] == "pdf_failed"
        assert result["failed_page"] == 2
        assert result["input"]["page_count"] is None
        assert [page["page"] for page in result["pages"]] == [1]
        assert "face" in result["pages"][0]

    def test_pdf_too_many_pages_400(self, pdf_factory: Callable[..., bytes]) -> None:
        with _client(store=MemoryJobStore()) as client:
            response = _submit(client, data=pdf_factory(11))
            assert response.status_code == 400
            assert "limit is 10" in response.json()["error"]["message"]

    def test_oversized_upload_413(self, monkeypatch: pytest.MonkeyPatch) -> None:
        big = b"\xff" * (1024 * 1024 + 1)
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            BLITZID_API_MAX_UPLOAD_MB="1",
        ) as client:
            response = _submit(client, data=big)
            assert response.status_code == 413

    def test_oversized_dimensions_400(self) -> None:
        huge = _image_bytes(np.zeros((10001, 32, 3), dtype=np.uint8))
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            assert _submit(client, data=huge).status_code == 400

    def test_queue_full_503(self, monkeypatch: pytest.MonkeyPatch) -> None:
        store = MemoryJobStore(max_queued=1)
        with _env_client(
            monkeypatch,
            store=store,
            BLITZID_API_MAX_CONCURRENT_JOBS="0",
        ) as client:
            assert _submit(client).status_code == 202
            response = _submit(client)
            assert response.status_code == 503
            assert response.headers["Retry-After"] == "1"

    def test_redis_down_503(self) -> None:
        with _client(store=_BrokenStore()) as client:
            response = _submit(client)
            assert response.status_code == 503
            assert response.headers["Retry-After"] == "1"
            assert "internal-host" not in response.json()["error"]["message"]
            assert "secret" not in response.json()["error"]["message"]
            poll = client.get(f"{_API}/jobs/{'a' * 32}")
            assert poll.status_code == 503
            assert poll.headers["Retry-After"] == "1"
            assert "internal-host" not in poll.json()["error"]["message"]

    def test_engine_unavailable_400(self) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = _submit(client, types="face")
            assert response.status_code == 400
            response = _submit(client, types="ocr,mrz")
            assert response.status_code == 400

    def test_mrz_engine_unavailable_400(self) -> None:
        engines = Engines(
            detector=None,
            ocr_reader=_StubOCRReader([_ocr_text()]),
            mrz_reader=None,
        )
        with _client(store=MemoryJobStore(), engines=engines) as client:
            assert _submit(client, types="mrz").status_code == 400
            assert _submit(client, types="ocr").status_code == 202


def _assert_missing_engines(models: dict[str, bool]) -> None:
    """Assert the engine flags for an engine-less deployment."""
    assert models["face"] is False
    assert models["ocr"] is False
    assert models["structured"] is False
    assert models["mrz"] is False
    assert models["forensics"] is True


class TestHealth:
    @pytest.mark.parametrize("revision", [None, "", "a" * 40])
    def test_package_version_and_build_revision(
        self, monkeypatch: pytest.MonkeyPatch, revision: str | None
    ) -> None:
        monkeypatch.delenv("BLITZID_BUILD_REVISION", raising=False)
        if revision is not None:
            monkeypatch.setenv("BLITZID_BUILD_REVISION", revision)
        with _client(store=MemoryJobStore()) as client:
            monkeypatch.setenv("BLITZID_BUILD_REVISION", "changed-after-app-creation")
            body = client.get(f"{_API}/health").json()
            schema = client.get("/openapi.json").json()
        assert body["version"] == schema["info"]["version"] == version("blitzid")
        assert body.get("revision") == (revision or None)

    def test_reports_engines_redis_and_jobs(self) -> None:
        with _client(store=MemoryJobStore(), engines=_stub_engines()) as client:
            response = client.get(f"{_API}/health")
            assert response.status_code == 200
            body = response.json()
            assert body["status"] == "ok"
            models = body["models"]
            assert set(models) >= {
                "face",
                "verify",
                "attributes",
                "antispoof",
                "ocr",
                "mrz",
                "barcode",
                "structured",
                "consistency",
                "forensics",
                "crop",
            }
            for name in (
                "face",
                "verify",
                "attributes",
                "antispoof",
                "ocr",
                "mrz",
                "barcode",
                "structured",
                "consistency",
                "forensics",
            ):
                assert models[name] is True
            assert isinstance(models["crop"], bool)
            assert body["redis"] is True
            assert set(body["jobs"]) == {
                "queued",
                "running",
                "results_pending_claim",
            }

    def test_degraded_without_engines_and_redis(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_BUILD_REVISION", "a" * 40)
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=_BrokenStore(), engines=engines) as client:
            response = client.get(f"{_API}/health")
            assert response.status_code == 503
            body = response.json()
        assert body["status"] == "degraded"
        assert (body["version"], body["revision"]) == (version("blitzid"), "a" * 40)
        assert body["redis"] is False
        assert body["jobs"] is None
        _assert_missing_engines(body["models"])

    def test_missing_engines_stay_200(self) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _client(store=MemoryJobStore(), engines=engines) as client:
            response = client.get(f"{_API}/health")
            assert response.status_code == 200
            assert response.json()["status"] == "ok"

    def test_required_engines_missing_return_503(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
        with _env_client(
            monkeypatch,
            store=MemoryJobStore(),
            engines=engines,
            BLITZID_API_HEALTH_REQUIRE_ENGINES="face,ocr",
        ) as client:
            response = client.get(f"{_API}/health")
        assert response.status_code == 503
        assert response.json()["status"] == "degraded"

    def test_unknown_required_engine_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_API_HEALTH_REQUIRE_ENGINES", "face,nope")
        with pytest.raises(ValueError, match="unknown engine"):
            ApiConfig.from_env()


def test_job_deadline_is_checked_after_the_last_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    from blitzid.api import _analyze

    def slow_sections(*args: Any, **kwargs: Any) -> dict[str, Any]:
        time.sleep(0.05)
        return {"face": {"faces": []}}

    monkeypatch.setattr(_analyze, "_run_sections", slow_sections)
    result = run_job(
        _tiny_image_bytes(),
        ["face"],
        _stub_engines(),
        deadline=time.monotonic() + 0.01,
    )
    assert result["state"] == "failed"
    assert result["error"] == "analysis deadline exceeded"
    assert result["error_code"] == "deadline_exceeded"
    assert result["input"] == {"kind": "image", "types": ["face"], "page_count": None}


def _assert_openapi_description(description: str) -> None:
    assert "## What you can do" in description
    assert "`POST /v1/verify` checks whether" in description
    assert "429 rate_limited" in description
    assert "429 quota_exceeded" in description


class TestOpenAPI:
    def test_info_tags_servers_and_auth(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        info = schema["info"]
        assert info["title"] == "BlitzID API"
        assert info["contact"]["email"] == "open@teneq.co"
        assert info["license"]["name"] == "MIT"
        _assert_openapi_description(info["description"])
        assert [server["url"] for server in schema["servers"]] == [
            "https://api.blitzid.io",
            "http://localhost:8000",
        ]
        assert [tag["name"] for tag in schema["tags"]] == [
            "Analysis",
            "Documents",
            "Face comparison",
            "Liveness",
            "Health",
        ]
        assert schema["security"] == [{"bearerAuth": []}, {}]
        scheme = schema["components"]["securitySchemes"]["bearerAuth"]
        assert (scheme["type"], scheme["scheme"]) == ("http", "bearer")

    def test_operations_are_tagged(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            paths = client.get("/openapi.json").json()["paths"]
        expected = {
            "/v1/analyze": "Analysis",
            "/v1/jobs/{job_id}": "Analysis",
            "/v1/crop": "Documents",
            "/v1/verify": "Face comparison",
            "/v1/liveness/challenge": "Liveness",
            "/v1/liveness/session": "Liveness",
            "/v1/health": "Health",
        }
        for path, tag in expected.items():
            operations = paths[path]
            assert [op["tags"] for op in operations.values()] == [[tag]]
            if path != "/v1/health":
                assert [op.get("security") for op in operations.values()] == [
                    [{"bearerAuth": []}]
                ]

    @staticmethod
    def _assert_job_schema(schemas: dict[str, Any]) -> None:
        job = schemas["JobResponse"]["properties"]
        assert job["status"]["enum"] == ["queued", "running", "done", "failed"]
        landmarks = schemas["FaceItem"]["properties"]["landmarks"]
        assert landmarks["items"]["items"]["type"] == "number"
        expected = {
            "face",
            "attributes",
            "antispoof",
            "ocr",
            "mrz",
            "barcode",
            "structured",
            "consistency",
            "forensics",
            "pages",
        }
        assert expected <= set(job)

    @staticmethod
    def _assert_business_schemas(schemas: dict[str, Any]) -> None:
        forensics = schemas["ForensicsSection"]["properties"]
        expected_forensics = {
            "width",
            "height",
            "flagged",
            "copy_move",
            "ela",
            "jpeg_grid",
            "metadata",
        }
        assert expected_forensics <= set(forensics)
        assert "advisory" not in forensics
        assert "analyzed_width" not in forensics
        consistency = schemas["ConsistencySection"]["properties"]
        expected_consistency = {
            "comparisons",
            "photo_comparisons",
            "barcode_comparisons",
            "consistent",
            "document_consistent",
            "photo_consistent",
            "summary",
        }
        assert expected_consistency <= set(consistency)
        barcode_row = schemas["BarcodeComparison"]["properties"]
        assert set(barcode_row) == {
            "field",
            "verdict",
            "barcode_value",
            "printed_value",
            "printed_confidence",
            "code_value",
        }

    def test_job_result_is_typed_and_documented(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        operation = schema["paths"]["/v1/jobs/{job_id}"]["get"]
        assert {"200", "404", "410"} <= set(operation["responses"])
        claimed = operation["responses"]["200"]["content"]["application/json"]
        assert claimed["schema"]["$ref"] == "#/components/schemas/JobResponse"
        schemas = schema["components"]["schemas"]
        self._assert_job_schema(schemas)
        self._assert_business_schemas(schemas)

    def test_uploads_are_documented_and_named(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        schemas = schema["components"]["schemas"]
        assert not [name for name in schemas if name.startswith("Body_")]
        bodies = {
            "/v1/analyze": "AnalyzeUpload",
            "/v1/crop": "CropUpload",
            "/v1/verify": "VerifyUpload",
            "/v1/liveness/session": "LivenessFrames",
        }
        for path, name in bodies.items():
            operation = next(iter(schema["paths"][path].values()))
            ref = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
            assert ref["$ref"] == f"#/components/schemas/{name}"
        upload = schemas["AnalyzeUpload"]
        assert upload["properties"]["image"]["description"]
        assert upload["properties"]["types"]["examples"] == [["ocr", "mrz"]]
        assert upload["properties"]["types"]["items"]["enum"] == [
            "face",
            "attributes",
            "antispoof",
            "ocr",
            "mrz",
            "barcode",
            "structured",
            "consistency",
            "forensics",
        ]
        assert set(upload["required"]) == {"image", "types"}
        assert {"400", "413", "422", "503"} <= set(
            schema["paths"]["/v1/analyze"]["post"]["responses"]
        )
        assert "408" in schema["paths"]["/v1/analyze"]["post"]["responses"]

    def test_protected_operations_document_auth_and_limit_responses(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        paths = schema["paths"]
        operations = [
            paths["/v1/analyze"]["post"],
            paths["/v1/jobs/{job_id}"]["get"],
            paths["/v1/crop"]["post"],
            paths["/v1/verify"]["post"],
            paths["/v1/liveness/challenge"]["post"],
            paths["/v1/liveness/session"]["post"],
        ]
        for operation in operations:
            responses = operation["responses"]
            assert {"401", "403", "429", "503"} <= set(responses)
            for code in ("401", "403", "429", "503"):
                schema_ref = responses[code]["content"]["application/json"]["schema"]
                assert schema_ref["$ref"] == "#/components/schemas/ErrorResponse"
            assert "Retry-After" in responses["429"]["headers"]
        error = schema["components"]["schemas"]["ErrorResponse"]
        assert set(error["properties"]) == {"error"}
        assert set(schema["components"]["schemas"]["ErrorDetail"]["properties"]) == {
            "code",
            "message",
            "details",
        }

    def test_validation_errors_use_the_error_envelope_schema(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        schemas = schema["components"]["schemas"]
        assert "HTTPValidationError" not in schemas
        assert "ValidationError" not in schemas
        operation = schema["paths"]["/v1/analyze"]["post"]
        response_schema = operation["responses"]["422"]["content"]["application/json"]
        assert response_schema["schema"]["$ref"] == "#/components/schemas/ErrorResponse"

    @staticmethod
    def _assert_plain_operation(operation: dict[str, Any]) -> None:
        assert operation.get("tags")
        assert operation.get("summary")
        assert operation.get("description")
        forbidden = (
            "Successful Response",
            "Validation Error",
            "1:1",
            "canonical",
            "per-check",
            "honor",
        )
        for response in operation["responses"].values():
            description = response.get("description", "")
            assert description
            assert not any(word in description for word in forbidden)

    def test_every_public_operation_has_plain_language_docs(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        public_paths = {
            path: operations
            for path, operations in schema["paths"].items()
            if path.startswith("/v1/")
        }
        assert len(public_paths) == 7
        for operations in public_paths.values():
            for method, operation in operations.items():
                assert method in {"get", "post"}
                self._assert_plain_operation(operation)
        upload = schema["components"]["schemas"]["VerifyUpload"]["properties"]
        assert "faces.image1" in upload["include_crops"]["description"]

    def test_health_status_description_matches_degraded_conditions(self) -> None:
        with _client(store=MemoryJobStore()) as client:
            schema = client.get("/openapi.json").json()
        description = schema["components"]["schemas"]["HealthResponse"]["properties"][
            "status"
        ]["description"].lower()
        assert "redis" in description
        assert "auth" in description
        assert "required engine" in description
        assert "422" not in schema["paths"]["/v1/health"]["get"]["responses"]


class TestIngestLimits:
    def test_oversized_body_is_rejected_before_parsing(self) -> None:
        client = _client()
        response = _submit(client, data=b"x" * (22 * 1024 * 1024))
        assert response.status_code == 413
        assert "upload limit" in response.json()["error"]["message"]

    def test_image_bomb_rejected_before_decoder(
        self,
        monkeypatch: pytest.MonkeyPatch,
        png_header_factory: Callable[[int, int], bytes],
    ) -> None:
        from fastapi import HTTPException

        from blitzid.api import _upload

        def boom(_data: bytes) -> None:
            raise AssertionError("decoder must not run for an oversized header")

        monkeypatch.setattr(_upload, "decode_image_bytes", boom)
        data = png_header_factory(8000, 8000)
        with pytest.raises(HTTPException, match="limit is 40 MP") as excinfo:
            _upload.validate_image_upload(data, 20 * 1024 * 1024)
        assert excinfo.value.status_code == 400

    def test_crop_response_jpeg_is_bounded(self) -> None:
        from blitzid.api._upload import encode_jpeg_b64

        img = np.zeros((3000, 4000, 3), dtype=np.uint8)
        data = encode_jpeg_b64(img)
        decoded = cv2.imdecode(
            np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR
        )
        assert max(decoded.shape[:2]) <= 2400


def test_job_deadline_is_enforced() -> None:

    engines = Engines(detector=None, ocr_reader=None, mrz_reader=None)
    result = run_job(b"not-an-image", ["face"], engines, deadline=time.monotonic() - 1)
    assert result["state"] == "failed"
    assert "deadline" in result["error"]


class TestOcrConfig:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("BLITZID_OCR_ENGINE", raising=False)
        monkeypatch.delenv("BLITZID_OCR_MODEL_TYPE", raising=False)
        monkeypatch.delenv("BLITZID_OCR_DET_LIMIT_SIDE_LEN", raising=False)
        monkeypatch.delenv("BLITZID_OCR_DET_LIMIT_TYPE", raising=False)
        config = ApiConfig.from_env()
        assert config.ocr_engine == "auto"
        assert config.ocr_model_type == "small"
        assert config.ocr_det_limit_side_len == 736
        assert config.ocr_det_limit_type == "min"

    def test_env_overrides_and_invalid_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_OCR_ENGINE", "ONNXRUNTIME")
        monkeypatch.setenv("BLITZID_OCR_MODEL_TYPE", "medium")
        config = ApiConfig.from_env()
        assert config.ocr_engine == "onnxruntime"
        assert config.ocr_model_type == "medium"
        monkeypatch.setenv("BLITZID_OCR_ENGINE", "bogus")
        with pytest.raises(ValueError, match="BLITZID_OCR_ENGINE"):
            ApiConfig.from_env()
        monkeypatch.setenv("BLITZID_OCR_ENGINE", "auto")
        monkeypatch.setenv("BLITZID_OCR_MODEL_TYPE", "large")
        with pytest.raises(ValueError, match="BLITZID_OCR_MODEL_TYPE"):
            ApiConfig.from_env()

    def test_det_limit_env_overrides_and_invalid_type(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLITZID_OCR_DET_LIMIT_SIDE_LEN", "960")
        monkeypatch.setenv("BLITZID_OCR_DET_LIMIT_TYPE", "MAX")
        config = ApiConfig.from_env()
        assert config.ocr_det_limit_side_len == 960
        assert config.ocr_det_limit_type == "max"
        monkeypatch.setenv("BLITZID_OCR_DET_LIMIT_TYPE", "longest")
        with pytest.raises(ValueError, match="BLITZID_OCR_DET_LIMIT_TYPE"):
            ApiConfig.from_env()
