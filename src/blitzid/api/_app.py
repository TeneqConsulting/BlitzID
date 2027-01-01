"""FastAPI application: lifespan, middleware, routes.

Engine singletons are built at lifespan startup by
:mod:`blitzid.api._runtime`; worker threads (see ``_workers.py``) claim
queued jobs from Redis and run analyses locally, and liveness
challenges live in Redis (see ``_liveness.py``), so every replica
behind a load balancer shares one queue and one challenge store.

Env knobs: ``BLITZID_API_REDIS_URL``,
``BLITZID_API_MAX_UPLOAD_MB``, ``BLITZID_API_JOB_TTL_SECONDS``,
``BLITZID_API_MAX_QUEUED_JOBS``,
``BLITZID_API_MAX_QUEUED_PER_ORG``,
``BLITZID_API_MAX_STORED_RESULTS``,
``BLITZID_API_MAX_CONCURRENT_JOBS``,
``BLITZID_API_LLM_CONCURRENCY``,
``BLITZID_API_OCR_CONCURRENCY``,
``BLITZID_API_MAX_INGEST_CONCURRENCY``,
``BLITZID_API_JOB_TIMEOUT_SECONDS``,
``BLITZID_API_JOB_LEASE_SECONDS``,
``BLITZID_API_BODY_TIMEOUT_SECONDS``,
``BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE``,
``BLITZID_API_CORS_ORIGINS`` (comma-separated browser origins),
``BLITZID_API_CV_THREADS`` — plus ``BLITZID_MODELS_DIR`` for the
engine weights and ``BLITZID_LLM_*`` for the structured engine.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from importlib.metadata import version
from threading import BoundedSemaphore
from types import MappingProxyType
from typing import Any

import cv2
from fastapi import (
    FastAPI,
    Request,
    Response,
)
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from blitzid._models import default_intra_op_threads
from blitzid.api._activity import (
    ActivityMiddleware,
    ActivitySink,
    PostgresActivitySink,
    build_activity_sink,
)
from blitzid.api._analyze import Engines
from blitzid.api._auth import (
    PostgresApiAuth,
    SaasError,
    build_api_auth,
)
from blitzid.api._config import ApiConfig
from blitzid.api._cors import ApiCorsMiddleware, cors_headers_for
from blitzid.api._handlers import _register_routes
from blitzid.api._headers import PRIVACY_HEADERS, PrivacyHeadersMiddleware
from blitzid.api._jobs import (
    RedisJobStore,
)
from blitzid.api._limits import BodySizeLimitMiddleware
from blitzid.api._liveness import ChallengeStore
from blitzid.api._routes import (
    UPLOAD_ROUTES,
)
from blitzid.api._runtime import _build_engines
from blitzid.api._schemas import (
    UPLOAD_REQUEST_SCHEMAS,
)
from blitzid.api._workers import Workers
from blitzid.reading.document import DocumentCropper

_LOG = logging.getLogger(__name__)

_HTTP_ERROR_CODES: Mapping[int, str] = MappingProxyType(
    {
        400: "invalid_request",
        404: "not_found",
        405: "method_not_allowed",
        408: "request_timeout",
        410: "gone",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "validation_error",
        503: "service_unavailable",
    }
)


def _error_code(status_code: int) -> str:
    return _HTTP_ERROR_CODES.get(status_code, f"http_{status_code}")


def _error_message(detail: object) -> str:
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict):
        message = detail.get("message")
        if isinstance(message, str):
            return message
    if isinstance(detail, list):
        parts = [
            f"{'.'.join(str(item) for item in error.get('loc', ['body']))}: "
            f"{error.get('msg', 'invalid value')}"
            for error in detail
            if isinstance(error, dict)
        ]
        if parts:
            return "; ".join(parts)
    return "request failed"


def _validation_details(errors: object) -> dict[str, Any] | None:
    """Collect dotted field locations from FastAPI validation errors."""
    if not isinstance(errors, list):
        return None
    fields = [
        ".".join(str(part) for part in error.get("loc", []))
        for error in errors
        if isinstance(error, dict)
    ]
    return {"fields": fields} if fields else None


def _explicit_error(detail: object) -> tuple[str, str, dict[str, Any] | None] | None:
    """Return ``(code, message, details)`` when *detail* is a coded error."""
    if not isinstance(detail, dict):
        return None
    code = detail.get("code")
    message = detail.get("message")
    if not isinstance(code, str) or not isinstance(message, str):
        return None
    details = detail.get("details")
    return code, message, details if isinstance(details, dict) else None


_OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "Analysis",
        "description": (
            "Start a job to read text, barcodes, faces, or LLM fields from a "
            "photo or PDF."
        ),
    },
    {
        "name": "Documents",
        "description": (
            "Crop document photos and check their image quality before analysis."
        ),
    },
    {
        "name": "Face comparison",
        "description": (
            "Compare faces in two photos to check whether they show the same person."
        ),
    },
    {
        "name": "Liveness",
        "description": (
            "Confirm a real person is present by asking for a simple action."
        ),
    },
    {
        "name": "Health",
        "description": "Check whether the service and its analysis engines are ready.",
    },
]

_OPENAPI_DESCRIPTION = """\
Read identity documents, faces, barcodes, and machine-readable zones.

## What you can do

- `POST /v1/analyze` starts a job for one photo or PDF. It returns a job id;
  poll `GET /v1/jobs/{job_id}` until the job is `done` or `failed`.
- `GET /v1/jobs/{job_id}` returns one named result block per requested
  analysis type. A block has `status: "ok"` and its data, or
  `status: "error"` with `code` and `message`. A failed block does not
  discard the other blocks.
- `POST /v1/crop` finds a document in a photo, corrects its perspective
  (straightens it), and returns an upright JPEG with quality checks.
- `POST /v1/verify` checks whether the main face in each of two photos is the
  same person.
- `POST /v1/liveness/challenge` returns a random action to perform. Send the
  challenge id and three frames to `POST /v1/liveness/session` to check it.
- `GET /v1/health` reports whether the service and its engines are ready.

Analysis types: `face` (find faces and landmarks), `attributes` (estimate age
band and sex for each face), `antispoof` (check whether a face is a live
person, not a photo or screen), `ocr` (read printed text), `mrz` (parse the
machine-readable zone on a passport or ID card), `barcode` (parse the PDF417
barcode on a North American driver's license), `structured` (extract named
fields with an LLM), `consistency` (cross-check printed fields, code strip,
barcode, and portrait), and `forensics` (advisory clues of editing, not proof).

A finished job result stays readable for 60 seconds after the first read so
retries return the same result. After that window, polling returns `410`.

## Authentication

Hosted requests use `Authorization: Bearer <api key>`. Create a key in the
[dashboard](/dashboard). Jobs are readable only with a key from the
organization that created them. Self-hosted installations do not require a
key unless a proxy enforces one.

## Errors

Every failed request returns one envelope:

```json
{"error": {"code": "stable_code", "message": "what happened", "details": {}}}
```

`details` is optional. The main error codes are:

- `400` — the upload could not be read (`invalid_upload`), or an analysis
  engine is unavailable (`engine_unavailable`; check `/v1/health` and the
  error message, which names the missing component).
- `401 invalid_api_key` — the API key is missing, wrong, revoked, or expired.
- `403 plan_required` — the key has no active plan.
- `404 not_found` — the job id does not exist or belongs to another
  organization.
- `410 result_expired` or `410 challenge_expired` — the result or challenge
  window has closed.
- `408 request_timeout` — the upload took too long to send.
- `413 payload_too_large` — the upload is larger than the configured limit.
- `415 unsupported_media_type` — a PDF was sent to an image-only endpoint.
- `422 validation_error` — a request field is missing or invalid.
- `422 no_face` — no usable face was found in a photo or frame.
- `429 rate_limited` or `429 auth_rate_limited` — slow down and wait for
  `Retry-After`. Job polls (`GET /v1/jobs/{job_id}`) do not count toward the
  per-minute limit and never return `429 rate_limited`.
- `429 quota_exceeded` — the monthly quota is used up; wait for the reset or
  upgrade.
- `503` — the service is temporarily unavailable (for example
  `queue_full`, `store_unavailable`, or `model_error`); retry with backoff
  and wait for `Retry-After` when present.

"""


def _schema_ref(response: Any) -> str | None:
    if not isinstance(response, dict):
        return None
    content = response.get("content")
    if not isinstance(content, dict):
        return None
    media = content.get("application/json")
    if not isinstance(media, dict):
        return None
    media_schema = media.get("schema")
    if not isinstance(media_schema, dict):
        return None
    ref = media_schema.get("$ref")
    return ref if isinstance(ref, str) else None


def _response_map(operation: Any) -> dict[str, Any] | None:
    if not isinstance(operation, dict):
        return None
    responses = operation.get("responses")
    return responses if isinstance(responses, dict) else None


def _normalize_422_response(
    responses: dict[str, Any], validation_ref: str, error_ref: str
) -> None:
    response = responses.get("422")
    if _schema_ref(response) != validation_ref and not (
        isinstance(response, dict) and "content" not in response
    ):
        return
    description = response.get("description") if isinstance(response, dict) else None
    if not description or description.strip().lower() == "validation error":
        description = "A request field is invalid or no usable face was found."
    responses["422"] = {
        "description": description,
        "content": {"application/json": {"schema": {"$ref": error_ref}}},
    }


def _normalize_validation_error_responses(schema: dict[str, Any]) -> None:
    """Point FastAPI's default 422 responses at the error envelope."""
    paths = schema.get("paths")
    if not isinstance(paths, dict):
        return
    validation_ref = "#/components/schemas/HTTPValidationError"
    error_ref = "#/components/schemas/ErrorResponse"
    for path_item in paths.values():
        if isinstance(path_item, dict):
            for operation in path_item.values():
                responses = _response_map(operation)
                if responses is not None:
                    _normalize_422_response(responses, validation_ref, error_ref)
    schemas = schema.get("components", {}).get("schemas", {})
    path_text = json.dumps(paths)
    for name in ("HTTPValidationError", "ValidationError"):
        if f"#/components/schemas/{name}" not in path_text:
            schemas.pop(name, None)


def _error_content(error_ref: str) -> dict[str, Any]:
    return {"application/json": {"schema": {"$ref": error_ref}}}


def _attach_error_content(responses: dict[str, Any], content: dict[str, Any]) -> None:
    """Wrap every declared 4xx/5xx status without content in ErrorResponse."""
    for code in list(responses):
        try:
            status = int(code)
        except (TypeError, ValueError):
            continue
        response = responses[code]
        if status >= 400 and isinstance(response, dict) and "content" not in response:
            responses[code] = {**response, "content": content}


def _add_implicit_responses(
    operation: dict[str, Any], responses: dict[str, Any], content: dict[str, Any]
) -> None:
    """Document the body-timeout and unhandled-error responses."""
    if "requestBody" in operation and "408" not in responses:
        responses["408"] = {"description": "Request body timeout.", "content": content}
    responses.setdefault(
        "500", {"description": "Internal server error.", "content": content}
    )


def _normalize_error_responses(schema: dict[str, Any]) -> None:
    """Attach the ErrorResponse schema to every declared error status."""
    paths = schema.get("paths")
    if not isinstance(paths, dict):
        return
    content = _error_content("#/components/schemas/ErrorResponse")
    for path_item in paths.values():
        if not isinstance(path_item, dict):
            continue
        for operation in path_item.values():
            responses = _response_map(operation)
            if responses is None:
                continue
            _attach_error_content(responses, content)
            _add_implicit_responses(operation, responses, content)


def _openapi_schema(app: FastAPI) -> dict[str, Any]:
    """Build the OpenAPI schema with auth, upload bodies, and links."""
    if app.openapi_schema is not None:
        return app.openapi_schema
    schema = get_openapi(
        title=app.title,
        version=app.version,
        openapi_version=app.openapi_version,
        description=app.description,
        routes=app.routes,
        tags=app.openapi_tags,
        servers=app.servers,
        terms_of_service=app.terms_of_service,
        contact=app.contact,
        license_info=app.license_info,
        separate_input_output_schemas=app.separate_input_output_schemas,
    )
    components: dict[str, Any] = schema.setdefault("components", {})
    components.setdefault("securitySchemes", {})["bearerAuth"] = {
        "type": "http",
        "scheme": "bearer",
        "description": (
            "API key for the hosted service, sent as "
            "`Authorization: Bearer <API key>`. Self-hosted installations need "
            "it only when a proxy enforces authentication."
        ),
    }
    # The empty alternative documents self-hosted calls without a key.
    schema["security"] = [{"bearerAuth": []}, {}]
    schemas: dict[str, Any] = components.setdefault("schemas", {})
    schemas.update(UPLOAD_REQUEST_SCHEMAS)
    for route in UPLOAD_ROUTES.values():
        operation = next(iter(schema["paths"][route.path].values()))
        operation["requestBody"] = {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {"$ref": f"#/components/schemas/{route.schema_name}"}
                }
            },
        }
    _normalize_validation_error_responses(schema)
    _normalize_error_responses(schema)
    app.openapi_schema = schema
    return schema


def _close_lifespan_resources(
    workers: Workers | None,
    built_activity: PostgresActivitySink | None,
    api_auth: PostgresApiAuth | None,
    previous_cv_threads: int | None,
) -> None:
    """Release startup resources, logging cleanup failures."""
    actions: list[Callable[[], None]] = []
    if workers is not None:
        actions.append(workers.stop)
    if built_activity is not None:
        actions.append(built_activity.close)
    if api_auth is not None:
        actions.append(api_auth.close)
    if previous_cv_threads is not None:
        actions.append(lambda: cv2.setNumThreads(previous_cv_threads))
    for action in actions:
        try:
            action()
        except Exception as e:
            _LOG.warning("lifespan cleanup failed: %s", type(e).__name__)


def _log_concurrency(config: ApiConfig, engines: Engines) -> None:
    """Log the effective per-process concurrency budget at startup.

    Engine locks and the branch budget mean configured worker
    concurrency is an upper bound, not a throughput figure; making the
    effective numbers visible keeps capacity planning honest.
    """
    _LOG.info(
        "api concurrency: jobs=%d branch_workers=%d ingest=%d llm=%d ocr=%d "
        "cv_threads=%d engines(ocr=%s structured=%s detector=%s)",
        config.max_concurrent,
        engines.branch_workers,
        max(1, config.max_ingest_concurrency),
        config.llm_concurrency,
        engines.ocr_workers,
        default_intra_op_threads(config.cv_threads),
        engines.ocr_reader is not None,
        engines.structured_reader is not None,
        engines.detector is not None,
    )


def create_app(
    store: RedisJobStore | None = None,
    engines: Engines | None = None,
    activity: ActivitySink | None = None,
    challenges: ChallengeStore | None = None,
    config: ApiConfig | None = None,
) -> FastAPI:
    """Build the FastAPI app with every route under the ``/v1`` prefix.

    Args:
        store: Job store to use; default-constructed from
            ``BLITZID_API_REDIS_URL``. Tests inject a fake.
        engines: Engine singletons to use; default-constructed at
            lifespan startup. Tests inject stubs.
        activity: Activity metrics sink; default-constructed from
            ``BLITZID_SAAS_DATABASE_URL`` when auth is enabled. Tests
            inject a fake.
        challenges: Liveness challenge store to use; default-constructed
            from ``BLITZID_API_REDIS_URL``. Tests inject a fake.
        config: Environment configuration; resolved from the
            ``BLITZID_*`` knobs when omitted (also used for the CORS
            allowlist and build revision, which must exist before the
            first request).
    """
    resolved_config = config if config is not None else ApiConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = resolved_config
        job_store = (
            store
            if store is not None
            else RedisJobStore.from_url(
                config.redis_url,
                config.ttl_seconds,
                config.max_queued,
                config.lease_seconds,
                max_results=config.max_stored_results,
                max_queued_per_org=config.max_queued_per_org,
            )
        )
        app_engines = engines if engines is not None else _build_engines(config)
        app.state.config = config
        ingest_limit = max(1, config.max_ingest_concurrency)
        app.state.ingest_semaphore = BoundedSemaphore(ingest_limit)
        app.state.upload_parse_semaphore = asyncio.Semaphore(ingest_limit)
        app.state.upload_admission_semaphore = asyncio.Semaphore(ingest_limit)
        app.state.store = job_store
        app.state.engines = app_engines
        app.state.challenges = (
            challenges
            if challenges is not None
            else ChallengeStore.from_url(config.redis_url)
        )
        api_auth = (
            build_api_auth(
                config.saas_database_url,
                config.redis_url,
                config.auth_lookup_limit_per_minute,
            )
            if config.auth_required
            else None
        )
        app.state.api_auth = api_auth
        built_activity: PostgresActivitySink | None = None
        workers: Workers | None = None
        previous_cv_threads: int | None = None
        try:
            app.state.cropper = DocumentCropper(
                detector=app_engines.detector,
                detector_lock=app_engines.detector_lock,
                allow_downloads=config.crop_allow_downloads,
            )
            if not app.state.cropper.deep_available:
                _LOG.warning(
                    "DocAligner crop fallback weights are missing; hard "
                    "/v1/crop requests will return 503 until the models cache "
                    "is populated"
                )
            built_activity = (
                build_activity_sink(config.saas_database_url)
                if config.auth_required and activity is None
                else None
            )
            app.state.activity = activity if activity is not None else built_activity
            workers = Workers(job_store, app_engines, config, app.state.activity)
            # OpenCV defaults to one thread per logical CPU, which oversubscribes
            # large hosts and slows small DNN/resize kernels; pin a modest budget
            # for the life of the app.
            previous_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(default_intra_op_threads(config.cv_threads))
            _log_concurrency(config, app_engines)
            workers.start()
            yield
        finally:
            _close_lifespan_resources(
                workers, built_activity, api_auth, previous_cv_threads
            )

    app = FastAPI(
        title="BlitzID API",
        version=version("blitzid"),
        description=_OPENAPI_DESCRIPTION,
        openapi_tags=_OPENAPI_TAGS,
        servers=[
            {"url": "https://api.blitzid.io", "description": "Hosted API"},
            {
                "url": "http://localhost:8000",
                "description": "Self-hosted deployment (default port)",
            },
        ],
        contact={
            "name": "BlitzID",
            "url": "https://blitzid.io",
            "email": "open@teneq.co",
        },
        license_info={
            "name": "MIT",
            "url": "https://github.com/TeneqConsulting/BlitzID/blob/HEAD/LICENSE",
        },
        lifespan=lifespan,
    )
    # FastAPI types openapi() as a plain method; replacing it caches the
    # decorated schema on this app instance.
    app.openapi = lambda: _openapi_schema(app)  # type: ignore[method-assign]

    @app.exception_handler(SaasError)
    async def _saas_error(request: Request, exc: SaasError) -> JSONResponse:
        if exc.org_id:
            request.state.activity_org = exc.org_id
        request.state.activity_code = exc.code
        headers = (
            {"Retry-After": str(exc.retry_after)}
            if exc.retry_after is not None
            else None
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
            headers=headers,
        )

    app.add_middleware(ActivityMiddleware)
    # Reject oversized bodies before anything parses them.
    app.add_middleware(BodySizeLimitMiddleware)
    # Browser-direct calls opt in per origin; server-to-server is unchanged.
    app.add_middleware(ApiCorsMiddleware, allowed_origins=resolved_config.cors_origins)
    # Outermost user middleware: no-store/nosniff on ordinary responses.
    app.add_middleware(PrivacyHeadersMiddleware)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        explicit = _explicit_error(exc.detail)
        if explicit is not None:
            code, message, details = explicit
            error: dict[str, Any] = {"code": code, "message": message}
            if details is not None:
                error["details"] = details
        else:
            error = {
                "code": _error_code(exc.status_code),
                "message": _error_message(exc.detail),
            }
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": error},
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        content: dict[str, Any] = {
            "code": "validation_error",
            "message": _error_message(errors),
        }
        details = _validation_details(errors)
        if details is not None:
            content["details"] = details
        return JSONResponse(status_code=422, content={"error": content})

    def _error_response(request: Request) -> JSONResponse:
        headers = {
            **PRIVACY_HEADERS,
            **cors_headers_for(
                request.headers.get("origin"), resolved_config.cors_origins
            ),
        }
        return JSONResponse(
            status_code=500,
            content={
                "error": {"code": "internal_error", "message": "Internal server error"}
            },
            headers=headers,
        )

    async def _unhandled_error(request: Request, _exc: Exception) -> Response:
        # ServerErrorMiddleware wraps user middleware, so unhandled 500s
        # bypass PrivacyHeadersMiddleware and ApiCorsMiddleware; this
        # handler re-adds both so browser clients still see a readable
        # response instead of an opaque network error.
        return _error_response(request)

    app.add_exception_handler(Exception, _unhandled_error)
    app.state.revision = resolved_config.build_revision
    _register_routes(app)
    return app


app = create_app()
