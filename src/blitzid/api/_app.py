"""FastAPI application: lifespan, engine singletons, routes.

Engine singletons start at lifespan startup (not per request), guarded
by per-engine locks, with the face detector's LRU cache disabled —
uploads are unique images, so the cache gives no hits and its
non-thread-safe ``OrderedDict`` LRU would be a data race. Worker
threads (see ``_workers.py``) claim queued jobs from Redis and run
analyses locally, and liveness challenges live in Redis (see
``_liveness.py``), so every replica behind a load balancer shares one
queue and one challenge store.

Env knobs (see ``.env.example``): ``BLITZID_API_REDIS_URL``,
``BLITZID_API_MAX_UPLOAD_MB``, ``BLITZID_API_JOB_TTL_SECONDS``,
``BLITZID_API_MAX_QUEUED_JOBS``, ``BLITZID_API_MAX_CONCURRENT_JOBS``,
``BLITZID_API_JOB_LEASE_SECONDS``,
``BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE``,
``BLITZID_API_CV_THREADS`` — plus ``BLITZID_MODELS_DIR`` for the
engine weights and ``BLITZID_LLM_*`` for the structured engine.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from importlib.metadata import version
from threading import BoundedSemaphore
from types import MappingProxyType
from typing import Annotated, Any, cast

import cv2
import numpy as np
import redis
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Path,
    Request,
    Response,
)
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse

from blitzid._image import crop_with_padding
from blitzid._models import default_intra_op_threads
from blitzid.api._activity import (
    ActivityMiddleware,
    ActivitySink,
    PostgresActivitySink,
    build_activity_sink,
)
from blitzid.api._analyze import FACE_CROP_PADDING, Engines
from blitzid.api._auth import (
    PostgresApiAuth,
    SaasError,
    build_api_auth,
    require_api_key,
)
from blitzid.api._config import ApiConfig, OCRModelType
from blitzid.api._headers import PRIVACY_HEADERS, PrivacyHeadersMiddleware
from blitzid.api._jobs import (
    JobSnapshot,
    QueueFullError,
    RedisJobStore,
)
from blitzid.api._limits import BodySizeLimitMiddleware
from blitzid.api._liveness import _CHALLENGE_TTL, ChallengeStore
from blitzid.api._multipart import ParsedUploadForm, parse_upload_form
from blitzid.api._routes import (
    ANALYZE_ROUTE,
    CROP_ROUTE,
    HEALTH_ROUTE,
    JOB_ROUTE,
    LIVENESS_CHALLENGE_ROUTE,
    LIVENESS_SESSION_ROUTE,
    VERIFY_ROUTE,
)
from blitzid.api._schemas import (
    UPLOAD_REQUEST_SCHEMAS,
    ChallengeResponse,
    ComparedFace,
    CropResponse,
    ErrorResponse,
    FaceRef,
    HealthResponse,
    JobCreated,
    JobResponse,
    LivenessResponse,
    VerifyResponse,
)
from blitzid.api._upload import (
    encode_jpeg_b64,
    validate_analyze_upload,
    validate_image_upload,
)
from blitzid.api._workers import Workers
from blitzid.exceptions import BlitzIDError, FaceVerificationError, ModelError
from blitzid.face._antispoof import AntiSpoofReader
from blitzid.face._attributes import FaceAttributeReader
from blitzid.face._face import Face
from blitzid.face._motion import verify_action
from blitzid.face.detector import FaceDetectorDNN
from blitzid.face.verifier import FaceVerifier, pick_face
from blitzid.reading.barcode import BarcodeReader
from blitzid.reading.document import DocumentCropper
from blitzid.reading.mrz import MRZReader
from blitzid.reading.ocr import RapidOCRReader
from blitzid.reading.structurize import StructuredOCRReader

_SIDES = frozenset({"front", "back", "unknown"})
_LOG = logging.getLogger(__name__)

_OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "Jobs",
        "description": "Submit a document or image job and poll for its result.",
    },
    {
        "name": "Documents",
        "description": "Capture QC and perspective cropping for document photos.",
    },
    {"name": "Faces", "description": "1:1 face comparison with evidence."},
    {
        "name": "Liveness",
        "description": "Randomized action challenge and three-frame verification.",
    },
    {
        "name": "Health",
        "description": "Engine, job store, and job availability for orchestration.",
    },
]

_OPENAPI_DESCRIPTION = """\
Analyze identity documents and faces.

## Quickstart

Create an API key in the [dashboard](/dashboard), then follow the
[hosted quickstart](https://github.com/TeneqConsulting/BlitzID/blob/HEAD/docs/integration.md#hosted-quickstart).

Submit an image or PDF to `POST /v1/analyze` and poll the returned `status_url`.
Save the first `done` or `failed` response; later reads return `410`.
`POST /v1/verify` is a separate endpoint for 1:1 face comparison.

## Authentication

Hosted requests use `Authorization: Bearer <api key>`. Jobs are scoped to the
key's organization. Self-hosted deployments do not require a key by default.

## Errors

`400` bad upload or unavailable engine · `401` invalid key · `403` no active
plan · `404` unknown job id · `410` result claimed or expired · `413` upload
too large · `415` PDF on an image-only route · `422` invalid field or no
usable face · `429 rate_limited` or `429 auth_rate_limited` check the key if
applicable and honor `Retry-After` · `429 quota_exceeded` wait for the budget
reset or upgrade · `503` temporarily unavailable (retry with backoff and
honor `Retry-After` when present).

"""

_UPLOAD_BODY_REFS: Mapping[str, str] = MappingProxyType(
    {
        ANALYZE_ROUTE: "AnalyzeUpload",
        CROP_ROUTE: "CropUpload",
        VERIFY_ROUTE: "VerifyUpload",
        LIVENESS_SESSION_ROUTE: "LivenessFrames",
    }
)
_AUTH_RESPONSES: Mapping[int | str, dict[str, Any]] = MappingProxyType(
    {
        401: {
            "model": ErrorResponse,
            "description": "Missing, invalid, revoked, or expired API key.",
        },
        403: {
            "model": ErrorResponse,
            "description": "An active plan is required.",
        },
        429: {
            "model": ErrorResponse,
            "description": (
                "Rate limit, authentication limit, or monthly quota exceeded; "
                "honor `Retry-After`."
            ),
            "headers": {
                "Retry-After": {
                    "description": "Seconds to wait before retrying.",
                    "schema": {"type": "string"},
                }
            },
        },
    }
)
_JOB_ID_RE = re.compile(r"[0-9a-f]{32}")


#: Synthetic canvas shapes (height, width) warmed at startup: the small
#: landscape canvas, a canonical ID crop (856x540), a wide bottom-zone
#: MRZ strip (40% of a 1280x960 capture), and a tall full-page portrait
#: (A4 at ~150 dpi). OpenVINO compiles CPU graphs per input shape.
_WARMUP_SHAPES: tuple[tuple[int, int], ...] = (
    (160, 480),
    (540, 856),
    (384, 1280),
    (1754, 1240),
)


def _synthetic_ocr_canvas(height: int, width: int) -> np.ndarray:
    """Draw a white synthetic canvas with two black text lines."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    scale = max(1.0, min(height, width) / 250.0)
    thickness = max(2, round(scale * 2))
    for text, fraction in (("WARMUP 123", 0.35), ("SPECIMEN 456", 0.70)):
        cv2.putText(
            canvas,
            text,
            (16, max(20, round(height * fraction))),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def _warm_ocr_engine(
    ocr_reader: RapidOCRReader,
    shapes: tuple[tuple[int, int], ...] = ((160, 480),),
) -> None:
    """Run one synthetic text read per shape so compilation happens at startup.

    OpenVINO compiles its CPU graphs per input shape on the first
    inference, not at reader construction; without a warm-up the first
    OCR job pays that one-time cost for each shape it uses. Startup
    passes the small, canonical-crop, MRZ-strip, and full-page shapes.
    A failure on one shape is logged without its text, the remaining
    shapes still run, and the engine stays in place for normal
    per-request error reporting.
    """
    for height, width in shapes:
        try:
            ocr_reader.read(_synthetic_ocr_canvas(height, width))
        except BlitzIDError as e:
            _LOG.warning(
                "ocr warm-up failed for %dx%d: %s",
                height,
                width,
                type(e).__name__,
            )


def _build_engines(config: ApiConfig) -> Engines:
    """Start the engine singletons; unavailable engines degrade to None."""
    try:
        detector = FaceDetectorDNN(log_level=logging.WARNING, enable_cache=False)
    except BlitzIDError as e:
        _LOG.warning("face engine unavailable: %s", e)
        detector = None
    verifier = None
    attribute_reader = None
    antispoof_reader = None
    if detector is not None:
        try:
            verifier = FaceVerifier(detector=detector, log_level=logging.WARNING)
        except BlitzIDError as e:
            _LOG.warning("verification engine unavailable: %s", e)
        try:
            attribute_reader = FaceAttributeReader(
                detector=detector, log_level=logging.WARNING
            )
        except BlitzIDError as e:
            _LOG.warning("attribute engine unavailable: %s", e)
        try:
            antispoof_reader = AntiSpoofReader(
                detector=detector, log_level=logging.WARNING
            )
        except BlitzIDError as e:
            _LOG.warning("antispoof engine unavailable: %s", e)
    ocr_reader = None
    mrz_reader = None
    try:
        ocr_reader = RapidOCRReader(
            log_level=logging.WARNING,
            engine=config.ocr_engine,
            model_type=config.ocr_model_type,
            use_angle_classifier=config.ocr_use_angle_classifier,
            inference_precision=config.ocr_inference_precision,
            det_limit_side_len=config.ocr_det_limit_side_len,
            det_limit_type=config.ocr_det_limit_type,
            fallback_model_type=(
                None
                if config.ocr_fallback_model_type == "none"
                else cast(OCRModelType, config.ocr_fallback_model_type)
            ),
        )
        mrz_reader = MRZReader(reader=ocr_reader, log_level=logging.WARNING)
        _warm_ocr_engine(ocr_reader, _WARMUP_SHAPES)
    except BlitzIDError as e:
        _LOG.warning("ocr/mrz engines unavailable: %s", e)
    barcode_reader = None
    try:
        barcode_reader = BarcodeReader(log_level=logging.WARNING)
    except BlitzIDError as e:
        _LOG.warning("barcode engine unavailable: %s", e)
    structured_reader = None
    try:
        importlib.import_module("pydantic_ai")
        structured_reader = StructuredOCRReader(log_level=logging.WARNING)
    except (ImportError, BlitzIDError) as e:
        _LOG.warning("structured engine unavailable: %s", e)
    return Engines(
        detector=detector,
        ocr_reader=ocr_reader,
        mrz_reader=mrz_reader,
        barcode_reader=barcode_reader,
        verifier=verifier,
        structured_reader=structured_reader,
        attribute_reader=attribute_reader,
        antispoof_reader=antispoof_reader,
    )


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
            "Hosted API key (`Authorization: Bearer $BLITZID_API_KEY`). "
            "Self-hosted deployments need it only when a proxy enforces auth."
        ),
    }
    # The empty alternative documents self-hosted calls without a key.
    schema["security"] = [{"bearerAuth": []}, {}]
    schemas: dict[str, Any] = components.setdefault("schemas", {})
    schemas.update(UPLOAD_REQUEST_SCHEMAS)
    for path, name in _UPLOAD_BODY_REFS.items():
        operation = next(iter(schema["paths"][path].values()))
        operation["requestBody"] = {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {"$ref": f"#/components/schemas/{name}"}
                }
            },
        }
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


def create_app(
    store: RedisJobStore | None = None,
    engines: Engines | None = None,
    activity: ActivitySink | None = None,
    challenges: ChallengeStore | None = None,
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
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = ApiConfig.from_env()
        job_store = (
            store
            if store is not None
            else RedisJobStore.from_url(
                config.redis_url,
                config.ttl_seconds,
                config.max_queued,
                config.lease_seconds,
            )
        )
        app_engines = engines if engines is not None else _build_engines(config)
        app.state.config = config
        app.state.ingest_semaphore = BoundedSemaphore(config.max_ingest_concurrency)
        app.state.upload_parse_semaphore = asyncio.Semaphore(
            max(1, config.max_ingest_concurrency)
        )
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
    # Outermost user middleware: no-store/nosniff on ordinary responses.
    app.add_middleware(PrivacyHeadersMiddleware)

    async def _unhandled_error(_request: Request, _exc: Exception) -> Response:
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "Internal server error",
                }
            },
            headers=PRIVACY_HEADERS,
        )

    # ServerErrorMiddleware wraps user middleware, so unhandled 500s bypass
    # PrivacyHeadersMiddleware; this handler adds the same headers.
    app.add_exception_handler(Exception, _unhandled_error)
    app.state.revision = os.environ.get("BLITZID_BUILD_REVISION") or None
    _register_routes(app)
    return app


def _parse_types(values: list[str]) -> list[str]:
    """Parse the ``types`` form field: repeated and/or comma-separated."""
    flat = [value.strip() for entry in values for value in entry.split(",")]
    types = [value for value in flat if value]
    if not types:
        raise HTTPException(
            422,
            f"at least one analysis type is required: {', '.join(_ENGINE_CHECKS)}",
        )
    unknown = sorted(set(types) - _ENGINE_CHECKS.keys())
    if unknown:
        names = ", ".join(unknown)
        raise HTTPException(422, f"unknown analysis type(s): {names}")
    return list(dict.fromkeys(types))


def _parse_float_field(value: str | None, field: str) -> float | None:
    """Parse an optional numeric form field (None when omitted)."""
    if value is None:
        return None
    try:
        return float(value)
    except ValueError as e:
        raise HTTPException(
            422,
            [
                {
                    "type": "float_parsing",
                    "loc": ["body", field],
                    "msg": "Input should be a valid number",
                }
            ],
        ) from e


def _parse_bbox(value: str | None, field: str) -> tuple[int, int, int, int] | None:
    """Parse an optional ``x,y,w,h`` form field (None when omitted).

    Raises:
        HTTPException: ``422`` for a malformed or degenerate box.
    """
    if value is None or not value.strip():
        return None
    try:
        x, y, w, h = (int(part) for part in value.split(","))
    except ValueError as e:
        raise HTTPException(422, f"{field} must be 'x,y,w,h' integers") from e
    if w <= 0 or h <= 0:
        raise HTTPException(422, f"{field} width and height must be positive")
    return (x, y, w, h)


def _face_evidence(img: np.ndarray, selected: Face, faces: list[Face]) -> ComparedFace:
    """Build the /verify evidence for one compared face."""
    crop = crop_with_padding(img, selected.bbox, FACE_CROP_PADDING)
    return ComparedFace(
        bbox=list(selected.bbox),
        confidence=selected.confidence,
        crop_base64=encode_jpeg_b64(crop),
        alternatives=[
            FaceRef(bbox=list(face.bbox), confidence=face.confidence)
            for face in faces
            if face is not selected
        ],
    )


_ENGINE_CHECKS: Mapping[str, Callable[[Engines], bool]] = MappingProxyType(
    {
        "face": lambda engines: engines.detector is None,
        "attributes": lambda engines: engines.attribute_reader is None,
        "antispoof": lambda engines: engines.antispoof_reader is None,
        "ocr": lambda engines: engines.ocr_reader is None,
        "mrz": lambda engines: engines.mrz_reader is None,
        "barcode": lambda engines: engines.barcode_reader is None,
        "structured": lambda engines: (
            engines.structured_reader is None or engines.ocr_reader is None
        ),
        "consistency": lambda engines: (
            engines.structured_reader is None
            or engines.ocr_reader is None
            or (engines.mrz_reader is None and engines.barcode_reader is None)
        ),
        "forensics": lambda engines: False,
    }
)


def _engine_unavailable(request: Request, message: str) -> HTTPException:
    """Build the 400 for a missing engine, tagged for activity metrics.

    The status alone is ambiguous between invalid input and a missing
    engine; the tag keeps the two apart in the dashboard counts.
    """
    request.state.activity_code = "engine_unavailable"
    return HTTPException(400, message)


def _ensure_engines(types: list[str], engines: Engines, request: Request) -> None:
    """Reject analyses whose engine is unavailable (missing weights/zxing)."""
    unavailable = sorted(
        type_name for type_name in types if _ENGINE_CHECKS[type_name](engines)
    )
    if unavailable:
        raise _engine_unavailable(
            request,
            f"analysis engine(s) unavailable: {', '.join(unavailable)}; "
            "ocr/mrz need the RapidOCR engine, barcode the zxing-cpp engine, "
            "face/attributes/antispoof need the YuNet weights "
            "(attributes also FastFace, antispoof also MiniFASNet), "
            "structured needs the OCR engine plus BLITZID_LLM_* config, "
            "and consistency needs the OCR engine, BLITZID_LLM_* config, "
            "and the MRZ or barcode engine",
        )


def _submit_safely(
    store: RedisJobStore,
    job_id: str,
    image: bytes,
    types: list[str],
    org: str | None,
) -> None:
    """Submit a job, mapping store failures to 503 + Retry-After."""
    try:
        store.submit(job_id, image, types, org)
    except QueueFullError as e:
        raise HTTPException(503, str(e), headers={"Retry-After": "1"}) from e
    except redis.RedisError as e:
        _LOG.warning("job store unavailable: %s", type(e).__name__)
        raise HTTPException(
            503,
            "job store unavailable; retry shortly",
            headers={"Retry-After": "1"},
        ) from e


def _authenticated(resolver: Any, authorization: str | None) -> bool:
    """Whether a valid API key backs this request (quota- and rate-free).

    Reuses the full authentication path (cache, lookup, digest,
    revocation, entitlement) without charging quota, rate budget, or
    recording usage, so health details stay free for a valid key while
    the endpoint stays anonymous for load balancers.
    """
    if resolver is None:
        return False
    try:
        resolver.authenticate_and_enforce(
            authorization, charge_quota=False, charge_rate=False
        )
    except SaasError:
        return False
    return True


def _register_routes(app: FastAPI) -> None:
    """Register the /v1/analyze, /v1/jobs, /v1/crop, /v1/verify,
    /v1/liveness, and /v1/health routes."""

    @app.post(
        ANALYZE_ROUTE,
        openapi_extra={"security": [{"bearerAuth": []}]},
        status_code=202,
        response_model=JobCreated,
        tags=["Jobs"],
        summary="Submit an analysis job",
        description=(
            "Upload one image or PDF and request one or more analysis types. "
            "The job is queued; poll `status_url` until `status` is `done` or "
            "`failed`. A finished result is claim-once, so a second read "
            "returns `410`. With API-key auth the job binds to the key's "
            "organization and is readable only with a key from that "
            "organization.\n\n"
            "Analysis types: `face`, `attributes`, `antispoof`, `ocr`, `mrz`, "
            "`barcode`, `structured`, `consistency`, `forensics`."
        ),
        responses={
            **_AUTH_RESPONSES,
            400: {
                "description": (
                    "Rejected upload (undecodable or out of bounds) or an "
                    "unavailable analysis engine."
                )
            },
            413: {"description": "Upload exceeds the configured size cap."},
            422: {"description": "Missing, unknown, or malformed analysis type."},
            503: {
                "description": "Job queue full or job store unavailable.",
                "headers": {
                    "Retry-After": {
                        "description": "Seconds to wait before retrying.",
                        "schema": {"type": "string"},
                    }
                },
            },
        },
    )
    def submit_job(
        request: Request,
        org: Annotated[str | None, Depends(require_api_key)],
        form: Annotated[ParsedUploadForm, Depends(parse_upload_form)],
    ) -> JobCreated:
        """Submit an analysis job (async-only queue), bound to the
        authenticated organization."""
        image = form.require_file("image")
        analysis_types = _parse_types(form.field_list("types"))
        _ensure_engines(analysis_types, request.app.state.engines, request)
        max_bytes = request.app.state.config.max_upload_bytes
        with request.app.state.ingest_semaphore:
            data = image.data
            validate_analyze_upload(data, max_bytes)
        job_id = uuid.uuid4().hex
        _submit_safely(request.app.state.store, job_id, data, analysis_types, org)
        return JobCreated(
            job_id=job_id, status="queued", status_url=JOB_ROUTE.format(job_id=job_id)
        )

    @app.get(
        JOB_ROUTE,
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=None,
        tags=["Jobs"],
        summary="Get a job result",
        description=(
            "Returns `queued` or `running` while the job is pending. A "
            "finished job is claim-once: the first read returns its result "
            "with `status: done` (or `failed`), and later reads return `410`; "
            "unknown ids return `404`. With API-key auth, a job owned by "
            "another organization reads as `404` without claiming its result."
        ),
        responses={
            **_AUTH_RESPONSES,
            200: {
                "model": JobResponse,
                "description": "Pending status, the claimed result, or a failure.",
            },
            404: {
                "description": (
                    "Unknown job id, or a job owned by another organization."
                )
            },
            410: {"description": "Result already claimed or expired."},
        },
    )
    def get_job(
        job_id: Annotated[
            str, Path(description=f"Job id returned by `POST {ANALYZE_ROUTE}`.")
        ],
        request: Request,
        org: Annotated[str | None, Depends(require_api_key)],
    ) -> dict[str, Any]:
        """Poll a job; a done or failed result is claimed by the read."""
        if not _JOB_ID_RE.fullmatch(job_id):
            raise HTTPException(404, "unknown job id")
        try:
            snapshot = request.app.state.store.get(job_id, org)
        except redis.RedisError as e:
            _LOG.warning("job store unavailable: %s", type(e).__name__)
            raise HTTPException(
                503,
                "job store unavailable; retry shortly",
                headers={"Retry-After": "1"},
            ) from e
        return _job_response(snapshot)

    @app.post(
        CROP_ROUTE,
        dependencies=[Depends(require_api_key)],
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=CropResponse,
        tags=["Documents"],
        summary="Crop a document capture",
        description=(
            "Run capture QC and return the canonical perspective crop, the "
            "detected quad, and per-check verdicts."
        ),
        responses={
            **_AUTH_RESPONSES,
            400: {"description": "Undecodable or out-of-bounds image."},
            413: {"description": "Upload exceeds the configured size cap."},
            415: {"description": "PDF upload; this endpoint accepts images only."},
            422: {"description": "Unknown `side` value."},
            503: {"description": "Document crop fallback model unavailable."},
        },
    )
    def crop_document(
        request: Request,
        form: Annotated[ParsedUploadForm, Depends(parse_upload_form)],
    ) -> CropResponse:
        """QC a document upload and return the canonical perspective crop."""
        image = form.require_file("image")
        side = form.field("side")
        if side is None:
            side = "unknown"
        if side not in _SIDES:
            raise HTTPException(422, "side must be one of: front, back, unknown")
        max_bytes = request.app.state.config.max_upload_bytes
        try:
            with request.app.state.ingest_semaphore:
                img = validate_image_upload(image.data, max_bytes)
                crop, report = request.app.state.cropper.crop(img, side)
        except ModelError as exc:
            raise HTTPException(
                503,
                f"document crop fallback unavailable: {exc}; prefetch the "
                "model cache or set BLITZID_API_CROP_ALLOW_DOWNLOADS=1",
                headers={"Retry-After": "60"},
            ) from exc
        return CropResponse(
            quad=[list(point) for point in report.quad] if report.quad else None,
            crop_base64=encode_jpeg_b64(crop) if crop is not None else None,
            width=report.width,
            height=report.height,
            side=side,
            face_found=report.face_found,
            checks=dict(report.checks),
            verdict=report.verdict,
        )

    @app.post(
        VERIFY_ROUTE,
        dependencies=[Depends(require_api_key)],
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=VerifyResponse,
        tags=["Faces"],
        summary="Compare two faces",
        description=(
            "Detect one face in each image and compare them 1:1. Optionally "
            "pin a face with `x,y,w,h` and override the decision threshold."
        ),
        responses={
            **_AUTH_RESPONSES,
            400: {"description": "Face verification engine unavailable."},
            413: {"description": "An upload exceeds the configured size cap."},
            415: {"description": "PDF upload; this endpoint accepts images only."},
            422: {
                "description": (
                    "Invalid threshold or bbox, or no usable face in an image."
                )
            },
        },
    )
    def verify_faces(
        request: Request,
        form: Annotated[ParsedUploadForm, Depends(parse_upload_form)],
    ) -> VerifyResponse:
        """Compare one face from each image (synchronous)."""
        image1 = form.require_file("image1")
        image2 = form.require_file("image2")
        threshold = _parse_float_field(form.field("threshold"), "threshold")
        engines: Engines = request.app.state.engines
        if engines.verifier is None or engines.detector is None:
            raise _engine_unavailable(
                request,
                "face verification engine unavailable (YuNet detector and "
                "SFace weights are required)",
            )
        if threshold is not None and not -1.0 <= threshold <= 1.0:
            raise HTTPException(422, "threshold must be between -1.0 and 1.0")
        pinned1 = _parse_bbox(form.field("face1_bbox"), "face1_bbox")
        pinned2 = _parse_bbox(form.field("face2_bbox"), "face2_bbox")
        config: ApiConfig = request.app.state.config
        with request.app.state.ingest_semaphore:
            img1 = validate_image_upload(image1.data, config.max_upload_bytes)
            img2 = validate_image_upload(image2.data, config.max_upload_bytes)
            with engines.detector_lock:
                faces1 = engines.detector.detect_face_landmarks(img1)
                faces2 = engines.detector.detect_face_landmarks(img2)
            try:
                selected1 = pick_face(faces1, pinned1, label="image1")
                selected2 = pick_face(faces2, pinned2, label="image2")
                with engines.verifier_lock:
                    result = engines.verifier.verify_faces(
                        img1, selected1, img2, selected2
                    )
            except FaceVerificationError as e:
                raise HTTPException(422, str(e)) from e
        if threshold is not None:
            result = replace(
                result, threshold=threshold, verified=result.similarity >= threshold
            )
        return VerifyResponse(
            verified=result.verified,
            similarity=result.similarity,
            threshold=result.threshold,
            face1=_face_evidence(img1, selected1, faces1),
            face2=_face_evidence(img2, selected2, faces2),
            processing_time_ms=round(result.processing_time * 1000, 1),
            backend=result.backend,
        )

    @app.post(
        LIVENESS_CHALLENGE_ROUTE,
        dependencies=[Depends(require_api_key)],
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=ChallengeResponse,
        tags=["Liveness"],
        summary="Issue a liveness challenge",
        description=(
            "Issue a one-use, short-lived random action for the client to "
            "perform while capturing the three frames."
        ),
        responses={
            **_AUTH_RESPONSES,
            503: {
                "description": (
                    "Challenge store unavailable (retry after `Retry-After`)."
                ),
                "headers": {
                    "Retry-After": {
                        "description": "Seconds to wait before retrying.",
                        "schema": {"type": "string"},
                    }
                },
            },
        },
    )
    def issue_liveness_challenge(request: Request) -> ChallengeResponse:
        """Issue one random liveness action (one-use, short-lived)."""
        try:
            challenge_id, action = request.app.state.challenges.issue()
        except redis.RedisError as e:
            raise HTTPException(
                503,
                "challenge store unavailable",
                headers={"Retry-After": "1"},
            ) from e
        return ChallengeResponse(
            challenge_id=challenge_id, action=action, expires_in=_CHALLENGE_TTL
        )

    @app.post(
        LIVENESS_SESSION_ROUTE,
        dependencies=[Depends(require_api_key)],
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=LivenessResponse,
        tags=["Liveness"],
        summary="Check a liveness session",
        description=(
            "Consume the challenge and verify the requested action across "
            "three frames. Challenges are one-use: an unknown, expired, or "
            "replayed id returns `410`."
        ),
        responses={
            **_AUTH_RESPONSES,
            400: {"description": "Face engine unavailable."},
            410: {"description": "Challenge unknown, expired, or already used."},
            413: {"description": "A frame exceeds the configured size cap."},
            415: {"description": "PDF upload; this endpoint accepts images only."},
            422: {"description": "No usable face in a frame."},
            503: {
                "description": (
                    "Challenge store unavailable (retry after `Retry-After`)."
                ),
                "headers": {
                    "Retry-After": {
                        "description": "Seconds to wait before retrying.",
                        "schema": {"type": "string"},
                    }
                },
            },
        },
    )
    def check_liveness(
        request: Request,
        form: Annotated[ParsedUploadForm, Depends(parse_upload_form)],
    ) -> LivenessResponse:
        """Verify one random action across three capture frames."""
        challenge_id = form.require_field("challenge_id")
        frame_parts = [
            form.require_file(name) for name in ("frame1", "frame2", "frame3")
        ]
        engines: Engines = request.app.state.engines
        if engines.detector is None:
            raise _engine_unavailable(
                request, "liveness requires the YuNet detector (face engine)"
            )
        try:
            action = request.app.state.challenges.consume(challenge_id)
        except redis.RedisError as e:
            raise HTTPException(
                503,
                "challenge store unavailable",
                headers={"Retry-After": "1"},
            ) from e
        if action is None:
            raise HTTPException(410, "challenge unknown, expired, or already used")
        config: ApiConfig = request.app.state.config
        start = time.perf_counter()
        with request.app.state.ingest_semaphore:
            frames = [
                validate_image_upload(part.data, config.max_upload_bytes)
                for part in frame_parts
            ]
            with engines.detector_lock:
                found = [
                    engines.detector.detect_face_landmarks(frame) for frame in frames
                ]
            try:
                picked = [
                    pick_face(faces, None, label=f"frame {index + 1}")
                    for index, faces in enumerate(found)
                ]
            except FaceVerificationError as e:
                raise HTTPException(422, str(e)) from e
            try:
                evidence = verify_action(action, picked)
            except BlitzIDError as e:
                raise HTTPException(422, str(e)) from e
        return LivenessResponse(
            live=evidence.verified,
            action=action,
            nose_shift=evidence.nose_shift,
            mouth_ratio_change=evidence.mouth_ratio_change,
            size_ratio=evidence.size_ratio,
            processing_time_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    @app.get(
        HEALTH_ROUTE,
        response_model=HealthResponse,
        tags=["Health"],
        summary="Service health",
        description=(
            "Report engine, Redis, and job availability for orchestration. "
            "Returns ``503`` when the job store is unreachable (the service "
            "cannot accept or process jobs, so the container is unhealthy), "
            "or when an engine listed in ``BLITZID_API_HEALTH_REQUIRE_ENGINES`` "
            "is unavailable. Otherwise a missing engine stays ``200`` with its "
            "``models`` flag false — submitting that analysis yields a precise "
            "``400``.\n\n"
            "With hosted key auth enabled, anonymous callers receive only "
            "`status` and `version` — engine flags, job counts, revision, and "
            "backend readiness are visible to a valid API key only (quota- "
            "and rate-free) or when auth is disabled (self-hosted)."
        ),
        responses={
            503: {
                "model": HealthResponse,
                "description": (
                    "Job store unreachable; the service cannot accept or process jobs."
                ),
            }
        },
    )
    def health(
        request: Request,
        response: Response,
        authorization: Annotated[str | None, Header()] = None,
    ) -> HealthResponse:
        """Report engine, Redis, and job availability for orchestration.

        With auth required, the detailed body is gated on a valid key;
        anonymous callers (load balancers) get ``status`` and ``version``
        only, and the status code still carries the health verdict.
        """
        store: RedisJobStore = request.app.state.store
        engines: Engines = request.app.state.engines
        config: ApiConfig = request.app.state.config
        redis_ok = store.ping()
        auth_ok: bool | None = None
        detailed = True
        if config.auth_required:
            resolver = request.app.state.api_auth
            auth_ok = bool(resolver is not None and resolver.ready())
            detailed = _authenticated(resolver, authorization)
        models = {
            "face": engines.detector is not None,
            "verify": engines.verifier is not None,
            "attributes": engines.attribute_reader is not None,
            "antispoof": engines.antispoof_reader is not None,
            "ocr": engines.ocr_reader is not None,
            "mrz": engines.mrz_reader is not None,
            "barcode": engines.barcode_reader is not None,
            "structured": engines.structured_reader is not None,
        }
        required_models_ok = config.health_require_engines <= {
            name for name, available in models.items() if available
        }
        healthy = redis_ok and auth_ok is not False and required_models_ok
        if not healthy:
            response.status_code = 503
        status = "ok" if healthy else "degraded"
        if not detailed:
            return HealthResponse(status=status, version=request.app.version)
        return HealthResponse(
            status=status,
            version=request.app.version,
            revision=request.app.state.revision,
            models=models,
            redis=redis_ok,
            jobs=store.counts(),
            auth=auth_ok,
        )


def _job_response(snapshot: JobSnapshot) -> dict[str, Any]:
    """Map a JobSnapshot to the /jobs response, honoring claim-once."""
    if snapshot.status in ("queued", "running"):
        return {"status": snapshot.status}
    if snapshot.status == "done":
        result = snapshot.result or {}
        if result.get("state") == "failed":
            return {"status": "failed", "error": result.get("error", "")}
        return {"status": "done", **{k: v for k, v in result.items() if k != "state"}}
    if snapshot.status == "gone":
        raise HTTPException(410, "job result is gone (already claimed or expired)")
    raise HTTPException(404, "unknown job id")


app = create_app()
