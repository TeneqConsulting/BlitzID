"""FastAPI route handlers for jobs, documents, faces, liveness, and health."""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Annotated, Any

import redis
from fastapi import (
    Depends,
    FastAPI,
    Path,
    Request,
    Response,
)

from blitzid.api._analyze import Engines
from blitzid.api._auth import (
    require_api_key,
)
from blitzid.api._config import ApiConfig
from blitzid.api._errors import api_error
from blitzid.api._jobs import JobSnapshot, RedisJobStore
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
    AuthStatus,
    ChallengeResponse,
    CropResponse,
    CropResult,
    HealthResponse,
    HealthStatus,
    JobCreated,
    JobResponse,
    LivenessCheck,
    LivenessFrameEvidence,
    LivenessResponse,
    VerifyFaces,
    VerifyResponse,
)
from blitzid.api._upload import (
    encode_jpeg_b64,
    encoded_jpeg_dims,
    validate_analyze_upload,
    validate_image_upload,
)
from blitzid.exceptions import BlitzIDError, FaceVerificationError, ModelError
from blitzid.face._motion import MOTION_METRICS, MOTION_THRESHOLDS, verify_action
from blitzid.face.verifier import pick_face

from .support import (
    _AUTH_RESPONSES,
    _ENGINE_CHECKS,
    _authenticated,
    _crop_checks,
    _engine_unavailable,
    _ensure_engines,
    _face_evidence,
    _parse_bbox,
    _parse_bool_field,
    _parse_float_field,
    _parse_types,
    _submit_safely,
)

_LOG = logging.getLogger(__name__)

_SIDES = frozenset({"front", "back", "unknown"})

_JOB_ID_RE = re.compile(r"[0-9a-f]{32}")
_POLL_AFTER_MS = 250


def _register_routes(app: FastAPI) -> None:
    """Register the /v1/analyze, /v1/jobs, /v1/crop, /v1/verify,
    /v1/liveness, and /v1/health routes."""

    @app.post(
        ANALYZE_ROUTE,
        openapi_extra={"security": [{"bearerAuth": []}]},
        status_code=202,
        response_model=JobCreated,
        tags=["Analysis"],
        summary="Start an analysis job",
        description=(
            "Send one photo or PDF and choose one or more analysis types:\n"
            "- `face`: find faces and landmarks.\n"
            "- `attributes`: estimate age band and sex for each face.\n"
            "- `antispoof`: check whether a face is a live person, not a photo "
            "shown to the camera.\n"
            "- `ocr`: read printed text.\n"
            "- `mrz`: parse the machine-readable zone on a passport or ID card.\n"
            "- `barcode`: parse the PDF417 barcode on a North American "
            "driver's license.\n"
            "- `structured`: extract named fields with an LLM.\n"
            "- `consistency`: cross-check printed fields, code strip, barcode, "
            "and portrait.\n"
            "- `forensics`: advisory clues of editing (not proof).\n\n"
            "Returns `202` with `job_id` and `status_path`. Poll that path "
            "(`GET /v1/jobs/{job_id}`) until `status` is `done` or `failed`, "
            "waiting at least `poll_after_ms` between polls. Polls do not "
            "consume quota or the per-minute rate limit.\n\n"
            "When done, the response contains one named block per requested "
            'type. A block is either a result (`status: "ok"`) or an error '
            '(`status: "error"` with `code` and `message`). A failed block '
            "does not discard the other blocks. PDF uploads return one entry "
            "per page under `pages`; image uploads return blocks at the top "
            "level.\n\n"
            "A finished result stays readable for 60 seconds after the first "
            "read, then returns `410`."
        ),
        responses={
            **_AUTH_RESPONSES,
            202: {
                "description": (
                    "Job accepted. Poll `status_path` until `status` is `done` "
                    "or `failed`."
                )
            },
            400: {
                "description": (
                    "The upload could not be read, is out of bounds, or an "
                    "analysis engine is unavailable."
                )
            },
            413: {"description": "Upload is larger than the configured limit."},
            422: {"description": "A required field is missing or invalid."},
            503: {
                "description": (
                    "The job queue is full or the job service is unavailable."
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
    def submit_job(
        request: Request,
        response: Response,
        org: Annotated[str | None, Depends(require_api_key)],
        form: Annotated[ParsedUploadForm, Depends(parse_upload_form)],
    ) -> JobCreated:
        """Start an analysis job for the authenticated organization."""
        image = form.require_file("image")
        analysis_types = _parse_types(form.field_list("types"))
        include_crops = _parse_bool_field(
            form.field("include_crops"), "include_crops", default=True
        )
        include_raw_text = _parse_bool_field(
            form.field("include_raw_text"), "include_raw_text", default=False
        )
        _ensure_engines(analysis_types, request.app.state.engines, request)
        max_bytes = request.app.state.config.max_upload_bytes
        with request.app.state.ingest_semaphore:
            data = image.data
            validate_analyze_upload(data, max_bytes)
        job_id = uuid.uuid4().hex
        _submit_safely(
            request.app.state.store,
            job_id,
            data,
            analysis_types,
            org,
            include_crops=include_crops,
            include_raw_text=include_raw_text,
        )
        response.headers["Location"] = str(request.url_for("get_job", job_id=job_id))
        return JobCreated(
            job_id=job_id,
            status_path=JOB_ROUTE.format(job_id=job_id),
            expires_in=request.app.state.config.ttl_seconds,
            poll_after_ms=_POLL_AFTER_MS,
        )

    @app.get(
        JOB_ROUTE,
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=JobResponse,
        response_model_exclude_unset=True,
        tags=["Analysis"],
        summary="Get a job result",
        description=(
            "Check a job started by `POST /v1/analyze`.\n\n"
            '- `status: "queued"` or `"running"`: no result yet; poll '
            "again after `poll_after_ms`.\n"
            '- `status: "done"`: one named block per requested analysis '
            'type. A block has `status: "ok"` and its data, or `status: '
            '"error"` with `code` and `message`. PDF uploads put blocks '
            "under `pages`; image uploads put them at the top level.\n"
            '- `status: "failed"`: a job-level `error`; partial PDF pages '
            "may still be returned with `failed_page`.\n\n"
            "A finished result stays readable for 60 seconds after the first "
            "read. Retrying in that window returns the same result; after it "
            "expires, this endpoint returns `410`. Unknown job ids return "
            "`404`. With API-key authentication, jobs from another "
            "organization also return `404` without consuming the result. "
            "Polls do not consume quota or the per-minute rate limit."
        ),
        responses={
            **_AUTH_RESPONSES,
            200: {
                "model": JobResponse,
                "description": ("Job status, or the finished result, or a failure."),
            },
            404: {
                "description": (
                    "Unknown job id, or a job owned by another organization."
                )
            },
            410: {"description": "The result expired after its 60-second read window."},
            503: {
                "description": "The job service is unavailable.",
                "headers": {
                    "Retry-After": {
                        "description": "Seconds to wait before retrying.",
                        "schema": {"type": "string"},
                    }
                },
            },
        },
    )
    def get_job(
        job_id: Annotated[
            str, Path(description=f"Job id returned by `POST {ANALYZE_ROUTE}`.")
        ],
        request: Request,
        org: Annotated[str | None, Depends(require_api_key)],
    ) -> dict[str, Any]:
        """Return a job's status or its finished result."""
        if not _JOB_ID_RE.fullmatch(job_id):
            raise api_error(404, "not_found", "unknown job id")
        try:
            snapshot = request.app.state.store.get(job_id, org)
        except redis.RedisError as e:
            _LOG.warning("job store unavailable: %s", type(e).__name__)
            raise api_error(
                503,
                "store_unavailable",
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
        summary="Crop a document photo",
        description=(
            "Find a document in a photo, correct its perspective, and return an "
            "upright JPEG crop with quality checks (resolution, sharpness, "
            "brightness, aspect ratio, and face presence). Returns the four "
            "document corners, the crop, and the reason for each warning or "
            "failure so the caller can ask for a better photo when needed."
        ),
        responses={
            **_AUTH_RESPONSES,
            200: {"description": "Document cropped and checked."},
            400: {
                "description": (
                    "The photo could not be read or the request is malformed."
                )
            },
            413: {"description": "The upload is larger than the configured limit."},
            415: {"description": "A PDF was sent; this endpoint accepts photos only."},
            422: {"description": "Unknown `side` or invalid boolean option."},
            503: {
                "description": (
                    "The document cropper or authentication service is unavailable."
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
    def crop_document(
        request: Request,
        form: Annotated[ParsedUploadForm, Depends(parse_upload_form)],
    ) -> CropResponse:
        """Straighten a document photo and return its quality checks."""
        start = time.perf_counter()
        image = form.require_file("image")
        side = form.field("side")
        if side is None:
            side = "unknown"
        if side not in _SIDES:
            raise api_error(
                422,
                "validation_error",
                "side must be one of: front, back, unknown",
                details={"field": "side"},
            )
        include_crop = _parse_bool_field(
            form.field("include_crop"), "include_crop", default=True
        )
        max_bytes = request.app.state.config.max_upload_bytes
        try:
            with request.app.state.ingest_semaphore:
                img = validate_image_upload(image.data, max_bytes)
                crop, report = request.app.state.cropper.crop(img, side)
        except ModelError as exc:
            _LOG.warning("document crop fallback unavailable: %s", type(exc).__name__)
            raise api_error(
                503,
                "crop_unavailable",
                "document crop engine unavailable; retry shortly",
                headers={"Retry-After": "60"},
            ) from exc
        crop_body: CropResult | None = None
        if crop is not None and include_crop:
            width, height = encoded_jpeg_dims(report.width, report.height)
            crop_body = CropResult(
                width=width,
                height=height,
                mime="image/jpeg",
                base64=encode_jpeg_b64(crop),
            )
        return CropResponse(
            quad=[list(point) for point in report.quad] if report.quad else None,
            crop=crop_body,
            checks=_crop_checks(report),
            verdict=report.verdict,
            processing_time_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    @app.post(
        VERIFY_ROUTE,
        dependencies=[Depends(require_api_key)],
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=VerifyResponse,
        response_model_exclude_none=True,
        tags=["Face comparison"],
        summary="Compare two faces",
        description=(
            "Check whether the main face in each photo is the same person. "
            "Returns a yes/no decision (`verified`), the similarity score, the "
            "threshold used, and the face locations and crops used for the "
            "comparison. You can choose a specific face with `x,y,w,h` pixels "
            "or set your own threshold."
        ),
        responses={
            **_AUTH_RESPONSES,
            200: {"description": "Comparison finished."},
            400: {
                "description": (
                    "A photo could not be read or the face engine is unavailable."
                )
            },
            413: {"description": "An upload is larger than the configured limit."},
            415: {"description": "A PDF was sent; this endpoint accepts photos only."},
            422: {
                "description": (
                    "Invalid threshold or face box, or no usable face in a photo."
                )
            },
            503: {
                "description": (
                    "The face engine or authentication service is unavailable."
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
    def verify_faces(
        request: Request,
        form: Annotated[ParsedUploadForm, Depends(parse_upload_form)],
    ) -> VerifyResponse:
        """Compare the main face in two photos."""
        start = time.perf_counter()
        image1 = form.require_file("image1")
        image2 = form.require_file("image2")
        include_crops = _parse_bool_field(
            form.field("include_crops"), "include_crops", default=True
        )
        threshold = _parse_float_field(form.field("threshold"), "threshold")
        engines: Engines = request.app.state.engines
        if engines.verifier is None or engines.detector is None:
            raise _engine_unavailable(
                request,
                "face verification engine unavailable: "
                "YuNet weights and SFace recognizer are required",
                ["verify"],
            )
        if threshold is not None and not -1.0 <= threshold <= 1.0:
            raise api_error(
                422,
                "validation_error",
                "threshold must be between -1.0 and 1.0",
                details={"field": "threshold"},
            )
        pinned1 = _parse_bbox(form.field("face1_bbox"), "face1_bbox")
        pinned2 = _parse_bbox(form.field("face2_bbox"), "face2_bbox")
        config: ApiConfig = request.app.state.config
        try:
            with request.app.state.ingest_semaphore:
                img1 = validate_image_upload(image1.data, config.max_upload_bytes)
                img2 = validate_image_upload(image2.data, config.max_upload_bytes)
                with engines.detector_lock:
                    faces1 = engines.detector.detect_face_landmarks(img1)
                    faces2 = engines.detector.detect_face_landmarks(img2)
                try:
                    selected1 = pick_face(faces1, pinned1, label="image1")
                    selected2 = pick_face(faces2, pinned2, label="image2")
                except FaceVerificationError as e:
                    raise api_error(422, "no_face", str(e)) from e
                try:
                    with engines.verifier_lock:
                        result = engines.verifier.verify_faces(
                            img1, selected1, img2, selected2
                        )
                except FaceVerificationError as e:
                    raise api_error(422, "face_verification_error", str(e)) from e
        except ModelError as e:
            _LOG.warning("face model failed: %s", type(e).__name__)
            raise api_error(
                503,
                "model_error",
                "face model failed; retry shortly",
                headers={"Retry-After": "1"},
            ) from e
        similarity = round(result.similarity, 4)
        applied_threshold = result.threshold if threshold is None else threshold
        verified = similarity >= applied_threshold
        margin = round(similarity - applied_threshold, 4)
        if margin == 0:
            margin = 0.0
        return VerifyResponse(
            verified=verified,
            similarity=similarity,
            threshold=applied_threshold,
            margin=margin,
            faces=VerifyFaces(
                image1=_face_evidence(
                    img1, selected1, faces1, include_crop=include_crops
                ),
                image2=_face_evidence(
                    img2, selected2, faces2, include_crop=include_crops
                ),
            ),
            processing_time_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    @app.post(
        LIVENESS_CHALLENGE_ROUTE,
        dependencies=[Depends(require_api_key)],
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=ChallengeResponse,
        tags=["Liveness"],
        summary="Start liveness challenge",
        description=(
            "Ask the person to perform a random action: turn their head, "
            "smile, or move closer. Returns a one-use `challenge_id`, the "
            "action, and how long the challenge stays valid. Send the id and "
            "three frames to `POST /v1/liveness/session` to check the result."
        ),
        responses={
            **_AUTH_RESPONSES,
            200: {
                "description": (
                    "Challenge created. Send it with three frames to "
                    "`/v1/liveness/session`."
                )
            },
            503: {
                "description": (
                    "The challenge or authentication service is unavailable; wait "
                    "for `Retry-After` before retrying."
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
        """Return a one-use random action for a liveness check."""
        try:
            challenge_id, action = request.app.state.challenges.issue()
        except redis.RedisError as e:
            raise api_error(
                503,
                "store_unavailable",
                "challenge store unavailable",
                headers={"Retry-After": "1"},
            ) from e
        return ChallengeResponse(
            challenge_id=challenge_id,
            action=action,
            expires_in_seconds=int(request.app.state.challenges.ttl_seconds),
        )

    @app.post(
        LIVENESS_SESSION_ROUTE,
        dependencies=[Depends(require_api_key)],
        openapi_extra={"security": [{"bearerAuth": []}]},
        response_model=LivenessResponse,
        tags=["Liveness"],
        summary="Verify liveness frames",
        description=(
            "Check that the person performed the requested action, using the "
            "first and last of three frames. The middle frame is checked for a "
            "usable face and size only. Returns `live: true` when the action "
            "passed and the measurement used to decide it. The challenge is "
            "one-use; an unknown, expired, or already-used id returns `410`. "
            "Upload and no-face errors are checked before the challenge is "
            "used, so they do not invalidate it."
        ),
        responses={
            **_AUTH_RESPONSES,
            200: {"description": "Liveness check finished."},
            400: {
                "description": (
                    "The face engine is unavailable or the request is malformed."
                )
            },
            410: {"description": "The challenge is unknown, expired, or already used."},
            413: {"description": "A frame is larger than the configured limit."},
            415: {"description": "A PDF was sent; this endpoint accepts photos only."},
            422: {"description": "No usable face was found in a frame."},
            503: {
                "description": (
                    "The challenge service, face engine, or authentication "
                    "service is unavailable; wait for `Retry-After` before "
                    "retrying."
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
        """Check the requested action across three frames."""
        start = time.perf_counter()
        challenge_id = form.require_field("challenge_id")
        frame_parts = [
            form.require_file(name) for name in ("frame1", "frame2", "frame3")
        ]
        engines: Engines = request.app.state.engines
        if engines.detector is None:
            raise _engine_unavailable(
                request, "liveness requires the YuNet detector (face engine)"
            )
        config: ApiConfig = request.app.state.config
        with request.app.state.ingest_semaphore:
            frames = [
                validate_image_upload(part.data, config.max_upload_bytes)
                for part in frame_parts
            ]
            try:
                with engines.detector_lock:
                    found = [
                        engines.detector.detect_face_landmarks(frame)
                        for frame in frames
                    ]
            except ModelError as e:
                _LOG.warning("liveness detector failed: %s", type(e).__name__)
                raise api_error(
                    503,
                    "model_error",
                    "face model failed; retry shortly",
                    headers={"Retry-After": "1"},
                ) from e
            try:
                picked = [
                    pick_face(faces, None, label=f"frame {index + 1}")
                    for index, faces in enumerate(found)
                ]
            except FaceVerificationError as e:
                raise api_error(422, "no_face", str(e)) from e
            try:
                verify_action("turn_head", picked)
            except BlitzIDError as e:
                raise api_error(422, "liveness_check_failed", str(e)) from e
        try:
            action = request.app.state.challenges.consume(challenge_id)
        except redis.RedisError as e:
            raise api_error(
                503,
                "store_unavailable",
                "challenge store unavailable",
                headers={"Retry-After": "1"},
            ) from e
        if action is None:
            raise api_error(
                410, "challenge_expired", "challenge unknown, expired, or already used"
            )
        try:
            evidence = verify_action(action, picked)
        except BlitzIDError as e:
            raise api_error(422, "liveness_check_failed", str(e)) from e
        metric = MOTION_METRICS[action]
        threshold = MOTION_THRESHOLDS[action]
        value = getattr(evidence, metric)
        reason = (
            None
            if evidence.verified
            else f"{metric} {value} is below threshold {threshold}"
        )
        return LivenessResponse(
            live=evidence.verified,
            action=action,
            check=LivenessCheck(
                metric=metric,
                value=value,
                threshold=threshold,
                passed=evidence.verified,
            ),
            reason=reason,
            signed_nose_shift=evidence.signed_nose_shift,
            frames=[
                LivenessFrameEvidence(
                    frame=index + 1,
                    bbox=list(face.bbox),
                    confidence=face.confidence,
                )
                for index, face in enumerate(picked)
            ],
            processing_time_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    @app.get(
        HEALTH_ROUTE,
        response_model=HealthResponse,
        response_model_exclude_unset=True,
        tags=["Health"],
        summary="Check service health",
        description=(
            "Check whether the service can accept and process jobs. Returns "
            "`ok` with HTTP `200`, or `degraded` with HTTP `503` when Redis "
            "(the job store) is unreachable, hosted auth is not ready, or an "
            "engine required by `BLITZID_API_HEALTH_REQUIRE_ENGINES` is "
            "missing. A missing optional engine still returns `200` with its "
            "entry false in `models`; submitting that analysis type then "
            "returns `400` with code `engine_unavailable`.\n\n"
            "When hosted key auth is enabled, callers without a valid key "
            "receive only `status` and `version`. A valid key, or a "
            "self-hosted installation, also receives `models`, `redis`, "
            "`jobs`, `auth`, and `revision`."
        ),
        responses={
            200: {"description": "Service is ready."},
            503: {
                "model": HealthResponse,
                "description": (
                    "The job service is unreachable, hosted auth is not ready, or "
                    "a required engine is missing."
                ),
            },
        },
    )
    def health(
        request: Request,
        response: Response,
    ) -> HealthResponse:
        """Report whether the service and its engines are ready.

        With auth required, the detailed body is returned only for a valid
        key; anonymous callers get ``status`` and ``version`` only, and the
        status code still carries the health result.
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
            detailed = _authenticated(resolver, request.headers.get("authorization"))
        models = {
            name: not unavailable(engines)
            for name, unavailable in _ENGINE_CHECKS.items()
        }
        models["verify"] = engines.verifier is not None and engines.detector is not None
        models["crop"] = request.app.state.cropper.deep_available
        required_models_ok = config.health_require_engines <= {
            name for name, available in models.items() if available
        }
        healthy = redis_ok and auth_ok is not False and required_models_ok
        if not healthy:
            response.status_code = 503
        status: HealthStatus = "ok" if healthy else "degraded"
        if not detailed:
            return HealthResponse(status=status, version=request.app.version)
        auth_status: AuthStatus = (
            ("ready" if auth_ok else "unavailable")
            if config.auth_required
            else "disabled"
        )
        jobs = None
        if redis_ok:
            jobs = store.counts()
            if jobs is None:
                redis_ok = False
                healthy = False
                response.status_code = 503
                status = "degraded"
        return HealthResponse(
            status=status,
            version=request.app.version,
            revision=request.app.state.revision,
            models=models,
            redis=redis_ok,
            jobs=jobs,
            auth=auth_status,
        )


def _job_response(snapshot: JobSnapshot) -> dict[str, Any]:
    """Map a JobSnapshot to the /jobs response."""
    if snapshot.status in ("queued", "running"):
        return {"status": snapshot.status}
    if snapshot.status == "done":
        if snapshot.result is None:
            raise api_error(500, "internal_error", "finished job has no result")
        result = snapshot.result
        base = {k: v for k, v in result.items() if k != "state"}
        if result.get("state") == "failed":
            error = {
                "code": result.get("error_code", "analysis_failed"),
                "message": result.get("error", "analysis failed"),
            }
            base.pop("error", None)
            base.pop("error_code", None)
            return {"status": "failed", "error": error, **base}
        return {"status": "done", **base}
    if snapshot.status == "gone":
        raise api_error(
            410,
            "result_expired",
            "job result is gone (expired after its read grace window)",
        )
    raise api_error(404, "not_found", "unknown job id")
