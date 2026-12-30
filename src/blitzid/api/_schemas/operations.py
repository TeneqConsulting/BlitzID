"""Pydantic response models for the synchronous API endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CheckStatus = Literal["pass", "warn", "fail", "n/a"]
CropVerdict = Literal["pass", "warn", "reject"]
LivenessAction = Literal["turn_head", "smile", "move_closer"]
HealthStatus = Literal["ok", "degraded"]
AuthStatus = Literal["ready", "unavailable", "disabled"]


class CropCheck(BaseModel):
    """One quality check on the photo, with its measured value and limit."""

    status: CheckStatus = Field(
        description="`pass`, `warn`, `fail`, or `n/a` when the check does not apply."
    )
    value: float | None = Field(
        default=None, description="Measured value, when the check is numeric."
    )
    threshold: float | None = Field(
        default=None, description="Limit used to pass the check, when numeric."
    )
    found: bool | None = Field(
        default=None, description="Whether a face was found, for `face_present`."
    )
    reason: str | None = Field(
        default=None,
        description="What to fix when `status` is `warn` or `fail`; null otherwise.",
    )


class CropResult(BaseModel):
    """Upright JPEG crop of the document and its exact dimensions."""

    width: int = Field(description="Width of the returned JPEG in pixels.")
    height: int = Field(description="Height of the returned JPEG in pixels.")
    mime: Literal["image/jpeg"] = Field(description="Format of the returned crop.")
    base64: str = Field(description="Base64-encoded JPEG image.")


class CropResponse(BaseModel):
    """Result of straightening and checking a document photo."""

    quad: list[list[int]] | None = Field(
        description=(
            "The four document corners in the original photo, as `[x, y]` "
            "pixels; null when no document was found."
        )
    )
    crop: CropResult | None = Field(
        description=(
            "The straightened JPEG document image; null when no document was "
            "found or `include_crop` is false."
        ),
        default=None,
    )
    checks: dict[str, CropCheck] = Field(
        description=(
            "Quality checks keyed by name: `document_found`, `aspect_ratio`, "
            "`resolution`, `sharpness`, `brightness`, and `face_present`."
        )
    )
    verdict: CropVerdict = Field(
        description=(
            "Overall result: `pass` to accept, `warn` to review, or `reject` "
            "to ask for a new photo."
        )
    )
    processing_time_ms: float = Field(
        description="Time spent on this request, in milliseconds."
    )


class FaceRef(BaseModel):
    """Another face found in the photo that was not compared."""

    index: int = Field(description="Face number, counting from 0 in detection order.")
    bbox: list[int] = Field(
        description="Face box as `[x, y, width, height]` in original-photo pixels."
    )
    confidence: float = Field(
        description="How confident the face detector is, from 0 to 1."
    )
    crop_base64: str | None = Field(
        default=None, description="Base64 JPEG face crop, when requested."
    )


class ComparedFace(BaseModel):
    """The face used from this photo in a `/verify` comparison."""

    index: int = Field(description="Face number, counting from 0 in detection order.")
    bbox: list[int] = Field(
        description="Face box as `[x, y, width, height]` in original-photo pixels."
    )
    confidence: float = Field(
        description="How confident the face detector is, from 0 to 1."
    )
    crop_base64: str | None = Field(
        default=None, description="Base64 JPEG face crop, when requested."
    )
    alternatives: list[FaceRef] = Field(
        description="Other faces found in the photo that were not used."
    )


class ChallengeResponse(BaseModel):
    """Action the person must perform and the id needed to check it."""

    challenge_id: str = Field(description="One-use id to send with the three frames.")
    action: LivenessAction = Field(
        description="Action to perform: `turn_head`, `smile`, or `move_closer`."
    )
    expires_in_seconds: int = Field(description="Seconds before the challenge expires.")


class LivenessCheck(BaseModel):
    """The measurement that decided the liveness result."""

    metric: Literal["nose_shift", "mouth_ratio_change", "size_ratio"] = Field(
        description="What was measured: head turn, smile, or distance change."
    )
    value: float = Field(description="Measured value for the action.")
    threshold: float = Field(description="Minimum value required to pass.")
    passed: bool = Field(
        description="Whether the measured value reached the threshold."
    )


class LivenessFrameEvidence(BaseModel):
    """The face found in one of the three frames."""

    frame: int = Field(description="Frame number in the request, from 1 to 3.")
    bbox: list[int] = Field(
        description="Face box as `[x, y, width, height]` in frame pixels."
    )
    confidence: float = Field(
        description="How confident the face detector is, from 0 to 1."
    )


class LivenessResponse(BaseModel):
    """Result of checking a liveness capture."""

    live: bool = Field(
        description=(
            "True when the requested action happened between the first and last frames."
        )
    )
    action: LivenessAction = Field(description="The action that was checked.")
    check: LivenessCheck = Field(
        description="The measurement used to decide the result."
    )
    reason: str | None = Field(description="Why `live` is false; null when it is true.")
    signed_nose_shift: float = Field(
        description=(
            "Signed side-to-side nose movement from the first to the last "
            "frame, in units of eye distance. Positive means movement toward "
            "the right-hand eye axis; the sign depends on whether the photo is "
            "mirrored."
        )
    )
    frames: list[LivenessFrameEvidence] = Field(
        description="The face found in each of the three frames, in order."
    )
    processing_time_ms: float = Field(
        description="Time spent on this request, in milliseconds."
    )


class VerifyFaces(BaseModel):
    """The two images' compared-face evidence."""

    image1: ComparedFace = Field(description="Face used from `image1`.")
    image2: ComparedFace = Field(description="Face used from `image2`.")


class VerifyResponse(BaseModel):
    """Result of comparing the faces in two photos."""

    verified: bool = Field(
        description=(
            "True when `similarity` is at or above the threshold; the same person."
        )
    )
    similarity: float = Field(
        description="How similar the two faces are, from 0 to 1, rounded to 4 places."
    )
    threshold: float = Field(description="The score needed to return `verified: true`.")
    margin: float = Field(
        description=(
            "How far `similarity` is above or below `threshold`, rounded to 4 "
            "places. Zero or higher means verified."
        )
    )
    faces: VerifyFaces = Field(description="The face used from each photo.")
    processing_time_ms: float = Field(
        description="Time spent on this request, in milliseconds."
    )


class HealthResponse(BaseModel):
    """Health response with package/build identity and engine/Redis/job state.

    Anonymous callers on the hosted API see only ``status`` and ``version``;
    the remaining fields are omitted. Detailed callers get ``revision``
    (null when unset), ``models``, ``redis``, ``jobs``, and ``auth``.
    """

    status: HealthStatus = Field(
        description=(
            "`ok`, or `degraded` when Redis is unreachable, hosted auth is "
            "not ready, or a required engine is missing."
        )
    )
    version: str = Field(description="Version of the running API package.")
    revision: str | None = Field(
        default=None,
        description="Build revision, when set and visible to this caller.",
    )
    models: dict[str, bool] | None = Field(
        default=None,
        description=(
            "Whether each capability is ready, keyed by analysis type plus "
            "`verify` and `crop`; null when hidden."
        ),
    )
    redis: bool | None = Field(
        default=None,
        description="Whether the job store (Redis) is reachable; null when hidden.",
    )
    jobs: dict[str, int] | None = Field(
        default=None,
        description=(
            "Job counts: `queued`, `running`, and `results_pending_claim`; "
            "null when hidden or when Redis is unreachable."
        ),
    )
    auth: AuthStatus | None = Field(
        default=None,
        description=(
            "Whether hosted API-key auth is `ready`, `unavailable`, or "
            "`disabled`; null when hidden."
        ),
    )
