"""Pydantic models for job submission, status, and results."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .analysis import (
    AnalysisType,
    AntiSpoofSection,
    AttributesSection,
    BarcodeSection,
    ConsistencySection,
    FaceSection,
    ForensicsSection,
    MRZSection,
    OCRSection,
    StructuredSection,
)
from .errors import ErrorDetail


class JobCreated(BaseModel):
    """202 response for POST /analyze."""

    job_id: str = Field(
        description="Identifier for this job; pass it to `GET /v1/jobs/{job_id}`.",
        examples=["0f8b9d2c4e6a4b1f9c3d5e7a8b0c1d2e"],
    )
    status_path: str = Field(
        description=(
            "Path to poll for the job result, relative to the API origin. "
            "The response also includes an absolute `Location` header."
        ),
        examples=["/v1/jobs/0f8b9d2c4e6a4b1f9c3d5e7a8b0c1d2e"],
    )
    expires_in: int = Field(
        description=("Maximum time in seconds before an unread job or result expires.")
    )
    poll_after_ms: int = Field(
        description="Wait this many milliseconds before the first status poll."
    )


class SectionError(BaseModel):
    """One failed analysis block in a job result."""

    status: Literal["error"] = Field(
        default="error", description="The analysis failed."
    )
    error: ErrorDetail = Field(description="What failed in this block.")
    processing_time_ms: float | None = Field(
        default=None, description="Time spent on this analysis, in milliseconds."
    )


class AnalysisSections(BaseModel):
    """Sections returned by a finished job (one per requested type)."""

    face: FaceSection | SectionError | None = None
    attributes: AttributesSection | SectionError | None = None
    antispoof: AntiSpoofSection | SectionError | None = None
    ocr: OCRSection | SectionError | None = None
    mrz: MRZSection | SectionError | None = None
    barcode: BarcodeSection | SectionError | None = None
    structured: StructuredSection | SectionError | None = None
    consistency: ConsistencySection | SectionError | None = None
    forensics: ForensicsSection | SectionError | None = None


class JobInput(BaseModel):
    """What was sent when the job was started."""

    kind: Literal["image", "pdf"] = Field(
        description="Whether a photo (`image`) or a PDF was uploaded."
    )
    types: list[AnalysisType] = Field(
        description="The analysis types that were requested, in order."
    )
    page_count: int | None = Field(
        default=None,
        description=(
            "Number of pages in the PDF; null for photos or when the PDF "
            "could not be counted."
        ),
    )


class JobPage(AnalysisSections):
    """Analysis blocks for one page of a PDF."""

    page: int = Field(description="Page number, starting at 1.")


class JobResponse(AnalysisSections):
    """Current state of a job: pending, finished, or failed."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"status": "queued"},
                {
                    "status": "done",
                    "input": {"kind": "image", "types": ["mrz"]},
                    "mrz": {
                        "status": "ok",
                        "record": {
                            "mrz_type": "TD3",
                            "document_code": "P<",
                            "issuer": "UTO",
                            "document_number": "L898902C3",
                            "birth_date": "1974-08-12",
                            "sex": "F",
                            "expiry_date": "2012-04-15",
                            "nationality": "UTO",
                            "surname": "ERIKSSON",
                            "given_names": "ANNA MARIA",
                            "optional_data1": "ZE184226B",
                            "optional_data2": "",
                        },
                        "processing_time_ms": 12.4,
                    },
                },
                {
                    "status": "failed",
                    "error": {
                        "code": "stored_image_invalid",
                        "message": "stored image bytes failed validation",
                    },
                },
            ]
        }
    )

    status: Literal["queued", "running", "done", "failed"] = Field(
        description=(
            "Job state: `queued` and `running` have no result yet; `done` has "
            "the result blocks; `failed` has a job-level error."
        )
    )
    error: ErrorDetail | None = Field(
        default=None,
        description="Why the job failed; null unless `status` is `failed`.",
    )
    input: JobInput | None = Field(
        default=None,
        description="The uploaded kind, requested types, and PDF page count.",
    )
    failed_page: int | None = Field(
        default=None,
        description=(
            "Page number where a PDF job stopped, when earlier pages are "
            "still returned."
        ),
    )
    expires_at: str | None = Field(
        default=None,
        description=(
            "When the stored result stops being available, as an ISO 8601 time."
        ),
    )
    processing_time_ms: float | None = Field(
        default=None,
        description=(
            "Total time spent processing the job, in milliseconds; null while "
            "queued or running."
        ),
    )
    pages: list[JobPage] | None = Field(
        default=None,
        description=(
            "One entry per PDF page. Image jobs return blocks at the top level "
            "instead, and leave this null."
        ),
    )
