"""Pydantic request/response models for the blitzid API."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

AnalysisType = Literal[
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
DocumentType = Literal["id", "plate", "mrz", "unknown"]
Verdict = Literal["match", "partial", "mismatch", "unavailable"]
ConsistencyField = Literal[
    "document_number",
    "date_of_birth",
    "date_of_expiry",
    "surname",
    "given_names",
    "sex",
]
PhotoField = Literal["age", "sex"]
BarcodeField = Literal[
    "date_of_birth",
    "date_of_expiry",
    "surname",
    "given_names",
    "sex",
    "license_number",
]
ForensicsFormat = Literal[
    "JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF", "MPO", "ICO", "PPM", "JPEG2000"
]
StructuredFieldName = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")
]
MRZWarningCode = Literal["mrz_composite_mismatch"]
CheckStatus = Literal["pass", "warn", "fail", "n/a"]
CropVerdict = Literal["pass", "warn", "reject"]
LivenessAction = Literal["turn_head", "smile", "move_closer"]
Sex = Literal["M", "F", "X"]
MRZType = Literal["TD1", "TD2", "TD3"]
AamvaVersion = Literal[
    "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14"
]
HealthStatus = Literal["ok", "degraded"]
AuthStatus = Literal["ready", "unavailable", "disabled"]


class ErrorDetail(BaseModel):
    """Machine-readable error code and safe message."""

    code: str = Field(description="Stable error code.")
    message: str = Field(description="Human-readable error message.")
    details: dict[str, Any] | None = Field(
        default=None, description="Optional machine-readable error context."
    )


class ErrorResponse(BaseModel):
    """Error envelope for all API failures."""

    error: ErrorDetail = Field(description="Structured error details.")


class JobCreated(BaseModel):
    """202 response for POST /analyze."""

    job_id: str = Field(
        description="Opaque job identifier.",
        examples=["0f8b9d2c4e6a4b1f9c3d5e7a8b0c1d2e"],
    )
    status_path: str = Field(
        description=(
            "Path to poll for status and result, relative to the API origin "
            "(the response also carries an absolute `Location` header)."
        ),
        examples=["/v1/jobs/0f8b9d2c4e6a4b1f9c3d5e7a8b0c1d2e"],
    )
    expires_in: int = Field(
        description=(
            "Upper bound in seconds before the queued payload or finished "
            "result expires."
        )
    )
    poll_after_ms: int = Field(
        description="Recommended delay before the first status poll, in milliseconds."
    )


class CropCheck(BaseModel):
    """One capture quality check with its measured value and threshold."""

    status: CheckStatus = Field(description="Check outcome.")
    value: float | None = Field(
        default=None, description="Measured value, when numeric."
    )
    threshold: float | None = Field(
        default=None, description="Pass threshold used, when numeric."
    )
    found: bool | None = Field(
        default=None, description="Face presence result for `face_present`."
    )
    reason: str | None = Field(
        default=None,
        description="What to fix when `status` is `warn` or `fail`; null otherwise.",
    )


class CropResult(BaseModel):
    """Perspective-corrected crop and the exact dimensions of the encoded JPEG."""

    width: int = Field(description="Encoded crop width in pixels.")
    height: int = Field(description="Encoded crop height in pixels.")
    mime: Literal["image/jpeg"] = Field(description="Crop MIME type.")
    base64: str = Field(description="Base64-encoded JPEG crop.")


class CropResponse(BaseModel):
    """200 response for POST /crop — QC verdict plus canonical crop."""

    quad: list[list[int]] | None = Field(
        description="Detected document corners as `[x, y]` pairs in source pixels."
    )
    crop: CropResult | None = Field(
        description="Perspective-corrected JPEG crop; null when no document was found.",
        default=None,
    )
    checks: dict[str, CropCheck] = Field(
        description="Per-check verdicts keyed by check name."
    )
    verdict: CropVerdict = Field(description="Overall capture QC verdict.")
    processing_time_ms: float = Field(description="Wall-clock request processing time.")


class FaceRef(BaseModel):
    """A detected face's location and score (e.g. an unpicked candidate)."""

    index: int = Field(description="Zero-based index in the detector's face list.")
    bbox: list[int] = Field(description="`[x, y, w, h]` face box in source pixels.")
    confidence: float = Field(description="Detector confidence for this face.")
    crop_base64: str | None = Field(
        default=None, description="Base64 JPEG face crop when requested."
    )


class ComparedFace(BaseModel):
    """One side of a /verify comparison — the evidence that was used."""

    index: int = Field(description="Zero-based index in the detector's face list.")
    bbox: list[int] = Field(description="`[x, y, w, h]` face box in source pixels.")
    confidence: float = Field(description="Detector confidence for this face.")
    crop_base64: str | None = Field(
        default=None, description="Base64 JPEG face crop when requested."
    )
    alternatives: list[FaceRef] = Field(
        description="Other faces found in the image that were not compared."
    )


class ChallengeResponse(BaseModel):
    """200 response for POST /liveness/challenge."""

    challenge_id: str = Field(description="One-use challenge identifier.")
    action: LivenessAction = Field(
        description="Randomized action the user must perform."
    )
    expires_in_seconds: int = Field(description="Seconds until the challenge expires.")


class LivenessCheck(BaseModel):
    """The action-specific measurement and threshold that decided liveness."""

    metric: Literal["nose_shift", "mouth_ratio_change", "size_ratio"] = Field(
        description="Measurement used for the requested action."
    )
    value: float = Field(description="Measured value.")
    threshold: float = Field(description="Minimum value required to pass.")
    passed: bool = Field(description="Whether `value >= threshold`.")


class LivenessFrameEvidence(BaseModel):
    """Per-frame face evidence for one liveness session."""

    frame: int = Field(description="1-based frame number.")
    bbox: list[int] = Field(description="`[x, y, w, h]` face box in source pixels.")
    confidence: float = Field(description="Detector confidence for this face.")


class LivenessResponse(BaseModel):
    """200 response for POST /liveness/session."""

    live: bool = Field(
        description=(
            "Whether the action passed between the first and last frames; "
            "the middle frame is geometry-validated only."
        )
    )
    action: LivenessAction = Field(description="Action that was checked.")
    check: LivenessCheck = Field(description="Deciding measurement and threshold.")
    reason: str | None = Field(
        description="Why the check failed; null when `live` is true."
    )
    signed_nose_shift: float = Field(
        description=(
            "Signed nose travel from first to last frame along the eye axis; "
            "positive is toward the image-right eye axis and mirror-dependent."
        )
    )
    frames: list[LivenessFrameEvidence] = Field(
        description="Face evidence for the three captured frames in order."
    )
    processing_time_ms: float = Field(description="Wall-clock request processing time.")


class VerifyFaces(BaseModel):
    """The two images' compared-face evidence."""

    image1: ComparedFace = Field(description="Face used from `image1`.")
    image2: ComparedFace = Field(description="Face used from `image2`.")


class VerifyResponse(BaseModel):
    """200 response for POST /verify — 1:1 face comparison with evidence."""

    verified: bool = Field(
        description="`similarity >= threshold` (or the backend default)."
    )
    similarity: float = Field(description="Face similarity score, rounded to 4 places.")
    threshold: float = Field(description="Threshold applied to `verified`.")
    margin: float = Field(
        description=(
            "Signed distance `similarity - threshold` rounded to 4 places; "
            "non-negative means the faces verified."
        )
    )
    faces: VerifyFaces = Field(description="Compared faces for each image.")
    processing_time_ms: float = Field(description="Wall-clock request processing time.")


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
    version: str = Field(description="Running package version.")
    revision: str | None = Field(
        default=None,
        description="Build revision, when set and visible to this caller.",
    )
    models: dict[str, bool] | None = Field(
        default=None,
        description=(
            "Per-capability availability keyed by analysis type plus `verify` "
            "and `crop`, or null when hidden."
        ),
    )
    redis: bool | None = Field(
        default=None,
        description="Whether the job store is reachable, or null when hidden.",
    )
    jobs: dict[str, int] | None = Field(
        default=None,
        description=(
            "Queue counts (`queued`, `running`, `results_pending_claim`), "
            "null when hidden or when Redis is unreachable."
        ),
    )
    auth: AuthStatus | None = Field(
        default=None,
        description=(
            "Hosted key-auth state (`ready`, `unavailable`, or `disabled`); "
            "omitted when the details are hidden from this caller."
        ),
    )


class AnalysisSection(BaseModel):
    """Shared success shape for every analysis section of a job result."""

    status: Literal["ok"] = Field(default="ok", description="Section completed.")
    processing_time_ms: float | None = Field(
        default=None, description="Wall-clock time spent on this section."
    )


class SectionError(BaseModel):
    """Error shape for one failed analysis section."""

    status: Literal["error"] = Field(default="error", description="Section failed.")
    error: ErrorDetail = Field(description="Structured section failure.")
    processing_time_ms: float | None = Field(
        default=None, description="Wall-clock time spent on this section."
    )


class FaceItem(BaseModel):
    """One detected face."""

    index: int = Field(description="Detector-order face index for joining sections.")
    bbox: list[int] = Field(description="`[x, y, w, h]` box in source pixels.")
    confidence: float = Field(description="Detector confidence.")
    landmarks: list[list[float]] = Field(
        description="Five landmark points as `[x, y]` pairs (subpixel coordinates)."
    )
    crop_base64: str | None = Field(
        default=None, description="Base64 JPEG face crop when requested."
    )


class FaceSection(AnalysisSection):
    """Face detection results (`face`)."""

    faces: list[FaceItem] = Field(description="Detected faces, highest score first.")


class FaceAttributeItem(BaseModel):
    """Predicted attributes for one face."""

    index: int = Field(description="Face index matching the `face` section.")
    bbox: list[int] = Field(description="`[x, y, w, h]` box in source pixels.")
    confidence: float = Field(description="Detector confidence.")
    age: str = Field(description="Age band, e.g. `20-29`.", examples=["20-29"])
    sex: Sex = Field(description="Predicted sex: `M`, `F`, or `X`.", examples=["F"])
    age_confidence: float = Field(
        description="Probability mass of the predicted age band."
    )
    gender_confidence: float = Field(description="Softmax score of the predicted sex.")


class AttributesSection(AnalysisSection):
    """Age and sex predictions (`attributes`)."""

    faces: list[FaceAttributeItem] = Field(description="One entry per face.")


class AntiSpoofItem(BaseModel):
    """Liveness score for one face."""

    index: int = Field(description="Face index matching the `face` section.")
    bbox: list[int] = Field(description="`[x, y, w, h]` box in source pixels.")
    confidence: float = Field(description="Detector confidence.")
    live_score: float = Field(description="Score of the real/live class, in [0, 1].")


class AntiSpoofSection(AnalysisSection):
    """Presentation-attack scores (`antispoof`)."""

    faces: list[AntiSpoofItem] = Field(description="One entry per face.")


class OCRLine(BaseModel):
    """One text line detected by OCR."""

    bbox: list[int] = Field(description="`[x, y, w, h]` box in source pixels.")
    text: str = Field(description="Recognized text.")
    confidence: float = Field(description="Recognition confidence, in [0, 1].")


class OCRSection(AnalysisSection):
    """Recognized text lines (`ocr`)."""

    lines: list[OCRLine] = Field(description="Text lines in reading order.")


class MRZWarning(BaseModel):
    """Structured advisory when only the composite check digit failed."""

    code: MRZWarningCode = Field(description="Stable warning code.")
    advisory: Literal[True] = Field(
        description="True: every field validated; only the composite digit failed."
    )
    message: str = Field(description="Human-readable mismatch summary.")


class MRZRecord(BaseModel):
    """Parsed ICAO 9303 machine-readable zone."""

    mrz_type: MRZType = Field(description="`TD1`, `TD2`, or `TD3`.")
    document_code: str = Field(description="Two-character document code, e.g. `P<`.")
    issuer: str = Field(description="Three-character issuing state code.")
    document_number: str = Field(description="Document number, fillers stripped.")
    birth_date: str = Field(description="Birth date as an ISO 8601 date.")
    sex: Sex = Field(description="`M`, `F`, or `X`.")
    expiry_date: str = Field(description="Expiry date as an ISO 8601 date.")
    nationality: str = Field(description="Three-character nationality code.")
    surname: str = Field(description="Primary identifier, fillers as spaces.")
    given_names: str = Field(description="Secondary identifier, fillers as spaces.")
    optional_data1: str = Field(
        description=(
            "First optional field with `<` fillers and any extended "
            "document-number overflow/check prefix removed."
        )
    )
    optional_data2: str = Field(
        description="Second optional field, fillers removed; usually empty."
    )
    warning: MRZWarning | None = Field(
        default=None,
        description=(
            "Structured advisory when only the composite check digit failed; "
            "the record fields remain validated."
        ),
    )


class MRZSection(AnalysisSection):
    """Code-strip parsing (`mrz`)."""

    record: MRZRecord = Field(description="Parsed machine-readable zone.")


class BarcodeRecord(BaseModel):
    """Parsed AAMVA PDF417 driver's-license record."""

    issuer_id: str = Field(
        description=(
            "Issuing jurisdiction's 6-digit AAMVA issuer identification number (IIN)."
        )
    )
    aamva_version: AamvaVersion = Field(description="AAMVA version, `02` through `14`.")
    jurisdiction_version: str = Field(description="The jurisdiction's version number.")
    family_name: str = Field(description="Family name (DCS).")
    given_name: str = Field(description="Given name (DAC).")
    middle_name: str | None = Field(description="Middle name(s), or null when absent.")
    birth_date: str = Field(description="Date of birth (DBB) as an ISO 8601 date.")
    issue_date: str = Field(description="Issue date (DBD) as an ISO 8601 date.")
    expiry_date: str = Field(description="Expiry date (DBA) as an ISO 8601 date.")
    sex: Sex = Field(description="`M`, `F`, or `X`.")
    license_number: str = Field(description="Customer ID number (DAQ).")
    height: BarcodeHeight | None = Field(description="Parsed driver height, or null.")


class BarcodeHeight(BaseModel):
    """Driver height from the AAMVA DAU element."""

    value: int = Field(description="Height in whole units.")
    unit: Literal["in", "cm"] = Field(description="Height unit.")


class BarcodeSection(AnalysisSection):
    """AAMVA barcode parsing (`barcode`)."""

    record: BarcodeRecord = Field(description="Parsed barcode record.")


class StructuredField(BaseModel):
    """One named field recovered from printed text."""

    value: str = Field(
        description=(
            "Extracted value; date-named fields are ISO 8601 dates "
            "(`YYYY-MM-DD`), everything else is plain text."
        )
    )
    confidence: float | None = Field(
        description="Model confidence, in [0, 1]; null when unrated."
    )


class StructuredRecord(BaseModel):
    """Structured document data derived from OCR text."""

    document_type: DocumentType | None = Field(
        description="`id`, `plate`, `mrz`, `unknown`, or null when undetermined."
    )
    fields: dict[StructuredFieldName, StructuredField] = Field(
        description=(
            "Extracted fields keyed by snake_case field name "
            "(`^[a-z][a-z0-9_]{0,63}$`)."
        )
    )
    raw_text: str | None = Field(
        default=None, description="OCR text fed to the model, when requested."
    )
    empty: bool = Field(
        description="True when no OCR text was available for extraction."
    )


class StructuredSection(AnalysisSection):
    """LLM structured extraction (`structured`)."""

    record: StructuredRecord = Field(description="Structured document data.")


class FieldComparison(BaseModel):
    """One field compared between the printed text and the code strip."""

    field: ConsistencyField = Field(description="Compared field name.")
    verdict: Verdict = Field(description="Agreement verdict.")
    code_value: str | None = Field(
        description="The code strip's value (dates normalized to ISO 8601)."
    )
    printed_value: str | None = Field(
        description="The printed side's value (ISO dates)."
    )
    printed_confidence: float | None = Field(
        description="Model confidence for the printed value."
    )


class PhotoComparison(BaseModel):
    """One portrait attribute compared against the document's data."""

    field: PhotoField = Field(description="Compared attribute (`age` or `sex`).")
    verdict: Verdict = Field(description="Agreement verdict.")
    document_value: str | None = Field(description="The document's value.")
    photo_value: str | None = Field(
        description="Photo value: age band, or normalized sex (`M`/`F`)."
    )
    photo_confidence: float | None = Field(
        description="Photo model confidence for the label."
    )


class BarcodeComparison(BaseModel):
    """One field compared between the PDF417/AAMVA barcode and printed text."""

    field: BarcodeField = Field(description="Compared barcode field name.")
    verdict: Verdict = Field(description="Agreement verdict.")
    barcode_value: str | None = Field(description="The barcode's value.")
    printed_value: str | None = Field(
        description="The printed visual-zone value, when extracted."
    )
    printed_confidence: float | None = Field(
        description="Extraction confidence for the printed value."
    )
    code_value: str | None = Field(
        default=None,
        description=(
            "The code strip's value for the same field, when present "
            "(dates normalized to ISO 8601)."
        ),
    )


class ConsistencySummary(BaseModel):
    """Verdict counts across all consistency rows."""

    matched: int = Field(description="Rows that matched.")
    partial: int = Field(description="Rows that partially matched.")
    mismatched: int = Field(description="Rows that mismatched.")
    unavailable: int = Field(description="Rows with no usable comparison.")


class ConsistencySection(AnalysisSection):
    """Cross-check of printed fields, code strip, barcode, and portrait."""

    comparisons: list[FieldComparison] = Field(
        description=(
            "One row per field compared between printed text and the code "
            "strip; empty when there is no MRZ or every row is unavailable."
        )
    )
    photo_comparisons: list[PhotoComparison] = Field(
        description=(
            "Photo-vs-document rows (age, sex); empty when no photo "
            "attributes were supplied or every row is unavailable."
        )
    )
    barcode_comparisons: list[BarcodeComparison] = Field(
        default_factory=list,
        description=(
            "Barcode-vs-printed rows when a PDF417/AAMVA record exists; empty "
            "when there is no barcode or every row is unavailable. The code "
            "strip's value is included when available, but does not affect the verdict."
        ),
    )
    consistent: bool = Field(
        description=(
            "True when a document-copy comparison succeeded without any "
            "mismatch and no photo row mismatched."
        )
    )
    document_consistent: bool = Field(
        description="True when document-copy rows have evidence and no mismatch."
    )
    photo_consistent: bool = Field(
        description="True when no photo comparison row mismatched."
    )
    summary: ConsistencySummary = Field(description="Verdict counts.")


class SuspectRegion(BaseModel):
    """Suspect rectangle in source image pixels."""

    x: int = Field(description="Left edge in source pixels.")
    y: int = Field(description="Top edge in source pixels.")
    width: int = Field(description="Region width in source pixels.")
    height: int = Field(description="Region height in source pixels.")


class CopyMoveSignal(BaseModel):
    """Copy-move evidence from spatially separated SIFT matches."""

    flagged: bool = Field(description="Whether the advisory threshold was crossed.")
    inliers: int = Field(description="RANSAC affine inlier count.")
    matches: int = Field(description="Ratio-test matches before RANSAC.")
    regions: list[SuspectRegion] = Field(
        description="Source and destination bounding boxes when flagged."
    )


class ElaSignal(BaseModel):
    """Error-level-analysis recompression score."""

    flagged: bool = Field(description="Whether the advisory threshold was crossed.")
    ratio: float = Field(
        description=(
            "Mean top-1%-block to median recompression-error ratio "
            "(median floored at 2.0)."
        )
    )
    regions: list[SuspectRegion] = Field(
        description="Strongest anomalous blocks when flagged."
    )


class JpegGridSignal(BaseModel):
    """JPEG 8x8 block-grid discontinuity score."""

    flagged: bool = Field(description="Whether the advisory threshold was crossed.")
    z_score: float = Field(
        description="Maximum robust z-score of block boundary-gradient excess."
    )
    regions: list[SuspectRegion] = Field(
        description="Strongest anomalous blocks when flagged."
    )


class ForensicsMetadata(BaseModel):
    """Encoded-file metadata hints."""

    format: ForensicsFormat | None = Field(description="Container format, e.g. `JPEG`.")
    software: str | None = Field(
        description="Truncated EXIF Software value when present."
    )
    has_exif: bool = Field(description="Whether any EXIF block was present.")
    editing_software: bool = Field(
        description="Whether the Software tag names a known image editor."
    )


class ForensicsSection(AnalysisSection):
    """Advisory classical tamper signals (`forensics`)."""

    width: int = Field(description="Original image width in pixels.")
    height: int = Field(description="Original image height in pixels.")
    flagged: bool = Field(description="True when any individual signal is flagged.")
    copy_move: CopyMoveSignal = Field(description="Copy-move signal.")
    ela: ElaSignal = Field(description="Multi-quality recompression signal.")
    jpeg_grid: JpegGridSignal = Field(description="JPEG block-grid signal.")
    metadata: ForensicsMetadata | None = Field(
        description="Encoded-file metadata hints; null when no source was inspected."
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
    """What was submitted for this job."""

    kind: Literal["image", "pdf"] = Field(description="Upload kind.")
    types: list[AnalysisType] = Field(description="Requested analysis types in order.")
    page_count: int | None = Field(
        default=None,
        description=(
            "PDF page count; null for image uploads or when a PDF could "
            "not be processed to the end."
        ),
    )


class JobPage(AnalysisSections):
    """One PDF page's analysis sections."""

    page: int = Field(description="1-based page number.")


class JobResponse(AnalysisSections):
    """200 response for GET /jobs/{job_id} — status, result, or error."""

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
        description="`queued` and `running` have no result yet."
    )
    error: ErrorDetail | None = Field(
        default=None, description="Failure object when `status` is `failed`."
    )
    input: JobInput | None = Field(
        default=None, description="Submitted input kind, types, and page count."
    )
    failed_page: int | None = Field(
        default=None,
        description="1-based PDF page that failed, when partial pages are returned.",
    )
    expires_at: str | None = Field(
        default=None, description="ISO 8601 time when the stored result expires."
    )
    processing_time_ms: float | None = Field(
        default=None,
        description=(
            "Worker processing time for the job in milliseconds; null while "
            "queued or running."
        ),
    )
    pages: list[JobPage] | None = Field(
        default=None,
        description=(
            "Per-page sections for PDF uploads; image jobs return "
            "sections at the top level."
        ),
    )


def _binary_field(title: str, description: str) -> dict[str, Any]:
    """Build an OpenAPI binary upload field schema."""
    return {
        "type": "string",
        "format": "binary",
        "contentMediaType": "application/octet-stream",
        "title": title,
        "description": description,
    }


UPLOAD_REQUEST_SCHEMAS: Mapping[str, dict[str, Any]] = MappingProxyType(
    {
        "AnalyzeUpload": {
            "properties": {
                "image": _binary_field("Image", "Image or PDF to analyze."),
                "types": {
                    "anyOf": [
                        {"items": {"type": "string"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "title": "Types",
                    "description": (
                        "Analysis types, repeated or comma-separated (e.g. `ocr,mrz`)."
                    ),
                    "examples": [["ocr", "mrz"]],
                },
                "include_crops": {
                    "type": "boolean",
                    "title": "Include Crops",
                    "description": "Include face crop thumbnails (default true).",
                    "default": True,
                },
                "include_raw_text": {
                    "type": "boolean",
                    "title": "Include Raw Text",
                    "description": (
                        "Include OCR text in a structured record (default false)."
                    ),
                    "default": False,
                },
            },
            "type": "object",
            "required": ["image", "types"],
            "title": "AnalyzeUpload",
        },
        "CropUpload": {
            "properties": {
                "image": _binary_field("Image", "Document photo to crop."),
                "side": {
                    "type": "string",
                    "enum": ["front", "back", "unknown"],
                    "title": "Side",
                    "description": "Document side: `front`, `back`, or `unknown`.",
                    "default": "unknown",
                },
                "include_crop": {
                    "type": "boolean",
                    "title": "Include Crop",
                    "description": "Return the base64 JPEG crop (default true).",
                    "default": True,
                },
            },
            "type": "object",
            "required": ["image"],
            "title": "CropUpload",
        },
        "VerifyUpload": {
            "properties": {
                "image1": _binary_field(
                    "Image1", "First image (comparison is symmetric)."
                ),
                "image2": _binary_field(
                    "Image2", "Second image (comparison is symmetric)."
                ),
                "threshold": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "null"},
                    ],
                    "title": "Threshold",
                    "description": (
                        "Override the backend threshold; `verified` becomes "
                        "`similarity >= threshold`."
                    ),
                },
                "face1_bbox": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "title": "Face1 Bbox",
                    "description": "Pin a face in `image1` as `x,y,w,h` pixels.",
                },
                "face2_bbox": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "title": "Face2 Bbox",
                    "description": "Pin a face in `image2` as `x,y,w,h` pixels.",
                },
                "include_crops": {
                    "type": "boolean",
                    "title": "Include Crops",
                    "description": (
                        "Include base64 evidence crops in `face1`/`face2` "
                        "(default true)."
                    ),
                    "default": True,
                },
            },
            "type": "object",
            "required": ["image1", "image2"],
            "title": "VerifyUpload",
        },
        "LivenessFrames": {
            "properties": {
                "challenge_id": {
                    "type": "string",
                    "title": "Challenge Id",
                    "description": "Challenge id from `POST /v1/liveness/challenge`.",
                },
                "frame1": _binary_field("Frame1", "Capture frame 1 of 3."),
                "frame2": _binary_field("Frame2", "Capture frame 2 of 3."),
                "frame3": _binary_field("Frame3", "Capture frame 3 of 3."),
            },
            "type": "object",
            "required": ["challenge_id", "frame1", "frame2", "frame3"],
            "title": "LivenessFrames",
        },
    }
)
