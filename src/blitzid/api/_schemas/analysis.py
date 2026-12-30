"""Pydantic models for each named analysis block in a job result."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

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
Sex = Literal["M", "F", "X"]
MRZType = Literal["TD1", "TD2", "TD3"]
AamvaVersion = Literal[
    "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14"
]


class AnalysisSection(BaseModel):
    """One completed analysis block in a job result."""

    status: Literal["ok"] = Field(default="ok", description="The analysis completed.")
    processing_time_ms: float | None = Field(
        default=None, description="Time spent on this analysis, in milliseconds."
    )


class FaceItem(BaseModel):
    """One face found in the photo."""

    index: int = Field(
        description=(
            "Face number, counting from 0 in detection order. Matches "
            "`index` in other sections."
        )
    )
    bbox: list[int] = Field(
        description="Face box as `[x, y, width, height]` in original-photo pixels."
    )
    confidence: float = Field(
        description="How confident the face detector is, from 0 to 1."
    )
    landmarks: list[list[float]] = Field(
        description=(
            "Five landmark points as `[x, y]` float pixel pairs, in this order: "
            "right eye, left eye, nose tip, right mouth corner, left mouth corner."
        )
    )
    crop_base64: str | None = Field(
        default=None, description="Base64 JPEG face crop, when requested."
    )


class FaceSection(AnalysisSection):
    """Face detection results (`face`)."""

    faces: list[FaceItem] = Field(description="Detected faces, highest score first.")


class FaceAttributeItem(BaseModel):
    """Estimated age and sex for one face."""

    index: int = Field(description="Face number matching the `face` section.")
    bbox: list[int] = Field(
        description="Face box as `[x, y, width, height]` in original-photo pixels."
    )
    confidence: float = Field(
        description="How confident the face detector is, from 0 to 1."
    )
    age: str = Field(
        description="Estimated age band, such as `20-29`.", examples=["20-29"]
    )
    sex: Sex = Field(
        description="Estimated sex: `M` (male), `F` (female), or `X` (unknown).",
        examples=["F"],
    )
    age_confidence: float = Field(
        description="How confident the model is in the age band, from 0 to 1."
    )
    gender_confidence: float = Field(
        description="How confident the model is in the sex prediction, from 0 to 1."
    )


class AttributesSection(AnalysisSection):
    """Estimated age band and sex for each face (`attributes`)."""

    faces: list[FaceAttributeItem] = Field(
        description="One entry per face, with the same `index` as the `face` section."
    )


class AntiSpoofItem(BaseModel):
    """Whether one face looks like a real person or a photo/screen."""

    index: int = Field(description="Face number matching the `face` section.")
    bbox: list[int] = Field(
        description="Face box as `[x, y, width, height]` in original-photo pixels."
    )
    confidence: float = Field(
        description="How confident the face detector is, from 0 to 1."
    )
    live_score: float = Field(
        description=(
            "Likelihood the face is a real person in front of the camera, from 0 to 1."
        )
    )


class AntiSpoofSection(AnalysisSection):
    """Whether each face looks live rather than a photo or screen (`antispoof`)."""

    faces: list[AntiSpoofItem] = Field(
        description="One entry per face, with the same `index` as the `face` section."
    )


class OCRLine(BaseModel):
    """One line of text read from the photo."""

    bbox: list[int] = Field(
        description="Text box as `[x, y, width, height]` in original-photo pixels."
    )
    text: str = Field(description="Text read from this line.")
    confidence: float = Field(
        description="How confident the reader is in this line, from 0 to 1."
    )


class OCRSection(AnalysisSection):
    """Text lines read from the photo (`ocr`)."""

    lines: list[OCRLine] = Field(
        description="Text lines in reading order, top to bottom and left to right."
    )


class MRZWarning(BaseModel):
    """Advisory when every field is valid except the final combined check digit."""

    code: MRZWarningCode = Field(description="Warning code: `mrz_composite_mismatch`.")
    advisory: Literal[True] = Field(
        description=(
            "Always true: all fields are valid; only the combined check digit failed."
        )
    )
    message: str = Field(description="What did not match.")


class MRZRecord(BaseModel):
    """Fields read from the machine-readable zone (the `<<<` lines on an ID)."""

    mrz_type: MRZType = Field(
        description=("Format: `TD1` or `TD2` for ID cards, `TD3` for passports.")
    )
    document_code: str = Field(
        description="Two-character document type code, such as `P<` for a passport."
    )
    issuer: str = Field(
        description="Three-letter code of the issuing country or organization."
    )
    document_number: str = Field(
        description="Document number, with `<` padding removed."
    )
    birth_date: str = Field(description="Date of birth as `YYYY-MM-DD`.")
    sex: Sex = Field(description="`M` (male), `F` (female), or `X` (unknown).")
    expiry_date: str = Field(description="Expiry date as `YYYY-MM-DD`.")
    nationality: str = Field(description="Three-letter nationality code.")
    surname: str = Field(description="Last name(s), with `<` padding shown as spaces.")
    given_names: str = Field(
        description="First and middle name(s), with `<` padding shown as spaces."
    )
    optional_data1: str = Field(
        description=(
            "First optional field, with `<` padding and any extra document-number "
            "characters and check digit removed."
        )
    )
    optional_data2: str = Field(
        description="Second optional field, with `<` padding removed; usually empty."
    )
    warning: MRZWarning | None = Field(
        default=None,
        description=(
            "Set when all record fields are valid but the final combined check "
            "digit failed."
        ),
    )


class MRZSection(AnalysisSection):
    """Fields read from the machine-readable zone (`mrz`)."""

    record: MRZRecord = Field(description="Parsed machine-readable zone.")


class BarcodeRecord(BaseModel):
    """Fields read from the PDF417 barcode on a North American driver's license."""

    issuer_id: str = Field(
        description=(
            "Six-digit code for the state, province, or agency that issued the license."
        )
    )
    aamva_version: AamvaVersion = Field(
        description="Barcode standard version, `02` through `14`."
    )
    jurisdiction_version: str = Field(
        description="Version number used by the issuing agency."
    )
    family_name: str = Field(description="Last name.")
    given_name: str = Field(description="First name.")
    middle_name: str | None = Field(description="Middle name(s); null when absent.")
    birth_date: str = Field(description="Date of birth as `YYYY-MM-DD`.")
    issue_date: str = Field(description="Issue date as `YYYY-MM-DD`.")
    expiry_date: str = Field(description="Expiry date as `YYYY-MM-DD`.")
    sex: Sex = Field(description="`M` (male), `F` (female), or `X` (unknown).")
    license_number: str = Field(description="Driver's license or customer number.")
    height: BarcodeHeight | None = Field(description="Driver height; null when absent.")


class BarcodeHeight(BaseModel):
    """Driver height from the license barcode."""

    value: int = Field(description="Height in whole units.")
    unit: Literal["in", "cm"] = Field(
        description="Unit: `in` for inches or `cm` for centimetres."
    )


class BarcodeSection(AnalysisSection):
    """Fields read from the driver's-license barcode (`barcode`)."""

    record: BarcodeRecord = Field(description="Fields from the barcode.")


class StructuredField(BaseModel):
    """One field extracted from printed text."""

    value: str = Field(
        description=(
            "Extracted value. Date fields use `YYYY-MM-DD`; other fields are "
            "plain text."
        )
    )
    confidence: float | None = Field(
        description=(
            "How confident the model is in this value, from 0 to 1; null when omitted."
        )
    )


class StructuredRecord(BaseModel):
    """Fields extracted from the document text by an LLM."""

    document_type: DocumentType | None = Field(
        description=(
            "What the document appears to be: `id`, `plate`, `mrz`, or "
            "`unknown`; null when undetermined."
        )
    )
    fields: dict[StructuredFieldName, StructuredField] = Field(
        description=(
            "Fields keyed by snake_case name (for example `surname`, "
            "`given_names`, `document_number`, `date_of_birth`, "
            "`date_of_expiry`, `sex`, `address`). Field names depend on the "
            "document and the LLM response."
        )
    )
    raw_text: str | None = Field(
        default=None,
        description="The OCR text given to the model, when `include_raw_text` is true.",
    )
    empty: bool = Field(
        description="True when the photo had no readable text to extract from."
    )


class StructuredSection(AnalysisSection):
    """Named fields extracted from printed text (`structured`)."""

    record: StructuredRecord = Field(description="Fields extracted from the document.")


class FieldComparison(BaseModel):
    """One field compared between the printed text and the MRZ."""

    field: ConsistencyField = Field(description="The field that was compared.")
    verdict: Verdict = Field(
        description=(
            "`match`, `partial`, `mismatch`, or `unavailable` when either "
            "side could not be read."
        )
    )
    code_value: str | None = Field(
        description=(
            "Value from the MRZ, with dates as `YYYY-MM-DD`; null when unavailable."
        )
    )
    printed_value: str | None = Field(
        description=(
            "Value read from the printed side, with dates as `YYYY-MM-DD`; "
            "null when unavailable."
        )
    )
    printed_confidence: float | None = Field(
        description=(
            "How confident the model is in the printed value, from 0 to 1; "
            "null when unavailable."
        )
    )


class PhotoComparison(BaseModel):
    """One portrait attribute compared with the document's data."""

    field: PhotoField = Field(description="The attribute compared: `age` or `sex`.")
    verdict: Verdict = Field(
        description="`match`, `partial`, `mismatch`, or `unavailable`."
    )
    document_value: str | None = Field(
        description="Value from the document; null when unavailable."
    )
    photo_value: str | None = Field(
        description=(
            "Value estimated from the portrait: an age band, or `M`/`F`; null "
            "when unavailable."
        )
    )
    photo_confidence: float | None = Field(
        description="How confident the model is in the portrait value, from 0 to 1."
    )


class BarcodeComparison(BaseModel):
    """One field compared between the driver's-license barcode and the printed text."""

    field: BarcodeField = Field(description="The field that was compared.")
    verdict: Verdict = Field(
        description="`match`, `partial`, `mismatch`, or `unavailable`."
    )
    barcode_value: str | None = Field(
        description="Value from the barcode; null when unavailable."
    )
    printed_value: str | None = Field(
        description="Value read from the printed text; null when unavailable."
    )
    printed_confidence: float | None = Field(
        description="How confident the model is in the printed value, from 0 to 1."
    )
    code_value: str | None = Field(
        default=None,
        description=(
            "Value from the MRZ for the same field, when present; dates as "
            "`YYYY-MM-DD`."
        ),
    )


class ConsistencySummary(BaseModel):
    """How many field comparisons ended in each result."""

    matched: int = Field(description="Fields that matched.")
    partial: int = Field(description="Fields that partially matched.")
    mismatched: int = Field(description="Fields that did not match.")
    unavailable: int = Field(description="Fields with no usable comparison.")


class ConsistencySection(AnalysisSection):
    """Cross-check of printed fields, MRZ, barcode, and portrait."""

    comparisons: list[FieldComparison] = Field(
        description=(
            "Printed-text vs MRZ comparisons, one per field. Empty when there "
            "is no MRZ or no field could be compared."
        )
    )
    photo_comparisons: list[PhotoComparison] = Field(
        description=(
            "Portrait vs document comparisons for age and sex. Empty when no "
            "portrait attributes were available or no field could be compared."
        )
    )
    barcode_comparisons: list[BarcodeComparison] = Field(
        default_factory=list,
        description=(
            "Barcode vs printed-text comparisons. Empty when there is no "
            "driver's-license barcode or no field could be compared."
        ),
    )
    consistent: bool = Field(
        description=(
            "True when the document data was cross-checked without a mismatch "
            "and no portrait comparison mismatched. This is the overall result."
        )
    )
    document_consistent: bool = Field(
        description=(
            "True when at least one document field could be compared and none "
            "mismatched."
        )
    )
    photo_consistent: bool = Field(
        description="True when no portrait comparison mismatched."
    )
    summary: ConsistencySummary = Field(description="Counts of each comparison result.")


class SuspectRegion(BaseModel):
    """A rectangle in the original photo that may have been edited."""

    x: int = Field(description="Left edge of the rectangle, in original-photo pixels.")
    y: int = Field(description="Top edge of the rectangle, in original-photo pixels.")
    width: int = Field(description="Width of the rectangle, in pixels.")
    height: int = Field(description="Height of the rectangle, in pixels.")


class CopyMoveSignal(BaseModel):
    """Clue that part of the image was copied from another part."""

    flagged: bool = Field(
        description="True when the copy-move clue passed its threshold."
    )
    inliers: int = Field(
        description="Number of matching features that agree on the copied area."
    )
    matches: int = Field(
        description="Number of candidate feature matches found before filtering."
    )
    regions: list[SuspectRegion] = Field(
        description="The original and copied rectangles, when `flagged` is true."
    )


class ElaSignal(BaseModel):
    """Clue that parts of the image were compressed differently (ELA)."""

    flagged: bool = Field(
        description="True when the compression clue passed its threshold."
    )
    ratio: float = Field(
        description=(
            "Strength of the least-consistent image blocks relative to the "
            "typical block. A high value is more suspicious."
        )
    )
    regions: list[SuspectRegion] = Field(
        description="The strongest suspect rectangles, when `flagged` is true."
    )


class JpegGridSignal(BaseModel):
    """Clue that JPEG block boundaries do not line up evenly."""

    flagged: bool = Field(
        description="True when the block-boundary clue passed its threshold."
    )
    z_score: float = Field(
        description=(
            "How unusual the strongest block-boundary mismatch is; higher is "
            "more suspicious."
        )
    )
    regions: list[SuspectRegion] = Field(
        description="The strongest suspect rectangles, when `flagged` is true."
    )


class ForensicsMetadata(BaseModel):
    """File-format and EXIF metadata found in the uploaded image."""

    format: ForensicsFormat | None = Field(
        description="Image format, such as `JPEG` or `PNG`; null when unknown."
    )
    software: str | None = Field(
        description="EXIF software tag, shortened when present; null otherwise."
    )
    has_exif: bool = Field(description="True when the file contains EXIF metadata.")
    editing_software: bool = Field(
        description="True when EXIF software names a known image editor."
    )


class ForensicsSection(AnalysisSection):
    """Advisory clues of image editing (`forensics`); not proof of forgery."""

    width: int = Field(description="Width of the original photo, in pixels.")
    height: int = Field(description="Height of the original photo, in pixels.")
    flagged: bool = Field(description="True when any clue below is flagged.")
    copy_move: CopyMoveSignal = Field(description="Clue from copied image regions.")
    ela: ElaSignal = Field(description="Clue from mixed compression quality (ELA).")
    jpeg_grid: JpegGridSignal = Field(
        description="Clue from uneven JPEG block boundaries."
    )
    metadata: ForensicsMetadata | None = Field(
        description=(
            "Format and EXIF hints; null for PDF pages or when no source file "
            "was available."
        )
    )
