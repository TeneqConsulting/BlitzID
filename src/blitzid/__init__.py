"""BlitzID — DNN-based face detection and verification.

Public API
----------
- ``FaceDetectorDNN`` — the YuNet-based face detector.
- ``Face`` — detection record (bbox, confidence, landmarks).
- ``DetectionMetrics`` — metrics dataclass returned by ``detect_face_with_metrics``.
- ``FaceVerifier`` — the SFace-based 1:1 face verifier.
- ``VerificationResult`` — verification outcome (verdict, similarity, threshold).
- ``pick_face`` — face-selection policy: best overlap with a pinned
  box, else highest confidence.
- ``verify_action``, ``LivenessAction``, ``MotionEvidence``,
  ``LIVENESS_ACTIONS``, ``MOTION_METRICS``, ``MOTION_THRESHOLDS`` —
  challenge-response liveness verification over three detected faces.
- ``FaceAttributeReader`` — age group and gender per face.
- ``FaceAttributes`` — one face's predicted attributes.
- ``AntiSpoofReader`` — passive live-vs-spoof scores per face.
- ``AntiSpoofResult`` — one face's spoof scores (paper, real, screen).
- ``RapidOCRReader`` — the RapidOCR-based text reader.
- ``OCRText`` — recognized text line (bbox, text, confidence).
- ``MRZReader`` — the ICAO 9303 machine-readable zone reader.
- ``MRZRecord`` — parsed MRZ fields.
- ``MRZWarning`` — structured advisory on an MRZ composite-digit mismatch.
- ``printed_lines`` — visual-zone OCR lines with a validated MRZ code
  strip excluded.
- ``BarcodeReader`` — the AAMVA PDF417 driver's-license reader
  (core).
- ``BarcodeRecord``, ``BarcodeHeight`` — parsed AAMVA payload fields
  (``to_dict`` gives a JSON-safe mapping).
- ``StructuredOCRReader`` — LLM-backed structured output from OCR lines
  (core).
- ``StructuredOCR``, ``ExtractedField`` — structured-output schemas.
- ``cross_check`` — field-by-field comparison of the printed fields
  against the machine-readable zone and the portrait photo.
- ``document_photo`` — the document portrait's attributes (its
  highest-confidence face).
- ``ConsistencyReport``, ``FieldComparison``, ``PhotoComparison``,
  ``BarcodeComparison`` — consistency records.
- ``analyze_forensics`` — cheap classical tamper signals (copy-move,
  ELA, JPEG grid, metadata), advisory only.
- ``ForensicsReport``, ``CopyMoveSignal``, ``ElaSignal``,
  ``JpegGridSignal``, ``FileMetadata``, ``SuspectRegion`` — forensics
  records.
- ``DocumentCropper`` — document localization, perspective crop, and QC.
- ``QualityReport`` — document crop quality-check verdict.
- ``crop_with_padding`` — crop an ``(x, y, w, h)`` box with relative
  padding, clipped to the image.
- ``BlitzIDError``, ``ModelError``, ``ImageError``, ``MRZError``,
  ``BarcodeError``, ``FaceVerificationError`` — exception hierarchy.
"""

from blitzid._image import crop_with_padding
from blitzid.exceptions import (
    BarcodeError,
    BlitzIDError,
    FaceVerificationError,
    ImageError,
    ModelError,
    MRZError,
)
from blitzid.face._antispoof import AntiSpoofReader, AntiSpoofResult
from blitzid.face._attributes import FaceAttributeReader, FaceAttributes
from blitzid.face._face import DetectionMetrics, Face, VerificationResult
from blitzid.face._motion import (
    LIVENESS_ACTIONS,
    MOTION_METRICS,
    MOTION_THRESHOLDS,
    LivenessAction,
    MotionEvidence,
    verify_action,
)
from blitzid.face.detector import FaceDetectorDNN
from blitzid.face.verifier import FaceVerifier, pick_face
from blitzid.reading.barcode import BarcodeHeight, BarcodeReader, BarcodeRecord
from blitzid.reading.consistency import (
    BarcodeComparison,
    ConsistencyReport,
    FieldComparison,
    PhotoComparison,
    cross_check,
    document_photo,
)
from blitzid.reading.document import DocumentCropper, QualityReport
from blitzid.reading.forensics import (
    CopyMoveSignal,
    ElaSignal,
    FileMetadata,
    ForensicsReport,
    JpegGridSignal,
    SuspectRegion,
    analyze_forensics,
)
from blitzid.reading.mrz import MRZReader, MRZRecord, MRZWarning, printed_lines
from blitzid.reading.ocr import OCRText, RapidOCRReader
from blitzid.reading.structurize import (
    ExtractedField,
    StructuredOCR,
    StructuredOCRReader,
)

FaceDetectorError = BlitzIDError
ModelDownloadError = ModelError
ImageLoadError = ImageError
ImageProcessingError = ImageError
InvalidParameterError = BlitzIDError

__all__ = [
    "LIVENESS_ACTIONS",
    "MOTION_METRICS",
    "MOTION_THRESHOLDS",
    "AntiSpoofReader",
    "AntiSpoofResult",
    "BarcodeComparison",
    "BarcodeError",
    "BarcodeHeight",
    "BarcodeReader",
    "BarcodeRecord",
    "BlitzIDError",
    "ConsistencyReport",
    "CopyMoveSignal",
    "DetectionMetrics",
    "DocumentCropper",
    "ElaSignal",
    "ExtractedField",
    "Face",
    "FaceAttributeReader",
    "FaceAttributes",
    "FaceDetectorDNN",
    "FaceDetectorError",
    "FaceVerificationError",
    "FaceVerifier",
    "FieldComparison",
    "FileMetadata",
    "ForensicsReport",
    "ImageError",
    "ImageLoadError",
    "ImageProcessingError",
    "InvalidParameterError",
    "JpegGridSignal",
    "LivenessAction",
    "MRZError",
    "MRZReader",
    "MRZRecord",
    "MRZWarning",
    "ModelDownloadError",
    "ModelError",
    "MotionEvidence",
    "OCRText",
    "PhotoComparison",
    "QualityReport",
    "RapidOCRReader",
    "StructuredOCR",
    "StructuredOCRReader",
    "SuspectRegion",
    "VerificationResult",
    "analyze_forensics",
    "crop_with_padding",
    "cross_check",
    "document_photo",
    "pick_face",
    "printed_lines",
    "verify_action",
]
