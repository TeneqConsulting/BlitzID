"""Custom exceptions for the blitzid package."""


class BlitzIDError(Exception):
    """Base exception for all blitzid errors."""


class ModelError(BlitzIDError):
    """Model download or load failure."""


class ImageError(BlitzIDError):
    """Image loading, validation, or processing failure."""


class MRZError(BlitzIDError):
    """MRZ not found, malformed, or failed check-digit validation.

    Args:
        message: What failed and which field.
        advisory: The only failing check is the composite check digit
            while every other field validated. Callers may soften their
            policy for this case; the record itself parsed apart from
            that digit.
        record: The parsed record when validation failed only on the
            composite check digit.
    """

    def __init__(
        self,
        message: str,
        *,
        advisory: bool = False,
        record: object | None = None,
    ) -> None:
        super().__init__(message)
        self.advisory = advisory
        self.record = record


class BarcodeError(BlitzIDError):
    """PDF417 barcode not found, malformed, or failed AAMVA validation."""


class FaceVerificationError(BlitzIDError):
    """Face verification failure (no detectable face, missing landmarks)."""
