"""Shared upload validation and image byte codecs for the API.

One code path for /analyze and /crop (not per-endpoint copies): bytes
are read once, checked against a pre-parse body cap (see the API body
limit middleware), checked against the size cap again here, and image
bytes are size-checked from their headers before OpenCV decodes them.
Analyze accepts images and small PDFs (page-rasterized in the worker);
the image-only validators reject PDFs elsewhere.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi import HTTPException

from blitzid._image import (
    MAX_DIMENSION,
    MIN_DIMENSION,
    preflight_encoded_image,
    validate_dimensions,
)
from blitzid.api._errors import api_error
from blitzid.api._pdf import is_pdf_bytes, pdf_page_count
from blitzid.exceptions import ImageError

ACCEPTED_IMAGE_FORMATS = "jpg/png/webp/bmp/tiff"
#: Longest side of a returned crop/face JPEG. Full-resolution 40 MP
#: crops produce multi-megabyte base64 fields and are not needed for QC.
MAX_CROP_RESPONSE_SIDE = 2400


def _check_upload_size(data: bytes, max_bytes: int) -> None:
    """Reject uploads above the byte cap."""
    if len(data) > max_bytes:
        raise api_error(
            413,
            "payload_too_large",
            f"upload exceeds the {max_bytes // (1024 * 1024)} MB limit",
        )


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    """Decode raw image bytes into a BGR array, or None if undecodable."""
    if not data:
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def _decode_reduced_image_bytes(data: bytes) -> np.ndarray | None:
    """Decode at 1/4 scale to prove the stream decodes with less work."""
    if not data:
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
    except cv2.error:
        return None


def _invalid_image_bytes() -> HTTPException:
    """Build the 400 for undecodable or out-of-bounds image bytes."""
    return api_error(
        400,
        "invalid_upload",
        "undecodable or out-of-bounds image bytes; "
        f"accepted image formats: {ACCEPTED_IMAGE_FORMATS} "
        f"({MIN_DIMENSION}-{MAX_DIMENSION} px per side)",
    )


def dims_within_bounds(img: np.ndarray) -> bool:
    """Whether the image dimensions match the library's bounds."""
    try:
        validate_dimensions(int(img.shape[1]), int(img.shape[0]))
    except ImageError:
        return False
    return True


def encoded_jpeg_dims(
    width: int, height: int, max_side: int = MAX_CROP_RESPONSE_SIDE
) -> tuple[int, int]:
    """Return the dimensions of the encoded JPEG after downscaling."""
    longest = max(height, width)
    if longest <= max_side:
        return width, height
    scale = max_side / longest
    return max(1, round(width * scale)), max(1, round(height * scale))


def encode_jpeg_b64(
    img: np.ndarray,
    *,
    max_side: int | None = MAX_CROP_RESPONSE_SIDE,
) -> str:
    """Encode a BGR array as a base64 JPEG string.

    Args:
        img: BGR array.
        max_side: Downscale so the longest side does not exceed this
            many pixels, or None to encode at full size.

    Raises:
        ImageError: If the image is empty or the JPEG encoder fails.
    """
    if img.size == 0:
        raise ImageError("cannot encode an empty image as JPEG")
    encoded = img
    if max_side is not None:
        height, width = img.shape[:2]
        longest = max(height, width)
        if longest > max_side:
            encoded = cv2.resize(
                img,
                encoded_jpeg_dims(width, height, max_side),
                interpolation=cv2.INTER_AREA,
            )
    try:
        ok, buffer = cv2.imencode(".jpg", encoded, [cv2.IMWRITE_JPEG_QUALITY, 90])
    except cv2.error as e:
        raise ImageError(f"failed to encode image as JPEG ({type(e).__name__})") from e
    if not ok:
        raise ImageError("failed to encode image as JPEG")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def validate_analyze_upload(data: bytes, max_bytes: int) -> None:
    """Validate /analyze upload bytes: images or small PDFs.

    Args:
        data: Raw upload bytes.
        max_bytes: Upload size cap in bytes.

    Raises:
        HTTPException: ``413`` above the size cap, ``400`` for
            undecodable bytes or out-of-bounds image or PDF page
            dimensions.
    """
    if is_pdf_bytes(data):
        validate_pdf_upload(data, max_bytes)
        return
    _check_upload_size(data, max_bytes)
    try:
        preflight_encoded_image(data)
    except ImageError as e:
        raise api_error(400, "invalid_upload", str(e)) from e
    # The worker decodes the full image again; here it is enough to prove
    # the stream is decodable. Reduced decode skips three quarters of the
    # DCT/IDCT work and memory. Formats without reduced decoding fall back
    # to a full decode so valid images are never rejected.
    if _decode_reduced_image_bytes(data) is None and decode_image_bytes(data) is None:
        raise _invalid_image_bytes()


def validate_pdf_upload(data: bytes, max_bytes: int) -> int:
    """Validate uploaded PDF bytes and return the page count.

    Args:
        data: Raw PDF bytes.
        max_bytes: Upload size cap in bytes.

    Returns:
        Number of pages in the PDF.

    Raises:
        HTTPException: ``413`` above the size cap, ``400`` for bytes
            that are not a readable PDF or a PDF outside the page or
            page-size bounds.
    """
    _check_upload_size(data, max_bytes)
    try:
        return pdf_page_count(data)
    except ImageError as e:
        raise api_error(400, "invalid_upload", str(e)) from e


def validate_image_upload(data: bytes, max_bytes: int) -> np.ndarray:
    """Validate uploaded image bytes and return the decoded BGR array.

    The header is checked before decoding so a small compressed image
    cannot force a large decoded allocation.

    Args:
        data: Raw image bytes.
        max_bytes: Upload size cap in bytes.

    Returns:
        The decoded image array (callers may discard it to only prove
        decodability).

    Raises:
        HTTPException: ``413`` above the size cap, ``415`` for PDF
            uploads (the image-only paths do not take PDFs), ``400`` for
            bytes no OpenCV decoder accepts or images outside the
            dimension and pixel bounds.
    """
    _check_upload_size(data, max_bytes)
    if is_pdf_bytes(data):
        raise api_error(
            415,
            "unsupported_media_type",
            "PDF uploads are not supported here; "
            f"accepted image formats: {ACCEPTED_IMAGE_FORMATS}",
        )
    try:
        preflight_encoded_image(data)
    except ImageError as e:
        raise api_error(400, "invalid_upload", str(e)) from e
    img = decode_image_bytes(data)
    if img is None or not dims_within_bounds(img):
        raise _invalid_image_bytes()
    return img
