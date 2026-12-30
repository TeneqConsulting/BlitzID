"""OpenAPI request-body schemas for multipart upload endpoints."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, get_args

from .analysis import AnalysisType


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
                "image": _binary_field(
                    "Image",
                    "Photo of a document or ID (JPEG, PNG, WebP, BMP, or TIFF).",
                ),
                "types": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(get_args(AnalysisType))},
                    "minItems": 1,
                    "title": "Types",
                    "description": (
                        "One or more analysis types. Repeat the field or send a "
                        "comma-separated list, for example `ocr,mrz`. Each "
                        "requested type returns its own named block in the result."
                    ),
                    "examples": [["ocr", "mrz"]],
                },
                "include_crops": {
                    "type": "boolean",
                    "title": "Include Crops",
                    "description": (
                        "Include base64 JPEG face crops in `face` results "
                        "(default true)."
                    ),
                    "default": True,
                },
                "include_raw_text": {
                    "type": "boolean",
                    "title": "Include Raw Text",
                    "description": (
                        "Include the OCR text given to the model in `structured` "
                        "results (default false)."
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
                "image": _binary_field(
                    "Image",
                    "Photo of a document (JPEG, PNG, WebP, BMP, or TIFF).",
                ),
                "side": {
                    "type": "string",
                    "enum": ["front", "back", "unknown"],
                    "title": "Side",
                    "description": (
                        "Which side of the document: `front`, `back`, or `unknown`."
                    ),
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
                    "Image1",
                    "First photo (JPEG, PNG, WebP, BMP, or TIFF). Comparison is "
                    "symmetric.",
                ),
                "image2": _binary_field(
                    "Image2",
                    "Second photo (JPEG, PNG, WebP, BMP, or TIFF). Comparison is "
                    "symmetric.",
                ),
                "threshold": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "null"},
                    ],
                    "title": "Threshold",
                    "description": (
                        "Score from -1 to 1 needed to return `verified: true`; "
                        "omit to use the default threshold."
                    ),
                },
                "face1_bbox": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "title": "Face1 Bbox",
                    "description": "Face to use from `image1`, as `x,y,w,h` pixels.",
                },
                "face2_bbox": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "title": "Face2 Bbox",
                    "description": "Face to use from `image2`, as `x,y,w,h` pixels.",
                },
                "include_crops": {
                    "type": "boolean",
                    "title": "Include Crops",
                    "description": (
                        "Include base64 JPEG face crops in `faces.image1` and "
                        "`faces.image2` (default true)."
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
                    "description": (
                        "The `challenge_id` returned by `POST /v1/liveness/challenge`."
                    ),
                },
                "frame1": _binary_field("Frame1", "First of three frames."),
                "frame2": _binary_field(
                    "Frame2",
                    "Second of three frames; checked for a usable face and size only.",
                ),
                "frame3": _binary_field(
                    "Frame3",
                    "Last frame; compared with the first to decide the result.",
                ),
            },
            "type": "object",
            "required": ["challenge_id", "frame1", "frame2", "frame3"],
            "title": "LivenessFrames",
        },
    }
)
