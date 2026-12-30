"""Pydantic models for the shared API error envelope."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """What failed and what to do next."""

    code: str = Field(description="Stable error code for programmatic handling.")
    message: str = Field(
        description="Plain description of the failure and the next step."
    )
    details: dict[str, Any] | None = Field(
        default=None, description="Optional field-level context for the error."
    )


class ErrorResponse(BaseModel):
    """Envelope returned for every failed request."""

    error: ErrorDetail = Field(description="The failure details.")
