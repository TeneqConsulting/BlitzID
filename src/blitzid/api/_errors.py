"""Small HTTP error builder carrying a stable machine-readable code."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

__all__ = ["api_error"]


def api_error(
    status_code: int,
    code: str,
    message: str,
    *,
    headers: dict[str, str] | None = None,
    details: dict[str, Any] | None = None,
) -> HTTPException:
    """Build an HTTPException whose detail is the error envelope."""
    detail: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        detail["details"] = details
    return HTTPException(status_code, detail, headers=headers)
