"""Date coercion shared by the reading pipeline.

Alongside the pipeline's ISO 8601, ``DD.MM.YYYY``, and ``DD/MM/YYYY``
shapes, the AAMVA
barcode reader feeds MMDDYYYY (U.S.) and CCYYMMDD (Canada) date
elements through these formats; ``%m%d%Y`` is tried first so a string
valid in both shapes (a US date) keeps the US reading.
"""

from __future__ import annotations

import contextlib
from datetime import date, datetime
from typing import overload

__all__ = ["parse_date", "parse_mrz_date"]

_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%m%d%Y", "%Y%m%d")


@overload
def parse_date(value: str) -> date | str: ...


@overload
def parse_date(value: date) -> date: ...


@overload
def parse_date(value: object) -> object: ...


def parse_date(value: object) -> object:
    """Parse an exact supported date string; return other values unchanged."""
    if not isinstance(value, str):
        return value
    for fmt in _DATE_FORMATS:
        with contextlib.suppress(ValueError):
            parsed = datetime.strptime(value, fmt).date()
            if parsed.strftime(fmt) == value:
                return parsed
    return value


def parse_mrz_date(raw: str, *, expiry: bool, today: date | None = None) -> date | None:
    """Parse a raw ``YYMMDD`` MRZ date.

    Expiry dates land in the 2000s. Birth dates take the most recent
    century that does not put the date after *today* (or the current
    local date when *today* is omitted).
    """
    if len(raw) != 6 or not raw.isdigit():
        return None
    yy, mm, dd = int(raw[:2]), int(raw[2:4]), int(raw[4:])
    try:
        parsed = date(2000 + yy, mm, dd)
    except ValueError:
        return None
    reference = today or date.today()
    if not expiry and parsed > reference:
        try:
            return date(1900 + yy, mm, dd)
        except ValueError:
            return None
    return parsed
