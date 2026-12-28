"""Image-only MRZ strip detection helpers.

Builds candidate code-strip rectangles from OCR line boxes or, when
generic OCR found nothing, from ink morphology on the lower half of the
image. Kept separate from :mod:`blitzid.reading.mrz` so parsing and
reader logic stay focused.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from blitzid.reading.ocr import OCRText

#: Rows shorter than this fraction of the image width are not strips.
_STRIP_MIN_WIDTH_FRACTION = 0.15


def _group_rows(
    spans: list[tuple[int, int, int, int]],
) -> list[dict[str, int]]:
    """Group ``(y1, y2, x1, x2)`` line spans into rows by vertical overlap."""
    rows: list[dict[str, int]] = []
    for y1, y2, x1, x2 in sorted(spans):
        placed = False
        for row in rows:
            overlap = min(row["y2"], y2) - max(row["y1"], y1)
            if overlap > 0.5 * min(row["y2"] - row["y1"], y2 - y1):
                row["y1"] = min(row["y1"], y1)
                row["y2"] = max(row["y2"], y2)
                row["x1"] = min(row["x1"], x1)
                row["x2"] = max(row["x2"], x2)
                placed = True
                break
        if not placed:
            rows.append({"y1": y1, "y2": y2, "x1": x1, "x2": x2})
    return rows


def _strip_rects_from_texts(
    img: NDArray[np.uint8], texts: list[OCRText]
) -> list[tuple[int, int, int, int]]:
    """Candidate MRZ strip rectangles, built from the OCR line boxes.

    The bottom-most rows of merged line boxes become strips — even
    rows whose text failed the MRZ shape filter, since the dedicated
    recognizer re-reads the pixels and is not bound by what the
    generic OCR tokenized.
    """
    height, width = img.shape[:2]
    if not texts:
        return []
    spans = [
        (
            text.bbox[1],
            text.bbox[1] + max(text.bbox[3], 1),
            text.bbox[0],
            text.bbox[0] + max(text.bbox[2], 1),
        )
        for text in texts
    ]
    rows = _group_rows(spans)
    bottom = [row for row in rows if row["y1"] >= 0.5 * height]
    if len(bottom) < 2:
        bottom = rows
    minimum = max(60.0, _STRIP_MIN_WIDTH_FRACTION * width)
    strips = [row for row in bottom if row["x2"] - row["x1"] >= minimum]
    return [
        (
            row["x1"],
            row["y1"],
            row["x2"],
            row["y2"],
        )
        for row in strips[-3:]
    ]


def _ink_band_rects(img: NDArray[np.uint8]) -> list[tuple[int, int, int, int]]:
    """Candidate strip rectangles from ink alone (OCR found nothing).

    A blackhat morphological pass over the lower half of the image
    merges MRZ characters into text-line blobs even when the generic
    OCR pass missed the strip entirely; the bands feed the dedicated
    recognizer, and the check digits still gate the result.
    """
    height, width = img.shape[:2]
    top = max(0, height - int(height * 0.55))
    zone = img[top:, :]
    gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)
    blackhat = cv2.blur(blackhat, (3, 3))
    threshold, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = (blackhat > max(float(threshold), 8.0)).astype(np.uint8)
    closed = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    )
    ink = closed.sum(axis=1, dtype=np.int64)
    active = ink >= max(3, int(0.02 * width))
    minimum = max(60.0, _STRIP_MIN_WIDTH_FRACTION * width)
    return _active_row_bands(closed, active, top, minimum)[-3:]


def _active_row_bands(
    closed: NDArray[Any],
    active: NDArray[np.bool_],
    top: int,
    minimum: float,
) -> list[tuple[int, int, int, int]]:
    """Rectangles for the horizontal runs of ink-active rows."""
    bands: list[tuple[int, int, int, int]] = []
    start = None
    for index, on in enumerate(active):
        if on and start is None:
            start = index
        elif not on and start is not None:
            bands.extend(
                _wide_band(closed[start:index], top + start, top + index, minimum)
            )
            start = None
    if start is not None:
        bands.extend(
            _wide_band(closed[start:], top + start, top + len(active), minimum)
        )
    return bands


def _wide_band(
    rows: NDArray[Any], top: int, bottom: int, minimum: float
) -> list[tuple[int, int, int, int]]:
    """The rectangle for one ink row-run, when it is wide enough to be a strip."""
    if bottom - top < 6:
        return []
    cols = np.where(rows.any(axis=0))[0]
    if cols.size and cols[-1] - cols[0] >= minimum:
        return [(int(cols[0]), top, int(cols[-1]), bottom)]
    return []
