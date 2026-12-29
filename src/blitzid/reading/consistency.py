"""Cross-check printed document fields against the machine-readable zone.

Every identity document stores its data twice: once as printed text
(the ``structured`` section's view of it) and once in the code strip at
the bottom, the lines of letters and ``<`` built for machines (the
``mrz`` section, whose check digits are validated on parse). This
module compares the two copies field by field and reports where they
disagree. A disagreement is either a camera misread or an altered
document, and both deserve a second look. The code strip is the
trustworthy copy: the printed side has been through OCR and a model,
and every row keeps its value and confidence next to the code strip's.

The report also carries photo-vs-document rows: the document portrait's
predicted age band and gender against the document's birth date and sex
marker. Those rows are advisory by nature (a coarse model over one
photo), so a disagreement means retake or human review, never an
automatic rejection. Attributes are not compared beyond age and gender.

Pure functions over already-parsed records: no models, no I/O.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Literal

from blitzid._dates import parse_date, parse_mrz_date
from blitzid.face._attributes import FaceAttributes
from blitzid.reading.barcode import BarcodeRecord
from blitzid.reading.mrz import MRZRecord
from blitzid.reading.structurize import StructuredOCR

__all__ = [
    "BarcodeComparison",
    "ConsistencyReport",
    "FieldComparison",
    "PhotoComparison",
    "cross_check",
    "document_photo",
]

Verdict = Literal["match", "partial", "mismatch", "unavailable"]

_COMPARED_FIELDS = (
    "document_number",
    "date_of_birth",
    "date_of_expiry",
    "surname",
    "given_names",
    "sex",
)

_PRINTED_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "date_of_birth": ("date_of_birth", "birth_date"),
        "date_of_expiry": ("date_of_expiry", "expiry_date"),
    }
)

_MRZ_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        "date_of_birth": "birth_date",
        "date_of_expiry": "expiry_date",
    }
)

_NAME_FIELDS = frozenset({"surname", "given_names"})

_BAND_TOLERANCE = 10
_PHOTO_SEXES: Mapping[str, str] = MappingProxyType({"Male": "M", "Female": "F"})


def _photo_rows(
    photo: FaceAttributes | None,
    mrz: MRZRecord | None,
    printed: dict[str, tuple[str | None, float | None]],
    today: date,
) -> list[PhotoComparison]:
    """Build the photo-vs-document rows (age and sex)."""
    if photo is None:
        return []
    birth = _document_birth(mrz, printed, today)
    age = None if birth is None else _age_in_years(birth, today)
    document_sex = (mrz.sex if mrz is not None else None) or printed["sex"][0]
    return [
        PhotoComparison(
            field="age",
            verdict="unavailable" if age is None else _age_verdict(age, photo.age),
            document_value=None if age is None else str(age),
            photo_value=photo.age,
            photo_confidence=photo.age_confidence,
        ),
        PhotoComparison(
            field="sex",
            verdict=_sex_verdict(document_sex, photo.gender),
            document_value=document_sex,
            photo_value=_PHOTO_SEXES.get(photo.gender),
            photo_confidence=photo.gender_confidence,
        ),
    ]


def _document_birth(
    mrz: MRZRecord | None,
    printed: dict[str, tuple[str | None, float | None]],
    today: date,
) -> date | None:
    """The document's birth date: the code strip's, else the printed one."""
    birth = (
        _mrz_date(mrz.birth_date, expiry=False, today=today)
        if mrz is not None
        else None
    )
    if birth is not None:
        return birth
    raw = printed["date_of_birth"][0]
    return _printed_date(raw) if raw else None


def _age_in_years(birth: date, today: date) -> int:
    return (
        today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))
    )


def _age_verdict(age: int, band: str) -> Verdict:
    """Compare an exact age to a predicted band, one band of slack.

    The slack absorbs the model's coarseness and the fact that document
    portraits age at issue time: a ten-year-old passport legitimately
    shows a younger face than today's birth date implies.
    """
    bounds = _band_bounds(band)
    if bounds is None:
        return "unavailable"
    low, high = bounds
    if low <= age <= high:
        return "match"
    if low - _BAND_TOLERANCE <= age <= high + _BAND_TOLERANCE:
        return "partial"
    return "mismatch"


def _band_bounds(band: str) -> tuple[int, int] | None:
    """Map an age band like ``"20-29"`` or ``"70+"`` to inclusive bounds."""
    if band.endswith("+"):
        head = band[:-1]
        return (int(head), 200) if head.isdigit() else None
    low, sep, high = band.partition("-")
    if sep and low.isdigit() and high.isdigit():
        return int(low), int(high)
    return None


def _sex_verdict(document_sex: str | None, gender: str | None) -> Verdict:
    """Compare the document's sex marker to the predicted gender."""
    if not document_sex or not gender:
        return "unavailable"
    if document_sex == "X":
        return "partial"
    expected = _PHOTO_SEXES.get(gender)
    if expected is None:
        return "unavailable"
    return "match" if document_sex == expected else "mismatch"


@dataclass(frozen=True)
class FieldComparison:
    """One field's agreement between the two on-document copies.

    Attributes:
        field: Compared field name, e.g. ``"date_of_birth"``.
        verdict: ``"match"``, ``"partial"`` (names share only some
            words), ``"mismatch"``, or ``"unavailable"`` (a side holds
            no usable value, so nothing was compared).
        code_value: The code strip's value (the trustworthy copy; dates
            normalized to ISO 8601).
        printed_value: The printed side's value.
        printed_confidence: The model's confidence for the printed
            value.
    """

    field: str
    verdict: Verdict
    code_value: str | None
    printed_value: str | None
    printed_confidence: float | None


@dataclass(frozen=True)
class PhotoComparison:
    """One photo attribute checked against the document's data.

    Attributes:
        field: ``"age"`` or ``"sex"``.
        verdict: ``"match"``, ``"partial"`` (close to the document,
            within the model's tolerance), ``"mismatch"``, or
            ``"unavailable"`` (a side holds no usable value).
        document_value: The document's value — exact age in years for
            ``"age"``, the sex marker (M/F/X) for ``"sex"``. This is
            the trustworthy side.
        photo_value: The photo model's value (age band for age rows,
            normalized sex ``M``/``F`` for sex rows).
        photo_confidence: The photo model's softmax score for it.
    """

    field: str
    verdict: Verdict
    document_value: str | None
    photo_value: str | None
    photo_confidence: float | None


@dataclass(frozen=True)
class BarcodeComparison:
    """One field's agreement between the barcode and the other copies.

    Attributes:
        field: Compared field name, e.g. ``"date_of_birth"`` or
            ``"license_number"``.
        verdict: ``"match"``, ``"partial"``, ``"mismatch"``, or
            ``"unavailable"`` (a side holds no usable value).
        barcode_value: The PDF417/AAMVA side's value (machine-read,
            checksummed — a trustworthy copy).
        printed_value: The printed (visual-zone) value, when the
            structured extraction recovered one.
        printed_confidence: The extraction confidence for the printed
            value.
        code_value: The code strip's value for the same field, when the
            document also carries an MRZ that holds it.
    """

    field: str
    verdict: Verdict
    barcode_value: str | None
    printed_value: str | None
    printed_confidence: float | None
    code_value: str | None = None


@dataclass(frozen=True)
class ConsistencyReport:
    """Comparison of the on-document copies and of the portrait photo.

    Attributes:
        comparisons: One row per compared field between the printed
            text and the code strip. Empty when there is no MRZ or all
            rows would be unavailable.
        photo_comparisons: The photo-vs-document rows (age, sex).
            Empty when no photo attributes were supplied or all rows
            would be unavailable.
        barcode_comparisons: The barcode-vs-printed rows (and barcode
            vs code strip where both exist). Empty when the document
            carries no barcode or all rows would be unavailable.
        consistent: False when any row in any block is a mismatch or
            when there is no usable comparison evidence. Partial
            matches stay visible in the rows but leave this flag true.
    """

    comparisons: tuple[FieldComparison, ...]
    photo_comparisons: tuple[PhotoComparison, ...]
    consistent: bool
    barcode_comparisons: tuple[BarcodeComparison, ...] = ()
    document_consistent: bool = True
    photo_consistent: bool = True


def document_photo(attributes: Sequence[FaceAttributes]) -> FaceAttributes | None:
    """The document portrait's attributes: its highest-confidence face.

    A document photo holds exactly one portrait, so the most
    confidently detected face is the portrait; stray background faces
    score lower. Pass the result as :func:`cross_check`'s ``photo``.

    Args:
        attributes: Per-face attribute predictions, e.g.
            :meth:`FaceAttributeReader.read_faces` output.

    Returns:
        The portrait's attributes, or None when no face was found.
    """
    return max(attributes, key=lambda item: item.confidence) if attributes else None


#: Barcode (AAMVA) fields compared against the printed side, and where
#: the code strip holds them too. US/Canadian licenses carry no MRZ;
#: Canadian DL/ID cards may carry both copies.
_BARCODE_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "date_of_birth": ("birth_date",),
        "date_of_expiry": ("expiry_date",),
        "surname": ("family_name",),
        "given_names": ("given_name", "middle_name"),
        "sex": ("sex",),
        "license_number": ("license_number",),
    }
)
_BARCODE_PRINTED_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        # The structured prompt's serial field holds the license
        # number on driver's licenses.
        "license_number": ("document_number",),
        "given_names": ("given_names",),
    }
)
_BARCODE_MRZ_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        "date_of_birth": "birth_date",
        "date_of_expiry": "expiry_date",
        "surname": "surname",
        "given_names": "given_names",
        "sex": "sex",
        # The MRZ document number is a different field from the DL
        # customer id; comparing them would manufacture mismatches.
    }
)


def _barcode_rows(
    barcode: BarcodeRecord,
    printed: dict[str, tuple[str | None, float | None]],
    mrz: MRZRecord | None,
    today: date,
) -> list[BarcodeComparison]:
    """Build the barcode-vs-printed rows (with the strip value where held)."""
    rows: list[BarcodeComparison] = []
    for field, sources in _BARCODE_FIELDS.items():
        barcode_value = _barcode_value(barcode, sources)
        printed_value, confidence = printed.get(
            _barcode_printed_field(field), (None, None)
        )
        code_value: str | None = None
        if mrz is not None and field in _BARCODE_MRZ_FIELDS:
            raw_mrz_value = getattr(mrz, _BARCODE_MRZ_FIELDS[field]) or None
            code_value = _display_mrz_value(raw_mrz_value, field, today)
        if field.startswith("date_of_"):
            verdict = _barcode_date_verdict(barcode_value, printed_value)
        elif field in _NAME_FIELDS:
            verdict = _name_verdict(barcode_value, printed_value)
        else:
            verdict = _text_verdict(barcode_value, printed_value)
        rows.append(
            BarcodeComparison(
                field=field,
                verdict=verdict,
                barcode_value=barcode_value,
                printed_value=printed_value,
                printed_confidence=confidence,
                code_value=code_value,
            )
        )
    return rows


def _barcode_printed_field(field: str) -> str:
    """The printed-side key holding *field*'s value."""
    return _BARCODE_PRINTED_ALIASES.get(field, (field,))[0]


def _barcode_value(barcode: BarcodeRecord, sources: tuple[str, ...]) -> str | None:
    """Join the barcode's source elements for one compared field."""
    parts: list[str] = []
    for name in sources:
        raw = getattr(barcode, name, None)
        if isinstance(raw, date):
            raw = raw.isoformat()
        if raw:
            parts.append(str(raw))
    return " ".join(parts) or None


def _barcode_date_verdict(
    barcode_value: str | None, printed_value: str | None
) -> Verdict:
    """Compare ISO dates from the barcode and the printed side."""
    if not barcode_value or not printed_value:
        return "unavailable"
    left = _printed_date(barcode_value)
    right = _printed_date(printed_value)
    if left is None or right is None:
        return "unavailable"
    return "match" if left == right else "mismatch"


def cross_check(
    structured: StructuredOCR,
    mrz: MRZRecord | None = None,
    photo: FaceAttributes | None = None,
    barcode: BarcodeRecord | None = None,
    today: date | None = None,
) -> ConsistencyReport:
    """Compare the printed fields and the portrait photo against the document.

    Args:
        structured: The printed side, as extracted from the document.
        mrz: The code-strip record (check digits validated). Optional —
            US/Canadian license backs carry a barcode instead.
        photo: The document portrait's predicted attributes (the
            highest-scoring face), when available.
        barcode: The decoded PDF417/AAMVA record, when the document
            carries one; its fields are compared against the printed
            side (and against the code strip where both exist).
        today: Reference date for the birth-century pivot of raw
            ``YYMMDD`` values and for exact ages. Defaults to the
            current local date.

    Returns:
        The per-field report. ``consistent`` is False when any field
        in any block disagrees outright.
    """
    today = today or date.today()
    printed = _printed_values(structured)
    rows = _drop_all_unavailable(_field_rows(mrz, printed, today))
    photo_rows = _drop_all_unavailable(_photo_rows(photo, mrz, printed, today))
    barcode_rows = (
        _drop_all_unavailable(_barcode_rows(barcode, printed, mrz, today))
        if barcode is not None
        else []
    )
    document_rows: tuple[FieldComparison | BarcodeComparison, ...] = (
        *rows,
        *barcode_rows,
    )
    document_evidence = any(
        row.verdict in {"match", "partial"} for row in document_rows
    )
    document_consistent = document_evidence and all(
        row.verdict != "mismatch" for row in document_rows
    )
    photo_consistent = all(row.verdict != "mismatch" for row in photo_rows)
    return ConsistencyReport(
        comparisons=tuple(rows),
        photo_comparisons=tuple(photo_rows),
        consistent=document_consistent and photo_consistent,
        barcode_comparisons=tuple(barcode_rows),
        document_consistent=document_consistent,
        photo_consistent=photo_consistent,
    )


def _drop_all_unavailable[RowT: (FieldComparison, PhotoComparison, BarcodeComparison)](
    rows: list[RowT],
) -> list[RowT]:
    """Suppress a block whose rows are all ``unavailable``."""
    if rows and all(row.verdict == "unavailable" for row in rows):
        return []
    return rows


def _field_rows(
    mrz: MRZRecord | None,
    printed: Mapping[str, tuple[str | None, float | None]],
    today: date,
) -> list[FieldComparison]:
    """Compare each printed field against the code-strip copy."""
    if mrz is None:
        return []
    rows = []
    for field in _COMPARED_FIELDS:
        raw_mrz_value = (
            getattr(mrz, _MRZ_FIELDS.get(field, field)) or None if mrz else None
        )
        printed_value, confidence = printed[field]
        if field in _MRZ_FIELDS:
            verdict = _date_verdict(raw_mrz_value, printed_value, field, today)
        elif field in _NAME_FIELDS:
            verdict = _name_verdict(raw_mrz_value, printed_value)
        else:
            verdict = _text_verdict(raw_mrz_value, printed_value)
        rows.append(
            FieldComparison(
                field=field,
                verdict=verdict,
                code_value=_display_mrz_value(raw_mrz_value, field, today),
                printed_value=printed_value,
                printed_confidence=confidence,
            )
        )
    return rows


def _printed_values(
    structured: StructuredOCR,
) -> dict[str, tuple[str | None, float | None]]:
    """Map each compared field to the printed side's ``(value, confidence)``."""
    values: dict[str, tuple[str | None, float | None]] = {}
    for field in _COMPARED_FIELDS:
        hit = next(
            (
                item
                for alias in _PRINTED_ALIASES.get(field, (field,))
                for item in structured.fields
                if item.name == alias
            ),
            None,
        )
        if hit is None:
            values[field] = (None, None)
            continue
        raw = hit.value.isoformat() if isinstance(hit.value, date) else hit.value
        values[field] = (raw or None, hit.confidence)
    return values


def _date_verdict(
    mrz_value: str | None, printed_value: str | None, field: str, today: date
) -> Verdict:
    if not mrz_value or not printed_value:
        return "unavailable"
    left = _mrz_date(mrz_value, expiry=field == "date_of_expiry", today=today)
    right = _printed_date(printed_value)
    if left is None or right is None:
        return "unavailable"
    return "match" if left == right else "mismatch"


def _name_verdict(mrz_value: str | None, printed_value: str | None) -> Verdict:
    if not mrz_value or not printed_value:
        return "unavailable"
    left, right = _words(mrz_value), _words(printed_value)
    if not left or not right:
        return "unavailable"
    if left == right:
        return "match"
    if left <= right or right <= left:
        return "partial"
    return "mismatch"


def _text_verdict(mrz_value: str | None, printed_value: str | None) -> Verdict:
    if not mrz_value or not printed_value:
        return "unavailable"
    return "match" if _norm(mrz_value) == _norm(printed_value) else "mismatch"


def _mrz_date(raw: str, *, expiry: bool, today: date) -> date | None:
    """Parse a raw ``YYMMDD`` code-strip date."""
    return parse_mrz_date(raw, expiry=expiry, today=today)


def _display_mrz_value(raw: str | None, field: str, today: date) -> str | None:
    """Show MRZ dates in ISO 8601 alongside printed/barcode dates."""
    if raw is None or not field.startswith("date_of_"):
        return raw
    parsed = parse_mrz_date(raw, expiry=field == "date_of_expiry", today=today)
    return parsed.isoformat() if parsed is not None else None


def _printed_date(raw: str) -> date | None:
    parsed = parse_date(raw)
    return parsed if isinstance(parsed, date) else None


def _words(value: str) -> frozenset[str]:
    return frozenset(_norm(value).split())


def _norm(value: str) -> str:
    """Uppercase, collapse whitespace, and drop trailing filler marks."""
    return " ".join(value.upper().split()).strip().rstrip("<").strip()
