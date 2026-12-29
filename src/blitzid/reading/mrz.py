"""MRZReader — ICAO 9303 machine-readable zone reading.

Selects MRZ lines from OCR text, validates them via ICAO 9303 check
digits plus the letter-only fields (document code, issuer, nationality),
and parses TD1 (3x30, ID cards), TD2 (2x36), and TD3 (2x44, passports)
layouts into :class:`MRZRecord` fields. Runs on top of the core
RapidOCRReader. Obvious OCR confusions are resolved before
validation: each field's alphabet determines the character (0/O, 1/I,
2/Z, 5/S, 6/G, 8/B), and the check digits then gate the result, so a
wrong guess still raises. A zone that does not validate raises
:class:`~blitzid.exceptions.MRZError` with the failing field; nothing
is invented or partially repaired. One check digit is never required:
ICAO fills the document-number check position with ``"<"`` for numbers
longer than the field (overflow in the optional-data field); the
composite check digit still covers the full number. When a composite
check digit fails while every other field validated, the parser returns
the record with a structured ``warning`` object, preferring a fully
valid candidate group when one exists.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

from blitzid._image import ImageInput, load_image
from blitzid.exceptions import BlitzIDError, ModelError, MRZError
from blitzid.reading._mrz_rec import MRZRecognizer
from blitzid.reading._mrz_strip import _ink_band_rects, _strip_rects_from_texts
from blitzid.reading.ocr import OCRText, RapidOCRReader

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["MRZReader", "MRZRecord", "MRZWarning", "printed_lines"]

_CHARSET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_WEIGHTS = (7, 3, 1)
_LINE_COUNT: Mapping[int, int] = MappingProxyType({30: 3, 36: 2, 44: 2})
#: Only the bottom-most N shape-matching lines per layout are tried.
MAX_MRZ_CANDIDATE_LINES = 12
#: Failed candidate messages included in the final error (the rest are counted).
MAX_MRZ_ERROR_DETAILS = 5
#: The bottom fraction of the image searched first for the code strip
#: (TD1/TD2/TD3 zones all sit in the lower third of their documents;
#: ~25% faster than a full-image OCR pass). A failed zone read falls
#: back to the full image, so the fast path never changes the result.
MRZ_ZONE_FRACTION = 0.40

# Obvious OCR confusions: one-to-one between digits and the letters
# they are misread from. A digit in a letters-only field can only be
# its paired letter, and the other way around.
_OCR_TO_LETTERS = str.maketrans("012586", "OIZSBG")
_OCR_TO_DIGITS = str.maketrans("OIZSBG", "012586")


@dataclass(frozen=True)
class MRZWarning:
    """Structured advisory attached when only the composite digit failed.

    Attributes:
        code: Stable warning code, ``"mrz_composite_mismatch"``.
        advisory: Always True: the record fields validated; only the
            composite check digit disagreed.
        message: Human-readable mismatch summary.
    """

    message: str
    code: Literal["mrz_composite_mismatch"] = "mrz_composite_mismatch"
    advisory: bool = True


@dataclass(frozen=True)
class MRZRecord:
    """Parsed ICAO 9303 machine-readable zone.

    Attributes:
        mrz_type: "TD1", "TD2", or "TD3".
        document_code: Two-character document code, e.g. "P<" or "I<".
        issuer: Three-character issuing state code.
        document_number: Document number, fillers stripped. Numbers
            longer than the field keep their overflow at the start of
            ``optional_data1`` (ICAO extended-number convention).
        birth_date: Birth date as YYMMDD.
        sex: "M", "F", or "X" (MRZ "<" normalized).
        expiry_date: Expiry date as YYMMDD.
        nationality: Three-character nationality code.
        surname: Primary identifier, fillers as spaces.
        given_names: Secondary identifier, fillers as spaces.
        optional_data1: First optional field (TD3: personal number),
            cleaned of ``<`` fillers and any extended document-number
            overflow/check-digit prefix.
        optional_data2: Second optional field (TD1), cleaned if non-empty.
        warning: Structured advisory when only the composite check digit
            failed, otherwise None.
    """

    mrz_type: str
    document_code: str
    issuer: str
    document_number: str
    birth_date: str
    sex: str
    expiry_date: str
    nationality: str
    surname: str
    given_names: str
    optional_data1: str
    optional_data2: str = ""
    warning: MRZWarning | None = None


def _char_value(ch: str) -> int:
    """ICAO 9303 character value: '<' is 0, digits 0-9, letters 10-35."""
    if ch == "<":
        return 0
    if ch.isdigit():
        return int(ch)
    return ord(ch) - ord("A") + 10


def _check_digit(text: str) -> int:
    """Compute the ICAO 9303 check digit (7-3-1 weighting, mod 10)."""
    return sum(_char_value(ch) * _WEIGHTS[idx % 3] for idx, ch in enumerate(text)) % 10


def _verify(label: str, text: str, expected: str) -> None:
    """Verify a printed check digit against the computed one.

    Args:
        label: Field name for the error message.
        text: The field the check digit covers.
        expected: The printed check digit character.

    Raises:
        MRZError: If the printed digit does not match the computed one.
    """
    if expected == "<" and not text.strip("<"):
        return
    digit = _fix_digits(expected)
    computed = _check_digit(text)
    if not digit.isdigit() or computed != int(digit):
        raise MRZError(
            f"{label} check digit mismatch: printed {expected!r}, computed {computed}"
        )


def _verify_document_number(
    label: str, text: str, expected: str, optional_data: str
) -> tuple[str, str | None]:
    """Validate a document number and return its full logical value.

    ICAO 9303 TD1/TD2: a number longer than its field puts overflow and
    a full-number check digit at the start of optional data, and fills
    the primary check position with ``"<"``. The check digit follows the
    overflow characters; whatever follows it is optional data behind
    fillers or a separator (real issuers pack extra fields there). Every
    consistent split of the optional field is checked and exactly one
    must validate — none or several are reported, never guessed. The
    returned value excludes the check digit, which is verified against
    the reconstructed number. Returns ``(document_number, remaining)``;
    ``remaining`` is the cleaned optional data after the overflow and
    check digit (None when the document number is not extended).

    Raises:
        MRZError: If either printed check does not match the computed one,
            the filler form has no overflow, the overflow has no check,
            no split checks out, or several splits check out.
    """
    if expected == "<":
        extended = optional_data.rstrip("<")
        if len(extended) < 2:
            raise MRZError(f"{label} extended form requires overflow and a check digit")
        base = text.rstrip("<")
        valid: list[int] = []
        for split in range(1, len(extended)):
            digit = _fix_digits(extended[split])
            remainder = extended[split + 1 :]
            if not digit.isdigit() or (remainder and not remainder.startswith("<")):
                continue
            if _check_digit(base + extended[:split]) == int(digit):
                valid.append(split)
        if not valid:
            raise MRZError(
                f"{label} check digit mismatch: "
                f"printed {extended[-1]!r}, "
                f"computed {_check_digit(base + extended[:-1])}"
            )
        if len(valid) > 1:
            raise MRZError(
                f"{label} check digit ambiguous: "
                f"{len(valid)} consistent overflow splits"
            )
        remainder = extended[valid[0] + 1 :]
        return base + extended[: valid[0]], _clean_optional(remainder)
    _verify(label, text, expected)
    return text.rstrip("<"), None


def _clean_optional(raw: str) -> str:
    """Strip leading/trailing ``<`` fillers while keeping internal ones."""
    return raw.strip("<")


def _fix_letters(code: str) -> str:
    """Undo digit confusions in a letters-only field (0/O, 1/I, ...)."""
    return code.translate(_OCR_TO_LETTERS)


def _fix_digits(code: str) -> str:
    """Undo letter confusions in a digits-only field (O/0, I/1, ...)."""
    return code.translate(_OCR_TO_DIGITS)


def _verify_letters(label: str, code: str) -> str:
    """Resolve and verify a letters-only MRZ field (fillers tolerated).

    A digit in a letters-only field (document code, issuer,
    nationality, names, sex) is an OCR confusion and can only be its
    paired letter (0/O, 1/I, 2/Z, 5/S, 6/G, 8/B), so it is mapped
    back first. Trailing '<' fillers are ignored, so "UTO" and "UT<"
    both pass; the field must still contain at least one letter.

    Returns:
        The normalized field.

    Raises:
        MRZError: If the normalized *code* contains a non-letter.
    """
    code = _fix_letters(code)
    letters = code.rstrip("<")
    if not letters or not all(ch in _LETTERS for ch in letters):
        raise MRZError(f"invalid {label}")
    return code


def _verify_date(label: str, yymmdd: str) -> str:
    """Resolve and verify a YYMMDD MRZ date is a real calendar date.

    Letters in a digits-only field are OCR confusions (O/0, I/1, ...)
    and are mapped back first.

    Returns:
        The normalized date field.

    Raises:
        MRZError: If the field is not a real calendar date.
    """
    yymmdd = _fix_digits(yymmdd)
    try:
        datetime.strptime(yymmdd, "%y%m%d")
    except ValueError as e:
        raise MRZError(f"invalid {label}: not a real date") from e
    return yymmdd


def _fillers_to_spaces(text: str) -> str:
    """Turn '<' fillers into single spaces, dropping empty parts."""
    return " ".join(part for part in text.split("<") if part)


def _verify_name(label: str, field: str) -> str:
    """Resolve OCR confusions and verify a name field's alphabet.

    Names may contain single '<' fillers inside the field (a filler in
    the middle of a name is a space) and '<<' as the surname/given-name
    separator. Digits can only be their paired OCR confusion; anything
    else (including unmapped digits such as 3, 4, 7, 9) is rejected.

    Raises:
        MRZError: If the field contains a non-letter after confusion
            repair, or has no letters at all.
    """
    fixed = _fix_letters(field)
    letters = fixed.replace("<", "")
    if not letters or not all(ch in _LETTERS for ch in letters):
        raise MRZError(f"invalid {label}")
    return fixed


def _parse_name(field: str) -> tuple[str, str]:
    """Split a name field into ``(surname, given_names)``."""
    surname, _, given = field.partition("<<")
    return _fillers_to_spaces(surname), _fillers_to_spaces(given)


def _normalize_sex(sex: str) -> str:
    """Map an MRZ sex character to "M", "F", or "X".

    Digit confusions (0/O, ...) are mapped back first.

    Raises:
        MRZError: If the character is not M, F, or "<".
    """
    sex = _fix_letters(sex)
    if sex not in {"M", "F", "<"}:
        raise MRZError("invalid sex character")
    return "X" if sex == "<" else sex


def _normalize_mrz_line(text: str) -> str:
    """Normalize one OCR line for code-strip candidate matching."""
    return text.replace(" ", "").upper()


def _is_mrz_line(text: str) -> bool:
    """Whether *text* could be one MRZ line (charset, length, content)."""
    return (
        len(text) in _LINE_COUNT
        and all(ch in _CHARSET for ch in text)
        and bool(text.strip("<"))
    )


def _select_mrz_lines(texts: list[OCRText]) -> Iterator[list[str]]:
    """Yield candidate MRZ line groups, bottom-most first.

    Candidates are lines of exactly 30, 36, or 44 characters over the
    MRZ charset, re-assembled top-to-bottom by bbox y (the reader sorts
    by confidence, not position). MRZ lines are the bottom of the
    document, so only the bottom-most ``MAX_MRZ_CANDIDATE_LINES`` lines
    per layout are considered. That bound matters: all combinations of
    attacker-controlled OCR lines would otherwise be cubic (a page of
    100 matching lines is 161,700 parse attempts, 500 is 20.7 M).
    """
    candidates: list[tuple[int, str]] = []
    for text in texts:
        line = _normalize_mrz_line(text.text)
        if _is_mrz_line(line):
            candidates.append((text.bbox[1], line))
    candidates.sort()
    for length, count in _LINE_COUNT.items():
        group = [(y, text) for y, text in candidates if len(text) == length]
        group = group[-MAX_MRZ_CANDIDATE_LINES:]
        for combo in combinations(reversed(group), count):
            yield [text for _, text in sorted(combo)]


def _track_failed_candidate(
    exc: MRZError, errors: list[str], advisory_record: MRZRecord | None
) -> MRZRecord | None:
    """Record one failed candidate, keeping the first advisory record."""
    if exc.advisory and isinstance(exc.record, MRZRecord):
        return advisory_record or replace(
            exc.record, warning=MRZWarning(message=str(exc))
        )
    message = str(exc)
    if message not in errors and len(errors) < MAX_MRZ_ERROR_DETAILS:
        errors.append(message)
    return advisory_record


def _mrz_failure(errors: list[str], attempts: int) -> MRZError:
    """Build the error when no candidate group validated."""
    if not errors:
        return MRZError("no MRZ found among OCR text lines")
    summary = "; ".join(errors)
    remaining = attempts - len(errors)
    if remaining > 0:
        summary += f"; {remaining} more candidate(s) failed"
    return MRZError(f"no valid MRZ: {summary}")


def _read_mrz(texts: list[OCRText]) -> MRZRecord:
    """Parse the first candidate MRZ line group that validates.

    An advisory candidate (only the composite digit failed) is kept as a
    fallback, but later fully valid candidates still win.

    Raises:
        MRZError: If there is no candidate group or none validates.
    """
    errors: list[str] = []
    advisory_record: MRZRecord | None = None
    attempts = 0
    for lines in _select_mrz_lines(texts):
        attempts += 1
        try:
            return _parse(lines)
        except MRZError as e:
            advisory_record = _track_failed_candidate(e, errors, advisory_record)
    if advisory_record is not None:
        return advisory_record
    raise _mrz_failure(errors, attempts)


def printed_lines(texts: Sequence[OCRText]) -> list[OCRText]:
    """Keep the visual-zone lines, excluding only a validated code strip.

    Shape matching alone would discard grouped printed serials and
    headings, so lines are dropped only when they belong to an MRZ
    candidate group that actually validates. Use this to keep a
    validated machine-readable zone out of printed-text processing
    (e.g. the structured-extraction prompt, where code-strip values
    would be glued into printed fields).

    Args:
        texts: Text lines as returned by :meth:`RapidOCRReader.read`.

    Returns:
        The lines that are not part of the validated code strip.
    """
    machine_lines: set[str] = set()
    advisory_lines: list[str] | None = None
    for lines in _select_mrz_lines(list(texts)):
        try:
            _parse(lines)
        except MRZError as e:
            if e.record is not None and advisory_lines is None:
                advisory_lines = lines
            continue
        machine_lines.update(lines)
        break
    if not machine_lines and advisory_lines is not None:
        machine_lines.update(advisory_lines)
    return [
        text for text in texts if _normalize_mrz_line(text.text) not in machine_lines
    ]


def _parse(lines: Sequence[str]) -> MRZRecord:
    """Parse normalized MRZ lines, dispatching on the line layout.

    Raises:
        MRZError: If the layout is not a supported MRZ type.
    """
    sizes = [len(line) for line in lines]
    if sizes == [30, 30, 30]:
        return _parse_td1(lines[0], lines[1], lines[2])
    if sizes == [36, 36]:
        return _parse_td2(lines[0], lines[1])
    if sizes == [44, 44]:
        return _parse_td3(lines[0], lines[1])
    raise MRZError(f"unsupported MRZ line layout: {sizes}")


def _parse_td1(l1: str, l2: str, l3: str) -> MRZRecord:
    """Parse a TD1 (3x30) machine-readable zone."""
    code = _verify_letters("TD1 document code", l1[0:2])
    issuer = _verify_letters("TD1 issuer", l1[2:5])
    document_number = l1[5:14]
    doc_check = _fix_digits(l1[14])
    optional1 = l1[15:30]
    birth_date = _verify_date("TD1 birth date", l2[0:6])
    birth_check = _fix_digits(l2[6])
    expiry_date = _verify_date("TD1 expiry date", l2[8:14])
    expiry_check = _fix_digits(l2[14])
    nationality = _verify_letters("TD1 nationality", l2[15:18])
    optional2 = l2[18:29]
    parsed_document_number, remaining_optional = _verify_document_number(
        "TD1 document number", document_number, doc_check, optional1
    )
    _verify("TD1 birth date", birth_date, birth_check)
    _verify("TD1 expiry date", expiry_date, expiry_check)
    surname, given_names = _parse_name(_verify_name("TD1 name", l3))
    record = MRZRecord(
        mrz_type="TD1",
        document_code=code,
        issuer=issuer,
        document_number=parsed_document_number,
        birth_date=birth_date,
        sex=_normalize_sex(l2[7]),
        expiry_date=expiry_date,
        nationality=nationality,
        surname=surname,
        given_names=given_names,
        optional_data1=(
            _clean_optional(optional1)
            if remaining_optional is None
            else remaining_optional
        ),
        optional_data2=_clean_optional(optional2),
    )
    try:
        _verify(
            "TD1 composite",
            document_number
            + doc_check
            + optional1
            + birth_date
            + birth_check
            + expiry_date
            + expiry_check
            + optional2,
            l2[29],
        )
    except MRZError as exc:
        raise MRZError(str(exc), advisory=True, record=record) from exc
    return record


def _parse_td2(l1: str, l2: str) -> MRZRecord:
    """Parse a TD2 (2x36) machine-readable zone."""
    code = _verify_letters("TD2 document code", l1[0:2])
    issuer = _verify_letters("TD2 issuer", l1[2:5])
    document_number = l2[0:9]
    doc_check = _fix_digits(l2[9])
    nationality = _verify_letters("TD2 nationality", l2[10:13])
    birth_date = _verify_date("TD2 birth date", l2[13:19])
    birth_check = _fix_digits(l2[19])
    expiry_date = _verify_date("TD2 expiry date", l2[21:27])
    expiry_check = _fix_digits(l2[27])
    optional_data = l2[28:35]
    parsed_document_number, remaining_optional = _verify_document_number(
        "TD2 document number", document_number, doc_check, optional_data
    )
    _verify("TD2 birth date", birth_date, birth_check)
    _verify("TD2 expiry date", expiry_date, expiry_check)
    surname, given_names = _parse_name(_verify_name("TD2 name", l1[5:36]))
    record = MRZRecord(
        mrz_type="TD2",
        document_code=code,
        issuer=issuer,
        document_number=parsed_document_number,
        birth_date=birth_date,
        sex=_normalize_sex(l2[20]),
        expiry_date=expiry_date,
        nationality=nationality,
        surname=surname,
        given_names=given_names,
        optional_data1=(
            _clean_optional(optional_data)
            if remaining_optional is None
            else remaining_optional
        ),
    )
    try:
        _verify(
            "TD2 composite",
            document_number
            + doc_check
            + birth_date
            + birth_check
            + expiry_date
            + expiry_check
            + optional_data,
            l2[35],
        )
    except MRZError as exc:
        raise MRZError(str(exc), advisory=True, record=record) from exc
    return record


def _parse_td3(l1: str, l2: str) -> MRZRecord:
    """Parse a TD3 (2x44) machine-readable zone."""
    code = _verify_letters("TD3 document code", l1[0:2])
    issuer = _verify_letters("TD3 issuer", l1[2:5])
    document_number = l2[0:9]
    doc_check = _fix_digits(l2[9])
    nationality = _verify_letters("TD3 nationality", l2[10:13])
    birth_date = _verify_date("TD3 birth date", l2[13:19])
    birth_check = _fix_digits(l2[19])
    expiry_date = _verify_date("TD3 expiry date", l2[21:27])
    expiry_check = _fix_digits(l2[27])
    optional_data = l2[28:42]
    optional_check = _fix_digits(l2[42])
    _verify("TD3 document number", document_number, doc_check)
    _verify("TD3 birth date", birth_date, birth_check)
    _verify("TD3 expiry date", expiry_date, expiry_check)
    _verify("TD3 personal number", optional_data, optional_check)
    surname, given_names = _parse_name(_verify_name("TD3 name", l1[5:44]))
    record = MRZRecord(
        mrz_type="TD3",
        document_code=code,
        issuer=issuer,
        document_number=document_number.rstrip("<"),
        birth_date=birth_date,
        sex=_normalize_sex(l2[20]),
        expiry_date=expiry_date,
        nationality=nationality,
        surname=surname,
        given_names=given_names,
        optional_data1=_clean_optional(optional_data),
    )
    try:
        _verify(
            "TD3 composite",
            document_number
            + doc_check
            + birth_date
            + birth_check
            + expiry_date
            + expiry_check
            + optional_data
            + optional_check,
            l2[43],
        )
    except MRZError as exc:
        raise MRZError(str(exc), advisory=True, record=record) from exc
    return record


class MRZReader:
    """Reads the ICAO 9303 machine-readable zone from document images.

    The primary path OCRs the bottom zone of the image first (the code
    strip lives in the lower third of TD1/TD2/TD3 documents) and falls
    back to the full image when the zone holds no valid MRZ, so the
    fast path never changes the result. When generic OCR does find
    candidate lines but every group fails validation, a dedicated
    37-character CTC recognizer re-reads the strips as a last resort —
    its output goes through the same check-digit gates, and a fallback
    that still does not validate raises like the primary failure.

    Safe to share across threads when the injected OCR reader is
    thread-safe: lazy construction of the fallback recognizer is
    guarded by a lock.

    Args:
        reader: RapidOCRReader to reuse. Default-constructed when None.
        log_level: Logging level for the reader's logger.
        fast_crop: Search the bottom zone first (the default). Pass
            False to always OCR the full image.
        deep_fallback: Re-read failed strips with the dedicated MRZ
            recognizer (the default). Pass False for a hard bound on
            model usage. The weights download on first use like every
            other model.
        model_dir: Where the fallback recognizer weights live.
            Defaults to the blitzid models dir.
        allow_downloads: Whether missing fallback weights may be
            downloaded.

    Raises:
        BlitzIDError: If the rapidocr dependency is unavailable.
    """

    def __init__(
        self,
        reader: RapidOCRReader | None = None,
        log_level: int = logging.INFO,
        fast_crop: bool = True,
        deep_fallback: bool = True,
        model_dir: Path | None = None,
        allow_downloads: bool = True,
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)
        self.reader = (
            reader if reader is not None else RapidOCRReader(log_level=log_level)
        )
        self.fast_crop = fast_crop
        self.deep_fallback = deep_fallback
        self.model_dir = model_dir
        self.allow_downloads = allow_downloads
        self._fallback_lock = threading.Lock()
        self._fallback: MRZRecognizer | None = None
        self._fallback_failed = False

    def read(self, image_input: ImageInput) -> MRZRecord:
        """Read the MRZ from an image.

        Args:
            image_input: Path, NumPy array (BGR), or PIL Image.

        Returns:
            The parsed :class:`MRZRecord`; a composite-only advisory record
            is kept when no fully valid read exists.

        Raises:
            ImageError: If the image cannot be loaded or is invalid.
            ModelError: If the OCR engine returns a partial result.
            MRZError: If no MRZ is found or a check digit fails.
        """
        img = load_image(image_input, self.logger)
        zone_record: MRZRecord | None = None
        if self.fast_crop and img.shape[0] * MRZ_ZONE_FRACTION >= 32:
            zone_record = self._read_zone(img)
            if zone_record is not None and zone_record.warning is None:
                return zone_record
        try:
            return self._read_full(img)
        except MRZError:
            if zone_record is not None:
                return zone_record
            raise

    def _read_zone(self, img: NDArray[np.uint8]) -> MRZRecord | None:
        """Parse the MRZ from the bottom zone; None when it holds none."""
        height = img.shape[0]
        crop = img[int(height * (1.0 - MRZ_ZONE_FRACTION)) :, :]
        try:
            return self._read_lines(self.reader.read(crop), crop)
        except MRZError:
            self.logger.debug(
                "no valid MRZ in the bottom %.0f%% of the image; "
                "retrying the full image",
                MRZ_ZONE_FRACTION * 100,
            )
            return None

    def _read_full(self, img: NDArray[np.uint8]) -> MRZRecord:
        """Parse the MRZ from a full-image OCR pass."""
        return self._read_lines(self.reader.read(img), img)

    def parse(
        self,
        lines: list[OCRText],
        img: NDArray[np.uint8] | None = None,
    ) -> MRZRecord:
        """Parse the MRZ from already-read OCR text lines.

        Lets callers that ran :class:`RapidOCRReader` once reuse its
        output instead of running the OCR pass a second time.

        Args:
            lines: Text lines as returned by :meth:`RapidOCRReader.read`.
            img: The BGR image the lines were read from. When given,
                a parse failure triggers the dedicated recognizer
                fallback; without it, a failed parse raises directly.

        Returns:
            The parsed :class:`MRZRecord`.

        Raises:
            MRZError: If no MRZ is found or a check digit fails.
        """
        if img is None:
            record = _read_mrz(lines)
            self.logger.info("MRZ read: %s", record.mrz_type)
            return record
        return self._read_lines(lines, img)

    def _read_lines(self, lines: list[OCRText], img: NDArray[np.uint8]) -> MRZRecord:
        """Parse the lines, running the dedicated fallback on failure.

        An advisory composite-only record is a fallback rather than a
        final answer: the dedicated recognizer gets a chance to return a
        fully valid record, and the advisory record is kept if it does
        not.
        """
        try:
            record = _read_mrz(lines)
        except MRZError:
            fallback = self._fallback_record(img, lines)
            if fallback is None:
                raise
            self._log_fallback(fallback)
            return fallback
        if record.warning is not None:
            fallback = self._fallback_record(img, lines)
            if fallback is not None and fallback.warning is None:
                self._log_fallback(fallback)
                return fallback
        self.logger.info("MRZ read: %s", record.mrz_type)
        return record

    def _log_fallback(self, record: MRZRecord) -> None:
        self.logger.info(
            "MRZ read: %s (dedicated recognizer fallback)",
            record.mrz_type,
        )

    def _fallback_record(
        self, img: NDArray[np.uint8], lines: list[OCRText]
    ) -> MRZRecord | None:
        """Read the strips with the dedicated recognizer, if it yields a record."""
        fallback_lines = self._deep_read(img, lines)
        if fallback_lines is None:
            return None
        try:
            return _read_mrz(fallback_lines)
        except MRZError:
            return None

    def _deep_read(
        self, img: NDArray[np.uint8], texts: list[OCRText]
    ) -> list[OCRText] | None:
        """Re-read candidate strips with the dedicated MRZ recognizer.

        Returns the recognized lines (possibly empty), or None when the
        fallback is disabled, its weights are unavailable, or no
        candidate strip exists.
        """
        if not self.deep_fallback:
            return None
        recognizer = self._fallback_recognizer()
        if recognizer is None:
            return None
        rects = _strip_rects_from_texts(img, texts)
        if not rects:
            rects = _ink_band_rects(img)
        if not rects:
            return None
        height = img.shape[0]
        strips = [
            img[
                max(0, y1 - max(1, int(0.15 * (y2 - y1)))) : min(
                    height, y2 + max(1, int(0.15 * (y2 - y1)))
                ),
                x1:x2,
            ]
            for x1, y1, x2, y2 in rects
        ]
        try:
            recognized = recognizer.recognize(strips)
        except ModelError as exc:
            self.logger.warning("MRZ fallback read failed: %s", type(exc).__name__)
            return None
        return [
            OCRText(
                bbox=(x1, y1, x2 - x1, y2 - y1),
                text=line.text,
                confidence=line.confidence,
            )
            for (x1, y1, x2, y2), line in zip(rects, recognized, strict=True)
        ]

    def _fallback_recognizer(self) -> MRZRecognizer | None:
        """Lazily load the dedicated recognizer; None when unavailable.

        A load failure is logged once and remembered — a broken
        fallback degrades to the strict primary error instead of
        failing every read.
        """
        if self._fallback_failed:
            return None
        fallback = self._fallback
        if fallback is not None:
            return fallback
        with self._fallback_lock:
            if self._fallback_failed:
                return None
            if self._fallback is None:
                try:
                    self._fallback = MRZRecognizer(
                        model_dir=self.model_dir,
                        log_level=logging.WARNING,
                        allow_downloads=self.allow_downloads,
                    )
                except (BlitzIDError, ModelError) as exc:
                    self._fallback_failed = True
                    self.logger.warning(
                        "MRZ dedicated recognizer unavailable: %s",
                        type(exc).__name__,
                    )
            return self._fallback
