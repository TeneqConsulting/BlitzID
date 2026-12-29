"""Tests for blitzid.reading.mrz — ICAO 9303 check digits, parsing, line selection.

All tests are pure-function / fast: no OCR engine, models, or network.
Test vectors are the public ICAO 9303 specimen strings.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np
import pytest

from blitzid import MRZReader
from blitzid.exceptions import BlitzIDError, MRZError
from blitzid.reading.mrz import (
    _check_digit,
    _is_mrz_line,
    _parse,
    _parse_name,
    _read_mrz,
    _select_mrz_lines,
    printed_lines,
)
from blitzid.reading.ocr import OCRText

TD1 = [
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
]
TD2 = [
    "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<",
    "D231458907UTO7408122F1204159<<<<<<<6",
]
TD3 = [
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
]
# TD1 extended-number zone: the primary check position holds '<', then
# overflow 123 and full-number check 3 start optional data. TD3 has no
# extended-document-number form, so its corresponding vector is invalid.
TD1_EXTENDED = [
    "I<UTOD23145890<1233<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<2",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
]
TD3_INVALID_EXTENDED = [
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C3<UTO7408122F12041596D<<<<<<<<<<<<18",
]


def _texts(*lines: str) -> list[OCRText]:
    return [
        OCRText(bbox=(0, 30 * idx, 100, 20), text=text, confidence=0.9)
        for idx, text in enumerate(lines)
    ]


class TestCheckDigit:
    def test_known_values(self) -> None:
        assert _check_digit("L898902C3") == 6
        assert _check_digit("740812") == 2
        assert _check_digit("120415") == 9
        assert _check_digit("ZE184226B<<<<<") == 1

    def test_filler_is_zero(self) -> None:
        assert _check_digit("<") == 0
        assert _check_digit("<<<") == 0

    def test_letter_values(self) -> None:
        assert _check_digit("D") == 1  # 13 * 7 = 91
        assert _check_digit("B") == 7  # 11 * 7 = 77
        assert _check_digit("DB") == 4  # 91 + 33 = 124


class TestIsMrzLine:
    def test_accepts_valid_lines(self) -> None:
        for line in TD1 + TD2 + TD3:
            assert _is_mrz_line(line)

    def test_rejects_wrong_length(self) -> None:
        assert not _is_mrz_line("I<UTO" + "<" * 24)

    def test_rejects_all_filler_lines(self) -> None:
        assert not _is_mrz_line("<" * 30)
        assert not _is_mrz_line("<" * 44)

    def test_rejects_lowercase_and_spaces(self) -> None:
        assert not _is_mrz_line(TD1[0].lower())
        assert not _is_mrz_line("I<UTO D231458907<<<<<<<<<<<<")


class TestSelectMrzLines:
    def test_td1_bottom_most_with_noise(self) -> None:
        noise = [
            "BUNDESREPUBLIK DEUTSCHLAND",
            "LZ6311T4777111111111111111",
        ]
        groups = list(_select_mrz_lines(_texts(*noise, *TD1)))
        assert groups == [TD1]

    def test_reassembles_line_order_by_y(self) -> None:
        """Confidence-sorted input must be re-assembled by bbox y."""
        swapped = [
            OCRText(bbox=(0, 30, 100, 20), text=TD3[1], confidence=0.5),
            OCRText(bbox=(0, 0, 100, 20), text=TD3[0], confidence=0.9),
        ]
        assert list(_select_mrz_lines(swapped)) == [TD3]

    @pytest.mark.parametrize("lowercase", [False, True])
    def test_normalizes_ocr_spaces_and_case(self, lowercase: bool) -> None:
        spaced = [line.replace("<", "< ", 3) for line in TD2]
        if lowercase:
            spaced = [line.lower() for line in spaced]
        assert list(_select_mrz_lines(_texts(*spaced))) == [TD2]

    def test_equal_y_lines_keep_lexical_order(self) -> None:
        texts = [
            OCRText(bbox=(0, 0, 100, 20), text=line, confidence=0.9)
            for line in reversed(TD1)
        ]
        assert list(_select_mrz_lines(texts)) == [sorted(TD1)]

    def test_noise_line_interleaved_between_td1_lines(self) -> None:
        """A 30-char noise line between MRZ lines must not displace them."""
        noise = "AB" * 15
        texts = _texts(TD1[0], noise, TD1[1], TD1[2])
        assert TD1 in list(_select_mrz_lines(texts))

    def test_td3_with_three_30_char_noise_lines(self) -> None:
        """30-char noise must not shadow a valid 44-char TD3 group."""
        noise = ["AB" * 15, "CD" * 15, "EF" * 15]
        texts = _texts(*noise, *TD3)
        assert _read_mrz(texts).mrz_type == "TD3"

    def test_no_mrz_yields_no_candidates(self) -> None:
        assert not list(_select_mrz_lines(_texts("NOT AN MRZ LINE", "12345")))


class TestReadMrz:
    def test_reads_td3(self) -> None:
        assert _read_mrz(_texts(*TD3)).document_number == "L898902C3"

    def test_incomplete_group_raises(self) -> None:
        with pytest.raises(MRZError, match="no MRZ"):
            _read_mrz(_texts(TD3[0]))

    def test_no_valid_group_raises(self) -> None:
        """Candidate groups exist but every one fails validation."""
        bad_digit = TD1[1].replace("740812", "740813", 1)
        with pytest.raises(MRZError, match=r"no valid MRZ: .*birth date"):
            _read_mrz(_texts(TD1[0], bad_digit, TD1[2]))

    def test_advisory_composite_failure_returns_record_with_warning(self) -> None:
        bad = [TD3[0], TD3[1][:-1] + "1"]
        record = _read_mrz(_texts(*bad))
        assert record.document_number == "L898902C3"
        assert record.warning is not None
        assert record.warning.code == "mrz_composite_mismatch"
        assert record.warning.advisory is True
        assert "TD3 composite" in record.warning.message

    def test_valid_candidate_wins_over_earlier_advisory_candidate(self) -> None:
        bad = [TD3[0], TD3[1][:-1] + "1"]
        record = _read_mrz(_texts(*TD3, *bad))
        assert record.document_number == "L898902C3"
        assert record.warning is None


class TestParse:
    def test_all_filler_group_rejected(self) -> None:
        """All-'<' lines must never parse as a valid MRZ."""
        with pytest.raises(MRZError, match="no MRZ"):
            _read_mrz(_texts("<" * 30, "<" * 30, "<" * 30))

    def test_filler_document_code_rejected(self) -> None:
        bad = ["<<" + TD1[0][2:], TD1[1], TD1[2]]
        with pytest.raises(MRZError, match="TD1 document code"):
            _parse(bad)

    def test_filler_issuer_rejected(self) -> None:
        bad = [TD1[0][:2] + "<<<" + TD1[0][5:], TD1[1], TD1[2]]
        with pytest.raises(MRZError, match="TD1 issuer"):
            _parse(bad)

    def test_trailing_filler_in_issuer_tolerated(self) -> None:
        """Trailing '<' fillers are ignored, but a letter must remain."""
        padded = [TD1[0][:2] + "UT<" + TD1[0][5:], TD1[1], TD1[2]]
        assert _parse(padded).issuer == "UT<"

    def test_filler_nationality_rejected(self) -> None:
        bad = [TD1[0], TD1[1][:15] + "<<<" + TD1[1][18:], TD1[2]]
        with pytest.raises(MRZError, match="TD1 nationality"):
            _parse(bad)

    def test_letters_fields_undo_digit_confusions(self) -> None:
        """A digit in a letters-only slot can only be its paired letter."""
        garbled = [TD3[0].replace("UTO", "UT0", 1), TD3[1].replace("UTO", "UT0", 1)]
        record = _parse(garbled)
        assert record.issuer == "UTO"
        assert record.nationality == "UTO"

    def test_date_fields_undo_letter_confusions(self) -> None:
        garbled = [TD3[0], TD3[1].replace("740812", "74O812", 1)]
        assert _parse(garbled).birth_date == "740812"

    def test_unguessable_garble_still_raises(self) -> None:
        """A changed digit is not a confusion and must fail the checks."""
        bad = [TD3[0], TD3[1].replace("740812", "740819", 1)]
        with pytest.raises(MRZError, match="birth date"):
            _parse(bad)

    def test_impossible_birth_date_rejected(self) -> None:
        """991239 (month 99, day 12) has valid check digits but no date."""
        l1 = TD1[0]
        l2 = (
            "991239"
            + str(_check_digit("991239"))
            + "F"
            + "120415"
            + str(_check_digit("120415"))
            + "UTO"
            + "<" * 11
        )
        composite = l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]
        l2 += str(_check_digit(composite))
        with pytest.raises(MRZError, match=r"TD1 birth date.*not a real date"):
            _parse([l1, l2, "<" * 30])

    def test_impossible_expiry_date_rejected(self) -> None:
        bad = [TD1[0], TD1[1][:8] + "990231" + TD1[1][14:], TD1[2]]
        with pytest.raises(MRZError, match="TD1 expiry date"):
            _parse(bad)

    def test_leap_day_accepted(self) -> None:
        """Feb 29 on a leap century (2000) is a real date and must pass."""
        birth = "000229"
        l1 = TD1[0]
        l2 = (
            birth
            + str(_check_digit(birth))
            + "F"
            + "120415"
            + str(_check_digit("120415"))
            + "UTO"
            + "<" * 11
        )
        composite = l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]
        l2 += str(_check_digit(composite))
        assert _parse([l1, l2, TD1[2]]).birth_date == "000229"

    def test_td1(self) -> None:
        record = _parse(TD1)
        assert (record.mrz_type, record.document_code, record.issuer) == (
            "TD1",
            "I<",
            "UTO",
        )
        assert (record.document_number, record.nationality) == ("D23145890", "UTO")
        assert (record.birth_date, record.sex, record.expiry_date) == (
            "740812",
            "F",
            "120415",
        )
        assert (record.surname, record.given_names) == ("ERIKSSON", "ANNA MARIA")
        assert (record.optional_data1, record.optional_data2) == ("", "")

    def test_td2(self) -> None:
        record = _parse(TD2)
        assert (record.mrz_type, record.document_code, record.issuer) == (
            "TD2",
            "I<",
            "UTO",
        )
        assert (record.document_number, record.nationality) == ("D23145890", "UTO")
        assert (record.birth_date, record.sex, record.expiry_date) == (
            "740812",
            "F",
            "120415",
        )
        assert (record.surname, record.given_names) == ("ERIKSSON", "ANNA MARIA")
        assert (record.optional_data1, record.optional_data2) == ("", "")

    def test_td3(self) -> None:
        record = _parse(TD3)
        assert (record.mrz_type, record.document_code, record.issuer) == (
            "TD3",
            "P<",
            "UTO",
        )
        assert (record.document_number, record.nationality) == ("L898902C3", "UTO")
        assert (record.birth_date, record.sex, record.expiry_date) == (
            "740812",
            "F",
            "120415",
        )
        assert (record.surname, record.given_names) == ("ERIKSSON", "ANNA MARIA")
        assert (record.optional_data1, record.optional_data2) == (
            "ZE184226B",
            "",
        )

    def test_bad_document_number_check_digit(self) -> None:
        bad = [TD3[0], "L898902C30UTO7408122F1204159ZE184226B<<<<<10"]
        with pytest.raises(MRZError, match="TD3 document number"):
            _parse(bad)

    def test_td1_extended_document_number_accepted(self) -> None:
        record = _parse(TD1_EXTENDED)
        assert record.document_number == "D23145890123"
        assert record.optional_data1 == ""

    def test_td2_extended_document_number_accepted(self) -> None:
        body = "D23145890<UTO7408122F12041591233<<<"
        composite_text = body[:10] + body[13:20] + body[21:28] + body[28:35]
        record = _parse([TD2[0], body + str(_check_digit(composite_text))])
        assert record.document_number == "D23145890123"
        assert record.optional_data1 == ""

    def test_td3_extended_document_number_rejected(self) -> None:
        with pytest.raises(MRZError, match="TD3 document number"):
            _parse(TD3_INVALID_EXTENDED)

    def test_extended_document_number_composite_still_gates(self) -> None:
        """Corrupting the second optional field fails the composite check."""
        line = TD1_EXTENDED[1]
        bad = [TD1_EXTENDED[0], line[:18] + "5" + line[19:], TD1_EXTENDED[2]]
        with pytest.raises(MRZError, match="TD1 composite"):
            _parse(bad)

    def test_extended_document_number_check_is_verified(self) -> None:
        line = TD1_EXTENDED[0][:18] + "9" + TD1_EXTENDED[0][19:]
        base = TD1_EXTENDED[1][:-1]
        composite = line[5:30] + base[0:7] + base[8:15] + base[18:29]
        with pytest.raises(MRZError, match="TD1 document number"):
            _parse([line, base + str(_check_digit(composite)), TD1_EXTENDED[2]])

    @pytest.mark.parametrize("suffix", ["<" * 15, "3" + "<" * 14])
    def test_extended_form_requires_overflow_and_check(self, suffix: str) -> None:
        line = TD1_EXTENDED[0][:15] + suffix
        base = TD1_EXTENDED[1][:-1]
        composite = line[5:30] + base[0:7] + base[8:15] + base[18:29]
        with pytest.raises(MRZError, match="requires overflow and a check digit"):
            _parse([line, base + str(_check_digit(composite)), TD1_EXTENDED[2]])

    def test_td1_overflow_check_before_separator_data(self) -> None:
        """A card in the Dominican cédula style: the doc-number check
        digit sits right after the overflow digits, with extra optional
        data behind a '<' separator. The check digit must be located
        right after the overflow characters, not at the end of the
        optional field.
        """
        l1 = "IDD0MCW0012345<65<9876543210<<"
        l2 = "8002022F3512311D0M<<<<<<<<<<<7"
        l3 = "RODRIGEZ<<MARIA<ELENA<<<<<<<<<"
        record = _parse([l1, l2, l3])
        assert record.document_number == "CW00123456"
        assert record.optional_data1 == "9876543210"
        assert (record.issuer, record.nationality, record.sex) == ("DOM", "DOM", "F")
        assert (record.birth_date, record.expiry_date) == ("800202", "351231")
        assert (record.surname, record.given_names) == ("RODRIGEZ", "MARIA ELENA")

    def test_td1_overflow_without_separator_unchanged(self) -> None:
        """The plain extended-number form (no separator) parses as before."""
        l1 = "IDD0M001123456<789<<<<<<<<<<<<"
        l2 = "7501012F3012316D0M<<<<<<<<<<<8"
        record = _parse([l1, l2, "PEREZ<GOMEZ<<JUAN<ANTONIO<<<<<"])
        assert record.document_number == "00112345678"
        assert record.optional_data1 == ""

    def test_td1_overflow_separator_no_valid_split(self) -> None:
        l1 = "IDD0MCW0012345<65X9876543210<<"
        l2 = "8002022F3512311D0M<<<<<<<<<<<7"
        l3 = "RODRIGEZ<<MARIA<ELENA<<<<<<<<<"
        with pytest.raises(
            MRZError,
            match=r"TD1 document number check digit mismatch: printed '0', computed 6",
        ) as excinfo:
            _parse([l1, l2, l3])
        assert excinfo.value.advisory is False

    def test_td1_composite_only_failure_is_advisory(self) -> None:
        """A card in the Dominican cédula style whose only failing check
        is the composite: the raised error carries the advisory marker so
        callers may soften their policy."""
        l1 = "IDD0M001123456<789<<<<<<<<<<<<"
        l2 = "7501012F3012316D0M<<<<<<<<<<<9"
        l3 = "PEREZ<GOMEZ<<JUAN<ANTONIO<<<<<"
        with pytest.raises(
            MRZError,
            match=r"TD1 composite check digit mismatch: printed '9', computed 8",
        ) as excinfo:
            _parse([l1, l2, l3])
        assert excinfo.value.advisory is True

    def test_td1_second_failure_drops_advisory(self) -> None:
        """A birth-check error next to the composite raises without the
        advisory marker: the marker never masks a second defect."""
        l1 = "IDD0M001123456<789<<<<<<<<<<<<"
        l2 = "7501013F3012316D0M<<<<<<<<<<<8"
        with pytest.raises(
            MRZError,
            match=r"TD1 birth date check digit mismatch: printed '3', computed 2",
        ) as excinfo:
            _parse([l1, l2, "PEREZ<GOMEZ<<JUAN<ANTONIO<<<<<"])
        assert excinfo.value.advisory is False

    def test_td3_document_check_filler_rejected(self) -> None:
        base = TD3[1][:9] + "<" + TD3[1][10:-1]
        composite = base[:10] + base[13:20] + base[21:28] + base[28:43]
        with pytest.raises(MRZError, match="TD3 document number"):
            _parse([TD3[0], base + str(_check_digit(composite))])

    def test_bad_composite_check_digit(self) -> None:
        bad = [TD3[0], TD3[1][:-1] + "1"]
        with pytest.raises(MRZError, match="TD3 composite"):
            _parse(bad)

    @pytest.mark.parametrize(("template", "index"), [(TD1, 7), (TD2, 20), (TD3, 20)])
    def test_bad_sex_raises(self, template: list[str], index: int) -> None:
        bad = template.copy()
        bad[1] = bad[1][:index] + "2" + bad[1][index + 1 :]
        with pytest.raises(MRZError, match="invalid sex character"):
            _parse(bad)

    def test_ocr_digit_in_issuer_fixed(self) -> None:
        """O→0 in a letters-only slot is unambiguous and gets mapped back."""
        record = _parse(["P<UT0ERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", TD3[1]])
        assert record.issuer == "UTO"

    def test_unmapped_digit_in_issuer_raises(self) -> None:
        bad = ["P<UT3ERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", TD3[1]]
        with pytest.raises(MRZError, match="TD3 issuer"):
            _parse(bad)

    def test_ocr_digit_in_document_code_fixed(self) -> None:
        record = _parse([TD1[0].replace("I<", "1<"), TD1[1], TD1[2]])
        assert record.document_code == "I<"

    def test_unmapped_digit_in_document_code_raises(self) -> None:
        bad = [TD1[0].replace("I<", "3<"), TD1[1], TD1[2]]
        with pytest.raises(MRZError, match="TD1 document code"):
            _parse(bad)

    def test_filler_document_number_stripped(self) -> None:
        """Trailing '<' fillers in the document number are stripped.

        '<' and '0' share check-digit value 0, so swapping the trailing
        digit for a filler keeps both document-number and composite
        check digits valid.
        """
        l1 = TD1[0][:5] + "D2314589<" + "7" + "<" * 15
        record = _parse([l1, TD1[1], TD1[2]])
        assert record.document_number == "D2314589"

    @pytest.mark.parametrize(("template", "index"), [(TD1, 7), (TD2, 20), (TD3, 20)])
    @pytest.mark.parametrize(("sex", "expected"), [("M", "M"), ("F", "F"), ("<", "X")])
    def test_sex_normalized(
        self, template: list[str], index: int, sex: str, expected: str
    ) -> None:
        lines = template.copy()
        lines[1] = lines[1][:index] + sex + lines[1][index + 1 :]
        assert _parse(lines).sex == expected

    def test_unsupported_layout_raises(self) -> None:
        with pytest.raises(MRZError, match="unsupported"):
            _parse(["AB", "CD"])

    def test_td3_empty_personal_number_allows_filler_check(self) -> None:
        lines = [TD3[0], "L898902C36UTO7408122F1204159" + "<" * 15 + "8"]
        record = _parse(lines)
        assert record.optional_data1 == ""

    def test_td3_filler_check_with_data_raises(self) -> None:
        bad = [TD3[0], TD3[1][:42] + "<" + TD3[1][43]]
        with pytest.raises(MRZError, match="TD3 personal number"):
            _parse(bad)


class TestParseName:
    def test_primary_and_secondary(self) -> None:
        assert _parse_name("ERIKSSON<<ANNA<MARIA<<<<<<<<<<") == (
            "ERIKSSON",
            "ANNA MARIA",
        )

    def test_surname_only(self) -> None:
        assert _parse_name("SVEN<<<<<<<<<<<<<<<<<<<<<<") == ("SVEN", "")

    def test_empty(self) -> None:
        assert _parse_name("<<<<<<<<<<<<<<<<<<<<<<<<<<") == ("", "")


class TestMissingDependency:
    def test_init_raises_without_rapidocr(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "rapidocr", None)
        with pytest.raises(BlitzIDError, match="required dependency"):
            MRZReader()


class _FakeOCRReader:
    """RapidOCRReader stand-in: fixed lines, counts the OCR passes."""

    def __init__(self, texts: list[OCRText]) -> None:
        self._texts = texts
        self.calls = 0

    def read(self, image_input: object) -> list[OCRText]:
        self.calls += 1
        return self._texts


class _SequentialOCRReader:
    """OCR stand-in returning different lines per pass (zone, then full)."""

    def __init__(self, zone_texts: list[OCRText], full_texts: list[OCRText]) -> None:
        self._zone_texts = zone_texts
        self._full_texts = full_texts
        self.calls = 0

    def read(self, image_input: object) -> list[OCRText]:
        self.calls += 1
        return self._zone_texts if self.calls == 1 else self._full_texts


class TestMRZReaderParse:
    def test_parse_reuses_ocr_lines_without_an_ocr_pass(self) -> None:
        ocr = _FakeOCRReader(_texts(*TD3))
        reader = MRZReader(reader=ocr)  # type: ignore[arg-type]
        record = reader.parse(ocr.read("doc.jpg"))
        assert ocr.calls == 1
        assert record.mrz_type == "TD3"
        assert record.document_number == "L898902C3"

    def test_read_is_ocr_then_parse(self) -> None:
        ocr = _FakeOCRReader(_texts(*TD1))
        reader = MRZReader(reader=ocr)  # type: ignore[arg-type]
        img = np.zeros((200, 400, 3), dtype=np.uint8)
        assert reader.read(img) == reader.parse(ocr.read(img))
        # One OCR pass from the bottom-zone fast path, one explicit pass.
        assert ocr.calls == 2

    def test_read_falls_back_to_the_full_image_when_the_zone_fails(
        self,
    ) -> None:
        ocr = _SequentialOCRReader([], _texts(*TD1))
        reader = MRZReader(reader=ocr, deep_fallback=False)  # type: ignore[arg-type]
        img = np.zeros((200, 400, 3), dtype=np.uint8)
        record = reader.read(img)
        # Zone pass found nothing, the full-image pass did.
        assert ocr.calls == 2
        assert record.document_number == "D23145890"

    def test_zone_fallback_disabled_reads_the_full_image(
        self,
    ) -> None:
        ocr = _FakeOCRReader(_texts(*TD1))
        reader = MRZReader(reader=ocr, fast_crop=False)  # type: ignore[arg-type]
        record = reader.read(np.zeros((200, 400, 3), dtype=np.uint8))
        assert ocr.calls == 1
        assert record.document_number == "D23145890"

    def test_parse_raises_without_mrz(self) -> None:
        reader = MRZReader(reader=_FakeOCRReader([]))  # type: ignore[arg-type]
        with pytest.raises(MRZError, match="no MRZ found"):
            reader.parse([])

    def test_advisory_zone_prefers_a_valid_full_image_read(self) -> None:
        bad = [TD3[0], TD3[1][:-1] + "1"]
        ocr = _SequentialOCRReader(_texts(*bad), _texts(*TD3))
        reader = MRZReader(reader=ocr, deep_fallback=False)  # type: ignore[arg-type]
        record = reader.read(np.zeros((200, 400, 3), dtype=np.uint8))
        assert ocr.calls == 2
        assert record.warning is None

    def test_advisory_zone_is_kept_when_the_full_image_fails(self) -> None:
        bad = [TD3[0], TD3[1][:-1] + "1"]
        ocr = _SequentialOCRReader(_texts(*bad), [])
        reader = MRZReader(reader=ocr, deep_fallback=False)  # type: ignore[arg-type]
        record = reader.read(np.zeros((200, 400, 3), dtype=np.uint8))
        assert ocr.calls == 2
        assert record.warning is not None

    def test_advisory_read_prefers_the_dedicated_recognizer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader = MRZReader(reader=_FakeOCRReader([]), deep_fallback=False)  # type: ignore[arg-type]
        monkeypatch.setattr(reader, "_deep_read", lambda _img, _lines: _texts(*TD3))
        bad = [TD3[0], TD3[1][:-1] + "1"]
        record = reader.parse(_texts(*bad), img=np.zeros((200, 400, 3), dtype=np.uint8))
        assert record.warning is None

    def test_fallback_recognizer_construction_is_serialized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int] = []
        first_started = threading.Event()
        release = threading.Event()

        class _FakeRecognizer:
            def __init__(self, **kwargs: object) -> None:
                del kwargs
                calls.append(1)
                if len(calls) == 1:
                    first_started.set()
                    assert release.wait(timeout=2.0)

        monkeypatch.setattr("blitzid.reading.mrz.MRZRecognizer", _FakeRecognizer)
        reader = MRZReader(reader=_FakeOCRReader([]))  # type: ignore[arg-type]
        first = threading.Thread(target=reader._fallback_recognizer)
        second = threading.Thread(target=reader._fallback_recognizer)
        first.start()
        assert first_started.wait(timeout=2.0)
        second.start()
        time.sleep(0.05)
        release.set()
        first.join(timeout=2.0)
        second.join(timeout=2.0)
        assert len(calls) == 1


class TestPrintedLines:
    """The visual-zone filter must drop code-strip lines, keep everything else."""

    def _line(self, text: str, y: int = 0) -> OCRText:
        return OCRText(bbox=(0, y, 10, 10), text=text, confidence=0.9)

    def test_drops_mrz_lines(self) -> None:
        lines = [
            self._line("I<NLDSPECI20142999999990<<<<<8", y=0),
            self._line("6503101F2403096NLD<<<<<<<<<<<8", y=30),
            self._line("DE<BRUIJN<<WILLEKE<LISELOTTE<<", y=60),
        ]
        assert printed_lines(lines) == []

    def test_keeps_visual_zone_lines(self) -> None:
        lines = [
            self._line("SPECI2014"),
            self._line("999999990"),
            self._line("De Bruijn"),
            self._line("10 MAA/MAR 1965"),
            self._line("IDENTITY CARD"),
        ]
        assert printed_lines(lines) == lines

    def test_keeps_short_alnum_runs(self) -> None:
        # 9 chars of digits is a printed field, not a 30-char code strip.
        assert [t.text for t in printed_lines([self._line("999999990")])] == [
            "999999990"
        ]

    def test_keeps_long_printed_identifier(self) -> None:
        line = self._line("ABCDEFGHIJKLMNOP")
        assert printed_lines([line]) == [line]

    def test_keeps_document_heading(self) -> None:
        line = self._line("PERSONALAUSWEIS")
        assert printed_lines([line]) == [line]

    def test_drops_mrz_lines_with_ocr_spaces(self) -> None:
        lines = [
            self._line("I<NLD SPECI20142999999990<<<<<8", y=0),
            self._line("6503101F2403096NLD<<<<<<<<<<<8", y=30),
            self._line("DE<BRUIJN<<WILLEKE<LISELOTTE<<", y=60),
        ]
        assert printed_lines(lines) == []

    def test_keeps_grouped_printed_serial_at_mrz_length(self) -> None:
        line = self._line("ABCDEFGHIJKLMNOPQRSTUVWXYZ 1234")
        assert printed_lines([line]) == [line]

    def test_keeps_incomplete_mrz_candidate(self) -> None:
        line = self._line("I<NLDSPECI20142999999990<<<<<8")
        assert printed_lines([line]) == [line]

    def test_prefers_a_valid_mrz_candidate_over_an_earlier_advisory_one(self) -> None:
        bad = [TD3[0], TD3[1][:-1] + "1"]
        valid = [TD3[0].replace("ERIKSSON", "LARSSONX"), TD3[1]]
        lines = [
            self._line(valid[0], y=20),
            self._line(valid[1], y=30),
            self._line(bad[0], y=40),
            self._line(bad[1], y=50),
        ]
        assert [text.text for text in printed_lines(lines)] == bad


class TestAdversarialInputs:
    def _line(self, text: str, y: int) -> OCRText:
        return OCRText(bbox=(0, y, 300, 10), text=text, confidence=0.9)

    def test_candidate_count_is_bounded(self) -> None:
        from blitzid.reading.mrz import MAX_MRZ_CANDIDATE_LINES, _select_mrz_lines

        texts = [self._line("A" * 30, y * 10) for y in range(500)]
        candidates = list(_select_mrz_lines(texts))
        maximum = (
            MAX_MRZ_CANDIDATE_LINES
            * (MAX_MRZ_CANDIDATE_LINES - 1)
            * (MAX_MRZ_CANDIDATE_LINES - 2)
            // 6
        )
        assert len(candidates) <= maximum

    def test_error_message_is_bounded_and_sanitized(self) -> None:
        from blitzid.reading.mrz import _read_mrz

        # A date-shaped value that would previously be echoed in the error.
        texts = [self._line("A" * 30, y * 10) for y in range(500)]
        with pytest.raises(MRZError) as excinfo:
            _read_mrz(texts)
        message = str(excinfo.value)
        assert len(message) < 2000
        assert "AAAAAA" not in message
        assert "more candidate(s) failed" in message

    def test_unmapped_digit_in_name_is_rejected(self) -> None:
        bad = [TD3[0].replace("ERIKSSON", "ER4KSSON"), TD3[1]]
        with pytest.raises(MRZError, match="TD3 name"):
            _parse(bad)


class TestNameValidation:
    def test_name_validation_accepts_internal_fillers(self) -> None:
        assert _parse(TD3).given_names == "ANNA MARIA"
