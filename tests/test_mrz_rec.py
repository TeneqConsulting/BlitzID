"""Tests for blitzid.reading._mrz_rec — fallback MRZ recognizer contracts."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from blitzid import ModelError
from blitzid.reading._mrz_rec import (
    MRZREC_CLASSES,
    MRZRecognizer,
)


def _strip() -> np.ndarray:
    return np.zeros((32, 640), dtype=np.uint8)


def _recognizer_with_output(output: np.ndarray) -> MRZRecognizer:
    recognizer = object.__new__(MRZRecognizer)
    recognizer.session = Mock()
    recognizer.session.run.return_value = [output]
    recognizer._input_name = "image"
    recognizer._output_name = "logits"
    return recognizer


class TestRecognizeOutputValidation:
    @pytest.mark.parametrize(
        "shape",
        [
            (1, MRZREC_CLASSES + 1, 1, 160),
            (1, MRZREC_CLASSES - 1, 1, 160),
            (1, MRZREC_CLASSES, 1, 0),
        ],
    )
    def test_unexpected_shape_raises_model_error(self, shape: tuple[int, ...]) -> None:
        output = np.zeros(shape, dtype=np.float32)
        if shape[1] > MRZREC_CLASSES:
            output[0, MRZREC_CLASSES, 0, 0] = 10.0
        with pytest.raises(ModelError) as exc:
            _recognizer_with_output(output).recognize([_strip()])
        message = str(exc.value)
        assert "unexpected output shape" in message
        assert "re-download" in message

    @pytest.mark.parametrize("bad_logit", [np.nan, np.inf, -np.inf])
    def test_non_finite_logits_raise_model_error(self, bad_logit: float) -> None:
        output = np.zeros((1, MRZREC_CLASSES, 1, 160), dtype=np.float32)
        output[0, 0, 0, 0] = bad_logit
        with pytest.raises(ModelError) as exc:
            _recognizer_with_output(output).recognize([_strip()])
        message = str(exc.value)
        assert "non-finite logits" in message
        assert "re-download" in message
