"""Tests for face attributes (age group and gender).

Pure tests run without weights; the reader test needs the FastFace
weights (downloaded on first use) and the YuNet detector.
"""

from __future__ import annotations

from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from onnxruntime.capi.onnxruntime_pybind11_state import RuntimeException

from blitzid import Face, FaceAttributeReader, FaceAttributes, ModelError
from blitzid._image import crop_with_padding
from blitzid.exceptions import ImageError
from blitzid.face._attributes import (
    AGE_GROUPS,
    ATTRIBUTE_INPUT_SIZE,
    GENDERS,
    _age_group,
    _softmax,
    to_blob,
)


class TestToBlob:
    def test_blob_shape_and_dtype(self) -> None:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        blob = to_blob(img, (10, 10, 50, 50), ATTRIBUTE_INPUT_SIZE)
        assert blob.shape == (1, 3, ATTRIBUTE_INPUT_SIZE[1], ATTRIBUTE_INPUT_SIZE[0])
        assert blob.dtype == np.float32

    def test_small_model_blob_uses_its_input_size(self) -> None:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        blob = to_blob(img, (10, 10, 50, 50), (112, 112))
        assert blob.shape == (1, 3, 112, 112)

    def test_black_pixel_normalization(self) -> None:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        blob = to_blob(img, (0, 0, 160, 120), ATTRIBUTE_INPUT_SIZE)
        # RGB(0,0,0) → (0 - mean) / std per channel.
        assert blob[0, 0, 0, 0] == pytest.approx(-0.485 / 0.229, abs=1e-5)
        assert blob[0, 1, 0, 0] == pytest.approx(-0.456 / 0.224, abs=1e-5)
        assert blob[0, 2, 0, 0] == pytest.approx(-0.406 / 0.225, abs=1e-5)

    def test_margin_crop_is_clamped_to_the_image(self) -> None:
        img = np.zeros((60, 80, 3), dtype=np.uint8)
        crop = crop_with_padding(img, (70, 50, 20, 20), 0.2)
        assert crop.shape == (14, 14, 3)
        assert crop_with_padding(img, (0, 0, 80, 60), 0.2).shape == (60, 80, 3)

    def test_fully_outside_box_is_rejected(self) -> None:
        img = np.zeros((60, 80, 3), dtype=np.uint8)
        with pytest.raises(ImageError, match="Crop box lies outside the image"):
            to_blob(img, (200, 200, 20, 20), ATTRIBUTE_INPUT_SIZE)


class TestSoftmax:
    def test_large_logits_are_normalized_without_overflow(self) -> None:
        scores = _softmax(np.array([1000.0, 1001.0, 1002.0], dtype=np.float32))
        assert scores.dtype == np.float64
        np.testing.assert_allclose(
            scores, [0.09003057, 0.24472847, 0.66524096], rtol=1e-6
        )


class TestHeads:
    def test_age_group_uses_probability_mass(self) -> None:
        logits = np.full(101, -50.0, dtype=np.float32)
        logits[25] = 10.0
        band, score = _age_group(logits)
        assert band == "20-29"
        assert score > 0.99

    def test_age_group_rejects_wrong_distribution_size(self) -> None:
        with pytest.raises(ModelError, match="malformed age distribution"):
            _age_group(np.zeros(100, dtype=np.float32))


class TestVocabulary:
    def test_label_sets(self) -> None:
        assert len(AGE_GROUPS) == 9
        assert GENDERS == ("Male", "Female")


class TestReader:
    def test_reads_attributes_for_the_specimen_portrait(self) -> None:
        reader = FaceAttributeReader()
        attributes = reader.read("images/bub_der_personalausweis_kopie.jpg")
        assert attributes, "no face found"
        first = attributes[0]
        assert isinstance(first, FaceAttributes)
        assert first.age in AGE_GROUPS
        assert first.gender in GENDERS
        assert first.bbox[2] > 0 and first.bbox[3] > 0

    def test_confidences_are_scores(self) -> None:
        reader = FaceAttributeReader()
        first = reader.read("images/bub_der_personalausweis_kopie.jpg")[0]
        assert 0.0 <= first.confidence <= 1.0
        assert 0.0 <= first.age_confidence <= 1.0
        assert 0.0 <= first.gender_confidence <= 1.0

    def test_no_faces_returns_empty(self) -> None:
        reader = FaceAttributeReader()
        blank = np.full((200, 200, 3), 255, dtype=np.uint8)
        assert reader.read(blank) == []

    def test_read_faces_matches_read_for_the_same_detections(self) -> None:
        reader = FaceAttributeReader()
        img = cv2.imread("images/bub_der_personalausweis_kopie.jpg")
        faces = reader.detector.detect_face_landmarks(img)
        assert reader.read_faces(img, faces) == reader.read(img)
        assert reader.read_faces(img, []) == []

    def test_backend_failure_raises_model_error(self) -> None:
        reader = object.__new__(FaceAttributeReader)
        reader.session = Mock()
        reader.session.run.side_effect = RuntimeException("inference failed")
        reader._input_name = "input"
        reader._input_size = ATTRIBUTE_INPUT_SIZE
        reader._output_indices = [0, 1, 2]
        face = Face(bbox=(10, 10, 50, 50), confidence=0.9)
        with pytest.raises(ModelError, match="FastFace inference failed"):
            reader.read_faces(
                np.zeros((100, 100, 3), dtype=np.uint8),
                [face],
            )

    def test_malformed_backend_output_raises_model_error(self) -> None:
        reader = object.__new__(FaceAttributeReader)
        reader.session = Mock()
        reader.session.run.return_value = []
        reader._input_name = "input"
        reader._input_size = ATTRIBUTE_INPUT_SIZE
        reader._output_indices = [0, 1, 2]
        face = Face(bbox=(10, 10, 50, 50), confidence=0.9)
        with pytest.raises(ModelError, match="FastFace inference failed"):
            reader.read_faces(
                np.zeros((100, 100, 3), dtype=np.uint8),
                [face],
            )

    def test_unknown_model_type_is_rejected(self) -> None:
        from blitzid.exceptions import BlitzIDError

        with pytest.raises(BlitzIDError, match="model_type"):
            FaceAttributeReader(model_type="gigantic")  # type: ignore[arg-type]


def test_softmax_rejects_non_finite_logits() -> None:
    from blitzid.face._attributes import _softmax

    with pytest.raises(ModelError, match="non-finite"):
        _softmax(np.array([1.0, np.nan, 2.0]))
    with pytest.raises(ModelError, match="non-finite"):
        _softmax(np.array([]))
