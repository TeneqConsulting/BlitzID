"""Tests for blitzid.reading.ocr — result conversion and reader validation.

Pure-function and stubbed-reader tests run without models or network.
The engine-backed tests download PP-OCR weights on first use, so they
only run when BLITZID_OCR_INTEGRATION=1 is set.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from blitzid import BlitzIDError, ModelError, OCRText, RapidOCRReader
from blitzid._models import default_intra_op_threads
from blitzid.reading.ocr import _polygon_to_xywh, _to_ocr_texts

SPECIMEN = Path(__file__).parent.parent / "images" / "bub_der_personalausweis_kopie.jpg"
_INTEGRATION = bool(os.environ.get("BLITZID_OCR_INTEGRATION"))


class TestPolygonToXYWH:
    def test_axis_aligned_polygon(self) -> None:
        polygon = np.array([[128, 16], [431, 16], [431, 34], [128, 34]])
        assert _polygon_to_xywh(polygon) == (128, 16, 303, 18)

    def test_rotated_polygon_uses_envelope(self) -> None:
        polygon = np.array([[10, 20], [40, 10], [50, 40], [20, 50]], dtype=np.float64)
        assert _polygon_to_xywh(polygon) == (10, 10, 40, 40)


class TestToOCRTexts:
    def test_converts_and_sorts_by_confidence(self) -> None:
        boxes = np.array(
            [
                [[0, 0], [10, 0], [10, 5], [0, 5]],
                [[100, 0], [120, 0], [120, 8], [100, 8]],
            ]
        )
        texts = _to_ocr_texts(boxes, ("low", "high"), (0.5, 0.99))
        assert texts == [
            OCRText(bbox=(100, 0, 20, 8), text="high", confidence=0.99),
            OCRText(bbox=(0, 0, 10, 5), text="low", confidence=0.5),
        ]

    def test_empty_result(self) -> None:
        assert _to_ocr_texts(None, None, None) == []

    def test_txts_none_with_boxes(self) -> None:
        boxes = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]])
        assert _to_ocr_texts(boxes, None, None) == []

    def test_scores_cast_to_float(self) -> None:
        boxes = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]])
        texts = _to_ocr_texts(boxes, ("a",), (np.float32(0.75),))
        assert texts[0].confidence == pytest.approx(0.75)

    def test_mismatched_lengths_raise(self) -> None:
        boxes = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]])
        with pytest.raises(ModelError, match="mismatched pipeline lengths"):
            _to_ocr_texts(boxes, ("a", "b"), (0.9,))


def _install_fake_rapidocr(
    monkeypatch: pytest.MonkeyPatch, captured: dict[str, object]
) -> tuple[type, type]:
    """Install a fake rapidocr module and return its EngineType/ModelType.

    The digest verification is stubbed out: the fake engine never
    downloads the model files it is pinned against.
    """
    from enum import Enum
    from types import ModuleType

    class EngineType(Enum):
        OPENVINO = "openvino"

    class ModelType(Enum):
        SMALL = "small"
        MEDIUM = "medium"

    class FakeRapidOCR:
        def __init__(self, params: dict[str, object]) -> None:
            captured.update(params)

    fake = ModuleType("rapidocr")
    fake.RapidOCR = FakeRapidOCR
    fake.EngineType = EngineType
    fake.ModelType = ModelType
    monkeypatch.setitem(sys.modules, "rapidocr", fake)
    monkeypatch.setattr("blitzid.reading.ocr._verify_pinned_models", lambda *a: None)
    monkeypatch.setattr("blitzid.reading.ocr._ensure_pinned_models", lambda *a: None)
    return EngineType, ModelType


class TestEngineSelection:
    def test_init_raises_without_rapidocr(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "rapidocr", None)
        with pytest.raises(BlitzIDError, match="required dependency"):
            RapidOCRReader(engine="onnxruntime")

    def test_onnxruntime_engine_caps_cpu_threads(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        _, ModelType = _install_fake_rapidocr(monkeypatch, captured)
        reader = RapidOCRReader(model_dir=tmp_path, engine="onnxruntime")
        assert reader.backend == "onnxruntime"
        assert reader.engine is not None
        assert captured["Global.model_root_dir"] == str(tmp_path)
        assert captured["Det.model_type"] is ModelType.SMALL
        assert captured["Rec.model_type"] is ModelType.SMALL
        assert (
            captured["EngineConfig.onnxruntime.intra_op_num_threads"]
            == default_intra_op_threads()
        )
        assert captured["EngineConfig.onnxruntime.inter_op_num_threads"] == 1

    def test_intra_op_threads_override_caps_engine_threads(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        _install_fake_rapidocr(monkeypatch, captured)
        reader = RapidOCRReader(
            model_dir=tmp_path, engine="onnxruntime", intra_op_threads=3
        )
        assert reader.intra_op_threads == 3
        assert captured[
            "EngineConfig.onnxruntime.intra_op_num_threads"
        ] == default_intra_op_threads(3)

    def test_auto_prefers_openvino_when_installed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        EngineType, ModelType = _install_fake_rapidocr(monkeypatch, captured)
        monkeypatch.setattr("blitzid.reading.ocr._openvino_available", lambda: True)
        reader = RapidOCRReader(model_dir=tmp_path)
        assert reader.backend == "openvino"
        assert captured["Det.engine_type"] is EngineType.OPENVINO
        assert captured["Rec.engine_type"] is EngineType.OPENVINO
        assert captured["Cls.engine_type"] is EngineType.OPENVINO
        assert (
            captured["EngineConfig.openvino.inference_num_threads"]
            == default_intra_op_threads()
        )
        assert captured["Det.model_type"] is ModelType.SMALL
        assert "EngineConfig.onnxruntime.intra_op_num_threads" not in captured

    @pytest.mark.parametrize("engine", ["auto", "openvino"])
    def test_openvino_missing_raises_with_install_hint(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        engine: Any,
    ) -> None:
        monkeypatch.setattr("blitzid.reading.ocr._openvino_available", lambda: False)
        with pytest.raises(BlitzIDError, match="core dependency for OCR"):
            RapidOCRReader(model_dir=tmp_path, engine=engine)

    def test_medium_model_type_selects_medium(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        _, ModelType = _install_fake_rapidocr(monkeypatch, captured)
        RapidOCRReader(model_dir=tmp_path, engine="onnxruntime", model_type="medium")
        assert captured["Det.model_type"] is ModelType.MEDIUM
        assert captured["Rec.model_type"] is ModelType.MEDIUM

    def test_angle_classifier_and_precision_knobs_reach_the_engine(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        EngineType, _ = _install_fake_rapidocr(monkeypatch, captured)
        monkeypatch.setattr("blitzid.reading.ocr._openvino_available", lambda: True)
        RapidOCRReader(
            model_dir=tmp_path,
            use_angle_classifier=False,
            inference_precision="bf16",
        )
        assert captured["Global.use_cls"] is False
        assert captured["Cls.engine_type"] is EngineType.OPENVINO
        assert captured["EngineConfig.openvino.inference_precision_hint"] == "bf16"

    def test_det_limit_defaults_reach_the_engine(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        _install_fake_rapidocr(monkeypatch, captured)
        RapidOCRReader(model_dir=tmp_path, engine="onnxruntime")
        assert captured["Det.limit_side_len"] == 736
        assert captured["Det.limit_type"] == "min"

    @pytest.mark.parametrize("engine", ["onnxruntime", "openvino"])
    def test_det_limit_knobs_reach_the_engine(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        engine: Any,
    ) -> None:
        captured: dict[str, object] = {}
        _install_fake_rapidocr(monkeypatch, captured)
        if engine == "openvino":
            monkeypatch.setattr("blitzid.reading.ocr._openvino_available", lambda: True)
        RapidOCRReader(
            model_dir=tmp_path,
            engine=engine,
            det_limit_side_len=960,
            det_limit_type="max",
        )
        assert captured["Det.limit_side_len"] == 960
        assert captured["Det.limit_type"] == "max"

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"inference_precision": "int8"}, "inference_precision"),
            ({"fallback_model_type": "tiny"}, "fallback_model_type"),
            ({"det_limit_side_len": 0}, "det_limit_side_len"),
            ({"det_limit_side_len": -1}, "det_limit_side_len"),
            ({"det_limit_side_len": "960"}, "det_limit_side_len"),
            ({"det_limit_side_len": True}, "det_limit_side_len"),
            ({"det_limit_type": "longest"}, "det_limit_type"),
        ],
    )
    def test_invalid_new_options_raise(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        kwargs: dict[str, Any],
        match: str,
    ) -> None:
        captured: dict[str, object] = {}
        _install_fake_rapidocr(monkeypatch, captured)
        with pytest.raises(BlitzIDError, match=match):
            RapidOCRReader(model_dir=tmp_path, engine="onnxruntime", **kwargs)

    def test_fallback_equal_to_primary_is_disabled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        _install_fake_rapidocr(monkeypatch, captured)
        reader = RapidOCRReader(
            model_dir=tmp_path, engine="onnxruntime", model_type="medium"
        )
        assert reader.fallback_model_type is None


class TestPinnedModelVerification:
    """The independent RapidOCR digest pin must fail closed."""

    def test_missing_model_file_raises(self, tmp_path: Path) -> None:
        from blitzid.reading.ocr import _verify_pinned_models

        with pytest.raises(ModelError, match="missing"):
            _verify_pinned_models(tmp_path, "small")

    def test_tampered_model_file_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from blitzid.reading import ocr as ocr_module

        for name in (
            "PP-OCRv6_det_small.onnx",
            "PP-OCRv6_rec_small.onnx",
            "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        ):
            (tmp_path / name).write_bytes(b"tampered")
        monkeypatch.setattr(ocr_module, "_sha256_of", lambda path: "0" * 64)
        with pytest.raises(ModelError, match="failed digest verification"):
            ocr_module._verify_pinned_models(tmp_path, "small")

    def test_matching_digests_pass(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from blitzid.reading import ocr as ocr_module

        for name in (
            "PP-OCRv6_det_small.onnx",
            "PP-OCRv6_rec_small.onnx",
            "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        ):
            (tmp_path / name).write_bytes(b"weights")
        monkeypatch.setattr(
            ocr_module, "_sha256_of", lambda path: ocr_module._PINNED_SHA256[path.name]
        )
        ocr_module._verify_pinned_models(tmp_path, "small")

    def test_weights_are_fetched_before_digest_verification(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """RapidOCR downloads lazily; the reader must fetch before pinning."""
        events: list[str] = []
        _install_fake_rapidocr(monkeypatch, {})
        monkeypatch.setattr(
            "blitzid.reading.ocr._ensure_pinned_models",
            lambda *a: events.append("download"),
        )
        monkeypatch.setattr(
            "blitzid.reading.ocr._verify_pinned_models",
            lambda *a: events.append("verify"),
        )
        RapidOCRReader(model_dir=tmp_path, engine="onnxruntime")
        assert events == ["download", "verify"]

    @pytest.mark.parametrize(
        ("engine", "model_type", "match"),
        [
            ("bad", "small", "engine must be one of"),
            ("auto", "large", "model_type must be one of"),
        ],
    )
    def test_invalid_options_raise(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        engine: Any,
        model_type: Any,
        match: str,
    ) -> None:
        captured: dict[str, object] = {}
        _install_fake_rapidocr(monkeypatch, captured)
        with pytest.raises(BlitzIDError, match=match):
            RapidOCRReader(
                model_dir=tmp_path,
                engine=engine,
                model_type=model_type,
            )


def _stub_reader(engine: object) -> RapidOCRReader:
    """Build a RapidOCRReader around a stub engine, no model download."""
    reader = object.__new__(RapidOCRReader)
    reader.logger = logging.getLogger(__name__)
    reader.model_dir = Path(".")
    reader.engine = engine
    reader.fallback_model_type = None
    reader._fallback_engine = None
    reader._fallback_failed = False
    return reader


class TestReadSpecimen:
    @pytest.mark.skipif(
        not _INTEGRATION, reason="set BLITZID_OCR_INTEGRATION=1 to download models"
    )
    def test_reads_text_lines(self) -> None:
        texts = RapidOCRReader(log_level=logging.WARNING).read(SPECIMEN)
        assert texts
        for line in texts:
            assert line.text
            assert line.confidence > 0
            x, y, w, h = line.bbox
            assert x >= 0 and y >= 0 and w > 0 and h > 0
        confidences = [line.confidence for line in texts]
        assert confidences == sorted(confidences, reverse=True)

    @pytest.mark.skipif(
        not _INTEGRATION, reason="set BLITZID_OCR_INTEGRATION=1 to download models"
    )
    def test_blank_image_yields_no_text(self) -> None:
        reader = RapidOCRReader(log_level=logging.WARNING)
        assert reader.read(np.zeros((480, 640, 3), dtype=np.uint8)) == []

    def test_partial_pipeline_result_raises_model_error(self) -> None:
        from rapidocr.ch_ppocr_det.utils import TextDetOutput

        def det_only_engine(img: object) -> object:
            return TextDetOutput(boxes=np.zeros((1, 4, 2)), scores=[0.5])

        reader = _stub_reader(det_only_engine)
        with pytest.raises(ModelError, match="partial"):
            reader.read(SPECIMEN)

    def test_inference_failure_raises_model_error(self) -> None:
        def failing_engine(img: object) -> object:
            raise RuntimeError("inference failed")

        reader = _stub_reader(failing_engine)
        with pytest.raises(ModelError, match="RapidOCR inference failed"):
            reader.read(SPECIMEN)
