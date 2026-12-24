"""Tests for the benchmark script's model-free rows."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _load_benchmark_script() -> ModuleType:
    path = Path(__file__).parent.parent / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def benchmark_script() -> ModuleType:
    return _load_benchmark_script()


class TestModelFreeRows:
    def test_barcode_row(self, benchmark_script: ModuleType) -> None:
        pipeline, name, init_ms, median_ms = benchmark_script._benchmark_barcode(2)
        assert pipeline == "BarcodeReader"
        assert "PDF417" in name
        assert init_ms >= 0.0
        assert median_ms >= 0.0

    def test_consistency_row(self, benchmark_script: ModuleType) -> None:
        pipeline, name, init_ms, median_ms = benchmark_script._benchmark_consistency(2)
        assert pipeline == "Consistency"
        assert "cross_check" in name
        assert init_ms == 0.0
        assert median_ms >= 0.0

    def test_liveness_row(self, benchmark_script: ModuleType) -> None:
        pipeline, name, init_ms, median_ms = benchmark_script._benchmark_liveness(2)
        assert pipeline == "Liveness"
        assert "verify_action" in name
        assert init_ms == 0.0
        assert median_ms >= 0.0
