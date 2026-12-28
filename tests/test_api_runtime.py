"""API runtime concurrency budget, OCR pool, and reader-builder tests."""

from __future__ import annotations

from threading import Barrier, Thread
from typing import Any, cast

import numpy as np
import pytest

from blitzid.api._config import ApiConfig
from blitzid.api._runtime import (
    _branch_worker_budget,
    _build_ocr_engines,
    _build_ocr_readers,
    _ocr_reader_count,
    _PooledOCRReader,
)
from blitzid.exceptions import ModelError
from blitzid.reading.ocr import OCRText


def test_branch_worker_budget_scales_with_worker_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("blitzid._models.usable_cpu_count", lambda: 64)

    def budget(cv_threads: int, max_concurrent: int) -> int:
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=1024,
            ttl_seconds=1,
            max_queued=1,
            max_concurrent=max_concurrent,
            lease_seconds=1,
            cv_threads=cv_threads,
        )
        return _branch_worker_budget(config)

    assert budget(8, 1) == 4
    assert budget(8, 2) == 4
    assert budget(8, 4) == 2
    assert budget(8, 8) == 1
    assert budget(1, 4) == 1
    assert budget(8, 0) == 4


def test_branch_worker_budget_respects_usable_cpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("blitzid._models.usable_cpu_count", lambda: 2)
    config = ApiConfig(
        redis_url="redis://localhost:6379/0",
        max_upload_bytes=1024,
        ttl_seconds=1,
        max_queued=1,
        max_concurrent=4,
        lease_seconds=1,
        cv_threads=8,
    )
    assert _branch_worker_budget(config) == 1


def test_ocr_reader_count_is_bounded_by_workers() -> None:
    def count(ocr_concurrency: int, max_concurrent: int) -> int:
        config = ApiConfig(
            redis_url="redis://localhost:6379/0",
            max_upload_bytes=1024,
            ttl_seconds=1,
            max_queued=1,
            max_concurrent=max_concurrent,
            lease_seconds=1,
            ocr_concurrency=ocr_concurrency,
        )
        return _ocr_reader_count(config)

    assert count(2, 4) == 2
    assert count(4, 2) == 2
    assert count(4, 0) == 1
    assert count(1, 4) == 1


def test_pooled_ocr_reader_overlaps_reads() -> None:
    barrier = Barrier(2)

    class _Reader:
        def read(self, image_input: Any) -> list[OCRText]:
            barrier.wait(timeout=2.0)
            return []

    pool = _PooledOCRReader(cast(Any, [_Reader(), _Reader()]))
    errors: list[Exception] = []

    def run() -> None:
        try:
            pool.read(np.zeros((1, 1, 3), dtype=np.uint8))
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3.0)
    assert all(not thread.is_alive() for thread in threads)
    assert errors == []


def test_build_ocr_readers_allocates_threads_and_degrades_partially(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    class _FakeReader:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(int(kwargs["intra_op_threads"]))
            if len(calls) == 2:
                raise ModelError("second reader failed")

        def read(self, image_input: Any) -> list[OCRText]:
            return []

    monkeypatch.setattr("blitzid.api._runtime.RapidOCRReader", _FakeReader)
    monkeypatch.setattr(
        "blitzid.api._runtime.default_intra_op_threads", lambda cap: cap
    )
    config = ApiConfig(
        redis_url="redis://localhost:6379/0",
        max_upload_bytes=1024,
        ttl_seconds=1,
        max_queued=1,
        max_concurrent=4,
        lease_seconds=1,
        cv_threads=8,
        ocr_concurrency=2,
    )
    readers = _build_ocr_readers(config)
    assert len(readers) == 1
    assert calls == [4, 4]


def test_build_ocr_engines_wraps_single_reader_in_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeReader:
        def read(self, image_input: Any) -> list[OCRText]:
            return []

    fake = _FakeReader()
    sentinel = object()
    monkeypatch.setattr(
        "blitzid.api._runtime._build_ocr_readers", lambda config: [fake]
    )
    monkeypatch.setattr("blitzid.api._runtime.MRZReader", lambda **kwargs: sentinel)
    config = ApiConfig(
        redis_url="redis://localhost:6379/0",
        max_upload_bytes=1024,
        ttl_seconds=1,
        max_queued=1,
        max_concurrent=1,
        lease_seconds=1,
    )
    reader, mrz_reader, count = _build_ocr_engines(config)
    assert isinstance(reader, _PooledOCRReader)
    assert mrz_reader is sentinel
    assert count == 1
    assert reader.read(np.zeros((1, 1, 3), dtype=np.uint8)) == []
