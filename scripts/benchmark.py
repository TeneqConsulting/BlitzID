"""Benchmark script — timing for detection, cache, OCR/MRZ, crop, classifiers,
advisory forensics.

Run examples::

    python scripts/benchmark.py
    python scripts/benchmark.py --runs 30 --markdown

Results are printed and written as markdown into the results directory
(default: ``results/``, a local artifact — not committed).
"""

from __future__ import annotations

import argparse
import logging
import math
import platform
import statistics
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import onnxruntime as ort  # type: ignore[import-untyped]

from blitzid import (
    AntiSpoofReader,
    DocumentCropper,
    FaceAttributeReader,
    FaceDetectorDNN,
    FaceVerifier,
    analyze_forensics,
)

PRESETS = ("fast", "balanced", "accurate")
_INIT_RUNS = 5


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark blitzid pipelines.")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("images/bub_der_personalausweis_kopie.jpg"),
        help="Image for the detection benchmarks (path).",
    )
    parser.add_argument(
        "--mrz-image",
        type=Path,
        default=Path("images/nl_td1_id_specimen.jpg"),
        help="Document image for the OCR/MRZ benchmarks (path).",
    )
    parser.add_argument(
        "--crop-image",
        type=Path,
        default=Path("images/nys_driver_license_sample.webp"),
        help="Document image for the crop-fallback benchmark (path).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Timed runs per benchmark (default: 20).",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print results as a markdown table.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write the benchmark markdown file into.",
    )
    return parser.parse_args(argv)


def _timed_ms(func: Callable[[], object], runs: int) -> list[float]:
    """Return *runs* wall-clock timings in ms after one warm-up call."""
    func()
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        func()
        timings.append((time.perf_counter() - start) * 1000)
    return timings


def _detector(preset: str) -> FaceDetectorDNN:
    factory = {
        "fast": FaceDetectorDNN.create_fast_detector,
        "balanced": FaceDetectorDNN.create_balanced_detector,
        "accurate": FaceDetectorDNN.create_accurate_detector,
    }[preset]
    return factory(log_level=logging.WARNING)


def _benchmark_detection(
    preset: str, image: Path, runs: int
) -> tuple[str, str, float, float]:
    """Time engine init and warm detection for one preset.

    Init is the median of several constructions — a single sample is
    dominated by one-time engine setup and run order, not by the preset
    (all presets load the same model). The cache is cleared before every
    timed call so presets with caching enabled measure inference, not
    lookup.
    """
    init_timings = []
    for _ in range(_INIT_RUNS):
        start = time.perf_counter()
        detector = _detector(preset)
        init_timings.append((time.perf_counter() - start) * 1000)

    def detect() -> None:
        detector.clear_cache()
        detector.detect_face(image)

    timings = _timed_ms(detect, runs)
    return (
        preset,
        f"detect_face ({image.name})",
        statistics.median(init_timings),
        statistics.median(timings),
    )


def _benchmark_cache(image: Path, runs: int) -> tuple[str, str, float, float]:
    """Time cache miss vs hit via detect_face_with_metrics."""
    detector = FaceDetectorDNN.create_balanced_detector(log_level=logging.WARNING)
    detector.detect_face_with_metrics(image)  # prime the cache
    timings = _timed_ms(lambda: detector.detect_face_with_metrics(image), runs)
    return (
        "balanced",
        "detect_face_with_metrics (cache hit)",
        0.0,
        statistics.median(timings),
    )


def _benchmark_reading(
    name: str, func: Callable[[], object], runs: int
) -> tuple[str, str, float, float]:
    """Time an OCR/MRZ read; init is part of the first warm-up call."""
    start = time.perf_counter()
    func()
    init_ms = (time.perf_counter() - start) * 1000
    timings = _timed_ms(func, runs)
    return (name, "read", init_ms, statistics.median(timings))


def _benchmark_verification(image: Path, runs: int) -> tuple[str, str, float, float]:
    """Time FaceVerifier init and warm 1:1 verification."""
    init_timings = []
    for _ in range(_INIT_RUNS):
        start = time.perf_counter()
        verifier = FaceVerifier(log_level=logging.WARNING)
        init_timings.append((time.perf_counter() - start) * 1000)

    timings = _timed_ms(lambda: verifier.verify(image, image), runs)
    return (
        "FaceVerifier",
        f"verify (same image twice: {image.name})",
        statistics.median(init_timings),
        statistics.median(timings),
    )


def _benchmark_ocr(mrz_image: Path, runs: int) -> list[tuple[str, str, float, float]]:
    """Benchmark RapidOCRReader and MRZReader."""
    from blitzid import MRZReader, RapidOCRReader

    reader = RapidOCRReader(log_level=logging.WARNING)
    mrz = MRZReader(reader=reader, log_level=logging.WARNING)
    return [
        _benchmark_reading("RapidOCRReader", lambda: reader.read(mrz_image), runs),
        _benchmark_reading("MRZReader", lambda: mrz.read(mrz_image), runs),
    ]


def _benchmark_end_to_end(
    image: Path, runs: int
) -> list[tuple[str, str, float, float]]:
    """Time the full ID-read flow: detect → OCR+MRZ → 1:1 verify, in memory.

    Reported as two rows — the warm median and the p95 — over *runs*
    executions. The p95 is the number to hold against a sub-second
    full-ID-read bar. (Document crop is benchmarked separately; a
    crop-then-read flow depends on the document filling the frame.)
    """
    from blitzid import FaceVerifier, MRZReader, RapidOCRReader

    ocr_reader = RapidOCRReader(log_level=logging.WARNING)
    mrz_reader = MRZReader(reader=ocr_reader, log_level=logging.WARNING)
    detector = FaceDetectorDNN.create_balanced_detector(log_level=logging.WARNING)
    verifier = FaceVerifier(log_level=logging.WARNING)

    def flow() -> None:
        loaded = cv2.imread(str(image))
        if loaded is None:
            raise SystemExit(f"cannot read benchmark image: {image}")
        faces, _, _ = detector.detect_from_array(loaded)
        mrz_reader.read(loaded)
        if faces:
            x, y, w, h = faces[0].bbox
            face_crop = loaded[max(0, y) : y + h, max(0, x) : x + w]
            verifier.verify(face_crop, face_crop)

    start = time.perf_counter()
    flow()
    init_ms = (time.perf_counter() - start) * 1000
    timings = _timed_ms(flow, runs)
    return [
        (
            "End-to-end",
            f"detect+ocr+mrz+verify median ({image.name})",
            init_ms,
            statistics.median(timings),
        ),
        (
            "End-to-end",
            f"detect+ocr+mrz+verify p95 ({image.name})",
            0.0,
            _percentile(timings, 0.95),
        ),
    ]


def _percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of timing samples."""
    ordered = sorted(values)
    rank = min(len(ordered), max(1, math.ceil(fraction * len(ordered))))
    return ordered[rank - 1]


def _benchmark_classifier_row(
    name: str,
    factory: Callable[[], FaceAttributeReader | AntiSpoofReader],
    image: Path,
    runs: int,
) -> tuple[str, str, float, float]:
    """Time reader construction separately from warm classifier reads."""
    init_timings = []
    for _ in range(_INIT_RUNS):
        start = time.perf_counter()
        reader = factory()
        init_timings.append((time.perf_counter() - start) * 1000)
    timings = _timed_ms(lambda: reader.read(image), runs)
    return (name, "read", statistics.median(init_timings), statistics.median(timings))


def _benchmark_classifiers(
    image: Path, runs: int
) -> list[tuple[str, str, float, float]]:
    """Benchmark FastFace attributes and MiniFASNet anti-spoof."""
    return [
        _benchmark_classifier_row(
            "FaceAttributeReader",
            lambda: FaceAttributeReader(log_level=logging.WARNING),
            image,
            runs,
        ),
        _benchmark_classifier_row(
            "AntiSpoofReader",
            lambda: AntiSpoofReader(log_level=logging.WARNING),
            image,
            runs,
        ),
    ]


def _benchmark_forensics(image: Path, runs: int) -> tuple[str, str, float, float]:
    """Time advisory classical tamper signals (no models or engines)."""
    start = time.perf_counter()
    analyze_forensics(image)
    init_ms = (time.perf_counter() - start) * 1000
    timings = _timed_ms(lambda: analyze_forensics(image), runs)
    return (
        "Forensics",
        f"analyze_forensics ({image.name})",
        init_ms,
        statistics.median(timings),
    )


def _benchmark_crop(image: Path, runs: int) -> tuple[str, str, float, float]:
    """Time DocumentCropper init plus the first crop (loads the fallback)."""
    start = time.perf_counter()
    cropper = DocumentCropper(log_level=logging.WARNING)
    cropper.crop(image)
    init_ms = (time.perf_counter() - start) * 1000
    timings = _timed_ms(lambda: cropper.crop(image), runs)
    return (
        "DocumentCropper",
        f"crop ({image.name})",
        init_ms,
        statistics.median(timings),
    )


def _cpu_model() -> str:
    """Best-effort CPU model name for the benchmark context line."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _context_line() -> str:
    return (
        f"python {platform.python_version()} | "
        f"opencv {cv2.__version__} | onnxruntime {ort.__version__} | "
        f"{_cpu_model()} | {platform.machine()}"
    )


def _print_header(markdown: bool) -> None:
    print(_context_line())
    if markdown:
        print("\n| Pipeline | Benchmark | Init (ms) | Median (ms) |")
        print("|---|---|---|---|")


def _print_row(row: tuple[str, str, float, float], markdown: bool) -> None:
    pipeline, name, init_ms, median_ms = row
    if markdown:
        print(f"| {pipeline} | {name} | {init_ms:.1f} | {median_ms:.1f} |")
    else:
        print(
            f"{pipeline:<14} {name:<45} "
            f"init {init_ms:>8.1f} ms   median {median_ms:>8.1f} ms"
        )


def _table_rows(rows: list[tuple[str, str, float, float]]) -> list[str]:
    """Render the environment line and results as markdown lines."""
    lines = [
        _context_line(),
        "",
        "| Pipeline | Benchmark | Init (ms) | Median (ms) |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| {pipeline} | {name} | {init_ms:.1f} | {median_ms:.1f} |"
        for pipeline, name, init_ms, median_ms in rows
    )
    return lines


def _write_results(
    rows: list[tuple[str, str, float, float]], results_dir: Path
) -> Path:
    """Write the benchmark table to a markdown file; return its path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = results_dir / f"benchmark-{stamp}.md"
    out_path.write_text("\n".join(_table_rows(rows)) + "\n")
    return out_path


def main(argv: Iterable[str] | None = None) -> None:
    """CLI entrypoint."""
    args = _parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.WARNING)

    rows = [_benchmark_detection(preset, args.image, args.runs) for preset in PRESETS]
    rows.append(_benchmark_cache(args.image, args.runs))
    rows.append(_benchmark_verification(args.image, args.runs))
    rows.extend(_benchmark_classifiers(args.image, args.runs))
    rows.append(_benchmark_crop(args.image, args.runs))
    rows.append(_benchmark_crop(args.crop_image, args.runs))
    rows.append(_benchmark_forensics(args.image, args.runs))
    rows.extend(_benchmark_ocr(args.mrz_image, args.runs))
    rows.extend(_benchmark_end_to_end(args.mrz_image, args.runs))

    _print_header(args.markdown)
    for row in rows:
        _print_row(row, args.markdown)

    out_path = _write_results(rows, args.results_dir)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
