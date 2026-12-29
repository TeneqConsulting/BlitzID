"""Benchmark script — timing for detection, cache, OCR/MRZ, crop, classifiers,
barcode, consistency, liveness, and advisory forensics.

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
from collections.abc import Callable, Iterable, Sequence
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]

from blitzid import (
    AntiSpoofReader,
    BarcodeHeight,
    BarcodeReader,
    BarcodeRecord,
    DocumentCropper,
    ExtractedField,
    Face,
    FaceAttributeReader,
    FaceAttributes,
    FaceDetectorDNN,
    FaceVerifier,
    LivenessAction,
    MRZRecord,
    OCRText,
    RapidOCRReader,
    StructuredOCR,
    analyze_forensics,
    cross_check,
    document_photo,
    printed_lines,
    verify_action,
)

PRESETS = ("fast", "balanced", "accurate")
_INIT_RUNS = 5

_AAMVA_SAMPLE = (
    "@\n\x1e\rANSI 636000100102DL00410278ZV03190008DLDAQT64235789\n"
    "DCSSAMPLE\nDDEN\nDACMICHAEL\nDDFN\nDADJOHN\nDDGN\nDCUJR\nDCAD\n"
    "DCBK\nDCDPH\nDBD06062019\nDBB06061986\nDBA12102024\nDBC1\n"
    "DAU068 in\nDAYBRO\nDAG2300 WEST BROAD STREET\nDAIRICHMOND\nDAJVA\n"
    "DAK232690000  \nDCF2424244747474786102204\nDCGUSA\nDCK123456789\n"
    "DDAF\nDDB06062018\nDDC06062020\nDDD1\rZVZVA01\r"
)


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
        "--passport-image",
        type=Path,
        default=Path("images/td3_passport_specimen.jpg"),
        help="TD3 passport image for MRZ and end-to-end benchmarks (path).",
    )
    parser.add_argument(
        "--license-image",
        type=Path,
        default=Path("images/nys_driver_license_sample.webp"),
        help="Visual-zone OCR image for the license benchmark (path).",
    )
    parser.add_argument(
        "--multi-face-image",
        type=Path,
        default=Path("images/solvay_conference_1927.jpg"),
        help="Multi-face image for the detection benchmark (path).",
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


def _benchmark_multi_face(image: Path, runs: int) -> tuple[str, str, float, float]:
    """Time one balanced detection on a multi-face image."""
    detector = FaceDetectorDNN.create_balanced_detector(log_level=logging.WARNING)

    def detect() -> None:
        detector.clear_cache()
        detector.detect_face(image)

    timings = _timed_ms(detect, runs)
    return (
        "balanced",
        f"detect_face ({image.name}, multi-face)",
        0.0,
        statistics.median(timings),
    )


def _benchmark_reading(
    name: str,
    func: Callable[[], object],
    runs: int,
    label: str = "read",
) -> tuple[str, str, float, float]:
    """Time an OCR/MRZ read; init is part of the first warm-up call."""
    start = time.perf_counter()
    func()
    init_ms = (time.perf_counter() - start) * 1000
    timings = _timed_ms(func, runs)
    return (name, label, init_ms, statistics.median(timings))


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


def _benchmark_ocr(
    mrz_image: Path,
    passport_image: Path,
    license_image: Path,
    runs: int,
) -> list[tuple[str, str, float, float]]:
    """Benchmark OCR variants and MRZ fast/full/passport paths."""
    from blitzid import MRZReader, RapidOCRReader

    reader = RapidOCRReader(log_level=logging.WARNING)
    onnx_reader = RapidOCRReader(
        engine="onnxruntime",
        fallback_model_type=None,
        log_level=logging.WARNING,
    )
    medium_reader = RapidOCRReader(
        model_type="medium",
        log_level=logging.WARNING,
    )
    mrz = MRZReader(reader=reader, log_level=logging.WARNING)
    mrz_full = MRZReader(reader=reader, fast_crop=False, log_level=logging.WARNING)
    mrz_passport = MRZReader(reader=reader, log_level=logging.WARNING)
    return [
        _benchmark_reading("RapidOCRReader", lambda: reader.read(mrz_image), runs),
        _benchmark_reading(
            "RapidOCRReader (onnxruntime)",
            lambda: onnx_reader.read(mrz_image),
            runs,
        ),
        _benchmark_reading(
            "RapidOCRReader (medium, OpenVINO)",
            lambda: medium_reader.read(mrz_image),
            runs,
        ),
        _benchmark_reading(
            "RapidOCRReader (license)",
            lambda: reader.read(license_image),
            runs,
        ),
        _benchmark_reading("MRZReader", lambda: mrz.read(mrz_image), runs),
        _benchmark_reading(
            "MRZReader (full image)",
            lambda: mrz_full.read(mrz_image),
            runs,
        ),
        _benchmark_reading(
            "MRZReader (TD3 passport)",
            lambda: mrz_passport.read(passport_image),
            runs,
        ),
    ]


def _structured_read(
    reader: RapidOCRReader,
    cropper: DocumentCropper,
    image: np.ndarray,
    *,
    crop_first: bool,
) -> list[OCRText]:
    """Read printed-zone OCR lines as the structured section does."""
    if not crop_first:
        return printed_lines(reader.read(image))
    crop, report = cropper.crop_classical(image)
    usable = (
        report.quad is not None
        and report.checks.get("document_found") == "pass"
        and report.verdict in {"pass", "warn"}
    )
    if usable and crop is not None:
        return printed_lines(reader.read(crop))
    return printed_lines(reader.read(image))


def _benchmark_structured_reading(
    license_image: Path,
    passport_image: Path,
    runs: int,
) -> list[tuple[str, str, float, float]]:
    """Benchmark crop-first structured-path reading vs full-page OCR."""
    reader = RapidOCRReader(log_level=logging.WARNING)
    cropper = DocumentCropper(deep_fallback=False, log_level=logging.WARNING)
    rows: list[tuple[str, str, float, float]] = []
    for image in (license_image, passport_image):
        loaded = cv2.imread(str(image))
        if loaded is None:
            raise SystemExit(f"cannot read benchmark image: {image}")
        for crop_first in (True, False):
            mode = "crop-first" if crop_first else "full page"

            def read(page: np.ndarray = loaded, use_crop: bool = crop_first) -> None:
                _structured_read(reader, cropper, page, crop_first=use_crop)

            rows.append(
                _benchmark_reading(
                    "RapidOCRReader",
                    read,
                    runs,
                    label=f"structured path {mode} ({image.name})",
                )
            )
    return rows


def _benchmark_end_to_end(
    images: Sequence[Path], runs: int
) -> list[tuple[str, str, float, float]]:
    """Time the full ID-read flow: detect → OCR+MRZ → 1:1 verify, in memory.

    Reported as two rows per image — the warm median and the p95 — over
    *runs* executions. The p95 is the number to hold against a sub-second
    full-ID-read bar. (Document crop is benchmarked separately; a
    crop-then-read flow depends on the document filling the frame.)
    """
    from blitzid import FaceVerifier, MRZReader, RapidOCRReader

    ocr_reader = RapidOCRReader(log_level=logging.WARNING)
    mrz_reader = MRZReader(reader=ocr_reader, log_level=logging.WARNING)
    detector = FaceDetectorDNN.create_balanced_detector(log_level=logging.WARNING)
    verifier = FaceVerifier(log_level=logging.WARNING)
    rows: list[tuple[str, str, float, float]] = []

    for image in images:

        def flow(current: Path = image) -> None:
            loaded = cv2.imread(str(current))
            if loaded is None:
                raise SystemExit(f"cannot read benchmark image: {current}")
            faces, _, _ = detector.detect_from_array(loaded)
            mrz_reader.read(loaded)
            if faces:
                verifier.verify_faces(loaded, faces[0], loaded, faces[0])

        start = time.perf_counter()
        flow()
        init_ms = (time.perf_counter() - start) * 1000
        timings = _timed_ms(flow, runs)
        rows.extend(
            [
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
        )
    return rows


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
            "FaceAttributeReader (small)",
            lambda: FaceAttributeReader(model_type="small", log_level=logging.WARNING),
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


def _benchmark_barcode(runs: int) -> tuple[str, str, float, float]:
    """Time PDF417 decoding and AAMVA parsing on a synthetic payload."""
    import zxingcpp

    symbol = np.asarray(
        zxingcpp.create_barcode(
            _AAMVA_SAMPLE, format=zxingcpp.BarcodeFormat.PDF417
        ).to_image()
    )
    init_timings = []
    for _ in range(_INIT_RUNS):
        start = time.perf_counter()
        reader = BarcodeReader(log_level=logging.WARNING)
        init_timings.append((time.perf_counter() - start) * 1000)
    timings = _timed_ms(lambda: reader.read(symbol), runs)
    return (
        "BarcodeReader",
        "read (synthetic AAMVA PDF417)",
        statistics.median(init_timings),
        statistics.median(timings),
    )


def _consistency_inputs() -> tuple[
    StructuredOCR, MRZRecord, FaceAttributes, BarcodeRecord
]:
    """Representative synthetic records for the pure consistency check."""
    structured = StructuredOCR(
        document_type="id",
        fields=[
            ExtractedField(name="document_number", value="SPECI2014", confidence=0.9),
            ExtractedField(name="date_of_birth", value="1965-03-10", confidence=0.9),
            ExtractedField(name="date_of_expiry", value="2026-03-09", confidence=0.9),
            ExtractedField(name="surname", value="DE BRUIJN", confidence=0.9),
            ExtractedField(
                name="given_names", value="WILLEKE LISELOTTE", confidence=0.9
            ),
            ExtractedField(name="sex", value="F", confidence=0.9),
        ],
        raw_text="SPECIMEN",
    )
    mrz = MRZRecord(
        mrz_type="TD3",
        document_code="P<",
        issuer="UTO",
        document_number="SPECI2014",
        birth_date="650310",
        sex="F",
        expiry_date="260309",
        nationality="UTO",
        surname="DE BRUIJN",
        given_names="WILLEKE LISELOTTE",
        optional_data1="",
    )
    photo = FaceAttributes(
        bbox=(0, 0, 10, 10),
        confidence=0.95,
        age="60-69",
        gender="Female",
        age_confidence=0.5,
        gender_confidence=0.9,
    )
    barcode = BarcodeRecord(
        jurisdiction="636000",
        aamva_version="08",
        jurisdiction_version="01",
        family_name="SAMPLE",
        given_name="MICHAEL",
        middle_name="JOHN",
        birth_date=date(1986, 6, 6),
        issue_date=date(2019, 6, 6),
        expiry_date=date(2024, 12, 10),
        sex="M",
        license_number="T64235789",
        height=BarcodeHeight(value=68, unit="in"),
        extra_tags={},
        symbology="PDF417",
    )
    return structured, mrz, photo, barcode


def _benchmark_consistency(runs: int) -> tuple[str, str, float, float]:
    """Time the pure printed/MRZ/barcode/photo cross-check and photo pick."""
    structured, mrz, photo, barcode = _consistency_inputs()

    def check() -> None:
        cross_check(
            structured,
            mrz=mrz,
            photo=photo,
            barcode=barcode,
            today=date(2026, 10, 1),
        )
        document_photo([photo])

    timings = _timed_ms(check, runs)
    return (
        "Consistency",
        "cross_check + document_photo (synthetic records)",
        0.0,
        statistics.median(timings),
    )


def _sample_face(
    nose_x: float = 50.0, mouth_half: float = 10.0, height: int = 60
) -> Face:
    """One synthetic face whose eye gap scales with its height."""
    eye_half = height / 6
    landmarks = (
        (50.0 - eye_half, 40.0),
        (50.0 + eye_half, 40.0),
        (nose_x, 55.0),
        (50.0 - mouth_half, 70.0),
        (50.0 + mouth_half, 70.0),
    )
    return Face(bbox=(30, 10, 40, height), confidence=0.9, landmarks=landmarks)


def _benchmark_liveness(runs: int) -> tuple[str, str, float, float]:
    """Time challenge-response liveness motion checks (pure geometry)."""
    frames: tuple[tuple[LivenessAction, tuple[Face, Face, Face]], ...] = (
        ("turn_head", (_sample_face(48), _sample_face(52), _sample_face(58))),
        (
            "smile",
            (
                _sample_face(mouth_half=10),
                _sample_face(mouth_half=11),
                _sample_face(mouth_half=12),
            ),
        ),
        (
            "move_closer",
            (
                _sample_face(height=60),
                _sample_face(height=70),
                _sample_face(height=80),
            ),
        ),
    )

    def verify() -> None:
        for action, faces in frames:
            verify_action(action, faces)

    timings = _timed_ms(verify, runs)
    return (
        "Liveness",
        "verify_action (3 actions, synthetic frames)",
        0.0,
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

    rows: list[tuple[str, str, float, float]] = [
        _benchmark_detection(preset, args.image, args.runs) for preset in PRESETS
    ]
    rows.append(_benchmark_cache(args.image, args.runs))
    rows.append(_benchmark_multi_face(args.multi_face_image, args.runs))
    rows.append(_benchmark_verification(args.image, args.runs))
    rows.extend(_benchmark_classifiers(args.image, args.runs))
    rows.append(_benchmark_crop(args.image, args.runs))
    rows.append(_benchmark_crop(args.crop_image, args.runs))
    rows.append(_benchmark_forensics(args.image, args.runs))
    rows.append(_benchmark_barcode(args.runs))
    rows.append(_benchmark_consistency(args.runs))
    rows.append(_benchmark_liveness(args.runs))
    rows.extend(
        _benchmark_ocr(
            args.mrz_image,
            args.passport_image,
            args.license_image,
            args.runs,
        )
    )
    rows.extend(
        _benchmark_structured_reading(
            args.license_image,
            args.passport_image,
            args.runs,
        )
    )
    rows.extend(
        _benchmark_end_to_end(
            [args.mrz_image, args.passport_image],
            args.runs,
        )
    )

    _print_header(args.markdown)
    for row in rows:
        _print_row(row, args.markdown)

    out_path = _write_results(rows, args.results_dir)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
