"""Tests for blitzid.reading.forensics — cheap advisory tamper signals.

All tests are pure-function and fast: synthetic images only, no models,
no network.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from blitzid import (
    CopyMoveSignal,
    ElaSignal,
    FileMetadata,
    ForensicsReport,
    JpegGridSignal,
    SuspectRegion,
    analyze_forensics,
)
from blitzid.exceptions import ImageError
from blitzid.reading.forensics import (
    FORENSICS_ADVISORY,
    FORENSICS_MAX_SIDE,
    _regions_from_mask,
    _to_source_region,
)


def _noise_image(width: int = 640, height: int = 480, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(190, 12, (height, width, 3)), 0, 255).astype(np.uint8)


def _copy_move_image(scale: int = 1) -> np.ndarray:
    rng = np.random.default_rng(42)
    height, width = 700 * scale, 1000 * scale
    patch_w, patch_h = 180 * scale, 140 * scale
    image = np.full((height, width, 3), 240, dtype=np.uint8)
    patch = rng.integers(0, 255, (patch_h, patch_w, 3), dtype=np.uint8)
    for row in range(0, patch_h, max(1, 20 * scale)):
        cv2.line(patch, (0, row), (patch_w, row), (0, 0, 0), 2)
    for col in range(0, patch_w, max(1, 20 * scale)):
        cv2.line(patch, (col, 0), (col, patch_h), (255, 255, 255), 2)
    for y0, x0 in ((120, 100), (420, 650)):
        image[y0 * scale : y0 * scale + patch_h, x0 * scale : x0 * scale + patch_w] = (
            patch
        )
    return image


def _ela_image() -> np.ndarray:
    rng = np.random.default_rng(1)
    image = np.full((600, 800, 3), 225, dtype=np.uint8)
    patch = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    image[150:246, 300:428] = patch
    return image


def _jpeg_bytes(
    image: np.ndarray, *, software: str | None = None, extra_exif: bool = False
) -> bytes:
    exif = Image.Exif()
    if software is not None:
        exif[0x0131] = software
    if extra_exif:
        exif[0x010F] = "TestCam"
    buffer = io.BytesIO()
    kwargs = {"format": "JPEG", "quality": 90}
    if software is not None or extra_exif:
        kwargs["exif"] = exif.tobytes()
    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(buffer, **kwargs)
    return buffer.getvalue()


def _assert_region_in_bounds(region: SuspectRegion, width: int, height: int) -> None:
    assert region.x >= 0
    assert region.y >= 0
    assert region.x + region.width <= width
    assert region.y + region.height <= height


def _assert_copy_move_report(report: ForensicsReport) -> None:
    assert isinstance(report, ForensicsReport)
    assert isinstance(report.copy_move, CopyMoveSignal)
    assert report.copy_move.flagged is True
    assert report.copy_move.inliers >= 30
    assert report.copy_move.matches >= report.copy_move.inliers
    assert len(report.copy_move.regions) == 2
    for region in report.copy_move.regions:
        assert isinstance(region, SuspectRegion)
        _assert_region_in_bounds(region, report.width, report.height)
    assert report.flagged is True


class TestForensicsSignals:
    def test_copy_move_is_flagged_with_two_regions(self) -> None:
        report = analyze_forensics(_copy_move_image())
        _assert_copy_move_report(report)
        assert report.advisory == FORENSICS_ADVISORY

    def test_clean_noise_image_has_no_flags_or_regions(self) -> None:
        report = analyze_forensics(_noise_image())
        assert report.flagged is False
        assert report.copy_move.flagged is False
        assert report.ela.flagged is False
        assert report.jpeg_grid.flagged is False
        assert report.metadata.flagged is False
        assert report.copy_move.regions == ()
        assert report.ela.regions == ()
        assert report.jpeg_grid.regions == ()

    def test_ela_flags_high_contrast_recompression_block(self) -> None:
        report = analyze_forensics(_ela_image())
        assert isinstance(report.ela, ElaSignal)
        assert report.ela.flagged is True
        assert report.ela.ratio >= 6.5
        assert report.ela.regions
        region = report.ela.regions[0]
        assert 0 <= region.x < report.width
        assert region.x + region.width <= report.width

    def test_image_smaller_than_analysis_block_reports_normally(self) -> None:
        report = analyze_forensics(np.full((12, 12, 3), 200, dtype=np.uint8))
        assert (report.analyzed_width, report.analyzed_height) == (12, 12)
        assert np.isfinite(report.ela.ratio)
        assert report.flagged is False
        for signal in (report.copy_move, report.ela, report.jpeg_grid):
            assert signal.flagged is False

    def test_uniform_image_grid_score_is_finite_and_zero(self) -> None:
        report = analyze_forensics(np.full((128, 128, 3), 200, dtype=np.uint8))
        assert isinstance(report.jpeg_grid, JpegGridSignal)
        assert np.isfinite(report.jpeg_grid.z_score)
        assert report.jpeg_grid.z_score == 0.0
        assert report.jpeg_grid.flagged is False
        assert report.flagged is False

    def test_large_image_is_bounded_and_regions_map_to_source(self) -> None:
        report = analyze_forensics(_copy_move_image(scale=2))
        assert (report.width, report.height) == (2000, 1400)
        assert (report.analyzed_width, report.analyzed_height) == (
            FORENSICS_MAX_SIDE,
            700,
        )
        assert report.copy_move.flagged is True
        for region in report.copy_move.regions:
            _assert_region_in_bounds(region, 2000, 1400)
        assert any(region.x > 1000 for region in report.copy_move.regions)

    def test_to_source_region_scales_and_clips(self) -> None:
        region = _to_source_region(
            (100, 50, 200, 100), scale=0.5, width=2000, height=1400
        )
        assert region == SuspectRegion(x=200, y=100, width=400, height=200)
        clipped = _to_source_region(
            (900, 600, 200, 200), scale=0.5, width=2000, height=1400
        )
        assert clipped.x + clipped.width <= 2000
        assert clipped.y + clipped.height <= 1400
        assert clipped.width >= 1 and clipped.height >= 1

    def test_non_positive_max_side_raises(self) -> None:
        with pytest.raises(ImageError, match="max_side"):
            analyze_forensics(_noise_image(), max_side=0)

    def test_invalid_image_raises(self) -> None:
        with pytest.raises(ImageError):
            analyze_forensics(np.zeros((1, 1, 3), dtype=np.uint8))


class TestForensicsMetadata:
    def test_editing_software_in_encoded_bytes_is_flagged(self) -> None:
        image = _noise_image()
        data = _jpeg_bytes(image, software="Adobe Photoshop 25.0")
        report = analyze_forensics(image, encoded_bytes=data)
        assert isinstance(report.metadata, FileMetadata)
        assert report.metadata.format == "JPEG"
        assert report.metadata.software == "Adobe Photoshop 25.0"
        assert report.metadata.has_exif is True
        assert report.metadata.editing_software is True
        assert report.metadata.flagged is True
        assert report.flagged is True
        assert report.advisory == FORENSICS_ADVISORY

    def test_phone_software_is_not_flagged(self) -> None:
        image = _noise_image()
        data = _jpeg_bytes(image, software="Android 14")
        report = analyze_forensics(image, encoded_bytes=data)
        assert report.metadata.software == "Android 14"
        assert report.metadata.has_exif is True
        assert report.metadata.editing_software is False
        assert report.metadata.flagged is False

    def test_exif_without_software_is_not_flagged(self) -> None:
        image = _noise_image()
        data = _jpeg_bytes(image, extra_exif=True)
        report = analyze_forensics(image, encoded_bytes=data)
        assert report.metadata.has_exif is True
        assert report.metadata.software is None
        assert report.metadata.flagged is False

    def test_path_input_reads_metadata(self, tmp_path: Path) -> None:
        image = _noise_image()
        target = tmp_path / "edited.jpg"
        target.write_bytes(_jpeg_bytes(image, software="GIMP 2.10"))
        report = analyze_forensics(target)
        assert report.metadata.format == "JPEG"
        assert report.metadata.software == "GIMP 2.10"
        assert report.metadata.editing_software is True
        assert report.metadata.flagged is True

    def test_png_without_metadata_is_unflagged(self) -> None:
        image = _noise_image()
        buffer = io.BytesIO()
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(
            buffer, format="PNG"
        )
        report = analyze_forensics(image, encoded_bytes=buffer.getvalue())
        assert report.metadata.format == "PNG"
        assert report.metadata.software is None
        assert report.metadata.has_exif is False
        assert report.metadata.flagged is False

    def test_malformed_encoded_bytes_raise(self) -> None:
        with pytest.raises(ImageError, match="metadata"):
            analyze_forensics(_noise_image(), encoded_bytes=b"not-an-image")

    def test_long_software_value_is_truncated(self) -> None:
        image = _noise_image()
        long_name = "Photoshop " + "x" * 200
        data = _jpeg_bytes(image, software=long_name)
        report = analyze_forensics(image, encoded_bytes=data)
        assert report.metadata.software is not None
        assert len(report.metadata.software) <= 80
        assert report.metadata.editing_software is True

    def test_array_input_has_no_metadata(self) -> None:
        report = analyze_forensics(_noise_image())
        assert report.metadata == FileMetadata()
        assert report.metadata.format is None


def test_region_mapping_never_returns_empty_for_a_flagged_mask() -> None:
    scores = np.array([[0.0, 2.5], [1.0, 0.0]], dtype=np.float32)
    regions = _regions_from_mask(
        scores,
        np.zeros_like(scores, dtype=bool),
        block=8,
        scale=1.0,
        width=32,
        height=32,
    )
    assert len(regions) == 1
    assert (regions[0].x, regions[0].y) == (8, 0)
