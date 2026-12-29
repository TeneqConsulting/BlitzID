"""Cheap classical tamper signals — advisory only, no models.

Four low-cost signals over a bounded copy of the image:

- copy-move: SIFT keypoints matched against themselves, filtered by
  spatial separation and ratio test, then RANSAC affine inliers;
- ELA: multi-quality JPEG recompression ratio of the strongest
  16x16 blocks against the median;
- JPEG grid: excess of 8x8 block-boundary gradients over interior
  gradients, scored as the maximum robust z-score of a block;
- file metadata: EXIF ``Software`` tag matching known image editors
  when the encoded source is available.

Each signal returns a raw score, a conservative ``flagged`` boolean,
and (when flagged) suspect rectangles in original image pixels. The
report is an advisory tamper signal, not proof of forgery: classical
forensics degrades after re-encoding and resizing, cannot detect
high-quality physical counterfeits, and repeated document patterns
can trigger copy-move false positives.
"""

from __future__ import annotations

import io
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from blitzid._image import ImageInput, load_image
from blitzid.exceptions import BlitzIDError, ImageError

if TYPE_CHECKING:
    from PIL.Image import Image as PILImageType

__all__ = [
    "CopyMoveSignal",
    "ElaSignal",
    "FileMetadata",
    "ForensicsReport",
    "JpegGridSignal",
    "SuspectRegion",
    "analyze_forensics",
]

FORENSICS_MAX_SIDE = 1000
FORENSICS_ADVISORY = "Advisory tamper signals only; not proof of forgery."

_ELA_QUALITIES = (90, 75, 50)
_ELA_BLOCK = 16
_ELA_TOP_FRACTION = 0.01
_ELA_MEDIAN_FLOOR = 2.0
_ELA_FLAG_RATIO = 6.5
_ELA_REGION_RATIO = 4.0
_JPEG_BLOCK = 8
_JPEG_INTERIOR_FLOOR = 0.5
_JPEG_MAD_FLOOR = 0.25
_JPEG_FLAG_Z = 10.0
_JPEG_REGION_Z = 8.0
_COPY_MOVE_FLAG_INLIERS = 30
_COPY_MOVE_MIN_POINTS = 4
_COPY_MOVE_MAX_FEATURES = 2000
_COPY_MOVE_SPATIAL_FRACTION = 0.03
_COPY_MOVE_RATIO = 0.75
_COPY_MOVE_KNN = 5
_COPY_MOVE_RANSAC_PX = 3.0
_MAX_REGIONS = 3
_METADATA_SOFTWARE_MAX = 80
_EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "lightroom",
    "illustrator",
    "gimp",
    "snapseed",
    "picsart",
    "canva",
    "affinity photo",
    "pixelmator",
    "photopea",
    "imagemagick",
    "inkscape",
    "krita",
    "acdsee",
    "luminar",
    "fotor",
    "microsoft paint",
)


@dataclass(frozen=True)
class SuspectRegion:
    """One suspect rectangle in original image pixels.

    Attributes:
        x: Left edge in source pixels.
        y: Top edge in source pixels.
        width: Region width in source pixels.
        height: Region height in source pixels.
    """

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class CopyMoveSignal:
    """Copy-move evidence: RANSAC affine inliers between image patches.

    Attributes:
        flagged: Whether the inlier count crossed the advisory
            threshold.
        inliers: RANSAC affine inliers among spatially separated
            keypoint matches.
        matches: Ratio-test matches before RANSAC.
        regions: Source and destination bounding boxes of the inlier
            points in original pixels, or empty when not flagged.
    """

    flagged: bool
    inliers: int
    matches: int
    regions: tuple[SuspectRegion, ...] = ()


@dataclass(frozen=True)
class ElaSignal:
    """Error-level-analysis score from multi-quality recompression.

    Attributes:
        flagged: Whether the mean top-block-to-median ratio crossed the
            advisory threshold.
        ratio: Mean over JPEG qualities of the strongest 1% of 16x16
            blocks' mean absolute recompression error divided by the
            larger of the image median and 2.0.
        regions: Strongest anomalous blocks in original pixels, or
            empty when not flagged.
    """

    flagged: bool
    ratio: float
    regions: tuple[SuspectRegion, ...] = ()


@dataclass(frozen=True)
class JpegGridSignal:
    """8x8 JPEG block-grid discontinuity score.

    Attributes:
        flagged: Whether the maximum block z-score crossed the advisory
            threshold.
        z_score: Maximum robust z-score of per-block boundary-gradient
            excess over interior gradients.
        regions: Strongest anomalous blocks in original pixels, or
            empty when not flagged.
    """

    flagged: bool
    z_score: float
    regions: tuple[SuspectRegion, ...] = ()


@dataclass(frozen=True)
class FileMetadata:
    """File-level metadata hints from the encoded source.

    Attributes:
        format: Container format reported by Pillow (e.g. ``JPEG``),
            or None when no encoded source was inspected.
        software: Truncated EXIF ``Software`` value when present.
        has_exif: Whether any EXIF block was present.
        editing_software: Whether ``software`` names a known image
            editor.
        flagged: Whether the metadata signal is flagged (currently
            equivalent to ``editing_software``).
    """

    format: str | None = None
    software: str | None = None
    has_exif: bool = False
    editing_software: bool = False
    flagged: bool = False


@dataclass(frozen=True)
class ForensicsReport:
    """Advisory tamper signals for one image.

    Attributes:
        width: Original image width in pixels.
        height: Original image height in pixels.
        analyzed_width: Width of the bounded working copy.
        analyzed_height: Height of the bounded working copy.
        flagged: True when any individual signal is flagged.
        advisory: Fixed advisory note; signals are not proof of forgery.
        copy_move: Copy-move signal.
        ela: Multi-quality recompression signal.
        jpeg_grid: JPEG block-grid discontinuity signal.
        metadata: Encoded-file metadata hints.
    """

    width: int
    height: int
    analyzed_width: int
    analyzed_height: int
    flagged: bool
    advisory: str
    copy_move: CopyMoveSignal
    ela: ElaSignal
    jpeg_grid: JpegGridSignal
    metadata: FileMetadata


def _bounded_work_copy(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale *img* so its longest side is at most *max_side*."""
    height, width = img.shape[:2]
    scale = min(1.0, max_side / float(max(height, width)))
    if scale >= 1.0:
        return img, 1.0
    work = cv2.resize(
        img,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return work, scale


def _to_source_region(
    region: tuple[int, int, int, int],
    *,
    scale: float,
    width: int,
    height: int,
) -> SuspectRegion:
    """Map a work-image rectangle back to clipped source pixels."""
    x, y, box_w, box_h = region
    x0 = max(0, min(width - 1, round(x / scale)))
    y0 = max(0, min(height - 1, round(y / scale)))
    x1 = max(x0 + 1, min(width, round((x + box_w) / scale)))
    y1 = max(y0 + 1, min(height, round((y + box_h) / scale)))
    return SuspectRegion(x=x0, y=y0, width=x1 - x0, height=y1 - y0)


def _regions_from_mask(
    scores: np.ndarray,
    mask: np.ndarray,
    *,
    block: int,
    scale: float,
    width: int,
    height: int,
) -> tuple[SuspectRegion, ...]:
    """Map the strongest connected components of *mask* to regions."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    components: list[tuple[float, int]] = []
    for label in range(1, count):
        component_score = float(scores[labels == label].mean())
        components.append((component_score, label))
    components.sort(reverse=True)
    if not components:
        flat = int(np.argmax(scores))
        row, col = divmod(flat, scores.shape[1])
        return (
            _to_source_region(
                (col * block, row * block, block, block),
                scale=scale,
                width=width,
                height=height,
            ),
        )
    regions: list[SuspectRegion] = []
    for _, label in components[:_MAX_REGIONS]:
        x, y, box_w, box_h, _ = stats[label]
        regions.append(
            _to_source_region(
                (
                    int(x) * block,
                    int(y) * block,
                    int(box_w) * block,
                    int(box_h) * block,
                ),
                scale=scale,
                width=width,
                height=height,
            )
        )
    return tuple(regions)


def _block_means(values: np.ndarray, block: int) -> np.ndarray:
    """Mean of non-overlapping ``block`` x ``block`` tiles.

    An image smaller than one tile yields a single whole-image tile.
    """
    height, width = values.shape[:2]
    rows, cols = height // block, width // block
    if rows == 0 or cols == 0:
        return np.array([[float(values.mean())]], dtype=np.float32)
    sized = values[: rows * block, : cols * block]
    return sized.reshape(rows, block, cols, block).mean(axis=(1, 3))


def _jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    """Re-encode *img* as JPEG at *quality* and decode it again."""
    try:
        ok, encoded = cv2.imencode(
            ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
        )
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else None
    except cv2.error as exc:
        raise ImageError(f"JPEG recompression failed ({type(exc).__name__})") from exc
    if not ok or decoded is None:
        raise ImageError("JPEG recompression failed")
    return decoded


def _ela_signal(
    work: np.ndarray, *, scale: float, width: int, height: int
) -> ElaSignal:
    """Compute the multi-quality ELA ratio and suspect regions."""
    original = work.astype(np.float32)
    ratios: list[float] = []
    normalized_maps: list[np.ndarray] = []
    for quality in _ELA_QUALITIES:
        recompressed = _jpeg_roundtrip(work, quality).astype(np.float32)
        diff = np.mean(np.abs(original - recompressed), axis=2)
        blocks = _block_means(diff, _ELA_BLOCK)
        top_count = max(1, int(blocks.size * _ELA_TOP_FRACTION))
        top = float(np.sort(blocks.ravel())[-top_count:].mean())
        median = max(float(np.median(blocks)), _ELA_MEDIAN_FLOOR) + 1e-3
        ratios.append(top / median)
        normalized_maps.append(blocks / median)
    ratio = float(np.mean(ratios))
    flagged = ratio >= _ELA_FLAG_RATIO
    if not flagged:
        return ElaSignal(flagged=False, ratio=ratio)
    mean_map = np.mean(normalized_maps, axis=0)
    regions = _regions_from_mask(
        mean_map,
        mean_map >= _ELA_REGION_RATIO,
        block=_ELA_BLOCK,
        scale=scale,
        width=width,
        height=height,
    )
    return ElaSignal(flagged=True, ratio=ratio, regions=regions)


def _jpeg_grid_scores(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Return per-block log boundary-excess z-scores and their maximum."""
    height, width = gray.shape
    rows, cols = height // _JPEG_BLOCK, width // _JPEG_BLOCK
    if rows == 0 or cols == 0:
        return np.zeros((1, 1), dtype=np.float32), 0.0
    sized = gray[: rows * _JPEG_BLOCK, : cols * _JPEG_BLOCK]
    dh = np.abs(np.diff(sized, axis=1, prepend=sized[:, :1]))
    dv = np.abs(np.diff(sized, axis=0, prepend=sized[:1, :]))
    dh = dh.reshape(rows, _JPEG_BLOCK, cols, _JPEG_BLOCK)
    dv = dv.reshape(rows, _JPEG_BLOCK, cols, _JPEG_BLOCK)
    boundary = dh[:, :, :, 0].mean(axis=1) + dv[:, 0, :, :].mean(axis=2)
    interior = (
        dh[:, :, :, 1:].mean(axis=(1, 3))
        + dv[:, 1:, :, :].mean(axis=(1, 3))
        + _JPEG_INTERIOR_FLOOR
    )
    excess = np.log(boundary / interior + 1e-6)
    median = float(np.median(excess))
    mad = float(np.median(np.abs(excess - median)))
    z_scores = (excess - median) / max(1.4826 * mad, _JPEG_MAD_FLOOR)
    return z_scores.astype(np.float32), float(z_scores.max())


def _jpeg_grid_signal(
    work: np.ndarray, *, scale: float, width: int, height: int
) -> JpegGridSignal:
    """Compute the JPEG block-grid discontinuity signal."""
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    z_scores, z_max = _jpeg_grid_scores(gray)
    flagged = z_max >= _JPEG_FLAG_Z
    if not flagged:
        return JpegGridSignal(flagged=False, z_score=z_max)
    regions = _regions_from_mask(
        z_scores,
        z_scores >= _JPEG_REGION_Z,
        block=_JPEG_BLOCK,
        scale=scale,
        width=width,
        height=height,
    )
    return JpegGridSignal(flagged=True, z_score=z_max, regions=regions)


def _self_matches(
    knn: Sequence[Sequence[cv2.DMatch]],
    keypoints: Sequence[cv2.KeyPoint],
    diagonal: float,
) -> list[tuple[int, int]]:
    """Pick ratio-tested non-self matches separated in space."""
    good: list[tuple[int, int]] = []
    for mlist in knn:
        candidates = []
        for match in mlist:
            if match.queryIdx == match.trainIdx:
                continue
            x1, y1 = keypoints[match.queryIdx].pt
            x2, y2 = keypoints[match.trainIdx].pt
            if math.hypot(x1 - x2, y1 - y2) > _COPY_MOVE_SPATIAL_FRACTION * diagonal:
                candidates.append(match)
            if len(candidates) >= 2:
                break
        if (
            len(candidates) >= 2
            and candidates[0].distance < _COPY_MOVE_RATIO * candidates[1].distance
        ):
            good.append((candidates[0].queryIdx, candidates[0].trainIdx))
    return good


def _copy_move_regions(
    source_points: np.ndarray,
    target_points: np.ndarray,
    *,
    scale: float,
    width: int,
    height: int,
) -> tuple[SuspectRegion, ...]:
    """Bounding regions of the inlier source and target points."""
    regions: list[SuspectRegion] = []
    for points in (source_points, target_points):
        xs, ys = points[:, 0], points[:, 1]
        span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
        pad = max(8.0, 0.1 * span)
        raw = (
            max(0, math.floor(float(xs.min()) - pad)),
            max(0, math.floor(float(ys.min()) - pad)),
            math.ceil(float(xs.max() - xs.min()) + 2 * pad),
            math.ceil(float(ys.max() - ys.min()) + 2 * pad),
        )
        region = _to_source_region(raw, scale=scale, width=width, height=height)
        if region not in regions:
            regions.append(region)
    return tuple(regions)


def _copy_move_signal(
    work: np.ndarray, *, scale: float, width: int, height: int
) -> CopyMoveSignal:
    """Detect copy-move with SIFT self-matching and RANSAC."""
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    try:
        detector = cv2.SIFT.create(
            nfeatures=_COPY_MOVE_MAX_FEATURES, contrastThreshold=0.03
        )
        keypoints, descriptors = detector.detectAndCompute(gray, None)
    except cv2.error as exc:
        raise ImageError(f"copy-move detection failed ({type(exc).__name__})") from exc
    if descriptors is None or len(keypoints) < _COPY_MOVE_MIN_POINTS:
        return CopyMoveSignal(flagged=False, inliers=0, matches=0)
    try:
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        knn = matcher.knnMatch(descriptors, descriptors, k=_COPY_MOVE_KNN)
        good = _self_matches(knn, keypoints, math.hypot(height, width))
        if len(good) < _COPY_MOVE_MIN_POINTS:
            return CopyMoveSignal(flagged=False, inliers=0, matches=len(good))
        source = np.asarray([keypoints[q].pt for q, _ in good], dtype=np.float32)
        target = np.asarray([keypoints[t].pt for _, t in good], dtype=np.float32)
        _, inlier_mask = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=_COPY_MOVE_RANSAC_PX,
            maxIters=2000,
            confidence=0.99,
        )
    except cv2.error as exc:
        raise ImageError(f"copy-move detection failed ({type(exc).__name__})") from exc
    if inlier_mask is None:
        return CopyMoveSignal(flagged=False, inliers=0, matches=len(good))
    selected = inlier_mask.ravel().astype(bool)
    inliers = int(selected.sum())
    flagged = inliers >= _COPY_MOVE_FLAG_INLIERS
    if not flagged:
        return CopyMoveSignal(flagged=False, inliers=inliers, matches=len(good))
    regions = _copy_move_regions(
        source[selected], target[selected], scale=scale, width=width, height=height
    )
    return CopyMoveSignal(
        flagged=True, inliers=inliers, matches=len(good), regions=regions
    )


def _clean_software(value: object) -> str | None:
    """Normalize and bound an EXIF Software value."""
    if value is None:
        return None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="ignore")
    elif isinstance(value, str):
        text = value
    else:
        text = str(value)
    printable = "".join(char if char.isprintable() else " " for char in text)
    cleaned = " ".join(printable.split())
    return cleaned[:_METADATA_SOFTWARE_MAX] or None


def _is_editing_software(software: str | None) -> bool:
    """Whether a normalized Software tag names a known image editor."""
    if not software:
        return False
    lowered = software.casefold()
    return any(keyword in lowered for keyword in _EDITING_SOFTWARE_KEYWORDS)


def _no_metadata() -> FileMetadata:
    """Empty metadata result for inputs without an encoded source."""
    return FileMetadata()


def _metadata_from_image(image: PILImageType) -> FileMetadata:
    """Read bounded metadata hints from an open Pillow image."""
    exif = image.getexif()
    software = _clean_software(exif.get(0x0131))
    if software is None:
        info = image.info if isinstance(image.info, dict) else {}
        software = _clean_software(info.get("Software"))
    editing = _is_editing_software(software)
    return FileMetadata(
        format=image.format,
        software=software,
        has_exif=bool(exif),
        editing_software=editing,
        flagged=editing,
    )


def _extract_metadata(
    source: str | Path | io.BytesIO | None,
) -> FileMetadata:
    """Read bounded metadata hints from an encoded source.

    Raises:
        BlitzIDError: If Pillow is missing from the installation.
        ImageError: If *source* cannot be parsed as a recognized image.
    """
    if source is None:
        return _no_metadata()
    try:
        from PIL import Image as PILImage
    except ImportError as exc:  # pragma: no cover
        raise BlitzIDError(
            "pillow is a required dependency but is not installed; reinstall blitzid"
        ) from exc
    try:
        with PILImage.open(source) as image:
            return _metadata_from_image(image)
    except (
        OSError,
        ValueError,
        SyntaxError,
        PILImage.DecompressionBombError,
    ) as exc:
        raise ImageError(
            "Could not read image metadata: not a recognized image file"
        ) from exc


def _metadata_source(
    image_input: ImageInput, encoded_bytes: bytes | None
) -> str | Path | io.BytesIO | None:
    """Choose the encoded source to inspect for metadata, if any."""
    if encoded_bytes is not None:
        return io.BytesIO(encoded_bytes)
    if isinstance(image_input, (str, Path)):
        return image_input
    return None


def analyze_forensics(
    image_input: ImageInput,
    *,
    encoded_bytes: bytes | None = None,
    max_side: int = FORENSICS_MAX_SIDE,
) -> ForensicsReport:
    """Compute cheap classical tamper signals for one image.

    Args:
        image_input: File path, NumPy BGR array, or PIL Image.
        encoded_bytes: Encoded file bytes for metadata inspection.
            Supplied by the API worker because it already holds the
            upload bytes; path inputs are inspected directly. Ignored
            for array/PIL inputs when omitted.
        max_side: Longest side of the bounded working copy used by the
            pixel signals. Defaults to :data:`FORENSICS_MAX_SIDE`;
            suspect regions are always returned in source pixels.

    Returns:
        Advisory per-signal scores, suspect regions, metadata hints,
        and a fixed disclaimer. Never a genuine/forged verdict.

    Raises:
        ImageError: If the image cannot be loaded, is invalid, or
            *max_side* is not positive.
        BlitzIDError: If a required core dependency is missing.
    """
    if max_side <= 0:
        raise ImageError("max_side must be positive")
    logger = logging.getLogger(__name__)
    img = load_image(image_input, logger)
    height, width = img.shape[:2]
    work, scale = _bounded_work_copy(img, max_side)
    metadata = _extract_metadata(_metadata_source(image_input, encoded_bytes))
    copy_move = _copy_move_signal(work, scale=scale, width=width, height=height)
    ela = _ela_signal(work, scale=scale, width=width, height=height)
    jpeg_grid = _jpeg_grid_signal(work, scale=scale, width=width, height=height)
    flagged = any(signal.flagged for signal in (copy_move, ela, jpeg_grid, metadata))
    return ForensicsReport(
        width=width,
        height=height,
        analyzed_width=int(work.shape[1]),
        analyzed_height=int(work.shape[0]),
        flagged=flagged,
        advisory=FORENSICS_ADVISORY,
        copy_move=copy_move,
        ela=ela,
        jpeg_grid=jpeg_grid,
        metadata=metadata,
    )
