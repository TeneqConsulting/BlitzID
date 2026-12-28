"""MIDV-500 MRZ sweep — validate MRZReader against real document stills.

Fetches the per-document-type ground truth and the provided scan
rendition from the official FTP distribution
(``ftp://smartengines.com/midv-500/dataset/``), then runs
:class:`blitzid.MRZReader` on the MRZ-bearing document images and
aggregates failures by issuer and stable reason class.

The dataset stays in the platformdirs cache outside the repository.
The full per-image JSON (including parsed MRZ fields) is written into
the cache directory and must never be committed; only the issuer-level
markdown summary is safe to share.

Run examples::

    python scripts/midv_sweep.py --fetch
    python scripts/midv_sweep.py --limit 5
    python scripts/midv_sweep.py --out ~/.cache/blitzid/midv500/run.json
"""

from __future__ import annotations

import argparse
import contextlib

# MIDV-500 is distributed over anonymous FTP only (no HTTPS mirror).
import ftplib  # nosec B402
import json
import logging
import struct
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

import platformdirs

from blitzid import MRZReader, MRZRecord
from blitzid.exceptions import BlitzIDError, MRZError

_logger = logging.getLogger("midv_sweep")

_FTP_HOST = "smartengines.com"
_FTP_DATASET_DIR = "/midv-500/dataset"
_SOURCE_URL = f"ftp://{_FTP_HOST}{_FTP_DATASET_DIR}/"
_FTP_TIMEOUT = 120
_FTP_BLOCKSIZE = 64 * 1024
_ZIP_TAIL_BYTES = 300_000
_ZIP_LOCAL_HEADER = b"PK\x03\x04"
_ZIP_CENTRAL_HEADER = b"PK\x01\x02"
_ZIP_END_HEADER = b"PK\x05\x06"
_DATASET_DIRNAME = "dataset"
_DEFAULT_OUT_NAME = "midv500_sweep.json"

_MRZ_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
_MRZ_LENGTHS = frozenset({30, 36, 44})
_MRZ_LAYOUTS: tuple[tuple[tuple[int, ...], str], ...] = (
    ((30, 30, 30), "TD1"),
    ((36, 36), "TD2"),
    ((44, 44), "TD3"),
)
_CHECK_FIELD_LABELS: tuple[tuple[str, str], ...] = (
    ("composite", "composite"),
    ("document number", "document number"),
    ("birth date", "birth date"),
    ("expiry date", "expiry date"),
    ("personal number", "personal number"),
)

Status = Literal["ok", "failed", "skipped"]


class _RangeComplete(Exception):
    """Stops an FTP stream once the requested byte range is complete."""


@dataclass(frozen=True)
class _ZipEntry:
    """One entry in a remote ZIP central directory."""

    method: int
    crc: int
    compressed_size: int
    local_header_offset: int


@dataclass(frozen=True)
class _DocumentSpec:
    """One MIDV-500 document type and its selected still image."""

    document_dir: str
    document_type: str
    document_kind: str
    issuer: str
    image_path: Path
    mrz_layout: str | None


@dataclass(frozen=True)
class _ImageResult:
    """Outcome for one document image."""

    document_dir: str
    document_type: str
    document_kind: str
    issuer: str
    image: str
    mrz_layout: str | None
    status: Status
    reason: str | None
    fields: tuple[tuple[str, str], ...]
    error: str | None


@dataclass(frozen=True)
class _DocumentSummary:
    """PII-free aggregate for one issuer/document-type pair."""

    issuer: str
    document_type: str
    document_kind: str
    attempts: int
    ok: int
    reasons: tuple[tuple[str, int], ...]

    @property
    def failed(self) -> int:
        return self.attempts - self.ok

    @property
    def failure_rate(self) -> float:
        return self.failed / self.attempts if self.attempts else 0.0


def _default_cache_dir() -> Path:
    return Path(platformdirs.user_cache_dir("blitzid")) / "midv500"


def _connect(host: str) -> ftplib.FTP:
    """Open an anonymous FTP connection to the public dataset host."""
    return ftplib.FTP(host, timeout=_FTP_TIMEOUT)  # nosec B321


def _ftp_range(host: str, remote_path: str, offset: int, length: int) -> bytes:
    """Read exactly *length* bytes at *offset* from an FTP server."""
    chunks = bytearray()

    def collect(chunk: bytes) -> None:
        chunks.extend(chunk)
        if len(chunks) >= length:
            raise _RangeComplete

    ftp = _connect(host)
    try:
        ftp.login()
        with contextlib.suppress(_RangeComplete):
            ftp.retrbinary(
                f"RETR {remote_path}", collect, rest=offset, blocksize=_FTP_BLOCKSIZE
            )
    finally:
        try:
            ftp.quit()
        except (OSError, EOFError, ftplib.Error):
            ftp.close()
    return bytes(chunks[:length])


def _read_zip_directory(host: str, remote_path: str) -> dict[str, _ZipEntry]:
    """Read and parse the ZIP central directory over FTP."""
    with _connect(host) as ftp:
        ftp.login()
        size = ftp.size(remote_path)
        if size is None:
            raise BlitzIDError(f"FTP server did not report a size for {remote_path}")
        tail_len = min(size, _ZIP_TAIL_BYTES)
        tail = bytearray()
        ftp.retrbinary(
            f"RETR {remote_path}",
            tail.extend,
            rest=size - tail_len,
            blocksize=_FTP_BLOCKSIZE,
        )
        cd_offset, cd_size = _parse_eocd(bytes(tail), remote_path)
        directory = bytearray()
        ftp.retrbinary(
            f"RETR {remote_path}",
            directory.extend,
            rest=cd_offset,
            blocksize=_FTP_BLOCKSIZE,
        )
    return _parse_central_directory(bytes(directory[:cd_size]), remote_path)


def _parse_eocd(tail: bytes, source: str) -> tuple[int, int]:
    """Return ``(central_directory_offset, central_directory_size)``."""
    index = tail.rfind(_ZIP_END_HEADER)
    if index < 0 or index + 22 > len(tail):
        raise BlitzIDError(f"no ZIP end-of-central-directory record in {source}")
    unpacked = struct.unpack_from("<IHHHHIIH", tail, index)
    cd_size = unpacked[5]
    cd_offset = unpacked[6]
    return cd_offset, cd_size


def _parse_central_directory(directory: bytes, source: str) -> dict[str, _ZipEntry]:
    """Parse ZIP central-directory entries keyed by archive path."""
    entries: dict[str, _ZipEntry] = {}
    pos = 0
    try:
        while pos < len(directory):
            if pos + 46 > len(directory):
                raise BlitzIDError(f"truncated ZIP central directory in {source}")
            if directory[pos : pos + 4] != _ZIP_CENTRAL_HEADER:
                raise BlitzIDError(f"bad ZIP central-directory signature in {source}")
            fields = struct.unpack_from("<IHHHHHHIIIHHHHHII", directory, pos)
            name_len, extra_len, comment_len = fields[10], fields[11], fields[12]
            name_start = pos + 46
            name_end = name_start + name_len
            name = directory[name_start:name_end].decode("utf-8", errors="replace")
            entries[name] = _ZipEntry(
                method=fields[4],
                crc=fields[7],
                compressed_size=fields[8],
                local_header_offset=fields[16],
            )
            pos = name_end + extra_len + comment_len
    except struct.error as exc:
        raise BlitzIDError(f"malformed ZIP central directory in {source}") from exc
    return entries


def _inflate_entry(name: str, entry: _ZipEntry, raw: bytes) -> bytes:
    """Decode one ZIP entry payload and verify its CRC32."""
    try:
        if entry.method == 0:
            data = raw
        elif entry.method == 8:
            data = zlib.decompress(raw, -15)
        else:
            raise BlitzIDError(f"unsupported ZIP compression method {entry.method}")
    except zlib.error as exc:
        raise BlitzIDError(f"cannot inflate {name}") from exc
    if zlib.crc32(data) & 0xFFFFFFFF != entry.crc:
        raise BlitzIDError(f"CRC32 mismatch for {name}")
    return data


def _extract_entry(
    remote_path: str, name: str, entry: _ZipEntry, destination: Path
) -> None:
    """Fetch one ZIP entry by byte range, verify CRC32, and write it."""
    header = _ftp_range(_FTP_HOST, remote_path, entry.local_header_offset, 30)
    if len(header) != 30 or header[:4] != _ZIP_LOCAL_HEADER:
        raise BlitzIDError(f"bad ZIP local header for {name}")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    payload_offset = entry.local_header_offset + 30 + name_len + extra_len
    raw = _ftp_range(_FTP_HOST, remote_path, payload_offset, entry.compressed_size)
    if len(raw) != entry.compressed_size:
        raise BlitzIDError(f"short read for {name}")
    data = _inflate_entry(name, entry, raw)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def _fetch_archive(archive_name: str, dataset_dir: Path) -> None:
    """Fetch the root scan and ground truth JSON from one archive."""
    document_dir = archive_name.removesuffix(".zip")
    ground_truth_rel = f"{document_dir}/ground_truth/{document_dir}.json"
    image_rel = f"{document_dir}/images/{document_dir}.tif"
    targets = {
        ground_truth_rel: dataset_dir
        / document_dir
        / "ground_truth"
        / f"{document_dir}.json",
        image_rel: dataset_dir / document_dir / "images" / f"{document_dir}.tif",
    }
    if all(path.is_file() for path in targets.values()):
        _logger.info("cached %s", document_dir)
        return
    remote_path = f"{_FTP_DATASET_DIR}/{archive_name}"
    entries = _read_zip_directory(_FTP_HOST, remote_path)
    for rel_name, destination in targets.items():
        if destination.is_file():
            continue
        entry = entries.get(rel_name)
        if entry is None:
            raise BlitzIDError(f"missing {rel_name} in {remote_path}")
        _extract_entry(remote_path, rel_name, entry, destination)
    _logger.info("fetched %s", document_dir)


def _list_archives() -> list[str]:
    """List the dataset ZIP archive names from the official FTP directory."""
    with _connect(_FTP_HOST) as ftp:
        ftp.login()
        listing = ftp.nlst(_FTP_DATASET_DIR)
    archives = sorted(
        PurePosixPath(item).name for item in listing if item.endswith(".zip")
    )
    if not archives:
        raise BlitzIDError(f"no ZIP archives listed at {_SOURCE_URL}")
    return archives


def _fetch_dataset(cache_dir: Path, limit: int | None) -> None:
    """Fetch ground truth and scan renditions into the cache dataset dir."""
    archives = _list_archives()
    if limit is not None:
        archives = archives[:limit]
    dataset_dir = cache_dir / _DATASET_DIRNAME
    for archive in archives:
        _logger.info("fetching %s", archive)
        _fetch_archive(archive, dataset_dir)


def _select_image(images_dir: Path, document_dir: str) -> Path:
    """Pick the provided scan rendition for a document type."""
    candidates = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.stem == document_dir
    )
    if len(candidates) != 1:
        found = len(candidates)
        raise BlitzIDError(
            f"expected one provided image for {document_dir}, found {found}"
        )
    return candidates[0]


def _load_ground_truth(path: Path) -> object:
    """Read and parse a ground truth JSON file."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BlitzIDError(f"cannot read ground truth {path.name}") from exc


def _ground_truth_values(data: object) -> list[str]:
    """Extract string field values from a ground truth JSON mapping."""
    if not isinstance(data, dict):
        raise BlitzIDError("ground truth JSON is not an object")
    values: list[str] = []
    for item in data.values():
        if not isinstance(item, dict):
            continue
        value = item.get("value")
        if isinstance(value, str):
            values.append(value)
    return values


def _is_mrz_candidate(line: str) -> bool:
    """Whether a normalized ground-truth value looks like an MRZ line."""
    return (
        len(line) in _MRZ_LENGTHS
        and "<" in line
        and all(ch in _MRZ_CHARS for ch in line)
    )


def _detect_mrz_layout(data: object) -> str | None:
    """Return the MRZ layout present in ground truth, if any.

    A complete TD1/TD2/TD3 line group yields its layout name; any other
    MRZ-like lines yield ``"partial"`` so the reader still sees them.
    """
    counts: Counter[int] = Counter()
    for value in _ground_truth_values(data):
        line = "".join(value.split()).upper()
        if _is_mrz_candidate(line):
            counts[len(line)] += 1
    for lengths, layout in _MRZ_LAYOUTS:
        required = Counter(lengths)
        if all(counts[length] >= count for length, count in required.items()):
            return layout
    return "partial" if counts else None


def _document_kind(document_type: str) -> str:
    """Classify a document slug into a coarse document kind."""
    if "drvlic" in document_type:
        return "driving_licence"
    if "passport" in document_type and "card" not in document_type:
        return "passport"
    if "_id" in document_type:
        return "id_card"
    return "other"


def _discover_documents(dataset_dir: Path, limit: int | None) -> list[_DocumentSpec]:
    """Build document specs for the extracted MIDV-500 dataset."""
    if not dataset_dir.is_dir():
        raise BlitzIDError(
            f"dataset directory missing: {dataset_dir}; run with --fetch first"
        )
    specs: list[_DocumentSpec] = []
    for document_path in sorted(
        path for path in dataset_dir.iterdir() if path.is_dir()
    ):
        document_dir = document_path.name
        ground_truth = document_path / "ground_truth" / f"{document_dir}.json"
        images_dir = document_path / "images"
        if not ground_truth.is_file() or not images_dir.is_dir():
            continue
        image_path = _select_image(images_dir, document_dir)
        layout = _detect_mrz_layout(_load_ground_truth(ground_truth))
        document_type = document_dir.split("_", 1)[-1]
        issuer = document_type.split("_", 1)[0].upper()
        specs.append(
            _DocumentSpec(
                document_dir=document_dir,
                document_type=document_type,
                document_kind=_document_kind(document_type),
                issuer=issuer,
                image_path=image_path,
                mrz_layout=layout,
            )
        )
    if not specs:
        raise BlitzIDError(f"no MIDV-500 document folders found under {dataset_dir}")
    if limit is not None:
        specs = specs[:limit]
    return specs


def _classify_mrz_detail(detail: str) -> str:
    """Map one parser error detail to a stable, PII-free reason class."""
    if "check digit mismatch" in detail:
        for needle, label in _CHECK_FIELD_LABELS:
            if needle in detail:
                return f"{label} check digit mismatch"
        return "check digit mismatch"
    if "check digit ambiguous" in detail or "extended form requires" in detail:
        return "document number check digit mismatch"
    if "unsupported mrz line layout" in detail:
        return "unsupported MRZ layout"
    if "invalid" in detail:
        if detail.endswith(" name"):
            return "name field mismatch"
        if "date" in detail:
            return "invalid date"
        return "invalid field"
    return "other MRZ error"


def _classify_mrz_error(message: str) -> str:
    """Classify an MRZError message into a stable reason class."""
    lowered = message.lower()
    if "no mrz found" in lowered:
        return "no MRZ found"
    marker = "no valid mrz:"
    if marker not in lowered:
        return "other MRZ error"
    for detail in lowered.split(marker, 1)[1].split(";"):
        stripped = detail.strip()
        if not stripped or "more candidate" in stripped:
            continue
        return _classify_mrz_detail(stripped)
    return "malformed MRZ"


def _record_fields(record: MRZRecord) -> tuple[tuple[str, str], ...]:
    """Serialize an MRZRecord into raw name/value pairs."""
    return (
        ("mrz_type", record.mrz_type),
        ("document_code", record.document_code),
        ("issuer", record.issuer),
        ("document_number", record.document_number),
        ("birth_date", record.birth_date),
        ("sex", record.sex),
        ("expiry_date", record.expiry_date),
        ("nationality", record.nationality),
        ("surname", record.surname),
        ("given_names", record.given_names),
        ("optional_data1", record.optional_data1),
        ("optional_data2", record.optional_data2),
    )


def _base_result(
    spec: _DocumentSpec, status: Status, reason: str | None
) -> _ImageResult:
    return _ImageResult(
        document_dir=spec.document_dir,
        document_type=spec.document_type,
        document_kind=spec.document_kind,
        issuer=spec.issuer,
        image=f"{spec.document_dir}/images/{spec.image_path.name}",
        mrz_layout=spec.mrz_layout,
        status=status,
        reason=reason,
        fields=(),
        error=None,
    )


def _read_document(reader: MRZReader, spec: _DocumentSpec) -> _ImageResult:
    """Run MRZReader on one image and classify success or failure."""
    try:
        record = reader.read(spec.image_path)
    except MRZError as exc:
        message = str(exc)
        result = _base_result(spec, "failed", _classify_mrz_error(message))
        return replace(result, error=message)
    except BlitzIDError as exc:
        message = str(exc)
        reason = f"read error: {type(exc).__name__}"
        result = _base_result(spec, "failed", reason)
        return replace(result, error=message)
    result = _base_result(spec, "ok", None)
    return replace(result, fields=_record_fields(record))


def _sweep(reader: MRZReader, specs: Sequence[_DocumentSpec]) -> list[_ImageResult]:
    """Sweep all MRZ-bearing documents; non-MRZ types are recorded as skipped."""
    results: list[_ImageResult] = []
    for spec in specs:
        if spec.mrz_layout is None:
            results.append(_base_result(spec, "skipped", "no MRZ in ground truth"))
            _logger.info("%s: skipped (no MRZ in ground truth)", spec.document_type)
            continue
        result = _read_document(reader, spec)
        results.append(result)
        _logger.info(
            "%s: %s (%s)",
            spec.document_type,
            result.status,
            result.reason or "ok",
        )
    return results


def _summarize(results: Sequence[_ImageResult]) -> list[_DocumentSummary]:
    """Aggregate image results into issuer/document-type summaries."""
    groups: dict[tuple[str, str, str], list[_ImageResult]] = defaultdict(list)
    for result in results:
        if result.status != "skipped":
            key = (result.issuer, result.document_type, result.document_kind)
            groups[key].append(result)
    summaries: list[_DocumentSummary] = []
    for (issuer, document_type, kind), items in groups.items():
        ok = sum(1 for item in items if item.status == "ok")
        reasons = Counter(
            item.reason or "unknown" for item in items if item.status != "ok"
        )
        summaries.append(
            _DocumentSummary(
                issuer=issuer,
                document_type=document_type,
                document_kind=kind,
                attempts=len(items),
                ok=ok,
                reasons=tuple(sorted(reasons.items())),
            )
        )
    summaries.sort(
        key=lambda row: (-row.failure_rate, -row.failed, row.issuer, row.document_type)
    )
    return summaries


def _result_payload(result: _ImageResult) -> dict[str, object]:
    return {
        "document_dir": result.document_dir,
        "issuer": result.issuer,
        "document_type": result.document_type,
        "document_kind": result.document_kind,
        "image": result.image,
        "mrz_layout": result.mrz_layout,
        "status": result.status,
        "reason": result.reason,
        "fields": dict(result.fields) if result.fields else None,
        "error": result.error,
    }


def _summary_payload(summary: _DocumentSummary) -> dict[str, object]:
    return {
        "issuer": summary.issuer,
        "document_type": summary.document_type,
        "document_kind": summary.document_kind,
        "attempts": summary.attempts,
        "ok": summary.ok,
        "failed": summary.failed,
        "failure_rate": round(summary.failure_rate, 4),
        "failures": dict(summary.reasons),
    }


def _render_markdown(
    results: Sequence[_ImageResult], summaries: Sequence[_DocumentSummary]
) -> str:
    """Render the PII-free issuer-level summary table as markdown."""
    mrz_types = sum(1 for result in results if result.mrz_layout is not None)
    lines = [
        "# MIDV-500 MRZ sweep",
        "",
        f"Document types inspected: {len(results)}; "
        f"MRZ-bearing: {mrz_types}; "
        f"skipped (no MRZ in ground truth): {len(results) - mrz_types}.",
        "",
        "| Issuer | Document type | Attempts | OK | Failure rate "
        "| Failures by reason |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for summary in summaries:
        reasons = ", ".join(f"{reason} ({count})" for reason, count in summary.reasons)
        lines.append(
            f"| {summary.issuer} | {summary.document_type} "
            f"| {summary.attempts} | {summary.ok} "
            f"| {summary.failure_rate:.0%} | {reasons or '-'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_outputs(
    out_path: Path,
    results: Sequence[_ImageResult],
    summaries: Sequence[_DocumentSummary],
) -> Path:
    """Write the full untracked JSON and the PII-free markdown summary."""
    payload = {
        "dataset": "MIDV-500",
        "source": _SOURCE_URL,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "document_types": len(results),
        "mrz_bearing_document_types": sum(
            1 for result in results if result.mrz_layout is not None
        ),
        "images": [_result_payload(result) for result in results],
        "aggregates": [_summary_payload(summary) for summary in summaries],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown_path = out_path.with_suffix(".md")
    markdown_path.write_text(_render_markdown(results, summaries), encoding="utf-8")
    _logger.info("wrote full results: %s", out_path)
    _logger.info("wrote summary: %s", markdown_path)
    return markdown_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate MRZReader against MIDV-500 document stills."
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch ground truth and scan renditions from the official FTP into "
        "the cache dir, then exit.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N document types.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache directory for the dataset and outputs "
        "(default: platformdirs user cache/blitzid/midv500).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Full results JSON path (default: <cache-dir>/midv500_sweep.json); "
        "the markdown summary is written next to it.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fetch or sweep command."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    limit: int | None = args.limit
    if limit is not None and limit < 1:
        parser.error("--limit must be at least 1")
    cache_dir: Path = (
        args.cache_dir if args.cache_dir is not None else _default_cache_dir()
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.fetch:
        try:
            _fetch_dataset(cache_dir, limit)
        except (BlitzIDError, OSError, EOFError, ftplib.Error) as exc:
            _logger.error("MIDV-500 fetch failed: %s", exc)
            return 1
        return 0

    try:
        specs = _discover_documents(cache_dir / _DATASET_DIRNAME, limit)
    except BlitzIDError as exc:
        _logger.error("%s", exc)
        return 1

    out_path: Path = args.out if args.out is not None else cache_dir / _DEFAULT_OUT_NAME
    reader = MRZReader(log_level=logging.WARNING, allow_downloads=False)
    results = _sweep(reader, specs)
    summaries = _summarize(results)
    _write_outputs(out_path, results, summaries)
    print(_render_markdown(results, summaries), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
