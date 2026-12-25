"""Model management for ONNX model weights.

Downloads model files (defaulting to the OpenCV Zoo YuNet detector) and
creates a CPU inference session. Custom files (attribute, anti-spoof,
and other ONNX engines) are selected via the ``filename`` / ``url`` /
``sha256`` constructor arguments; downloads are verified against the
pinned digest (pass ``sha256=""`` to skip the check for a custom model).
Weights live in the default models dir: ``BLITZID_MODELS_DIR`` when set,
else the ``platformdirs`` user cache.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import onnxruntime as ort  # type: ignore[import-untyped]
from platformdirs import user_cache_dir

from blitzid.exceptions import ModelError
from blitzid.face._yunet import (
    YUNET_MODEL_FILENAME,
    YUNET_MODEL_SHA256,
    YUNET_MODEL_URL,
)

_DOWNLOAD_CHUNK_BYTES = 64 * 1024
#: Attempts for transient download failures before giving up.
_DOWNLOAD_ATTEMPTS = 3
#: Base seconds between download retries (multiplied by attempt number).
_DOWNLOAD_RETRY_DELAY_SECONDS = 2.0
#: Hard cap on a downloaded model; model weights are well below this.
MAX_MODEL_BYTES = 512 * 1024 * 1024
#: Default intra-op thread cap for in-house ONNX sessions. Beyond this,
#: thread wake-up and barrier costs outweigh the extra parallelism on the
#: 112-256 px inputs these models see.
DEFAULT_INTRA_OP_THREADS = 16
#: Thread cap for tiny classifiers/regressors: fewer threads are faster
#: when the whole kernel is milliseconds of work.
SMALL_MODEL_INTRA_OP_THREADS = 4


def _cgroup_v2_relative_path(line: str) -> str:
    """Return the cgroup v2 path from one ``/proc/self/cgroup`` line."""
    parts = line.split("::", 1)
    if len(parts) != 2:
        return ""
    return parts[1].strip().lstrip("/")


def _cgroup_v2_paths() -> list[Path]:
    """Return candidate cgroup v2 ``cpu.max`` paths, relative first."""
    candidates = [Path("/sys/fs/cgroup/cpu.max")]
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return candidates
    for line in lines:
        relative = _cgroup_v2_relative_path(line)
        if relative:
            candidates.insert(0, Path("/sys/fs/cgroup") / relative / "cpu.max")
    return candidates


def _parse_cpu_max(text: str) -> int | None:
    """Return whole CPUs from one ``cpu.max`` file's text, if limited."""
    fields = text.split()
    if len(fields) < 2 or fields[0] == "max":
        return None
    try:
        quota, period = int(fields[0]), int(fields[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, quota // period)


def _read_cpu_max_file(path: Path) -> int | None:
    """Return whole CPUs from a readable ``cpu.max`` path, else None."""
    try:
        text = path.read_text()
    except OSError:
        return None
    return _parse_cpu_max(text)


def _cgroup_cpu_quota() -> int | None:
    """Return whole CPUs allowed by a cgroup v2 quota, when one is set."""
    limits: list[int] = []
    for path in _cgroup_v2_paths():
        cpus = _read_cpu_max_file(path)
        if cpus is not None:
            limits.append(cpus)
    return min(limits) if limits else None


def usable_cpu_count() -> int:
    """Return CPUs actually available to this process.

    Honors cpuset/affinity (``sched_getaffinity``) and a cgroup v2 CPU
    quota, falling back to ``os.cpu_count()``. Container CPU limits
    usually leave ``os.cpu_count()`` reporting the host's CPUs, which
    would otherwise oversubscribe the thread caps.

    Returns:
        Available whole CPUs, at least one.
    """
    counts: list[int] = []
    affinity_fn = getattr(os, "sched_getaffinity", None)
    if affinity_fn is not None:
        try:
            affinity = affinity_fn(0)
        except OSError:
            affinity = None
        if affinity:
            counts.append(len(affinity))
    quota = _cgroup_cpu_quota()
    if quota is not None:
        counts.append(quota)
    if counts:
        return max(1, min(counts))
    return max(1, os.cpu_count() or 1)


def default_intra_op_threads(cap: int = DEFAULT_INTRA_OP_THREADS) -> int:
    """Return *cap* bounded to the machine's available CPUs.

    Args:
        cap: Maximum intra-op threads to use.

    Returns:
        At least one thread count, capped by *cap* and usable CPUs.
    """
    return max(1, min(cap, usable_cpu_count()))


def session_options(
    intra_op_threads: int = DEFAULT_INTRA_OP_THREADS,
) -> ort.SessionOptions:
    """Session options shared by every in-house ONNX engine.

    Intra-op threads are capped (``DEFAULT_INTRA_OP_THREADS`` unless a
    tiny model overrides it with ``SMALL_MODEL_INTRA_OP_THREADS``), run
    sequentially, use the full graph optimizer, and do not spin-wait
    between kernels: the engines run in one process alongside other CPU
    work, so a pool busy-spinning after its last op only steals cores
    from the next session.

    Args:
        intra_op_threads: Requested intra-op thread cap; further bounded
            by the machine's usable CPUs.

    Returns:
        ONNX Runtime session options for a CPU inference session.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = default_intra_op_threads(intra_op_threads)
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def default_model_dir(subdir: str | None = None, *, create: bool = True) -> Path:
    """Return the default directory for storing model weights.

    Honors ``BLITZID_MODELS_DIR``; otherwise uses
    ``platformdirs.user_cache_dir("blitzid")``.

    Args:
        subdir: Optional subdirectory.
        create: Whether to create the directory. Read-only callers such
            as ``DocumentCropper.deep_available`` pass False.

    Returns:
        The :class:`~pathlib.Path`, created when ``create`` is true.
    """
    env_dir = os.environ.get("BLITZID_MODELS_DIR")
    base = Path(env_dir) if env_dir else Path(user_cache_dir("blitzid")) / "models"

    if subdir:
        base = base / subdir

    if not create:
        return base
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ModelError(
            f"Cannot create the model directory ({type(e).__name__})"
        ) from e
    return base


class ModelManager:
    """Manages an ONNX model file and its inference session."""

    MODEL_URL = YUNET_MODEL_URL
    MODEL_FILENAME = YUNET_MODEL_FILENAME
    MODEL_SHA256 = YUNET_MODEL_SHA256

    def __init__(
        self,
        model_dir: Path,
        logger: logging.Logger,
        allow_downloads: bool = True,
        download_timeout: float = 30.0,
        filename: str | None = None,
        url: str | None = None,
        sha256: str | None = None,
    ):
        self.model_dir = Path(model_dir)
        try:
            self.model_dir.mkdir(exist_ok=True, parents=True)
        except OSError as e:
            raise ModelError(
                f"Cannot create the model directory ({type(e).__name__})"
            ) from e
        self.logger = logger
        self.allow_downloads = allow_downloads
        self.download_timeout = download_timeout

        self.filename = filename if filename is not None else self.MODEL_FILENAME
        self.url = url if url is not None else self.MODEL_URL
        self.sha256 = sha256 if sha256 is not None else self.MODEL_SHA256
        self.model_path = self.model_dir / self.filename

    def ensure_model_exists(self) -> None:
        """Ensure the model file exists, downloading if allowed.

        Raises:
            ModelError: If the model is missing or fails digest
                verification while downloads are disabled, or the
                download fails.
        """
        if self.model_path.exists():
            if not self.sha256:
                return
            try:
                self._verify_digest(self.model_path)
            except ModelError as e:
                if not self.allow_downloads:
                    raise ModelError(
                        f"Cached model {self.model_path.name} failed digest "
                        "verification and downloads are disabled"
                    ) from e
                self.logger.warning(
                    "Cached %s failed digest verification; re-downloading",
                    self.model_path.name,
                )
                try:
                    self.model_path.unlink()
                except OSError as unlink_error:
                    raise ModelError(
                        f"Cannot replace cached model ({type(unlink_error).__name__})"
                    ) from unlink_error
            else:
                return

        if not self.allow_downloads:
            raise ModelError(
                f"Missing model file: {self.model_path.name}. "
                "Downloads are disabled; set allow_downloads=True."
            )

        self.logger.info("%s not found. Downloading...", self.filename)
        self._download_with_retries()

    def load_session(
        self,
        intra_op_threads: int = DEFAULT_INTRA_OP_THREADS,
    ) -> ort.InferenceSession:
        """Load the model as a CPU inference session.

        Args:
            intra_op_threads: Intra-op thread cap for the session.

        Raises:
            ModelError: If the model cannot be loaded.
        """
        self.ensure_model_exists()

        self.logger.info("Loading %s...", self.filename)
        try:
            return ort.InferenceSession(
                str(self.model_path),
                sess_options=session_options(intra_op_threads),
                providers=["CPUExecutionProvider"],
            )
        except Exception as e:
            raise ModelError(
                f"Failed to load model {self.model_path.name} ({type(e).__name__})"
            ) from e

    def _download_with_retries(self) -> None:
        """Download the model, retrying transient failures.

        Network hiccups and flaky CDNs must not fail a whole request or
        test run: retry with linear backoff before surfacing the error.

        Raises:
            ModelError: If every attempt fails.
        """
        for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
            try:
                self._download_model()
                return
            except ModelError:
                if attempt == _DOWNLOAD_ATTEMPTS:
                    raise
                self.logger.warning(
                    "Download attempt %d/%d for %s failed; retrying",
                    attempt,
                    _DOWNLOAD_ATTEMPTS,
                    self.filename,
                )
                time.sleep(_DOWNLOAD_RETRY_DELAY_SECONDS * attempt)

    def _download_model(self) -> None:
        """Download the model file.

        Streams to a unique ``.tmp`` file, verifies it against the pinned
        digest, and atomically renames it into place on success, so
        concurrent downloaders cannot corrupt each other's output.

        Raises:
            ModelError: If the download or digest verification fails, or the
                URL scheme is unsupported.
        """
        path = self.model_path
        url = self.url
        scheme = urllib.parse.urlparse(url).scheme.lower()
        if scheme not in {"http", "https"}:
            raise ModelError(
                f"Unsupported URL scheme for {path.name}: {scheme or '<none>'}"
            )
        headers = {"User-Agent": "Mozilla/5.0 (compatible; blitzid)"}

        self.logger.info("Downloading %s...", path.name)
        tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            req = urllib.request.Request(url, headers=headers)
            with (
                # Scheme is validated above; only HTTP(S) reaches urlopen.
                urllib.request.urlopen(  # nosec B310
                    req, timeout=self.download_timeout
                ) as response,
                open(tmp_path, "wb") as out_file,
            ):
                self._stream_response(response, out_file, path.name)

            self._verify_digest(tmp_path)

            tmp_path.replace(path)
            self.logger.info(
                "%s downloaded (%.1f KB)", path.name, path.stat().st_size / 1024
            )
        except (OSError, ValueError) as e:
            tmp_path.unlink(missing_ok=True)
            raise ModelError(
                f"Error downloading {path.name} "
                f"(timeout={self.download_timeout}s; {type(e).__name__})"
            ) from e
        except ModelError:
            tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _stream_response(response: Any, out_file: Any, name: str) -> None:
        """Stream a model response to disk under the hard size cap."""
        headers = getattr(response, "headers", None)
        declared = headers.get("Content-Length") if headers is not None else None
        if declared is not None:
            try:
                declared_size = int(declared)
            except ValueError:
                declared_size = None
            if declared_size is not None and declared_size > MAX_MODEL_BYTES:
                raise ModelError(
                    f"Model download for {name} exceeds the "
                    f"{MAX_MODEL_BYTES // (1024 * 1024)} MB limit"
                )
        written = 0
        while True:
            chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_MODEL_BYTES:
                raise ModelError(
                    f"Model download for {name} exceeds the "
                    f"{MAX_MODEL_BYTES // (1024 * 1024)} MB limit"
                )
            out_file.write(chunk)

    def _verify_digest(self, tmp_path: Path) -> None:
        """Fail when a downloaded file does not match the pinned digest.

        An empty ``sha256`` skips the check (custom models without a
        known digest).
        """
        if not self.sha256:
            return

        digest = hashlib.sha256()
        try:
            with open(tmp_path, "rb") as f:
                while chunk := f.read(_DOWNLOAD_CHUNK_BYTES):
                    digest.update(chunk)
        except OSError as e:
            raise ModelError(
                f"Cannot read {tmp_path.name} for digest verification "
                f"({type(e).__name__})"
            ) from e
        actual = digest.hexdigest()
        if actual != self.sha256:
            raise ModelError(
                f"Digest mismatch for {tmp_path.name}: expected "
                f"{self.sha256}, got {actual}"
            )
