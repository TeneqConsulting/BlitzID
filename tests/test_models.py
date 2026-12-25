"""Tests for blitzid._models — ModelManager and default_model_dir.

Uses mocking to avoid actual downloads.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock, patch

import onnxruntime as ort
import pytest

from blitzid._models import (
    ModelManager,
    default_intra_op_threads,
    default_model_dir,
    session_options,
    usable_cpu_count,
)
from blitzid.exceptions import ModelError
from blitzid.face._sface import SFACE_MODEL_FILENAME, SFACE_MODEL_URL
from blitzid.face._yunet import YUNET_MODEL_FILENAME

logger = logging.getLogger("test_models")


class _FakeResponse:
    """Minimal ``urlopen`` result: a chunked-read context manager."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._payload)
        chunk, self._payload = self._payload[:size], self._payload[size:]
        return chunk

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _BarrierResponse(_FakeResponse):
    """Synchronize two downloads after each has opened its temp file."""

    def __init__(self, payload: bytes, barrier: Barrier) -> None:
        super().__init__(payload)
        self._barrier = barrier

    def read(self, size: int = -1) -> bytes:
        if self._payload:
            self._barrier.wait(timeout=5)
        return super().read(size)


class TestDefaultModelDir:
    def test_directory_exists(self) -> None:
        result = default_model_dir()
        assert result.exists()
        assert result.is_dir()

    def test_subdir(self) -> None:
        result = default_model_dir("weights")
        assert result.exists()
        assert result.name == "weights"
        assert "models" in str(result)

    def test_env_override(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("BLITZID_MODELS_DIR", str(tmp_path))
        result = default_model_dir()
        assert result == tmp_path
        assert result.is_dir()

    def test_env_override_subdir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("BLITZID_MODELS_DIR", str(tmp_path))
        result = default_model_dir("rapidocr")
        assert result == tmp_path / "rapidocr"
        assert result.is_dir()


class TestModelManager:
    def test_downloads_disabled_raises(self, tmp_path: Path) -> None:
        """Missing model + allow_downloads=False → ModelError."""
        mgr = ModelManager(tmp_path, logger, allow_downloads=False)
        with pytest.raises(ModelError, match="Missing model file") as excinfo:
            mgr.ensure_model_exists()
        assert mgr.model_path.name in str(excinfo.value)
        assert str(tmp_path) not in str(excinfo.value)

    def test_existing_model_without_pin_not_downloaded(self, tmp_path: Path) -> None:
        mgr = ModelManager(tmp_path, logger, allow_downloads=True, sha256="")
        mgr.model_path.write_bytes(b"\x00" * 10)
        with patch.object(mgr, "_download_model") as mock_download:
            mgr.ensure_model_exists()
        mock_download.assert_not_called()

    def test_corrupt_cached_model_is_rejected(self, tmp_path: Path) -> None:
        mgr = ModelManager(
            tmp_path,
            logger,
            allow_downloads=False,
            filename="pinned.onnx",
            url="https://example.com/pinned.onnx",
            sha256="0" * 64,
        )
        mgr.model_path.write_bytes(b"garbage")
        with pytest.raises(ModelError, match="failed digest verification"):
            mgr.ensure_model_exists()

    def test_corrupt_cached_model_is_redownloaded(self, tmp_path: Path) -> None:
        mgr = ModelManager(
            tmp_path,
            logger,
            allow_downloads=True,
            filename="pinned.onnx",
            url="https://example.com/pinned.onnx",
            sha256="0" * 64,
        )
        mgr.model_path.write_bytes(b"garbage")
        with patch.object(mgr, "_download_model") as mock_download:
            mgr.ensure_model_exists()
        mock_download.assert_called_once()

    def test_download_failure_cleanup(self, tmp_path: Path) -> None:
        """Mock urlopen to raise → no .tmp files left behind."""
        mgr = ModelManager(tmp_path, logger, allow_downloads=True)
        with (
            patch(
                "blitzid._models.urllib.request.urlopen",
                side_effect=urllib.error.URLError("network error"),
            ),
            pytest.raises(ModelError, match="Error downloading"),
        ):
            mgr._download_model()

        assert list(tmp_path.glob("*.tmp")) == []
        assert not mgr.model_path.exists()

    def test_download_retries_transient_failures(self, tmp_path: Path) -> None:
        """A transient failure retries and the next attempt succeeds."""
        mgr = ModelManager(tmp_path, logger, allow_downloads=True, sha256="")
        with (
            patch.object(
                mgr,
                "_download_model",
                side_effect=[ModelError("transient"), None],
            ) as mock_download,
            patch("blitzid._models.time.sleep") as mock_sleep,
        ):
            mgr.ensure_model_exists()
        assert mock_download.call_count == 2
        mock_sleep.assert_called_once()

    def test_download_retries_are_exhausted(self, tmp_path: Path) -> None:
        """Persistent failures raise after the configured attempts."""
        mgr = ModelManager(tmp_path, logger, allow_downloads=True, sha256="")
        with (
            patch.object(
                mgr, "_download_model", side_effect=ModelError("down")
            ) as mock_download,
            patch("blitzid._models.time.sleep") as mock_sleep,
            pytest.raises(ModelError, match="down"),
        ):
            mgr.ensure_model_exists()
        assert mock_download.call_count == 3
        assert mock_sleep.call_count == 2

    def test_unsupported_url_scheme_rejected(self, tmp_path: Path) -> None:
        mgr = ModelManager(tmp_path, logger, url="file:///tmp/model.onnx")
        with pytest.raises(ModelError, match="Unsupported URL scheme"):
            mgr._download_model()
        assert not mgr.model_path.exists()

    def test_concurrent_downloads_use_independent_temp_files(
        self, tmp_path: Path
    ) -> None:
        payload = b"weights"
        digest = hashlib.sha256(payload).hexdigest()
        managers = [
            ModelManager(
                tmp_path,
                logger,
                filename="shared.onnx",
                url="https://example.com/shared.onnx",
                sha256=digest,
            )
            for _ in range(2)
        ]
        barrier = Barrier(2)

        def response(_request: object, timeout: float) -> _BarrierResponse:
            return _BarrierResponse(payload, barrier)

        with (
            patch("blitzid._models.urllib.request.urlopen", side_effect=response),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            list(pool.map(lambda manager: manager._download_model(), managers))

        assert (tmp_path / "shared.onnx").read_bytes() == payload
        assert list(tmp_path.glob("*.tmp")) == []

    def test_load_session_success(self, tmp_path: Path) -> None:
        """Session is created on the explicit CPU provider."""
        mgr = ModelManager(tmp_path, logger, sha256="")
        mgr.model_path.write_bytes(b"\x00" * 10)
        mock_session = MagicMock()

        with (
            patch(
                "blitzid._models.ort.InferenceSession", return_value=mock_session
            ) as mock_ort,
        ):
            session = mgr.load_session()

        assert session is mock_session
        (path,), kwargs = mock_ort.call_args
        assert path == str(mgr.model_path)
        assert kwargs["providers"] == ["CPUExecutionProvider"]
        options = kwargs["sess_options"]
        assert options.get_session_config_entry("session.intra_op.allow_spinning") == (
            "0"
        )

    def test_session_options_tune_the_cpu_profile(self) -> None:
        """Threads are capped, sequential, fully optimized, and not spinning."""
        options = session_options()
        assert options.intra_op_num_threads == default_intra_op_threads(16)
        assert options.inter_op_num_threads == 1
        assert options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
        assert (
            options.graph_optimization_level
            == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        assert options.get_session_config_entry("session.intra_op.allow_spinning") == (
            "0"
        )

    def test_session_options_cap_small_models_and_available_cpus(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert session_options(
            intra_op_threads=4
        ).intra_op_num_threads == default_intra_op_threads(4)
        monkeypatch.setattr("blitzid._models.usable_cpu_count", lambda: 2)
        assert session_options(intra_op_threads=4).intra_op_num_threads == 2

    def test_usable_cpu_count_honors_affinity_and_cgroup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False
        )
        monkeypatch.setattr("blitzid._models._cgroup_cpu_quota", lambda: None)
        assert usable_cpu_count() == 4
        monkeypatch.setattr("blitzid._models._cgroup_cpu_quota", lambda: 2)
        assert usable_cpu_count() == 2

    def test_usable_cpu_count_falls_back_to_os_cpu_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_affinity(_pid: int) -> set[int]:
            raise OSError("unsupported")

        monkeypatch.setattr(os, "sched_getaffinity", no_affinity, raising=False)
        monkeypatch.setattr("blitzid._models._cgroup_cpu_quota", lambda: None)
        monkeypatch.setattr("blitzid._models.os.cpu_count", lambda: 6)
        assert usable_cpu_count() == 6

    def test_load_session_failure_raises(self, tmp_path: Path) -> None:
        """A corrupt model file fails fast with ModelError."""
        mgr = ModelManager(tmp_path, logger, sha256="")
        mgr.model_path.write_bytes(b"\x00" * 10)

        with (
            patch(
                "blitzid._models.ort.InferenceSession",
                side_effect=RuntimeError("bad model"),
            ),
            pytest.raises(ModelError, match="Failed to load"),
        ):
            mgr.load_session()


class TestModelManagerCustomModel:
    def test_custom_filename_and_url(self, tmp_path: Path) -> None:
        mgr = ModelManager(
            tmp_path,
            logger,
            filename="sface.onnx",
            url="https://example.com/sface.onnx",
        )
        assert mgr.model_path == tmp_path / "sface.onnx"
        assert mgr.url == "https://example.com/sface.onnx"

    def test_yunet_defaults_without_overrides(self, tmp_path: Path) -> None:
        mgr = ModelManager(tmp_path, logger)
        assert mgr.model_path.name == YUNET_MODEL_FILENAME
        assert "opencv_zoo" in mgr.url

    def test_custom_url_is_downloaded(self, tmp_path: Path) -> None:
        """The url override is the URL actually fetched, not MODEL_URL."""
        mgr = ModelManager(
            tmp_path,
            logger,
            filename="sface.onnx",
            url="https://example.com/sface.onnx",
            sha256="",
        )
        with patch(
            "blitzid._models.urllib.request.urlopen",
            return_value=_FakeResponse(b"weights"),
        ) as mock_urlopen:
            mgr._download_model()

        request = mock_urlopen.call_args[0][0]
        assert request.full_url == "https://example.com/sface.onnx"
        assert mgr.model_path.read_bytes() == b"weights"

    def test_sface_manager_downloads_sface_url(self, tmp_path: Path) -> None:
        """The FaceVerifier model manager fetches the recognition URL."""
        payload = b"weights"
        mgr = ModelManager(
            tmp_path,
            logger,
            filename=SFACE_MODEL_FILENAME,
            url=SFACE_MODEL_URL,
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        with patch(
            "blitzid._models.urllib.request.urlopen",
            return_value=_FakeResponse(payload),
        ) as mock_urlopen:
            mgr._download_model()

        request = mock_urlopen.call_args[0][0]
        assert request.full_url == SFACE_MODEL_URL
        assert mgr.model_path.name == SFACE_MODEL_FILENAME


class TestDigestVerification:
    def test_matching_digest_accepted(self, tmp_path: Path) -> None:
        payload = b"weights"
        digest = hashlib.sha256(payload).hexdigest()
        mgr = ModelManager(
            tmp_path,
            logger,
            filename="sface.onnx",
            url="https://example.com/sface.onnx",
            sha256=digest,
        )
        with patch(
            "blitzid._models.urllib.request.urlopen",
            return_value=_FakeResponse(payload),
        ):
            mgr._download_model()

        assert mgr.model_path.read_bytes() == payload

    def test_mismatched_digest_rejected(self, tmp_path: Path) -> None:
        mgr = ModelManager(
            tmp_path,
            logger,
            filename="sface.onnx",
            url="https://example.com/sface.onnx",
            sha256="0" * 64,
        )
        with (
            patch(
                "blitzid._models.urllib.request.urlopen",
                return_value=_FakeResponse(b"weights"),
            ),
            pytest.raises(ModelError, match="Digest mismatch"),
        ):
            mgr._download_model()

        assert not mgr.model_path.exists()
        assert list(tmp_path.glob("*.tmp")) == []

    def test_empty_digest_skips_check(self, tmp_path: Path) -> None:
        mgr = ModelManager(
            tmp_path,
            logger,
            filename="sface.onnx",
            url="https://example.com/sface.onnx",
            sha256="",
        )
        with patch(
            "blitzid._models.urllib.request.urlopen",
            return_value=_FakeResponse(b"weights"),
        ):
            mgr._download_model()

        assert mgr.model_path.read_bytes() == b"weights"


def test_unwritable_model_dir_raises_model_error(tmp_path: Path) -> None:
    from blitzid._models import default_model_dir

    blocker = tmp_path / "file"
    blocker.write_text("x")
    with (
        patch.dict("os.environ", {"BLITZID_MODELS_DIR": str(blocker / "models")}),
        pytest.raises(ModelError, match="model directory"),
    ):
        default_model_dir()


def test_download_size_cap_is_enforced(tmp_path: Path) -> None:
    mgr = ModelManager(
        tmp_path,
        logger,
        filename="big.onnx",
        url="https://example.com/big.onnx",
        sha256="",
    )
    with (
        patch("blitzid._models.MAX_MODEL_BYTES", 4),
        patch(
            "blitzid._models.urllib.request.urlopen",
            return_value=_FakeResponse(b"too-large"),
        ),
        pytest.raises(ModelError, match="limit"),
    ):
        mgr._download_model()
    assert not mgr.model_path.exists()
