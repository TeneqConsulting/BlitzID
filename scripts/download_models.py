"""Download all model weights into a local models directory.

Run examples::

    python scripts/download_models.py
    python scripts/download_models.py --models-dir /models

YuNet (face detection), SFace (face recognition), FastFace (age/gender
attributes, both fp32 variants), MiniFASNetV2-SE (anti-spoofing), the
dedicated MRZ recognizer, DocAligner (document-crop
fallback), and RapidOCR text weights for the primary and fallback sizes
all download into the target directory (all are core dependencies).
"""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from blitzid._models import ModelManager
from blitzid.face._antispoof import (
    ANTISPOOF_MODEL_FILENAME,
    ANTISPOOF_MODEL_SHA256,
    ANTISPOOF_MODEL_URL,
)
from blitzid.face._attributes import _ATTRIBUTE_MODELS
from blitzid.face._sface import (
    SFACE_MODEL_FILENAME,
    SFACE_MODEL_SHA256,
    SFACE_MODEL_URL,
)
from blitzid.face._yunet import (
    YUNET_MODEL_FILENAME,
    YUNET_MODEL_SHA256,
    YUNET_MODEL_URL,
)
from blitzid.reading._docaligner import (
    DOCALIGNER_MODEL_FILENAME,
    DOCALIGNER_MODEL_SHA256,
    DOCALIGNER_MODEL_URL,
)
from blitzid.reading._mrz_rec import (
    MRZREC_MODEL_FILENAME,
    MRZREC_MODEL_SHA256,
    MRZREC_MODEL_URL,
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download all blitzid model weights.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help='Directory to download weights into (default: "models").',
    )
    parser.add_argument(
        "--ocr-model-type",
        choices=("small", "medium"),
        default=None,
        help=(
            "PP-OCRv6 model size to pre-fetch (default: "
            "BLITZID_OCR_MODEL_TYPE or small)."
        ),
    )
    parser.add_argument(
        "--ocr-fallback-model-type",
        choices=("small", "medium", "none"),
        default=None,
        help=(
            "PP-OCRv6 fallback size to pre-fetch alongside the primary "
            '(default: BLITZID_OCR_FALLBACK_MODEL_TYPE or medium; "none" disables).'
        ),
    )
    return parser.parse_args(argv)


def _download_yunet(models_dir: Path) -> None:
    """Download the YuNet detector weights if missing."""
    manager = ModelManager(
        models_dir,
        logging.getLogger("download_models"),
        filename=YUNET_MODEL_FILENAME,
        url=YUNET_MODEL_URL,
        sha256=YUNET_MODEL_SHA256,
    )
    manager.ensure_model_exists()
    size_kb = manager.model_path.stat().st_size / 1024
    print(f"YuNet detector: {manager.model_path} ({size_kb:.0f} KB)")


def _download_sface(models_dir: Path) -> None:
    """Download the SFace recognition weights if missing."""
    manager = ModelManager(
        models_dir,
        logging.getLogger("download_models"),
        filename=SFACE_MODEL_FILENAME,
        url=SFACE_MODEL_URL,
        sha256=SFACE_MODEL_SHA256,
    )
    manager.ensure_model_exists()
    size_kb = manager.model_path.stat().st_size / 1024
    print(f"SFace recognizer: {manager.model_path} ({size_kb:.0f} KB)")


def _download_attributes(models_dir: Path) -> None:
    """Download every FastFace attribute variant (both fp32 models)."""
    for model_type, (filename, url, sha256, _input_size) in _ATTRIBUTE_MODELS.items():
        manager = ModelManager(
            models_dir,
            logging.getLogger("download_models"),
            filename=filename,
            url=url,
            sha256=sha256,
        )
        manager.ensure_model_exists()
        size_kb = manager.model_path.stat().st_size / 1024
        print(
            f"FastFace attributes ({model_type}): {manager.model_path} "
            f"({size_kb:.0f} KB)"
        )


def _download_antispoof(models_dir: Path) -> None:
    """Download the MiniFASNetV2-SE anti-spoof weights if missing."""
    manager = ModelManager(
        models_dir,
        logging.getLogger("download_models"),
        filename=ANTISPOOF_MODEL_FILENAME,
        url=ANTISPOOF_MODEL_URL,
        sha256=ANTISPOOF_MODEL_SHA256,
    )
    manager.ensure_model_exists()
    size_kb = manager.model_path.stat().st_size / 1024
    print(f"MiniFASNetV2-SE anti-spoof: {manager.model_path} ({size_kb:.0f} KB)")


def _download_mrz_recognizer(models_dir: Path) -> None:
    """Download the dedicated MRZ recognizer weights if missing."""
    manager = ModelManager(
        models_dir,
        logging.getLogger("download_models"),
        filename=MRZREC_MODEL_FILENAME,
        url=MRZREC_MODEL_URL,
        sha256=MRZREC_MODEL_SHA256,
    )
    manager.ensure_model_exists()
    size_kb = manager.model_path.stat().st_size / 1024
    print(f"MRZ recognizer: {manager.model_path} ({size_kb:.0f} KB)")


def _download_docaligner(models_dir: Path) -> None:
    """Download the DocAligner document-corner weights if missing."""
    manager = ModelManager(
        models_dir,
        logging.getLogger("download_models"),
        filename=DOCALIGNER_MODEL_FILENAME,
        url=DOCALIGNER_MODEL_URL,
        sha256=DOCALIGNER_MODEL_SHA256,
    )
    manager.ensure_model_exists()
    size_kb = manager.model_path.stat().st_size / 1024
    print(f"DocAligner document corners: {manager.model_path} ({size_kb:.0f} KB)")


def _download_rapidocr(models_dir: Path, model_type: str) -> None:
    """Download every RapidOCR text-reading weight for the selected size."""
    from omegaconf import OmegaConf
    from rapidocr.main import DEFAULT_CFG_PATH
    from rapidocr.utils.download_models import download_models

    target = models_dir / "rapidocr"
    cfg = OmegaConf.load(DEFAULT_CFG_PATH)
    cfg.Global["model_root_dir"] = str(target)
    cfg.Det["model_type"] = model_type
    cfg.Rec["model_type"] = model_type
    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "rapidocr.yaml"
        OmegaConf.save(cfg, config_path)
        download_models(config_path)
    print(f"RapidOCR models ({model_type}): {target}")


def _ocr_model_types(primary: str, fallback: str) -> tuple[str, ...]:
    """Validate the OCR size settings and return the sizes to pre-fetch."""
    if primary not in {"small", "medium"}:
        raise SystemExit(
            "BLITZID_OCR_MODEL_TYPE must be one of ['medium', 'small'], "
            f"got {primary!r}"
        )
    if fallback not in {"small", "medium", "none"}:
        raise SystemExit(
            "BLITZID_OCR_FALLBACK_MODEL_TYPE must be one of "
            f"['medium', 'none', 'small'], got {fallback!r}"
        )
    if fallback == "none" or fallback == primary:
        return (primary,)
    return (primary, fallback)


def main(argv: Iterable[str] | None = None) -> None:
    """CLI entrypoint."""
    args = _parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    ocr_model_type = (
        args.ocr_model_type
        or os.environ.get("BLITZID_OCR_MODEL_TYPE", "small").strip().lower()
    )
    ocr_fallback_model_type = (
        args.ocr_fallback_model_type
        or os.environ.get("BLITZID_OCR_FALLBACK_MODEL_TYPE", "medium").strip().lower()
    )
    ocr_model_types = _ocr_model_types(ocr_model_type, ocr_fallback_model_type)
    _download_yunet(args.models_dir)
    _download_sface(args.models_dir)
    _download_attributes(args.models_dir)
    _download_antispoof(args.models_dir)
    _download_mrz_recognizer(args.models_dir)
    _download_docaligner(args.models_dir)
    for model_type in ocr_model_types:
        _download_rapidocr(args.models_dir, model_type)


if __name__ == "__main__":
    main()
