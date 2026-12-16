# Models

Local, gitignored storage for downloaded model weights — the repo commits
only this README and a `.gitkeep`.

Populate with:

```bash
python scripts/download_models.py            # -> ./models/
python scripts/download_models.py --models-dir /models
```

## Layout

- `face_detection_yunet_2026may.onnx` — YuNet face detector (OpenCV
  Zoo, MIT, ~230 KB); managed by
  [`ModelManager`](../src/blitzid/_models.py).
- `sface_2021dec.onnx` — SFace face recognizer (OpenCV Zoo, Apache 2.0,
  ~39 MB, 128-d embeddings); managed by `ModelManager` with the
  `filename`/`url`/`sha256` overrides.
- `fastface_large_128.onnx` — FastFace Large 128 attribute model (age
  group and gender per face, ~14 MB); managed by `ModelManager` with
  the `filename`/`url`/`sha256` overrides.
- `minifasnet_v2.onnx` — MiniFASNetV2 anti-spoof model (live vs
  printed photo vs screen photo, ~1.7 MB); managed by `ModelManager`
  with the `filename`/`url`/`sha256` overrides.
- `docaligner_fastvit_t8.onnx` — DocAligner FastViT-T8 document-corner
  model (fallback when the classical crop finds no plausible quad,
  ~13 MB); managed by `ModelManager` with the `filename`/`url`/`sha256`
  overrides.
- `rapidocr/` — PP-OCRv6 small text detection and recognition plus the
  PP-OCR mobile direction classifier (core dependency); set
  `BLITZID_OCR_MODEL_TYPE=medium` (or pass `--ocr-model-type medium`)
  to fetch the slower, slightly more accurate PP-OCRv6 medium
  detection/recognition files instead. OpenVINO uses the same ONNX
  files. Managed by RapidOCR's downloader, redirected from its
  in-package default.

The YuNet, SFace, FastFace, MiniFASNet, and DocAligner downloads are
verified against pinned SHA-256 digests before being moved into place;
RapidOCR uses its own downloader. Model weights are not covered by
blitzid's MIT license; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Default location

When unset, weights download on first use to the `platformdirs` user cache
(`~/.cache/blitzid/models/` on Linux). Set `BLITZID_MODELS_DIR` to
relocate all models (e.g. a Docker volume), or pass `model_dir=` to the
detector, verifier, attribute/anti-spoof readers, `DocumentCropper`, or
`RapidOCRReader` for per-instance control.

## Docker

Docker images are weight-free: they contain only code and dependencies,
never third-party model weights. With Compose, the one-shot `models`
service runs `scripts/download_models.py --models-dir /models` once per
deploy/upgrade, populating the persistent `blitzid_models` volume
(existing verified weights are skipped); the `api` service mounts that
same volume read-write at `/models` so `BLITZID_API_CROP_ALLOW_DOWNLOADS=1`
can fetch missing DocAligner weights on request. Local development
bind-mounts `./models` at `/models`, leaving weights gitignored on the
host.

Standalone Docker users should mount a writable volume at `/models`, set
`BLITZID_MODELS_DIR=/models`, and run
`python scripts/download_models.py --models-dir /models` in the
container to pre-populate everything (recommended). The API's first
start does not download every weight eagerly: face, verifier, attributes,
and anti-spoof weights load at startup; RapidOCR (OCR) weights download
lazily on the first OCR call; and DocAligner downloads only when
`BLITZID_API_CROP_ALLOW_DOWNLOADS=1` (crop downloads default off).
