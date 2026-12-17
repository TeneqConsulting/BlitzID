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
  group and gender per face, ~14 MB), the default; managed by
  `ModelManager` with the `filename`/`url`/`sha256` overrides.
- `fastface_small_112.onnx` — FastFace Small 112 attribute model
  (MobileNetV3-Small, ~4.9 MB, same heads, select with
  `FaceAttributeReader(model_type="small")`).
- `minifasnet_v2_se_int8.onnx` — MiniFASNetV2-SE retrained anti-spoof
  model (real vs spoof — printed photo and screen replay both score
  as spoof, ~0.6 MB); managed by `ModelManager` with the
  `filename`/`url`/`sha256` overrides.
- `mrz_rec.onnx` — dedicated 37-character MRZ line recognizer (the
  checksum-failure fallback inside `MRZReader`, ~2.4 MB); managed by
  `ModelManager` with the `filename`/`url`/`sha256` overrides.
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

The YuNet, SFace, FastFace, MiniFASNetV2-SE, MRZ-recognizer, and
DocAligner downloads are verified against pinned SHA-256 digests
before being moved into place. RapidOCR uses its own downloader, and
every RapidOCR ONNX file is then verified against blitzid-pinned
SHA-256 digests (`src/blitzid/reading/ocr.py`); a mismatch fails the
reader before any inference runs. Model weights are not covered by
blitzid's MIT license; see
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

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
