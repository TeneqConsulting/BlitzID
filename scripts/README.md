# Scripts

Demo, diagnostic, and benchmark scripts. Not part of the shipped
package. All commands run from the repo root with the project
environment: `uv sync --all-extras` first (scripts need the `scripts`
extra; OCR and structured extraction are core).

Model weights (YuNet, SFace, FastFace, MiniFASNet, DocAligner, PP-OCR)
download on first use into the platformdirs cache — never into the repo or
Docker image. `download_models.py --ocr-model-type medium` pre-fetches
the optional PP-OCRv6 medium OCR weights.

All output-producing scripts write into a results directory (default
`results/`, gitignored local artifact) in addition to printing:
face crops and visualizations, OCR lines, benchmark tables.

## `face_detector_demo.py` — face detection demo

Single-image or batch runs over `images/`, using the shared CLI in
`demo_cli.py` (`--preset`, `--image`, `--batch-dir`, `--run`,
`--confidence-threshold`, `--min-face-size`, `--padding`, `--cache`,
`--max-cache-size`, `--model-dir`, `--results-dir`, `--max-images`,
`--log-level`).

```bash
# single image, all runs, balanced preset
uv run python scripts/face_detector_demo.py --preset balanced --run all \
    --image images/bub_der_personalausweis_kopie.jpg

# batch over the committed fixtures
uv run python scripts/face_detector_demo.py
```

## `ocr_demo.py` — OCR text reading demo

Prints every recognized text line with bbox and confidence, and writes
them to `results/ocr-<image>-<timestamp>.md`.

```bash
uv run python scripts/ocr_demo.py --image images/nl_td1_id_specimen.jpg
uv run python scripts/ocr_demo.py --image images/td3_passport_specimen.jpg
```

## `structurize_smoke.py` — structured-extraction smoke test

Calls the configured LLM endpoint on
three document kinds — sample MRZ lines, a specimen ID image, and a
specimen license-plate image — asserts the `document_type`
classification (`mrz` / `id` / `plate`), and prints the extracted
fields with confidences. The pytest suite never calls the LLM endpoint;
this script and `api_smoke.py` do when run on demand. Configure the
endpoint via `BLITZID_LLM_BASE_URL` / `BLITZID_LLM_API_KEY` /
`BLITZID_LLM_MODEL` (all three required).

```bash
uv run --env-file .env python scripts/structurize_smoke.py
```

## `api_smoke.py` — HTTP API smoke test (needs the `api` extra)

Boots the FastAPI app in-process with real engines and walks the
identity flow over the committed fixtures: `/v1/health` (every engine
present), `/v1/crop`, a synthetic PDF417 barcode job, face counts per
document type (passport, driver licenses, ID card: one portrait is safe
to auto-select, two means pin the face with `face1_bbox`), `/v1/verify`
with and without pinning (evidence crops, `alternatives`, threshold
override), `structured` and `consistency` jobs, an advisory `forensics`
job, `attributes` and `antispoof` jobs, `/v1/liveness/*`, and one full
passport job (picture, OCR, MRZ, structured, and consistency together).
Uses an in-process Redis fake, so no server is needed. Run on demand: it loads every engine
and calls the LLM endpoint.

```bash
uv run --env-file .env python scripts/api_smoke.py
```

## `export_openapi.py` — OpenAPI schema export

Writes the FastAPI-generated OpenAPI 3.1 schema to JSON. Building the
schema does not start the app lifespan, so no Redis server and no model
weights are needed. Feed the file to Scalar (`scalarapi/api-reference`),
Redoc (`redocly/cli build-docs`), or an SDK generator.

```bash
uv run python scripts/export_openapi.py docs/openapi.json
```

## `benchmark.py` — pipeline timing

Times engine init and warm per-call latency for the detection presets,
the result cache and multi-face detection, OCR/MRZ paths (OpenVINO and
onnxruntime, small and medium tiers, TD1 and TD3 fixtures, full-image
MRZ), document crop, classifiers, barcode reading, consistency and
liveness checks, advisory forensics, and the end-to-end ID-read flow.
Prints a table and writes it to `results/benchmark-<timestamp>.md`.

```bash
uv run python scripts/benchmark.py --markdown
```

`StructuredOCRReader` (external LLM endpoint) and HTTP/PDF request
paths are outside this local library benchmark. The medium OCR row
needs the medium PP-OCR weights (`download_models.py
--ocr-model-type medium`); all other rows use the standard weights and
committed fixtures.

## `midv500.py` — MIDV-500 dataset tooling (needs `scripts` extra)

One script, two subcommands. `download` fetches the MIDV-500 /
MIDV-2019 dataset into a local data directory; `test` runs
`FaceDetectorDNN` across a downloaded tree, reporting detection
statistics; optionally saves crops and visualizations
(`--save-faces`, `--save-vis`, `--faces-dir`, `--results-dir`, plus
`--max-docs` / `--max-images-per-doc` / `--max-images-total` limits to
bound runtime). Datasets are runtime artifacts: keep them out of the
repo.

```bash
uv run python scripts/midv500.py download data/
uv run python scripts/midv500.py test data/midv500 --max-docs 3
```

## PII

These scripts process document imagery. Keep real photos and dataset
samples in untracked local directories (`data/` is gitignored) — never
commit them. The committed `images/` fixtures are specimen documents
and public-domain photos, attributed in `images/README.md`.
