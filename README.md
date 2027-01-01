# BlitzID

[![CI](https://github.com/TeneqConsulting/BlitzID/actions/workflows/ci.yml/badge.svg)](https://github.com/TeneqConsulting/BlitzID/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/blitzid.svg)](https://pypi.org/project/blitzid/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Read identity documents from images: find and compare faces, read printed
text, parse the machine-readable zone, and decode the PDF417 barcode on
US and Canadian driver's licenses, in one typed Python library that
runs on an ordinary CPU.

No GPU and no CUDA stack: every built-in model runs on CPU — OpenCV's
DNN backend for YuNet/SFace and onnxruntime/OpenVINO CPU for PP-OCR
and the attribute/anti-spoof classifiers. Face detection takes
single-digit milliseconds per image on a laptop, and the weights
(YuNet, SFace, FastFace, MiniFASNet, DocAligner, PP-OCR) download on
first use.
Structured extraction calls an OpenAI-compatible endpoint you choose; a
local CPU server is enough, so a GPU remains optional. Faces, ID
photos, and document scans are biometric PII, so the built-in pipeline
never sends them anywhere. All built-in inference runs in your process.
Structured extraction sends only the OCR text to the endpoint you
configure, and optional Langfuse tracing exports those spans to the
Langfuse instance you choose. Upload parts are parsed after auth into
bounded in-memory buffers (never written to temporary files), and job
payloads and results stay in RAM-only Redis.

## Why blitzid

- **One install, one API.** Face detection, OCR, MRZ parsing, PDF417
  barcode reading, and document crop/QC behind a single typed surface,
  instead of stitching a detector, an OCR engine, and your own MRZ code
  together.
- **Validation over guessing.** Every MRZ field is gated by ICAO 9303
  check digits. Obvious OCR confusions (0/O, 1/I, …) are undone by
  each field's alphabet before validation, and a zone that still does
  not validate raises `MRZError` naming the failing field, so a
  wrong-but-plausible document number never comes back from a fuzzy
  "correction".
- **CPU is the target, not a fallback.** Every built-in engine is CPU:
  OpenCV DNN for YuNet/SFace and onnxruntime's `CPUExecutionProvider`
  for PP-OCR, the attribute/anti-spoof classifiers, and the DocAligner
  document-crop fallback. There is nothing to install for accelerators
  and nothing to fall back from. What runs on your laptop runs the same
  in a container.
- **Ships as a service.** The same analyses come up as an HTTP job
  queue behind a weight-free Docker image; a one-shot `models` service
  populates the models volume before the API starts. A synchronous
  document-QC endpoint sits in front.
- **Typed and tested.** `py.typed`, mypy strict, and a pytest suite:
  pure-function tests run without models or network, behavioural tests
  use the committed specimen fixtures.

## Installation

```bash
pip install blitzid           # includes OCR, MRZ, barcode, and structured extraction
pip install blitzid[api]      # with the HTTP API server
```

OCR/MRZ, PDF417 barcode reading, and the LLM-backed structured reader
are core; the HTTP API is the only optional runtime extra.

## Quick start

Detect faces. Output is `(x, y, w, h, confidence)` tuples, or `Face`
records with 5-point landmarks:

```python
from blitzid import FaceDetectorDNN

detector = FaceDetectorDNN(confidence_threshold=0.5)
faces = detector.detect_face("images/nl_td1_id_specimen.jpg")
# [(49, 94, 85, 114, 0.93)]

records = detector.detect_face_landmarks("images/nl_td1_id_specimen.jpg")
# [Face(bbox=(49, 94, 85, 114), confidence=0.93,
#       landmarks=((72.2, 138.0), (113.5, 137.9), (91.7, 160.0),
#                  (72.8, 175.9), (108.2, 177.3)))]
```

Read the machine-readable zone of a document. Every
check digit is validated before you see a field:

```python
from blitzid import MRZReader

record = MRZReader().read("images/nl_td1_id_specimen.jpg")
print(record.mrz_type, record.document_number, record.surname)
# TD1 SPECI2014 DE BRUIJN
```

The face runs in single-digit milliseconds on CPU; the OCR pass behind
the MRZ takes about a second. Full timings under
[Performance](#performance).

Compare two faces — the document portrait against a fresh selfie, for
example (1:1 verification, same pipeline DeepFace-style tools use):

```python
from blitzid import FaceVerifier

verifier = FaceVerifier(threshold=0.363)
result = verifier.verify("id_portrait.jpg", "selfie.jpg")
print(result.verified, f"{result.similarity:.3f}")
# True 0.612

embeddings = verifier.embed("id_portrait.jpg"), verifier.embed("selfie.jpg")
FaceVerifier.similarity(*embeddings)  # cosine of the two vectors
```

## What it does

**Face detection.** YuNet (OpenCV Zoo ONNX weights, MIT) through
OpenCV's CPU DNN backend: boxes with confidence, 5-point landmarks
(right eye, left eye, nose tip, mouth corners), padded face crops, NMS
and size filtering, an optional multi-scale pass for small faces, a
content-hash LRU cache, batch processing, and bbox visualization.
Presets: `create_fast_detector`, `create_accurate_detector`,
`create_balanced_detector`.

**Face verification.** `FaceVerifier` (1:1 comparison) embeds faces
with SFace (OpenCV Zoo recognition weights, Apache 2.0) after aligning
them to the canonical 112×112 template by their five YuNet landmarks,
then compares the L2-normalized vectors by cosine similarity against a
decision threshold (default 0.363, OpenCV's recommended cosine
threshold; 0.3–0.5 is the sensible operating range, higher is
stricter). `verify()` detects and uses the
highest-confidence face of each image, `verify_faces()` reuses
already-detected `Face` records, `embed()` returns a reusable vector,
and `similarity()` is the cosine of two embeddings. Same photo, or
re-encoded/rescaled copy? Verification of an image against itself
scores ~1.0; different people land well below the 0.363 threshold
(about 0.21 for the conference fixture pair).

**Text reading.** `RapidOCRReader` (core) returns text lines
as `OCRText` records: bbox, text, confidence, sorted by confidence.
PP-OCRv6 runs on OpenVINO's CPU plugin by default (~2x onnxruntime on
the audit host), every downloaded weight is verified against a
blitzid-pinned SHA-256 before it runs, and a weak read (too few lines
or low mean confidence) is automatically retried with the more
accurate PP-OCRv6 medium engine — the stronger result is returned, so
quality costs latency only when it must.

**MRZ parsing.** `MRZReader` (core) OCRs the bottom zone of the image
first (the code strip lives in the lower third of TD1/TD2/TD3
documents; ~35% faster than a full-image pass) and falls back to the
full image when the zone holds no valid MRZ. It selects the ICAO 9303
zone from OCR output, reassembles the lines by position, validates
every check digit plus the letter-only fields (document code, issuer,
nationality), and parses TD1 (3x30), TD2 (2x36), and TD3 (2x44) into an
`MRZRecord`. Document numbers longer than their field follow the ICAO
convention (overflow and its check digit occupy the start of the optional
field and are folded into `document_number`; `optional_data1` keeps only
the remaining optional data, without `<` fillers). When every candidate group fails validation, a dedicated
37-character CTC recognizer re-reads the code-strip pixels and its
output passes through the same check-digit gates — a fallback that
still does not validate raises `MRZError` like the primary failure,
nothing is invented.

**PDF417 barcode reading.** `BarcodeReader` (core, zxing-cpp) decodes
the PDF417 code on the back of US and Canadian driver's licenses and
parses the AAMVA DL/ID payload into a typed `BarcodeRecord` —
jurisdiction, AAMVA version, names, dates, sex, and license number,
plus the raw jurisdiction-specific extras. The header's subfile
offsets, lengths, and number-of-entries count are validated and
the mandatory fields are gated, so a malformed payload raises
`BarcodeError` naming the offending field.

**Structured extraction.** `StructuredOCRReader` (core) feeds the
OCR lines to an OpenAI-compatible chat endpoint (e.g. a local vLLM
server) and returns a typed `StructuredOCR` record; fields the model
cannot recover are omitted instead of hallucinated, date fields come
back as `datetime.date`, text values are upper-cased by the reader, and
the `document_type` is a closed vocabulary (`id`, `plate`, `mrz`,
`unknown`). Endpoint via `BLITZID_LLM_BASE_URL` / `BLITZID_LLM_API_KEY`
/ `BLITZID_LLM_MODEL` (all three required). Tracing is opt-in via the
standard Langfuse SDK variables (`LANGFUSE_PUBLIC_KEY` /
`LANGFUSE_SECRET_KEY`, optionally `LANGFUSE_BASE_URL`): every LLM call
is exported as an OpenTelemetry trace. Note the spans carry the OCR
text (names, document numbers, dates) — point `LANGFUSE_BASE_URL` at an
instance you control.

**Document crop and QC.** `DocumentCropper` uses a fast classical CV
pass to find the document quadrilateral and, when that finds no
plausible quad, falls back to DocAligner FastViT-T8 (Apache 2.0, ~13 MB).
It warps the document flat at its own aspect and quality-checks the
crop: document found, aspect ratio near ID-1/ID-3 in either
orientation, resolution, sharpness, brightness, and a side-aware
face-presence check (`front` without a face warns; a `back` side never
fails for missing face). Returns the crop plus a `QualityReport`
verdict.

**Tamper signals.** `analyze_forensics` computes cheap classical
tamper signals on CPU without a model: SIFT copy-move with RANSAC
regions, multi-quality JPEG error-level analysis, 8×8 JPEG block-grid
discontinuity, and encoded-file metadata hints (known image-editing
software in EXIF `Software`). Work is capped at 1000 px on the longest
side and suspect regions are returned in source pixels. Signals are
advisory only, not proof of forgery; classical forensics degrades after
recompression/resizing and repeated patterns can trigger false
positives.

**HTTP API and Docker.** The `api` extra adds a FastAPI service: an
async job queue (Redis, persistence disabled) for
face/attributes/antispoof/OCR/MRZ/barcode/structured/consistency/forensics,
synchronous `/v1/crop` (document QC), `/v1/verify` (1:1 face
comparison), and `/v1/liveness/...` (challenge-response liveness), and
`/v1/health` for orchestration.
The Docker image is weight-free; the Compose one-shot `models` service
populates the `blitzid_models` volume before `api` starts (mounted
read-write in the API so request-time crop downloads can use it). Run
the full stack with `docker compose up -d`, or for API-only run
`docker compose run --rm models` before
`docker compose up -d --no-deps api redis`.

**Inputs.** File paths, NumPy arrays, and PIL Images.

## HTTP API

The `api` extra (`pip install blitzid[api]`) adds an HTTP service over
the library: async jobs for the analyses, synchronous document-QC and
face-verification endpoints, and a health check. Every route lives under
`/v1`. Docker is the primary
deployment: the image ships code and dependencies only, and a one-shot
`models` service populates the persistent `blitzid_models` volume
(mounted read-write at `/models`) before the API starts; the API talks
to a RAM-only Redis. [`docker-compose.yml`](docker-compose.yml)
is the self-hosted API stack (API, Redis, models, and log cleanup); it
does not include the hosted website or dashboard. A step-by-step
identity-onboarding guide lives in
[`docs/integration.md`](docs/integration.md).

```bash
# Full self-hosted stack (models service populates the weights volume first):
docker compose up -d

# API + Redis only: populate the models volume first, then --no-deps skips
# the logs cleanup service.
docker compose run --rm models
docker compose up -d --no-deps api redis
curl http://localhost:8000/v1/health
```

For full local hosted development with hot reload, run
`docker compose -f docker-compose.dev.yml up --build`. This starts the website,
PostgreSQL, Redis, migrations, models, and authenticated API with production-
shaped quota enforcement (see [`docs/integration.md`](docs/integration.md)).
Open the website at `http://localhost:8001` and API docs at
`http://localhost:17800/docs`. To test paid billing against a Stripe sandbox,
add the sandbox keys and prices to `.env` and run with `--profile stripe`; see
[`web/README.md`](web/README.md) for the one-time webhook secret command. For a
direct-Uvicorn website with SQLite, see [`web/README.md`](web/README.md).

**Browser CORS.** The API answers browser requests only for the exact
origins listed in the comma-separated `BLITZID_API_CORS_ORIGINS` env var
(empty by default). Allowed origins receive
`Access-Control-Allow-Origin`, methods `GET, POST, OPTIONS`, and the
`Authorization` and `Content-Type` request headers, including for `OPTIONS`
preflights; foreign origins get no CORS headers. Requests without an
`Origin` header (all server-to-server traffic) are unaffected. The hosted
dev stack sets the local website origins (`http://127.0.0.1:8001`,
`http://localhost:8001`) and production sets `https://blitzid.io`.

**POST /v1/analyze** submits a job (`multipart/form-data`): an `image`
file (any OpenCV-decodable format, or a PDF of at most 10 pages) and
`types` (repeated and/or comma-separated: `face`, `attributes`,
`antispoof`, `ocr`,
`mrz`, `barcode`, `structured`, `consistency`, `forensics`; `types` is
required). Optional boolean fields: `include_crops` (default `true`) and
`include_raw_text` (default `false`, for `structured`). `attributes` predicts
age group and sex per face, `antispoof` scores live vs spoof
(printed photos and screen replays), `barcode` decodes the PDF417/AAMVA payload
from a driver's-license back, `structured` rebuilds the OCR text into a
typed record via the LLM, `consistency` cross-checks that printed
record against the machine-readable zone (MRZ, or the barcode on a
US-style license back) and the portrait's age band
and sex against the birth date and sex, and `forensics` returns
advisory classical tamper signals; the photo rows need the
`attributes` engine and `structured`/`consistency` need the
`BLITZID_LLM_*` config).
Validation is eager, before the job exists: `422` unknown type or
missing fields, `400` undecodable bytes, a PDF outside the page or
page-size bounds, or an analysis whose engine is
unavailable (`code: "engine_unavailable"`; `ocr`/`mrz` when the RapidOCR
failed to start, `barcode` when the zxing-cpp engine failed to start,
`structured`/`consistency` when the OCR or LLM engine is unavailable),
`413` above the upload cap, and `503` when a required backend is
unavailable or the queue is full. Back off and honor `Retry-After` when
present. Accepted jobs return `202` with a relative `status_path`, a
`Location` header with the absolute URL, `expires_in`, and a recommended
`poll_after_ms`:

```bash
curl -F image=@id.jpg -F types=face,ocr localhost:8000/v1/analyze
# {"job_id": "<uuid>", "status_path": "/v1/jobs/<uuid>", "expires_in": 900,
#  "poll_after_ms": 250}
```

**GET /v1/jobs/{job_id}** polls: `{"status": "queued"}` / `running`; done
returns `200` with one section per requested type (`face`,
`attributes`, `antispoof`, `ocr`,
`mrz`, `barcode`, `structured`, `consistency`, `forensics`), plus
`input` (`kind`, `types`, `page_count`), `expires_at`, and job-level
`processing_time_ms`. Each section
carries `status: "ok"` and for an error `status: "error"` with a
structured `error: {"code", "message", "details"}` while the others
still return. A job whose requested sections all failed reports
`status: "failed"` with the section errors kept. PDF jobs return one
entry per page in `"pages"` instead:
`[{"page": 1, "<type>": <section>, ...}, ...]`. Finished results stay
readable for a 60-second grace window after the first read (retries are
idempotent); later reads get `410 result_expired`. Unknown ids get
`404` (an expired job reads `410` until twice the TTL past submission,
then `404`); results expire after `BLITZID_API_JOB_TTL_SECONDS`
(default 900). With hosted API-key auth, a job belongs to the key's
organization: another organization's key gets the same `404` as an
unknown id — without consuming or seeing its state — while any key of
the owning organization keeps access across rotation.

What a done result looks like (abbreviated; timings and model
confidences are illustrative):

```json
{
  "status": "done",
  "input": {"kind": "image", "types": ["face", "attributes", "ocr", "mrz", "structured", "consistency"]},
  "face": {
    "status": "ok",
    "faces": [
      {
        "index": 0,
        "bbox": [49, 94, 85, 114],
        "confidence": 0.93,
        "landmarks": [[72.2, 138.0], [113.5, 137.9], [91.7, 160.0], [72.8, 175.9], [108.2, 177.3]],
        "crop_base64": "/9j/4AAQSkZJRgABAQAAAQAB…"
      }
    ],
    "processing_time_ms": 39.1
  },
  "attributes": {
    "status": "ok",
    "faces": [{"index": 0, "bbox": [49, 94, 85, 114], "confidence": 0.93,
               "age": "40-49", "sex": "F",
               "age_confidence": 0.6, "gender_confidence": 0.95}],
    "processing_time_ms": 96.4
  },
  "ocr": {
    "status": "ok",
    "lines": [{"bbox": [20, 359, 70, 17], "text": "Specimen", "confidence": 1.0}, …],
    "processing_time_ms": 1126.9
  },
  "mrz": {
    "status": "ok",
    "record": {
      "mrz_type": "TD1", "document_code": "I<", "issuer": "NLD",
      "document_number": "SPECI2014", "birth_date": "1965-03-10", "sex": "F",
      "expiry_date": "2024-03-09", "nationality": "NLD",
      "surname": "DE BRUIJN", "given_names": "WILLEKE LISELOTTE",
      "optional_data1": "999999990", "optional_data2": ""
    },
    "processing_time_ms": 1059.4
  },
  "structured": {
    "status": "ok",
    "record": {
      "document_type": "id",
      "empty": false,
      "fields": {
        "surname": {"value": "DE BRUIJN", "confidence": 0.95},
        "date_of_birth": {"value": "1965-03-10", "confidence": 0.9}
      }
    },
    "processing_time_ms": 2450.3
  },
  "consistency": {
    "status": "ok",
    "comparisons": [
      {"field": "document_number", "verdict": "match",
       "code_value": "SPECI2014", "printed_value": "SPECI2014",
       "printed_confidence": 0.95},
      {"field": "date_of_birth", "verdict": "match",
       "code_value": "1965-03-10", "printed_value": "1965-03-10",
       "printed_confidence": 0.9}
    ],
    "photo_comparisons": [
      {"field": "age", "verdict": "match", "document_value": "61",
       "photo_value": "60-69", "photo_confidence": 0.55},
      {"field": "sex", "verdict": "match", "document_value": "F",
       "photo_value": "F", "photo_confidence": 0.97}
    ],
    "barcode_comparisons": [],
    "consistent": true,
    "document_consistent": true,
    "photo_consistent": true,
    "summary": {"matched": 8, "partial": 0, "mismatched": 0, "unavailable": 0},
    "processing_time_ms": 4871.0
  }
}
```

When the document carries a PDF417 barcode (a US/Canadian license back),
`consistency` also gets `barcode_comparisons` rows comparing the
barcode's fields (names, birth/expiry dates, sex, license number)
against the printed side. The code-strip value is included when
available but does not affect the barcode verdict. A license back with
no MRZ still reports its barcode rows; `comparisons` and
`photo_comparisons` are empty inapplicable blocks rather than rows of
`unavailable` values.

A `forensics` section pairs each signal's raw score and `flagged`
boolean with suspect regions in source pixels; `metadata` is `null`
when no encoded file was inspected (e.g. PDF pages):

```json
{
  "forensics": {
    "status": "ok",
    "width": 980, "height": 642,
    "flagged": false,
    "copy_move": {"flagged": false, "inliers": 11, "matches": 297, "regions": []},
    "ela": {"flagged": false, "ratio": 1.66, "regions": []},
    "jpeg_grid": {"flagged": false, "z_score": 9.7, "regions": []},
    "metadata": {
      "format": "WEBP", "software": null,
      "has_exif": false, "editing_software": false
    },
    "processing_time_ms": 123.7
  }
}
```

On a US driver's-license back, a `barcode` section looks like this:

```json
{
  "barcode": {
    "status": "ok",
    "record": {
      "issuer_id": "636014",
      "aamva_version": "08",
      "jurisdiction_version": "00",
      "family_name": "PUBLIC",
      "given_name": "JOHN",
      "middle_name": "QUINCY",
      "birth_date": "1989-01-24",
      "issue_date": "2013-06-04",
      "expiry_date": "2035-01-31",
      "sex": "M",
      "license_number": "D12345678",
      "height": {"value": 69, "unit": "in"}
    },
    "processing_time_ms": 87.2
  }
}
```

**POST /v1/crop** is synchronous document QC. A classical contour pass
runs in tens of ms; when it cannot find a plausible quad, DocAligner
FastViT-T8 runs on CPU (see the benchmark table for current timings,
including the lazy model load). The response is the perspective-corrected canonical crop plus
quality checks (`document_found`, `aspect_ratio`, `resolution`,
`sharpness`, `brightness`, and the side-aware `face_present`, which
never fails a document). Each check carries `status` plus its measured
`value`/threshold, `reason` on `warn`/`fail`, and `found` for
`face_present`. Optional `side`
field (`front` / `back` / `unknown`) and `include_crop` (default
`true`). Returns `503` with code `crop_unavailable` when the fallback is
required but its weights are unavailable (Compose's `models` service
pre-populates the writable models volume with DocAligner; a missing
volume returns `503`; set `BLITZID_API_CROP_ALLOW_DOWNLOADS=1` to let
`/v1/crop` fetch missing weights into the writable volume on request):

```bash
curl -F image=@id.jpg localhost:8000/v1/crop
# {"quad": [...], "crop": {"base64": "...", "width": 856, "height": 540,
#  "mime": "image/jpeg"},
#  "checks": {"sharpness": {"status": "pass", "value": 320.1, "threshold": 120.0}, ...},
#  "verdict": "pass", "processing_time_ms": 42.1}
```

The crop is the canonical image to keep and to re-submit to `/v1/analyze`
for cleaner OCR/MRZ.

**POST /v1/verify** is synchronous 1:1 face comparison: multipart fields
`image1` and `image2` (same upload rules as `/v1/analyze`) and two
optional knobs — `threshold` (`-1.0`–`1.0`, overriding the service
default `0.363`) and `face1_bbox` / `face2_bbox` (`x,y,w,h` pinning
which face to compare, e.g. a box from a prior `/v1/analyze` face result;
handy when a document carries a ghost portrait). Unpinned images use
the highest-confidence face. The chosen faces are aligned to the
SFace template and compared by cosine similarity; an image with no
usable face is `422`. The response is the verdict plus the evidence
used: each compared face with its `index`, `bbox`, `confidence`, a
`crop_base64` thumbnail, and `alternatives` entries carrying their own
`index`, `bbox`, `confidence`, and optional crop. `margin` is the signed
distance `similarity - threshold`. The verifier (YuNet + SFace weights) loads at
service startup alongside the other engines and shows as `verify` in
`/v1/health`, so the first call carries no warm-up at the cost of
loading the additional weights in every deployment:

```bash
curl -F image1=@id.jpg -F image2=@selfie.jpg localhost:8000/v1/verify
# {"verified": true, "similarity": 0.71, "threshold": 0.363, "margin": 0.347,
#  "faces": {
#    "image1": {"index": 0, "bbox": [49, 94, 85, 114], "confidence": 0.93,
#               "crop_base64": "/9j/4AAQ…", "alternatives": []},
#    "image2": {"index": 0, "bbox": [402, 90, 470, 560], "confidence": 0.97,
#               "crop_base64": "/9j/4AAQ…", "alternatives": []}},
#  "processing_time_ms": 42.0}
```

Pass `include_crops=false` as a form field to omit the two evidence
crops. `processing_time_ms` covers the full request (validation,
detection, alignment, and comparison).

**GET /v1/health** reports engine, Redis, and job availability for
container orchestration. It returns `503` when the job store is
unreachable (the container is unhealthy: it cannot accept or process
jobs), when hosted auth is not ready, or when an engine listed in
`BLITZID_API_HEALTH_REQUIRE_ENGINES` is unavailable; otherwise a missing
engine stays `200` with its `models` flag false, since submitting that
analysis yields a `400` with code `engine_unavailable`. `models` is keyed by analysis type (`face`,
`attributes`, `antispoof`, `ocr`, `mrz`, `barcode`, `structured`,
`consistency`, `forensics`) plus `verify` and `crop`.

It also returns `version` from the installed `blitzid` package and `revision`
from the image's `BLITZID_BUILD_REVISION` build argument (the Git commit SHA in
release images, null when unspecified). OpenAPI reports the same package
version. Engine flags indicate initialization, not an inference or LLM
connectivity check. `auth` is `ready`, `unavailable`, or `disabled`.
`jobs` carries `queued`, `running`, and `results_pending_claim` (or is
omitted / `null` when Redis is unreachable). On the hosted API, the
flags, job counts, `revision`, `redis`, and `auth` fields are visible
only with a valid API key (quota- and rate-free); anonymous callers get
only `status` and `version` with the status code still carrying the
verdict.

Privacy: auth runs before the multipart body is parsed, upload parts
stay in bounded in-memory buffers (no temporary files), and job payloads
and results live in RAM. They are stored as raw image bytes (never
base64-inflated), Redis runs with persistence disabled, and results are
TTL-bounded with a 60-second idempotent read grace window (later reads
return `410`). The body-limit middleware rejects
declared-oversized bodies before parsing and aborts chunked bodies while
they stream; the bounded multipart parser caps each file at the upload
limit and each text field at 64 KiB, and restricts the multipart charset
to UTF-8/Latin-1. Per-process semaphores bound simultaneous multipart
parses and decodes (both sized by `BLITZID_API_MAX_INGEST_CONCURRENCY`). Accepting a body is not a promise that it
will decode: encoded image headers are size-checked before OpenCV
allocates pixels, with a 40 MP decoded-pixel budget. `/v1/analyze`
validates image uploads with a 1/4-scale decode (the worker decodes the
full image). Worst-case Redis memory is bounded by the upload cap times
the queue and TTL windows, plus unclaimed stored results capped by
`BLITZID_API_MAX_STORED_RESULTS` (oldest evicted first; evicted polls
see `410`). Knobs live in
[`.env.example`](.env.example) (`BLITZID_API_REDIS_URL`,
`BLITZID_API_MAX_UPLOAD_MB`, `BLITZID_API_JOB_TTL_SECONDS`,
`BLITZID_API_MAX_QUEUED_JOBS`, `BLITZID_API_MAX_QUEUED_PER_ORG`,
`BLITZID_API_MAX_STORED_RESULTS`, `BLITZID_API_MAX_CONCURRENT_JOBS`,
`BLITZID_API_LLM_CONCURRENCY`, `BLITZID_API_OCR_CONCURRENCY`,
`BLITZID_API_MAX_INGEST_CONCURRENCY`, `BLITZID_API_BODY_TIMEOUT_SECONDS`,
`BLITZID_API_JOB_TIMEOUT_SECONDS`,
`BLITZID_API_JOB_LEASE_SECONDS`, `BLITZID_API_CROP_ALLOW_DOWNLOADS`,
`BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE`, `BLITZID_API_CV_THREADS`,
`BLITZID_API_HEALTH_REQUIRE_ENGINES`). Every `v*` tag push publishes
`ghcr.io/teneqconsulting/blitzid` (amd64), gated on the full CI gate plus a
compose smoke test. The GHCR package is public.

Dashboard activity metrics (hosted deployments only) are daily
aggregates scoped to the organization and route template, collecting
only date, organization id, route template, and bounded outcome counts —
never request bodies, OCR text, images, IPs, raw URLs, tokens, job ids,
or exception text. Job polls and health checks are excluded, an
unauthenticated request is never attributed to an organization, and each
terminal job counts once when the worker records its result. Rows are
retained for 90 days (`ANALYTICS_RETENTION_DAYS` in
[`api/_activity.py`](src/blitzid/api/_activity.py)); days before an
organization's collection start are shown as gaps or "No data yet" and
never backfilled as zeros. Recording is best-effort: a metrics failure
is logged, dropped, and never fails an API request. Quota accounting
(`usage_daily`/`usage_endpoint_daily`) is separate and unchanged.

## Website

[`web/`](web/) is the hosted public site served by its own container in the
Coolify deployment: the landing page, login, and a single docs page that
combines the quickstart with an interactive API reference generated from the
OpenAPI document baked into the image at build time. It is a FastAPI + Jinja
app with Google/GitHub OAuth, API-key management, free and paid plans, a
usage dashboard with an API activity panel, and a `/dashboard/playground`
that runs real checks from the browser with a short-lived free Playground
key.

The website is not part of the self-hosted `docker-compose.yml` stack.
Hosted production uses `docker-compose.coolify.yml`, which includes the
website, Postgres migrations/key store, Caddy labels, the external `coolify`
network, and no host ports. Releases also publish
`ghcr.io/teneqconsulting/blitzid-web` and can trigger Coolify; the workflow
settings and required server variables are in [`web/README.md`](web/README.md).

For local website development, see [`web/README.md`](web/README.md).

## API reference

Self-hosted deployments leave API-key authentication off and should run the API
behind their own auth proxy or a trusted network boundary. Hosted deployments
set `BLITZID_API_AUTH_REQUIRED=1` and `BLITZID_SAAS_DATABASE_URL`, which enables
Bearer keys, plan checks, rate limits, and monthly quotas; the website's
dashboard creates and rotates those keys. Job status polling
(`GET /v1/jobs/{id}`) is free: it consumes no quota or per-minute rate
budget and is not recorded as usage. Successful metered requests consume
quota and are recorded as usage after the response; validation errors,
server errors, and limit rejections are not counted.

Browser-direct API access is opt-in per origin through
`BLITZID_API_CORS_ORIGINS`: only the configured origins receive CORS
headers (methods `GET`, `POST`, `OPTIONS`; headers `Authorization` and
`Content-Type`), and requests without an `Origin` header keep the
unchanged server-to-server behavior. The website's `/dashboard/playground`
page uses this surface with a free auto-minted Playground key.

All public symbols are exported from [`blitzid`](src/blitzid/__init__.py).

### `FaceDetectorDNN`

Defined in [`face/detector.py`](src/blitzid/face/detector.py). The primary YuNet-based detector (CPU inference via OpenCV DNN).

| Method | Description |
|---|---|
| `detect_face(image_input)` | Returns `list[(x, y, w, h, confidence)]` |
| `detect_face_landmarks(image_input)` | Returns `list[Face]` with 5-point landmarks |
| `detect_face_with_metrics(image_input)` | Returns a `DetectionMetrics` dataclass |
| `detect_from_array(img)` | Detect from an already-loaded array; returns `(faces, processing_time, cache_hit)` |
| `extract_faces(image_input, padding=0.2)` | Cropped face arrays with bounding boxes |
| `visualize_detections(image_input, ...)` | Draw boxes on image; optionally save to disk |
| `detect_faces_batch(image_paths)` | Process multiple images |
| `clear_cache()` / `get_cache_size()` | Manage the optional LRU cache |

**Factory presets** (classmethods):

- `create_fast_detector()` — high confidence threshold, 480x480 inference, caching enabled
- `create_accurate_detector()` — low threshold, small min face size
- `create_balanced_detector()` — middle ground with caching

### `Face`

Frozen dataclass defined in [`face/_face.py`](src/blitzid/face/_face.py), returned by `detect_face_landmarks`.

| Field | Type | Description |
|---|---|---|
| `bbox` | `(x, y, w, h)` | Bounding box in image pixels |
| `confidence` | `float` | Detection score in `[0, 1]` |
| `landmarks` | `tuple[(x, y), ...]` | Right eye, left eye, nose tip, right mouth corner, left mouth corner; subpixel floats |

### `DetectionMetrics`

Dataclass defined in [`face/_face.py`](src/blitzid/face/_face.py).

| Field | Type | Description |
|---|---|---|
| `faces` | `list[Face]` | Detected face records |
| `processing_time` | `float` | Inference time in seconds |
| `image_size` | `(w, h)` | Input image dimensions |
| `backend` | `str` | `"OpenCV DNN (YuNet)"` |
| `num_faces` | `int` | Number of faces detected |
| `cache_hit` | `bool` | Whether the result came from cache |

### `FaceVerifier`

Defined in [`face/verifier.py`](src/blitzid/face/verifier.py). 1:1 face
verification: SFace embeddings (OpenCV Zoo recognition weights, CPU
inference via OpenCV DNN) over landmark-aligned faces, compared by
cosine similarity.

| Method | Description |
|---|---|
| `verify(image_input1, image_input2)` | Detects the best face in each image; returns a `VerificationResult` |
| `verify_faces(image_input1, face1, image_input2, face2)` | Verifies two already-detected `Face` records (no re-detection) |
| `embed(image_input, face=None)` | L2-normalized 128-d SFace embedding; detects the best face when `face` is omitted |
| `similarity(embedding1, embedding2)` | Cosine similarity of two embeddings (static) |

The constructor takes a `threshold` (default `0.363`; verified when
`similarity >= threshold`), an optional `detector` (a `FaceDetectorDNN`
to reuse instead of the internal default), `model_dir`, and
`allow_downloads`. When `model_dir` is omitted, the SFace weights are
looked up in the supplied detector's models directory, else the default
models dir. Raises `FaceVerificationError` when an image holds no
detectable face.

**`VerificationResult`** — frozen dataclass: `verified` (bool),
`similarity` (cosine in `[-1, 1]`), `threshold`, `processing_time`
(end-to-end seconds), `backend` (`"OpenCV DNN (SFace)"`).

```python
from blitzid import FaceDetectorDNN, FaceVerifier

detector = FaceDetectorDNN()
verifier = FaceVerifier(detector=detector, threshold=0.363)

faces = detector.detect_face_landmarks("id_card.jpg")
selfie = detector.detect_face_landmarks("selfie.jpg")
result = verifier.verify_faces("id_card.jpg", faces[0], "selfie.jpg", selfie[0])
```

### `pick_face`

Defined in [`face/verifier.py`](src/blitzid/face/verifier.py). The
face-selection policy shared by `FaceVerifier` and the API: with no pin,
the highest-confidence face wins; with an `x,y,w,h` pin, the face
covering the most of the pinned region wins (coverage before IoU, so a
large peripheral face cannot outweigh a contained one).

| Function | Description |
|---|---|
| `pick_face(faces, pinned=None, *, label="image")` | Returns the selected `Face`; raises `FaceVerificationError` when no face exists or none overlaps the pin |

### `RapidOCRReader`

Defined in [`reading/ocr.py`](src/blitzid/reading/ocr.py).
Reads text lines from document images via
RapidOCR (PP-OCRv6 ONNX models; `engine="auto"` uses OpenVINO, a core
dependency; `engine="onnxruntime"` is also available; intra-op threads
capped at `min(16, CPUs)`). `model_type="small"` is the fast default; `"medium"`
is slower and slightly more accurate.

Args: `model_dir`, `log_level`, `engine="auto"|"onnxruntime"|"openvino"`,
`model_type="small"|"medium"`, `intra_op_threads` (per-reader cap; default
16, further bounded by usable CPUs).

| Method | Description |
|---|---|
| `read(image_input)` | Returns `list[OCRText]` sorted by confidence |

**`OCRText`** — frozen dataclass: `bbox` `(x, y, w, h)` in image pixels,
`text` (recognized string), `confidence` in `[0, 1]`.

```python
from blitzid import RapidOCRReader

reader = RapidOCRReader()
for line in reader.read("id_card.jpg"):
    print(line.text, line.confidence)
```

### `cross_check`

Defined in [`reading/consistency.py`](src/blitzid/reading/consistency.py).
Compares one document's two data copies and its portrait photo.

| Method | Description |
|---|---|
| `cross_check(structured, mrz=None, photo=None, barcode=None, today=None)` | Returns a `ConsistencyReport` of per-field verdicts: printed vs MRZ rows, photo-vs-document rows, and (when `barcode` is given) barcode-vs-printed rows |
| `document_photo(attributes)` | The document portrait's `FaceAttributes` (its highest-confidence face) for `cross_check`'s `photo`; None when no face was found |

**`ConsistencyReport`** — frozen dataclass: `comparisons` (printed
text vs code strip, one `FieldComparison` per field), `photo_comparisons`
(two `PhotoComparison` rows: `age` and `sex`, or empty without photo
attributes), `barcode_comparisons` (one `BarcodeComparison` row per
barcode field when a `BarcodeRecord` was supplied, empty otherwise),
and `consistent` (false on any outright mismatch or when no comparison
has usable evidence). All-unavailable row blocks are omitted; each row
exposes `code_value` as the code strip's value.
Unavailable individual rows do not invalidate other usable evidence.
Every row keeps both values and the model's confidence.

### `analyze_forensics`

Defined in [`reading/forensics.py`](src/blitzid/reading/forensics.py).
Cheap classical tamper signals, advisory only and model-free: SIFT
copy-move with RANSAC regions, multi-quality JPEG error-level analysis,
8×8 JPEG block-grid discontinuity, and encoded-file metadata hints
(known image editors in EXIF `Software`). Work is capped at
`FORENSICS_MAX_SIDE` (1000 px) and suspect regions are mapped back to
source pixels.

| Method | Description |
|---|---|
| `analyze_forensics(image_input, *, encoded_bytes=None, max_side=1000)` | Returns a `ForensicsReport`; pass `encoded_bytes` (or a path input) to inspect metadata |

**`ForensicsReport`** — frozen dataclass: `width`, `height`,
`analyzed_width`, `analyzed_height`, `flagged` (any signal flagged),
`advisory` (fixed "not proof of forgery" note), `copy_move`
(`CopyMoveSignal`: `flagged`, `inliers`, `matches`, `regions`), `ela`
(`ElaSignal`: `flagged`, `ratio`, `regions`), `jpeg_grid`
(`JpegGridSignal`: `flagged`, `z_score`, `regions`), `metadata`
(`FileMetadata`: `format`, `software`, `has_exif`, `editing_software`,
`flagged`). Regions are `SuspectRegion(x, y, width, height)` in source
pixels. Signals are advisory: recompression/resizing weakens them,
repeated document patterns can trigger copy-move false positives, and
classical forensics is not proof of forgery.

```python
from blitzid import analyze_forensics

report = analyze_forensics("id_card.jpg")
print(report.flagged, report.copy_move.inliers, report.metadata.software)
```

### `AntiSpoofReader`

Defined in [`face/_antispoof.py`](src/blitzid/face/_antispoof.py).
Scores every detected face as a live person or a spoof (a printed
photo or a screen replay both land on the spoof side) with the
retrained MiniFASNetV2-SE model (weights download on first use,
pinned like the rest).

| Method | Description |
|---|---|
| `read(image_input)` | Returns `list[AntiSpoofResult]`, one per detected face |
| `read_faces(img, faces)` | Scores already-detected `Face` records of a loaded BGR array (no re-detection) |

**`AntiSpoofResult`** — frozen dataclass: `bbox`, `confidence`, and
the two model scores `live_score`, `spoof_score` (softmax over the
model's real/spoof logits, so they sum to 1.0).
Treat it as an advisory layer: it catches printed and screen photos of
still images, not video replay of a moving person and not generated
faces. The `/v1/liveness/challenge` + `/v1/liveness/session` block is
the gate; this is the second opinion.

### `verify_action`

Defined in [`face/_motion.py`](src/blitzid/face/_motion.py).
Challenge-response liveness: verifies one randomized action actually
happened across three detected faces, from the five-point landmarks and
box alone. `turn_head` moves the nose along the eye axis, `smile`
widens the mouth relative to the eye gap, `move_closer` grows the face.
All measurements are normalized by the inter-eye distance
(scale-independent) and mirror-safe. Pure geometry: no models, no I/O.

| Symbol | Description |
|---|---|
| `verify_action(action, faces)` | Returns a `MotionEvidence`; raises `BlitzIDError` unless *faces* holds exactly three |
| `LivenessAction` | Literal of `"turn_head"`, `"smile"`, `"move_closer"` |
| `LIVENESS_ACTIONS` | The action tuple a challenge may pick from |
| `MOTION_METRICS` | Deciding `MotionEvidence` attribute per action |
| `MOTION_THRESHOLDS` | Minimum passing value per action |

**`MotionEvidence`** — frozen dataclass: `verified` (bool), `nose_shift`
(nose travel magnitude in eye-gap units), `signed_nose_shift` (signed
travel, positive toward the image-right eye axis), `mouth_ratio_change`
(relative mouth widening), `size_ratio` (face height of the last frame
over the first). The verdict uses the rounded exposed value.

### `FaceAttributeReader`

Defined in [`face/_attributes.py`](src/blitzid/face/_attributes.py).
Predicts age group and gender for every detected face with the FastFace
model (default `model_type="large"`: MobileNetV3-Large, 128x128; or
`model_type="small"`: MobileNetV3-Small, 112x112, ~4.9 MB, parity on
ID portraits; weights download on first use, pinned like the rest).

| Method | Description |
|---|---|
| `read(image_input)` | Returns `list[FaceAttributes]`, one per detected face |
| `read_faces(img, faces)` | Predicts for already-detected `Face` records of a loaded BGR array (no re-detection) |

**`FaceAttributes`** — frozen dataclass: `bbox`, `confidence` (the
detector's score), `age` (one of
`AGE_GROUPS`, e.g. `"20-29"`, the band with the highest probability mass
in the model's 0-100 age distribution), `gender` (`"Male"`/`"Female"`),
`age_confidence` (probability mass of the predicted age band), and
`gender_confidence` (softmax score of the gender). Treat these as
descriptive metadata: the labels are model opinions and must not drive
decisions about people.

### `MRZReader`

Defined in [`reading/mrz.py`](src/blitzid/reading/mrz.py).
Selects MRZ lines from OCR text, validates them via ICAO 9303 check
digits, and parses TD1 (3x30, ID cards), TD2 (2x36), and TD3 (2x44,
passports) zones. Obvious OCR confusions (0/O, 1/I, …) are resolved by
each field's alphabet first; the check digits then gate acceptance,
and a zone that fails raises `MRZError`. When only the composite check
digit fails while every field validates, the record is returned with a
structured `MRZWarning`; a fully valid candidate still wins over an
advisory one.

| Method | Description |
|---|---|
| `read(image_input)` | Returns an `MRZRecord`; OCRs the bottom zone first (the code strip lives in the lower third), then the full image when the zone holds no valid MRZ |
| `parse(lines, img=None)` | Parses an `MRZRecord` from already-read `OCRText` lines (no second OCR pass). Pass the source image to arm the dedicated recognizer fallback on a failed parse |

Constructor options: `fast_crop` (default on — the bottom-zone fast
path), `deep_fallback` (default on — when every candidate group fails
validation, a dedicated 37-character CTC recognizer re-reads the
code-strip pixels; its output passes the same check-digit gates, and a
fallback that still does not validate raises the primary `MRZError`),
`model_dir`, `allow_downloads`.

**`printed_lines(lines)`** — function: keeps the visual-zone OCR
lines, excluding only a validated code-strip group (shape matching
alone would drop grouped printed serials and headings). Use it to keep
a machine-readable zone out of printed-text processing such as the
structured-extraction prompt.

**`MRZRecord`** — frozen dataclass: `mrz_type`, `document_code`,
`issuer`, `document_number`, `birth_date` (YYMMDD), `sex` (`M`/`F`/`X`),
`expiry_date` (YYMMDD), `nationality`, `surname`, `given_names`,
`optional_data1`, `optional_data2` (fillers and extended-number
overflow/check prefix removed), and `warning` (None, or an `MRZWarning`
with `code`, `advisory`, and `message` when only the composite check
digit failed).

```python
from blitzid import MRZReader

record = MRZReader().read("id_card.jpg")
print(record.mrz_type, record.document_number, record.surname)
```

### `BarcodeReader`

Defined in [`reading/barcode.py`](src/blitzid/reading/barcode.py).
Decodes the PDF417 code on the back of US and Canadian driver's
licenses with zxing-cpp and parses the AAMVA DL/ID payload (versions
02–14). The header's subfile offsets, lengths, and number-of-entries
count are validated, the mandatory fields are gated, and a failing
payload raises `BarcodeError` naming the offending field — nothing is
invented or repaired.

| Method | Description |
|---|---|
| `read(image_input)` | Decodes and returns a `BarcodeRecord` |

**`BarcodeRecord`** — frozen dataclass: `jurisdiction` (the issuer's
identification number), `aamva_version` (AAMVA version, `"02"`–`"14"`),
`jurisdiction_version`, `family_name`, `given_name`, `middle_name`,
`birth_date` / `issue_date` / `expiry_date` (`datetime.date`), `sex`
(`"M"`/`"F"`/`"X"`), `license_number`, `height` (`BarcodeHeight(value,
unit)` or None), `extra_tags` (every un-mapped element kept raw, jurisdiction
`Z..` extras included), and `symbology` (the decoded barcode symbology,
stamped by the reader). `to_dict()` returns a JSON-safe mapping
(dates as ISO 8601 strings).

```python
from blitzid import BarcodeReader

record = BarcodeReader().read("license_back.jpg")
print(record.aamva_version, record.family_name, record.expiry_date)
```

### `StructuredOCRReader`

Defined in [`reading/structurize.py`](src/blitzid/reading/structurize.py);
included in blitzid; configure the LLM endpoint below. Reconstructs a
typed record from OCR text lines via an LLM on an OpenAI-compatible
endpoint (`BLITZID_LLM_BASE_URL`, `BLITZID_LLM_API_KEY`, and
`BLITZID_LLM_MODEL` environment variables or the matching constructor
arguments — all required). The model is instructed to omit unknown
fields rather than invent them (prompt-enforced; treat low-confidence
fields as unreliable), and a `timeout` (default 180 s) bounds the
endpoint call.

| Method | Description |
|---|---|
| `read(texts, kind="auto")` | Returns a `StructuredOCR` from `OCRText` lines; `kind="id"/"plate"/"mrz"` picks a specialized prompt and stamps `document_type`, `"auto"` lets the model classify |

**`StructuredOCR`** — pydantic model: `document_type` (`"id"` —
identity document with person data, `"plate"` — license plate, `"mrz"`
— machine readable zone, `"unknown"`, or None), `fields` (list of
`ExtractedField`; one entry per name — duplicates collapse to the
highest-confidence value), `raw_text` (the joined OCR lines fed to the
model, stamped by the reader).
**`ExtractedField`** — pydantic model: `name` (snake_case label),
`value` (`datetime.date` for date-named fields like `date_of_birth` /
`birth_date` — ISO 8601 or `DD.MM.YYYY` input — upper-case text
otherwise), `confidence` in `[0, 1]` or `None` when the model omits it
(treat unrated fields as unreliable).

```python
from blitzid import RapidOCRReader, StructuredOCRReader

lines = RapidOCRReader().read("id_card.jpg")
record = StructuredOCRReader().read(lines)
print(record.document_type, [(f.name, f.value) for f in record.fields])
```

### `DocumentCropper`

Defined in [`reading/document.py`](src/blitzid/reading/document.py). Document localization and QC: a fast classical pass (Canny edges + contour approximation) finds the largest plausible document quad; when that finds no plausible quad, DocAligner FastViT-T8 (Apache 2.0, ~13 MB) is used as a fallback. The chosen quad is warped into an axis-aligned canonical crop at its own aspect, and the crop is quality-checked (thresholds are documented module constants).

| Method | Description |
|---|---|
| `crop(image_input, side="unknown")` | Returns `(crop, QualityReport)`; crop is None when no document was found |
| `crop_classical(image_input, side="unknown")` | Classical-only fast pass: returns `(crop, QualityReport)` without invoking the DocAligner fallback or loading model weights; crop is None when no plausible quad was found |

**Constructor:** `detector`, `detector_lock`, and `log_level` as before;
`deep_fallback=True` enables the DocAligner fallback, `model_dir` and
`allow_downloads` control its weights, and `deep_detector` injects a
custom corner detector (used by tests). Set `deep_fallback=False` for
the classical-only path.

**`QualityReport`** — frozen dataclass: `quad` (corners clockwise from
top-left, or None), `width`, `height`, `side`, `face_found`, `checks`
(each `pass` / `warn` / `fail` / `n/a`), `metrics` (raw aspect ratio,
short side, sharpness variance, and mean brightness), `verdict` (`pass`
— no fail,
`warn` — warns only, `reject` — any fail). The optional `detector`
constructor argument (a `FaceDetectorDNN`) enables the side-aware
`face_present` check: `front` without a face warns, `back` is not
expected (TD1 MRZ lives there), without a detector the check is `n/a`.
The optional `detector_lock` argument serializes that check when the
detector instance is shared across threads (the API passes its
per-engine lock).

### `crop_with_padding`

Defined in [`_image.py`](src/blitzid/_image.py). A pure utility:
`crop_with_padding(img, bbox, padding)` crops an `(x, y, w, h)` box
with relative padding (a fraction of the box's width and height) on
each side, clipped to the image bounds. The API's face-evidence crops
use `0.2`.

### Exceptions

Defined in [`exceptions.py`](src/blitzid/exceptions.py).

| Class | Purpose |
|---|---|
| `BlitzIDError` | Base exception for all blitzid errors |
| `ModelError` | Model download or load failure |
| `ImageError` | Image loading, validation, or processing failure |
| `MRZError` | MRZ not found, malformed, or failed check-digit validation |
| `BarcodeError` | PDF417 barcode not found, malformed, or failed AAMVA validation |
| `FaceVerificationError` | Face verification failure (no detectable face, missing landmarks) |

Backward-compatibility aliases, re-exported from `__init__.py`:
`FaceDetectorError` and `InvalidParameterError` alias `BlitzIDError`;
`ModelDownloadError` aliases `ModelError`; `ImageLoadError` and
`ImageProcessingError` alias `ImageError`.

## Architecture

```mermaid
graph TD
    A[blitzid] --> B[face/detector.py<br/>FaceDetectorDNN]
    A --> N[face/verifier.py<br/>FaceVerifier]
    A --> I[reading/mrz.py<br/>MRZReader]
    A --> C[reading/ocr.py<br/>RapidOCRReader]
    A --> M[reading/document.py<br/>DocumentCropper · QualityReport]
    A --> O[reading/forensics.py<br/>analyze_forensics · ForensicsReport]
    A --> D[exceptions.py<br/>BlitzIDError · ModelError · ImageError · MRZError]

    I --> C
    B --> E[_models.py<br/>ModelManager · models dir]
    B --> F[_image.py<br/>load_image · ImageInput]
    B --> G[face/_face.py<br/>Face · DetectionMetrics · cache]
    B --> H[face/_yunet.py<br/>map · letterbox]
    N --> B
    N --> E
    N --> F
    N --> G
    N --> J[face/_sface.py<br/>align · embed]
    C --> E
    C --> F
    M --> F
    O --> F
    H --> G
```

The optional HTTP API lives in `src/blitzid/api/` (`api` extra) and is
not part of the library import graph above.

## Models

`FaceDetectorDNN` runs the **YuNet** face detector (OpenCV Zoo
2026may ONNX export, MIT, ~230 KB) through OpenCV's **CPU DNN** backend.
The ONNX file is downloaded automatically on first use and reused
afterwards. There is no fallback to other models or providers: a
missing or unloadable model raises `ModelError`. Inference input size is
configurable via `det_size` (default `640x640`, multiples of 32); images
are letterboxed to preserve aspect ratio and boxes are mapped back to
original image coordinates.

`FaceVerifier` runs the **SFace** recognizer (OpenCV Zoo 2021dec ONNX
export, Apache 2.0, ~39 MB, 128-d embeddings) through the same OpenCV
CPU DNN backend: faces are aligned to the canonical 112×112 SFace
template by their five YuNet landmarks, embedded, and compared by
cosine similarity against the decision threshold. The same no-fallback
rule applies.

`RapidOCRReader` runs RapidOCR's **PP-OCR** ONNX models (RapidOCR 3.10
defaults: PP-OCRv6 small detection/recognition plus the PP-OCR mobile
direction classifier) on CPU. OpenVINO is a core dependency, so the
default path runs the same ONNX files on OpenVINO's CPU plugin (~284 ms
vs ~464 ms with onnxruntime on the audit host for the specimen);
onnxruntime remains selectable explicitly. `model_type="medium"`
uses the slower PP-OCRv6 medium files for a modest accuracy increase
(~896 ms on the same host).
The FastFace attribute model and MiniFASNet anti-spoof model use the
onnxruntime CPU profile.

Weights live in the default models dir: `BLITZID_MODELS_DIR` when set,
else `user_cache_dir("blitzid")/models/`. The repository and Docker
image ship no weights; pre-fetch everything with
`python scripts/download_models.py` (default target: `models/`) or let
Compose's one-shot `models` service populate the `blitzid_models`
volume; see [models/README.md](models/README.md).

## Performance

Rough single-image timings from [`scripts/benchmark.py`](scripts/benchmark.py)
(modern x86_64 CPU; python 3.12, opencv 5.1, onnxruntime 1.32; median
of 10 warm runs; init is the median of 5 constructions, or the first
call for OCR/MRZ and forensics rows):

| Pipeline | Benchmark | Init (ms) | Median (ms) |
|---|---|---|---|
| fast | `detect_face` (specimen ID card) | 3.1 | 8.3 |
| balanced | `detect_face` (specimen ID card) | 2.5 | 12.6 |
| accurate | `detect_face` (specimen ID card) | 2.6 | 11.0 |
| balanced | `detect_face_with_metrics` (cache hit) | — | 3.3 |
| balanced | `detect_face` (Solvay 29-face photo) | — | 26.2 |
| FaceVerifier | `verify` (specimen ID card, same image twice) | 56.2 | 25.4 |
| FaceAttributeReader | `read` (detect + FastFace Large attributes) | 27.2 | 13.1 |
| FaceAttributeReader (small) | `read` (detect + FastFace Small attributes) | 17.2 | 12.2 |
| AntiSpoofReader | `read` (detect + MiniFASNetV2-SE anti-spoof) | 23.0 | 16.7 |
| DocumentCropper | `crop` (German ID, classical fast path) | 7.7 | 7.0 |
| DocumentCropper | `crop` (NYS license, DocAligner FastViT-T8 fallback) | 69.4 | 35.3 |
| Forensics | `analyze_forensics` (specimen ID card, no model) | 58.5 | 53.3 |
| BarcodeReader | `read` (synthetic AAMVA PDF417) | 0.0 | 0.4 |
| Consistency | `cross_check` + `document_photo` (synthetic records) | — | 0.1 |
| Liveness | `verify_action` (3 actions, synthetic frames) | — | 0.0 |
| RapidOCRReader | `read` (specimen ID card, OpenVINO small) | 850.5 | 284.0 |
| RapidOCRReader (onnxruntime) | `read` (specimen ID card, onnxruntime small) | 544.8 | 463.7 |
| RapidOCRReader (medium) | `read` (specimen ID card, OpenVINO medium) | 1617.6 | 896.0 |
| RapidOCRReader (license) | `read` (NYS license, visual zone) | 179.7 | 130.5 |
| MRZReader | `read` (specimen TD1, bottom-zone fast path) | 252.4 | 194.7 |
| MRZReader (full image) | `read` (specimen TD1, `fast_crop=False`) | 287.0 | 282.9 |
| MRZReader (TD3 passport) | `read` (passport specimen, bottom-zone fast path) | 221.2 | 168.0 |
| End-to-end | detect + OCR/MRZ + verify, median (TD1 specimen) | 695.4 | 203.7 |
| End-to-end | detect + OCR/MRZ + verify, p95 (TD1 specimen) | — | 209.3 |
| End-to-end | detect + OCR/MRZ + verify, median (TD3 passport) | 215.8 | 176.6 |
| End-to-end | detect + OCR/MRZ + verify, p95 (TD3 passport) | — | 179.2 |

The Forensics row runs the bounded 1000 px classical pass (SIFT
copy-move, three JPEG recompressions, JPEG-grid score, and metadata
hints); it loads no model weights. The MRZ rows benefit from the
bottom-zone fast path (the code strip lives in the lower third of the
document; the full image is OCR'd only when the zone holds no valid
MRZ): the full-image row shows the ~90 ms cost of skipping that path.
The end-to-end rows run the full in-memory ID-read flow — face
detection, OCR + MRZ read with the zone fast path, and a 1:1
verification — on both the TD1 specimen and the TD3 passport, and are
the numbers to hold against a "sub-second ID read" bar: warm p95 is
~209 ms (TD1) and ~179 ms (TD3) on this host. OCR escalation to
PP-OCRv6 medium (when a read comes back weak) adds its latency only on
weak reads; the medium row above is that tier's standalone timing.
Barcode, consistency, and liveness are model-free; the latter two are
sub-millisecond pure functions. `StructuredOCRReader` (external LLM
endpoint) and the HTTP/PDF request path are intentionally not timed
by this library benchmark. At API startup each OCR reader in the pool
is warmed over synthetic shapes to absorb first-inference graph
compilation, and MRZ-only jobs use the bottom-zone fast path instead
of the full OCR pass.

For the NYS crop row, init includes the first lazy DocAligner load and
the median includes the classical pass plus the fallback. The Docker
image ships no weights; Compose's `models` service pre-populates the
writable models volume with DocAligner. A missing cache returns `503`
unless `BLITZID_API_CROP_ALLOW_DOWNLOADS=1` is set to fetch it into the
writable volume on request.

The benchmark reports the CPU model automatically, so results files in
`results/` carry the same context. Re-run locally with
`uv run python scripts/benchmark.py --markdown`. Numbers vary by machine: treat
them as ballpark figures, not guarantees. The detector and recognizer
run in OpenCV's CPU DNN engine; the HTTP API pins OpenCV to 4 threads
(`BLITZID_API_CV_THREADS`, default 4, clamped to CPU count) so small kernels do not
oversubscribe large hosts — library callers can call
`cv2.setNumThreads(4)` themselves for similar gains. In-house
onnxruntime sessions cap intra-op threads (16, or 4 for the tiny
MiniFASNet and DocAligner models), use sequential execution with all
graph optimizations, and disable intra-op spin-waiting
(`session.intra_op.allow_spinning=0`). RapidOCR's ONNX Runtime sessions cap intra-op threads at
`min(16, CPUs)` with one inter-op thread; the OpenVINO backend caps
`INFERENCE_NUM_THREADS` at the same value. The API returns model
inference, not certified ground truth — validate against your own
acceptance criteria.

## Demo

A CLI demo script is included at [`scripts/face_detector_demo.py`](scripts/face_detector_demo.py):

```bash
# Balanced preset on a single image
python scripts/face_detector_demo.py --preset balanced --run all \
    --image images/bub_der_personalausweis_kopie.jpg
```

An OCR demo is available at [`scripts/ocr_demo.py`](scripts/ocr_demo.py):

```bash
python scripts/ocr_demo.py --image images/bub_der_personalausweis_kopie.jpg
```

## Development

```bash
# Install dev dependencies
uv sync --extra dev

# Run tests
uv run pytest tests/ -v

# Lint & type-check (mirrors CI)
uv run ruff check src/ tests/ scripts/
uv run ruff format --check src/ tests/ scripts/
uv run mypy src/ scripts/
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for full guidelines and
[CHANGELOG.md](CHANGELOG.md) for release history.

## Credits

- [OpenCV Zoo](https://github.com/opencv/opencv_zoo) for the YuNet
  detector (MIT) and SFace recognizer (Apache 2.0)
- [OpenCV](https://opencv.org/) for the CPU DNN backend
- [RapidOCR](https://github.com/RapidAI/RapidOCR) for the PP-OCR text
  recognition pipeline
- [FastFace](https://huggingface.co/iFurySt/fastface) for the attribute model
  and [MiniFASNet](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
  for passive anti-spoofing
- [ONNX Runtime](https://onnxruntime.ai) for CPU inference
- [ICAO Doc 9303](https://www.icao.int/) for the machine-readable
  travel document specifications behind the MRZ parser

## License

blitzid's code is [MIT](LICENSE), copyright © 2025-2026 Teneq Consulting
LLC. Model weights are not part of the
repository or Docker image; they are downloaded at runtime or populated
into a separate models volume and keep their upstream licenses (YuNet
MIT, SFace Apache-2.0, FastFace Apache-2.0, MiniFASNet, DocAligner,
and PP-OCR Apache-2.0); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for attribution and license texts.
