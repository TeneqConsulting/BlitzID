# Composing verification flows with the BlitzID API

Blocks, not a pipeline: every endpoint stands alone, and each product
picks only what its signup needs. Every route lives under `/v1`. Two
kinds of input go in and facts come out: photos of a person's face and
photos of their documents.

This guide lists the blocks, then recipes of increasing size, and it
is for the two people who need it: developers wiring a flow into a
product, and the admin running the service. Every recipe below uses
`BLITZID_API_BASE` and `BLITZID_API_KEY` from the hosted quickstart. For a
local stack, set them first: the self-hosted Compose stack listens on
`http://localhost:8000` and needs no key by default, while the development
Compose stack listens on `http://localhost:17800` and requires a key from the
local dashboard on `http://localhost:8001` (`BLITZID_API_AUTH_REQUIRED=1`).

## What the service does, and what stays yours

The service quality-checks document photos, reads the printed text and
the machine-readable code strip, validates the strip's check digits,
decodes the PDF417 barcode on US and Canadian driver's-license backs,
compares a selfie to a document portrait, estimates age group and
sex per face, cross-checks the copies inside one document, and
computes advisory classical tamper signals (copy-move, ELA, JPEG grid,
file metadata).

It checks challenge-response liveness (one random action across three
frames) and passive anti-spoofing. Certified presentation-attack
detection, certified forgery verdicts and tamper forensics on card
artwork beyond the advisory signals, cross-document joins, and
eligibility policy stay yours. The data for the supported blocks comes
back; the policy does not.

## Hosted quickstart

Create an API key in the [dashboard](https://blitzid.io/dashboard). With
`curl` and `jq` installed, run this example using the public passport specimen.
Keep your real key out of shared logs and examples.

```bash
export BLITZID_API_BASE="${BLITZID_API_BASE:-https://api.blitzid.io}"
export BLITZID_API_KEY="REPLACE_WITH_YOUR_KEY"

curl -fsS -o td3_passport_specimen.jpg \
  https://raw.githubusercontent.com/TeneqConsulting/BlitzID/HEAD/images/td3_passport_specimen.jpg

curl -fsS -X POST "$BLITZID_API_BASE/v1/analyze" \
  -H "Authorization: Bearer $BLITZID_API_KEY" \
  -F "image=@td3_passport_specimen.jpg" \
  -F "types=mrz" \
  -o submitted.json

STATUS_PATH="$(jq -er .status_path submitted.json)" || exit 1
POLL_SECONDS="$(jq -er '.poll_after_ms / 1000' submitted.json)" || exit 1
case "$STATUS_PATH" in
  /v1/jobs/*) ;;
  *) echo "Unexpected job status path" >&2; exit 1 ;;
esac

while :; do
  curl -fsS -o result.json -H "Authorization: Bearer $BLITZID_API_KEY" \
    "$BLITZID_API_BASE$STATUS_PATH" || exit 1
  case "$(jq -r .status result.json)" in
    done|failed) break ;;
    queued|running) sleep "$POLL_SECONDS" ;;
    *) echo "Unexpected job status" >&2; exit 1 ;;
  esac
done

jq . result.json
```

`POST /v1/analyze` returns `202` with `status_path` (relative to the API
origin), an absolute `Location` header for the same status URL, and
`poll_after_ms`; wait at least `poll_after_ms` between polls. Polling
consumes no quota or per-minute rate budget and is not recorded as usage.
Finished
results stay readable for a 60-second grace window after the first read, so
retries are idempotent; after the window later reads return `410 result_expired`.
Check each section's `status` even if the job is `done`.

## For self-hosted admins

### Run the stack

Local installs need the `api` extra (`pip install blitzid[api]`); the
Docker image already includes it.

```bash
# Standard self-hosted stack: API, Redis, models, and log cleanup. The
# weight-free API image has no host mounts; the one-shot models service
# populates the named blitzid_models volume before api starts, and api
# mounts it read-write so BLITZID_API_CROP_ALLOW_DOWNLOADS=1 can fetch
# missing crop weights.
docker compose up -d

# API + Redis only: populate the models volume first, then skip the logs
# cleanup service.
docker compose run --rm models
docker compose up -d --no-deps api redis
curl http://localhost:8000/v1/health

# local iteration: full hosted dev stack (do not combine with
# docker-compose.yml), hot code, --reload on edits under ./src
# Website: http://localhost:8001
# API docs: http://localhost:17800/docs
docker compose -f docker-compose.dev.yml up --build
curl http://localhost:17800/v1/health
```

The development Compose file runs the full hosted application: website,
PostgreSQL migrations and auth storage, Redis, models, and the API. It uses
PostgreSQL for the website instead of the direct-Uvicorn SQLite default and
sets `BLITZID_API_AUTH_REQUIRED=1`, so local key and quota behavior matches
production. The website is on port 8001 and the API on port 17800.

To exercise paid billing in the development stack against a Stripe sandbox,
add the sandbox keys and price IDs to `.env`, fetch the listener's webhook
signing secret once with
`docker compose -f docker-compose.dev.yml --profile stripe run --rm --no-deps -T stripe listen --print-secret`,
set it as `STRIPE_WEBHOOK_SECRET`, and start with `--profile stripe`; see
[`../web/README.md`](../web/README.md) for the listener details and portal
setup.

The API image ships code and dependencies only, never model weights: a
Compose one-shot `models` service downloads them into the
`blitzid_models` volume (existing verified weights are skipped), and the
container runs as a non-root user against a RAM-only Redis. The
open-source API ships with API-key authentication disabled; put it behind
your own auth proxy or a trusted network boundary. No API key is needed and
this stack has no key management or quota enforcement: requests are not
metered, and only the queue and worker limits apply. API keys and monthly plan
quotas exist only in the hosted dashboard stack, where users create keys from
the dashboard. Hosted deployments enable
`BLITZID_API_AUTH_REQUIRED=1` with the Postgres key store, then require
`Authorization: Bearer <key>` on every `/v1` route except `/v1/health`; the
built-in FastAPI docs routes (`/docs`, `/redoc`, `/openapi.json`) stay public.
Jobs bind
to the authenticated key's organization: another organization's key gets
`404` for a job it does not own and never claims its result. Jobs queued
before auth was enabled carry no owner and fail closed (`404`), so drain
them before rollout: stop submissions, wait until the `jobs` counts in
`GET /v1/health` reach zero, then wait out twice
`BLITZID_API_JOB_TTL_SECONDS` so stale results expire. In Coolify,
use `docker-compose.coolify.yml`, which includes `migrate`, `postgres`, and
the web key store and enforces API keys. See [`../web/README.md`](../web/README.md)
for the Coolify settings and the required release tag.

### Configure it

| Variable | Required | Purpose |
|---|---|---|
| `BLITZID_LLM_BASE_URL` | for `structured` and `consistency` | your OpenAI-compatible chat endpoint |
| `BLITZID_LLM_API_KEY` | for `structured` and `consistency` | its key |
| `BLITZID_LLM_MODEL` | for `structured` and `consistency` | the model name it serves |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` | no | trace the LLM calls (spans carry OCR text, so point this somewhere you trust) |
| `BLITZID_API_MAX_UPLOAD_MB` | no (20) | upload cap per file |
| `BLITZID_API_JOB_TTL_SECONDS` | no (900) | how long results live |
| `BLITZID_API_MAX_QUEUED_JOBS` | no (50) | queue depth before `503` |
| `BLITZID_API_MAX_QUEUED_PER_ORG` | no (0) | per-organization queued-job cap (`0` disables; hosted stack uses 25) |
| `BLITZID_API_MAX_STORED_RESULTS` | no (200) | cap on unclaimed stored results (`0` disables) |
| `BLITZID_API_MAX_CONCURRENT_JOBS` | no (2) | worker threads, sized for an 8 vCPU host by default |
| `BLITZID_API_LLM_CONCURRENCY` | no (2) | simultaneous structured/consistency LLM extractions per process |
| `BLITZID_API_OCR_CONCURRENCY` | no (2) | independent OCR readers per process (bounded by workers) |
| `BLITZID_API_MAX_INGEST_CONCURRENCY` | no (2) | simultaneous multipart parses/decodes/crops per process |
| `BLITZID_API_BODY_TIMEOUT_SECONDS` | no (30) | max seconds to read one upload body before `408` |
| `BLITZID_API_CV_THREADS` | no (4) | OpenCV/branch/OCR thread budget pinned for the API process |
| `BLITZID_API_CORS_ORIGINS` | no (empty) | comma-separated browser origins allowed to call the API directly (`*` allows any; default ports normalized) |
| `BLITZID_API_JOB_TIMEOUT_SECONDS` | no (300) | wall-clock job budget (checked between sections/pages) |
| `BLITZID_API_JOB_LEASE_SECONDS` | no (120) | crash-recovery lease |
| `BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE` | no (1200) | shared per-minute cap on cache-miss API-key lookups |
| `BLITZID_API_CROP_ALLOW_DOWNLOADS` | no (0) | allow `/v1/crop` to fetch the DocAligner fallback into the writable models volume at request time; off by default because Compose's `models` service pre-populates it, and a missing volume returns `503` |
| `BLITZID_API_HEALTH_REQUIRE_ENGINES` | no (empty) | comma-separated capability flags (`face`, `verify`, `attributes`, `antispoof`, `ocr`, `mrz`, `barcode`, `structured`, `consistency`, `forensics`, `crop`) that must be available for `/v1/health` to return `200`; empty keeps missing engines at `200`, while the Coolify stack gates on the core engines |
| `BLITZID_MODELS_DIR` | no (platformdirs user cache, e.g. `~/.cache/blitzid/models` on Linux) | where model weights live; Docker Compose mounts the models volume there and sets `/models` |
| `BLITZID_OCR_ENGINE` | no (`auto`) | `auto` uses OpenVINO (core dependency); `onnxruntime` or `openvino` force a backend |
| `BLITZID_OCR_MODEL_TYPE` | no (`small`) | PP-OCRv6 model size: `small` (fast) or `medium` (slower, slightly more accurate; pre-fetch with the `models` service) |
| `BLITZID_OCR_FALLBACK_MODEL_TYPE` | no (`medium`) | model size used when a read is too weak: `medium`, `small`, or `none` to disable; pre-fetch with the `models` service |
| `BLITZID_OCR_USE_ANGLE_CLASSIFIER` | no (`1` direct, `0` in Compose stacks) | 180-degree text-angle classifier; set `0` for upright inputs (measured ~8-10% faster full-page OCR) |
| `BLITZID_OCR_DET_LIMIT_SIDE_LEN` | no (`736`) | text-detector input side limit in pixels; `960` with `max` is a large-photo CPU speed lever |
| `BLITZID_OCR_DET_LIMIT_TYPE` | no (`min`) | detector side-limit mode: `min` or `max`; `max` caps the long side for large photos (opt-in per PaddleOCR benchmarks; defaults unchanged) |
| `BLITZID_OCR_PRECISION` | no (`f32`) | inference precision: `f32` or `bf16` |

The API returns model inference, not certified ground truth. Validate
outputs against your own acceptance thresholds; the caller decides how
to use them.

The LLM endpoint sees the OCR text of every structured call. That is
names, birth dates, and document numbers, so choose an endpoint you
would trust with that.

### Check it is healthy

`GET /v1/health` returns `200` with capability flags in `models` for each
analysis type (`face`, `attributes`, `antispoof`, `ocr`, `mrz`, `barcode`,
`structured`, `consistency`, `forensics`) plus `verify` and `crop`. A `false`
flag means that analysis returns `400` with code `engine_unavailable` and the
missing piece named. `forensics` needs no model. `503` means the service is
unhealthy and cannot accept work: the job store is unreachable, the hosted
auth backend is not ready, or a capability listed in
`BLITZID_API_HEALTH_REQUIRE_ENGINES` is unavailable.

On the hosted API the flags, job counts, and build revision are
visible only with a valid API key (quota- and rate-free); anonymous
callers — load balancers — get `status` and `version` alone, with the
status code still carrying the verdict. Self-hosted deployments see the
full body.

## The blocks

| Block | Call | Gives you |
|---|---|---|
| Document quality gate | `POST /v1/crop` | `pass`/`warn`/`reject` verdict, per-check detail, and a corrected document crop |
| Data extraction | `POST /v1/analyze -F types=ocr,mrz,barcode,structured` | printed fields, code-strip fields (check digits validated), the PDF417/AAMVA record from a license back, typed records |
| Age signal | `POST /v1/analyze -F types=attributes` | age band and sex per face |
| Spoof signal | `POST /v1/analyze -F types=antispoof` | per-face scores: live, printed photo, screen photo |
| Document self-check | `POST /v1/analyze -F types=consistency` | printed text vs code strip vs portrait, per-field verdicts |
| Tamper signals | `POST /v1/analyze -F types=forensics` | advisory copy-move, ELA, JPEG-grid scores and suspect regions, plus editing-software metadata hints |
| Live selfie | `POST /v1/liveness/challenge` + `POST /v1/liveness/session` | one random action (`turn_head`, `smile`, `move_closer`) verified between the first and last of three frames |
| Face match | `POST /v1/verify` | similarity, verdict, and both compared crops as evidence |
| Health | `GET /v1/health` | which engines are loaded |

Every analysis block is in the core install; only the HTTP API server
is an extra (`pip install blitzid[api]`).

## Recipes

**+18 age gate (one call).** A social site or content platform that
only needs to keep minors out:

```bash
curl -H "Authorization: Bearer $BLITZID_API_KEY" \
  -F image=@id.jpg -F types=structured "$BLITZID_API_BASE/v1/analyze"
```

Read `date_of_birth` from the `structured` record (or `age` from
`types=attributes` when only a face is available) and apply your
policy, e.g. today minus birth date at least 18 years. No selfie, no
liveness, no MRZ needed. If the age comes from a face rather than a
document, run the liveness block first.

**Live selfie signup.** A product that accepts people but must see
them live: run the liveness block as the gate, then `types=antispoof`
as a second opinion (a low `live_score` means someone pointed a
camera at a photo or display). Add `types=attributes`
for an age band and `POST /v1/verify` when a previous photo exists.

**Full document onboarding.** Marketplace, mobility, finance: the
document-by-document path in the next section.

## Recipe: a full document onboarding

### 1. Capture the selfie first

It anchors the person, and the final match needs it. When the product
must see a live person, run the liveness block here: issue a
challenge, show its action in the live camera preview, and record
three frames while the user performs it. Liveness beyond that is your
app's job: refuse gallery uploads and capture from a live preview.

### 2. Capture the identity document

One document, both sides where the card has a back:

- **Passport**: one photo, the data page. The code strip is at the
  bottom of the same page.
- **ID card**: front and back. The back carries the code strip.
- **Driver license**: front and back. The back carries the PDF417
  barcode with the AAMVA record (a machine copy of the printed data,
  validated by the `barcode` analysis).

Capture paths depend on what the user must prove. "Selfie, then ID
front and back" is the base. "Selfie, then passport" is the same flow
with one capture. If the license is a separate card from the ID, or
your use case involves a vehicle (car sharing, delivery, ride-hailing),
keep going document by document the same way: registration, insurance
certificate, a photo of the plate on the vehicle.

Capture rules to put in your camera UI: the whole card in frame, glare
off the holograms, a flat dark surface, no fingers over the edges.

### 3. Check each document photo before you trust it

```bash
curl -H "Authorization: Bearer $BLITZID_API_KEY" \
  -F image=@id-front.jpg -F side=front "$BLITZID_API_BASE/v1/crop"
```

The response carries `verdict` (`pass`, `warn`, `reject`) plus typed
`checks` (each with `status`, measured `value`, pass `threshold` where
applicable, and a `reason` on `warn`/`fail`), `crop`:
`{base64, width, height, mime}` for the perspective-corrected JPEG, with
dimensions matching the encoded crop, and `processing_time_ms`. Analyze the
crop rather than the raw photo. `verdict` is `reject` when any check fails and
`warn` when any check warns, so read the failing `checks[].reason` (such as
`document_found`, `brightness`, `sharpness`, or `resolution`) and tailor the
retake message to it. Pass `include_crop=false` to skip the base64 crop.

A user whose document photo just failed is mid-signup and ready to blame
their phone. Lead with the fix named by the failing check: "Retake the photo:
the whole card must be in frame" for a `document_found` failure, or "Take the
photo in brighter light" for a `brightness` failure.

### 4. Read everything at once

```bash
curl -H "Authorization: Bearer $BLITZID_API_KEY" \
    -F image=@id-front-crop.jpg \
    -F types=face,ocr,mrz,structured,consistency \
    "$BLITZID_API_BASE/v1/analyze"
# {"job_id": "<uuid>", "status_path": "/v1/jobs/<uuid>", "expires_in": 900,
#  "poll_after_ms": 250}
```

Pick types per document:

| Document | Types |
|---|---|
| Passport data page | `face,ocr,mrz,structured,consistency` |
| ID card (back photographed) | `face,ocr,mrz,structured,consistency` |
| ID card (front only) | `face,ocr,structured` (no code strip to read) |
| Driver license (back photographed) | `face,ocr,barcode,structured,consistency` (no MRZ; consistency cross-checks the barcode against the printed side) |
| Driver license (front only) | `face,ocr,structured,attributes` (no barcode or MRZ on the front) |
| Vehicle registration / insurance | `ocr,structured` |
| Plate photo | `structured` |

`consistency` compares printed fields against the MRZ, the PDF417/AAMVA
barcode, or both when present; a barcode-only license back reports
`barcode_comparisons` rows rather than failing the section. Analyses run
as jobs so a slow LLM call never blocks your request thread. Poll `GET /v1/jobs/{job_id}` until
`status` is `done`. Results stay readable for a 60-second grace window
after the first read (retries are idempotent), then expire and return
`410 result_expired`; results also expire after
`BLITZID_API_JOB_TTL_SECONDS`. One job's sections share detection, OCR,
and the LLM, so asking for every section costs about one of each.
Sections carry `status: "ok"` or `status: "error"` with a structured
`error: {code, message}` and include `processing_time_ms` when measured; a job
whose requested sections all failed reports `status: "failed"` with the section
errors kept. PDF jobs return `pages`; if a page fails, `failed_page` gives its
1-based page number and the completed pages remain in `pages`.

The `structured` section returns typed fields keyed by name, with
`confidence: null` when unrated and `empty: true` when no OCR text was
available; opt in to `raw_text` with `-F include_raw_text=true`. Its
prompts cover
identity documents, code strips, and plates; other layouts (vehicle
papers, insurance certificates) come out as generic field lists, so
expect to map those names once. `forensics` is optional and advisory;
add it when you want cheap tamper hints and suspect regions alongside
the other sections.

### 5. Cross-check within each document

The `consistency` section returns up to three row blocks, plus a
`consistent` flag:

- `comparisons`: one row per field shared by the printed text and the
  code strip (`document_number`, `date_of_birth`, `date_of_expiry`,
  `surname`, `given_names`, `sex`), with `code_value`, `printed_value`, and
  `printed_confidence`. Empty when there is no MRZ or every row would be
  unavailable.
- `photo_comparisons`: `age` (birth date's exact age against the
  portrait's age band) and `sex` (M/F/X against the normalized predicted sex),
  with `document_value`, `photo_value`, and `photo_confidence`. Empty when no
  photo attributes are available.
- `barcode_comparisons`: PDF417/AAMVA fields compared with the printed
  visual zone, e.g. `date_of_birth`, `date_of_expiry`, `surname`,
  `license_number`, with `barcode_value`, `printed_value`,
  `printed_confidence`, and an optional `code_value` for the matching MRZ
  field. The code value does not affect the barcode verdict. Empty when
  the document has no barcode.

Every row keeps both values and the relevant confidence. A barcode-only
license back without an MRZ still returns its barcode rows rather than
failing the section; `document_consistent`, `photo_consistent`, and
`summary` expose the evidence split. The excerpt below shows one barcode
row; the other comparison rows are omitted.

```json
{
  "consistency": {
    "barcode_comparisons": [
      {
        "field": "license_number",
        "verdict": "match",
        "barcode_value": "D12345678",
        "printed_value": "D12345678",
        "printed_confidence": 0.93
      }
    ],
    "consistent": true,
    "document_consistent": true,
    "photo_consistent": true,
    "summary": {"matched": 5, "partial": 0, "mismatched": 0, "unavailable": 3}
  }
}
```

`verdict` is `match`, `partial`, `mismatch`, or `unavailable`. Names
compare word by word and ignore order, so an extra surname word comes
back `partial`. The age row allows one band of slack because the model
is coarse and portraits age at issue time. An `X` sex marker comes
back `partial`: a binary model cannot confirm it. No other face attribute
is cross-checked; documents do not carry them.

Treat the MRZ or PDF417 record as the trustworthy copy. It is
machine-written (and check-digit/AAMVA validated), while everything
else has been through the camera and a model. The `barcode` section
returns the parsed AAMVA record, for example:

```json
{
  "barcode": {
    "record": {
      "issuer_id": "636014",
      "aamva_version": "08",
      "family_name": "PUBLIC",
      "given_name": "JOHN",
      "birth_date": "1989-01-24",
      "issue_date": "2013-06-04",
      "expiry_date": "2035-01-31",
      "sex": "M",
      "license_number": "D12345678",
      "height": {"value": 69, "unit": "in"}
    }
  }
}
```

`middle_name` is `null` when absent. `height` is
`{"value": 69, "unit": "in"}`. Dates in MRZ, barcode, structured, and
consistency output are all ISO 8601. MRZ `warning`, when present, is
`{"code": "mrz_composite_mismatch", "advisory": true, "message": ...}`;
`optional_data1`/`optional_data2` omit `<` fillers and extended-number
overflow/check prefixes.

Face detection and antispoof are separate sections, not fields inside
`face`: `face.faces[]` carries `index`, `bbox`, `confidence`,
`landmarks`, and `crop_base64`; `antispoof.faces[]` carries `index`,
`bbox`, `confidence`, and `live_score`. `POST /v1/verify` is a separate
endpoint for 1:1 matching, not an `analyze` type.

### 6. Match the selfie to the document portrait

```bash
curl -H "Authorization: Bearer $BLITZID_API_KEY" \
    -F image1=@id-front-crop.jpg -F image2=@selfie.jpg \
    -F face1_bbox=49,94,85,114 "$BLITZID_API_BASE/v1/verify"
```

Pin the portrait with `face1_bbox` from the `face` section. ID cards
and some licenses carry a faint second portrait (the ghost image), and
an unpinned comparison may pick it. Match against the identity
document's portrait first; a second document's portrait is a useful
second opinion.

The response is the verdict plus the evidence: `faces.image1` and
`faces.image2` with their `bbox`, `confidence`, a `crop_base64` thumbnail, and
`alternatives` listing the candidates not picked, plus `processing_time_ms`;
pass `include_crops=false` to omit the crops. Keep both crops with
the application. When a user disputes a decision, those two thumbnails
are what actually happened.

### 7. Join multiple documents yourself

The service reads one document per job. When the flow collects a set
(ID, license, vehicle papers, plate), the joins live in your backend
today, and they are where multi-document fraud actually hides: the
name must be the same person across documents, the plate photo must
match the plate on the registration, dates must agree. All those
values come back normalized enough to compare directly.

## When things work

| Status | What happened | What to do next |
|---|---|---|
| `202` from `/v1/analyze` | The job is queued | Poll `GET /v1/jobs/{id}`; keep the id |
| `200` from `/v1/crop`, `verdict: pass` | Card found, sharp, bright | Keep the crop; analyze the crop |
| `200` from `/v1/crop`, `verdict: warn` | Usable, one weak check | Continue and lower your confidence in the data |
| Job `status: done` | One section per requested type | Store the body; retries replay it for 60 s, then return `410 result_expired` |
| `consistent: true` | At least one document-copy comparison is usable, no row outright mismatches | Review unavailable rows, then continue to the selfie match |
| Unhandled `500` | Internal error (`code: "internal_error"`, message names the exception type only) | Retry; report with request details if persistent |
| `200` from `/v1/verify`, `verified: true` | Same person at your threshold | Accept; keep both crops as evidence |
| `similarity` near your accept/reject edges | Borderline pair | Human review with both crops on screen |
| `200` from `/v1/liveness/session` | `live` plus the action-specific `check` (`metric`, `value`, `threshold`, `passed`), `reason`, `signed_nose_shift`, per-frame `frames` evidence, and `processing_time_ms`; frames and geometry are validated before the challenge is consumed | Retry a failed frame without losing the challenge |

## When things fail

| Status or signal | What happened | What to do | What to show the user |
|---|---|---|---|
| `422` | Bad request: unknown type, malformed `face*_bbox`, threshold out of range, or no face where one is needed | Fix the request, or ask for a retake | The retake rule in the first words |
| `400` | Undecodable bytes (`invalid_upload`), or that engine is missing (`engine_unavailable`) | Check the file; check `/v1/health` | "We could not read that photo, please try again" |
| `413` | Over `BLITZID_API_MAX_UPLOAD_MB` (`payload_too_large`) | Downscale before upload | "That photo is too large" |
| `415` | PDF upload (`unsupported_media_type`) | Ask for a photo | "Take a photo instead of a file" |
| `410` / `404` | Result expired after the read grace window (`result_expired`), or unknown id | Store results during the grace window; check `expires_at` | (internal) |
| `410 challenge_expired` | Liveness challenge unknown, expired, or replayed | Request a fresh challenge | "Let's try that motion again" |
| `429 rate_limited` + `Retry-After` | Per-minute rate limit on metered requests; job polls are exempt | Retry after `Retry-After` | "One moment, please try again" |
| `429 auth_rate_limited` | Too many invalid credentials | Check the key and honor `Retry-After` | "One moment, please try again" |
| `429 quota_exceeded` | Monthly plan quota used | Wait for the budget reset or raise the plan limit; do not hot-loop | "Your monthly limit is reached" |
| `503` | Queue, store, model, or enforcement backend unavailable (`queue_full`, `store_unavailable`, `model_error`, `auth_unavailable`) | Retry with backoff and honor `Retry-After` when present | "One moment, please try again" |
| `503 crop_unavailable` on `/v1/crop` | DocAligner fallback weights are missing from the models volume and request-time downloads are disabled | Populate the volume via the Compose `models` service (or prefetch into the models dir) or set `BLITZID_API_CROP_ALLOW_DOWNLOADS=1` to fetch them into the writable volume | "A quick retry — our service is not ready" |
| Document row `mismatch` | A misread character or an altered card | Retake, or human review with both values | "Let's double-check this document together" |
| Photo row `mismatch` | The photo does not look like the document's person, or the model is wrong about a tricky portrait (artwork, heavy filters) | Human review. Never auto-reject on this alone | "Please take a fresh selfie in good light" |
| Any row `partial` | Near-match: multi-part names, age inside the slack, an `X` sex marker | Your call; usually continue | (nothing) |

## Deciding with thresholds

`verified` is `similarity >= threshold`. The service default is `0.363`;
treat it as a starting point. Set three bands from your own traffic:
accept above some score, reject below some score, and send the middle
to a human. Two data points to calibrate against: the same photo twice
scores close to `1.0`, two different people scored about `0.21`. Where
real selfie-versus-document pairs land depends on your users' phones.

You can pass `threshold` per request to trial a policy without
redeploying. Return `similarity`, not just `verified`, to your support
team: a user arguing "that is me in both photos" needs the score and
the two crops, not a boolean.

## What is not covered yet

Read this before you promise a flow:

- **Barcode vs MRZ or portrait.** The `consistency` section compares the
  PDF417/AAMVA record against printed fields. It does not score barcode
  agreement with the MRZ or the portrait.
- **Replay, edited frames, and generated faces.** The liveness block checks
  geometric motion only: digitally resizing a still portrait can satisfy
  `move_closer`, and independently selected faces are not identity-matched
  across frames. Require live camera capture in the client and do not treat
  this endpoint alone as spoof resistance. The `antispoof` block is an
  advisory second signal. Video replay and real-time deepfakes need
  certified presentation-attack detection (ISO 30107-3 SDKs such as
  iProov or FaceTec).
- **Forgery and tamper verdicts.** The `forensics` section is advisory
  only: copy-move, ELA, JPEG-grid, and editing-software metadata hints
  are classical signals, not proof of forgery. They degrade after
  resizing/recompression, repeated document artwork can trigger copy-move
  false positives, and physical counterfeits are outside what a single
  photo can prove. Do not use `flagged` as an automatic rejection gate.
- **Cross-document matching.** Step 7 is yours today.
- **Eligibility policy.** Age minimums, validity windows, expiry
  cutoffs: compute them from the dates returned. The service reports;
  it does not judge.
- **Document kinds beyond IDs, code strips, and plates.** The
  structured reader extracts fields from any document text, but its
  prompts are tuned for those three. Expect generic field names
  elsewhere.
- **NFC chip (ePassport).** Needs native mobile code. The photo of the
  data page is what you get.

## Data and privacy

Jobs are raw image bytes in a Redis with persistence disabled, results
are TTL-bounded with a 60-second idempotent read grace window, and job
data stays in RAM. Multipart
uploads are parsed after auth into bounded in-memory buffers with hard
per-file and per-field caps — upload bytes are never written to
temporary files. Two further boundaries to choose deliberately: the
`structured` and `consistency` analyses send
OCR text to the endpoint named in `BLITZID_LLM_BASE_URL`, and tracing
exports spans (including that text) to Langfuse when the `LANGFUSE_*`
keys are set. Point both at infrastructure you trust with document
data. Face attributes (age band and sex) are model estimates: keep
them out of eligibility and risk decisions, and store them as display
metadata at most.
