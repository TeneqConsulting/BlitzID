"""Plain-Markdown guide for agents and LLMs: /llms.txt."""

from __future__ import annotations

from string import Template

_LLMS_TEMPLATE = Template(
    """# BlitzID

> BlitzID is an HTTP API for reading identity documents and faces from
> photos and PDFs. It returns structured JSON with faces, text, MRZ and
> barcode fields, LLM-extracted fields, quality checks, and liveness results.

Version: query `GET $api/v1/health` for the running API version.

## Links

- [API reference]($web/docs): Interactive OpenAPI documentation.
- [OpenAPI 3.1 schema]($web/openapi.json): Complete request and response schemas.
- [API base]($api/v1): Base path for all API endpoints in this deployment.
- [Dashboard]($web/dashboard): Create and manage hosted API keys.

## Endpoints

- `POST $api/v1/analyze` — start an asynchronous analysis job for a photo or PDF.
- `GET $api/v1/jobs/{job_id}` — get job status or the finished result.
- `POST $api/v1/crop` — crop and quality-check a document photo.
- `POST $api/v1/verify` — compare two faces.
- `POST $api/v1/liveness/challenge` — start a liveness check.
- `POST $api/v1/liveness/session` — verify three captured frames against the challenge.
- `GET $api/v1/health` — check service and engine readiness.

## Authentication

Hosted requests need an API key in the `Authorization` header:

```http
Authorization: Bearer <your API key>
```

`GET /v1/health` is public. Every other `/v1` route requires the key. A job is
visible only to keys from the organization that created it; another
organization's key receives `404`. Self-hosted installations accept requests
without a key unless a proxy enforces one.

Browser requests from another origin need CORS. The API allows only the origins
listed in `BLITZID_API_CORS_ORIGINS` (comma-separated, opt-in; `*` allows any
origin; requests without an `Origin` header are unaffected). Hosted deployments
allow the configured dashboard origin; self-hosted deployments must set the
variable to your app's origin.

## Inputs and limits

- `/v1/analyze` accepts one image or one PDF.
- Images: JPEG, PNG, WebP, BMP, or TIFF. Sides must be 10 to 10,000 pixels.
- PDFs: up to 10 pages, rendered at 200 DPI, 60 megapixels total. PDFs are
  accepted only by `/v1/analyze`; `/v1/crop`, `/v1/verify`, and liveness
  accept images only.
- Default upload limit: 20 MB per file (deployment-configurable). Exceeding it
  returns `413`.
- Multipart file fields are named per endpoint: `image`, `image1`/`image2`, or
  `frame1`/`frame2`/`frame3`.

## How analysis works

`POST /v1/analyze` is asynchronous:

1. Send the file and one or more `types` fields (repeat the field or use one
   comma-separated value, for example `types=ocr,mrz`).
2. Receive `202` with `job_id`, `status_path`, `expires_in`, `poll_after_ms`,
   and an absolute `Location` header pointing to the same status URL. Poll
   `GET <status_path>` with the same `Authorization` header, waiting at least
   `poll_after_ms` between polls.
3. While `status` is `queued` or `running`, poll again. Polls consume no
   quota or per-minute rate budget. When `status` is `done`, the response
   contains one named block per requested type, plus `input`,
   `processing_time_ms`, and `expires_at`. When `status` is `failed`,
   read `error.code` and `error.message`.
4. For an image upload, result blocks are top-level fields such as `mrz` or
   `face`. For a PDF, blocks are inside `pages`, one object per page with a
   `page` number. If a page fails, the job has `status: failed`, `failed_page`
   gives the 1-based failing page number, and the pages completed so far stay
   in `pages`.
5. Each block is independently either a result:
   `{"status":"ok", ...fields}` or a section error:
   `{"status":"error","error":{"code":"...","message":"..."}}`. A section
   error does not discard the other blocks in the same job. Sections include
   `processing_time_ms` when measured.
6. A finished result stays readable for 60 seconds after the first read.
   Retrying in that window returns the same result. After it expires, polling
   returns `410 result_expired`. Re-submit a new job to read it again.

Example request:

```http
POST <API_BASE>/v1/analyze
Authorization: Bearer <API_KEY>
Content-Type: multipart/form-data

image=<file bytes>
types=mrz
```

Example done image job (abridged):

```json
{
  "status": "done",
  "mrz": {
    "status": "ok",
    "record": {
      "mrz_type": "TD3",
      "document_code": "P<",
      "issuer": "UTO",
      "document_number": "L898902C3",
      "birth_date": "1974-08-12",
      "sex": "F",
      "expiry_date": "2012-04-15",
      "nationality": "UTO",
      "surname": "ERIKSSON",
      "given_names": "ANNA MARIA",
      "optional_data1": "ZE184226B",
      "optional_data2": "",
      "warning": null
    },
    "processing_time_ms": 12.4
  },
  "input": {"kind": "image", "types": ["mrz"], "page_count": null},
  "processing_time_ms": 412.5,
  "expires_at": "2026-01-01T00:15:00+00:00"
}
```

`POST /v1/analyze` optional fields:

- `include_crops` (boolean, default `true`): include base64 JPEG face crops
  in `face` results.
- `include_raw_text` (boolean, default `false`): include the OCR text given to
  the LLM in `structured.record.raw_text`.

## Analysis types

Pass any combination of these values in `types`:

### `face` — find faces

Returns `faces`, one object per face in detection order, each with `index`,
`bbox` (`[x, y, width, height]` in original pixels), `confidence` (0-1),
`landmarks` (five `[x, y]` points: right eye, left eye, nose tip, right mouth
corner, left mouth corner), and `crop_base64` when crops are included.
`index` matches the face in other sections.

### `attributes` — estimate age and sex per face

Returns `faces` with the same `index` and `bbox`, detector `confidence` (0-1),
`age` as a band such as `"20-29"`, `sex` as `"M"`, `"F"`, or `"X"`, plus
`age_confidence` and `gender_confidence` (0-1).

### `antispoof` — detect photo/screen spoofing

Returns `faces` with `index`, `bbox`, detector `confidence`, and `live_score`
from 0 (fake) to 1 (real person). `live_score` is the likelihood that the face
is a live person in front of the camera rather than a photo or screen.

### `ocr` — read printed text

Returns `lines` in reading order (top to bottom, left to right within a row),
each with `bbox` (`[x, y, width, height]`), `text`, and `confidence` (0-1).

### `mrz` — parse the machine-readable zone

Parses the `<<<` lines on a passport or ID card. Returns `record` with
`mrz_type` (`TD1` or `TD2` for ID cards and `TD3` for passports),
`document_code` (two-character document type code, such as `P<` for a
passport), `issuer` (three-letter issuing country or organization code),
`document_number`, `birth_date` and `expiry_date` (ISO `YYYY-MM-DD`), `sex`
(`"M"`, `"F"`, or `"X"`), `nationality` (three-letter code), `surname`,
`given_names`, `optional_data1`, `optional_data2`, and `warning`.
`document_number`, `surname`, and `given_names` have `<` padding removed or
shown as spaces. `optional_data1` and `optional_data2` are the cleaned optional
fields. `warning` is normally `null`; when all fields are valid but only the
final combined check digit failed, it is an advisory object with code
`mrz_composite_mismatch`. `sex` is also compared in `consistency`.

### `barcode` — parse a PDF417 driver's-license barcode

Parses the AAMVA PDF417 barcode on North American driver's licenses.
Returns `record` with `issuer_id` (six-digit issuing-agency code),
`aamva_version` (`"02"` through `"14"`), `jurisdiction_version`,
`family_name`, `given_name`, `middle_name` (nullable), `birth_date`,
`issue_date`, `expiry_date` (ISO `YYYY-MM-DD`), `sex` (`"M"`, `"F"`, or
`"X"`), `license_number`, and `height` (`{"value": 69, "unit": "in"}` or
`null`).

### `structured` — extract fields with an LLM

Runs OCR and asks a configured vision/chat LLM to return named fields.
Returns `record` with `document_type` (`"id"`, `"plate"`, `"mrz"`, `"unknown"`,
or `null`), `fields` as an object keyed by snake_case field name (for example
`date_of_birth`, `date_of_expiry`, `document_number`, `license_class`,
`surname`, `given_names`, `sex`, `address`), and `empty` (`true` when the
photo had no readable text). Each field is
`{"value": "...", "confidence": 0.9}` where `confidence` may be `null`.
Date-named fields are ISO `YYYY-MM-DD`. `raw_text` is included only when
`include_raw_text=true`.

### `consistency` — cross-check copies inside one document

Compares printed OCR fields with the MRZ (`comparisons`), portrait attributes
with document data (`photo_comparisons`), and the barcode with printed text
(`barcode_comparisons`, when a barcode exists). Each comparison has `field`,
`verdict` (`match`, `partial`, `mismatch`, or `unavailable`), and the compared
values with block-specific keys:

- `comparisons` rows use `code_value` (MRZ) and `printed_value` (OCR), plus
  `printed_confidence`.
- `photo_comparisons` rows (`age`, `sex`) use `document_value` and
  `photo_value`, plus `photo_confidence`.
- `barcode_comparisons` rows use `barcode_value` and `printed_value`, plus
  `printed_confidence`, and an optional `code_value` for the matching MRZ field
  when present.

`consistent` is the overall result: true only when document data was
cross-checked without a mismatch and no portrait comparison mismatched.
`document_consistent` and `photo_consistent` split those two conditions.
`summary` counts `matched`, `partial`, `mismatched`, and `unavailable` rows.
Empty arrays mean the corresponding block was unavailable or not applicable.

### `forensics` — advisory tamper clues

Classical, advisory signals only: never proof of forgery. Returns `width`,
`height`, `flagged`, and three signal objects: `copy_move` (`flagged`,
`inliers`, `matches`, `regions`), `ela` (`flagged`, `ratio`, `regions`), and
`jpeg_grid` (`flagged`, `z_score`, `regions`). `regions` are `[x, y, width,
height]` rectangles in original pixels. `metadata` is `null` when no source
file was inspected; otherwise it contains `format`, `software` (string or
null: the shortened EXIF software tag), `has_exif` (boolean), and
`editing_software` (boolean: true when the EXIF software tag names a known
image editor).

## Synchronous endpoints

### `POST /v1/crop` — crop and quality-check a document photo

Multipart fields: `image`; `side` (`front`, `back`, or `unknown`; default
`unknown`); `include_crop` (boolean, default `true`).

Returns `quad` (four `[x, y]` document corners in original pixels, or `null`),
`crop` (`{"width", "height", "mime": "image/jpeg", "base64"}` or `null`; the
returned JPEG has a longest side of at most 2400 px), `checks` keyed by
`document_found`, `aspect_ratio`, `resolution`, `sharpness`, `brightness`, and
`face_present`, `verdict` (`pass`, `warn`, or `reject`), and
`processing_time_ms`. Each check has `status` (`pass`, `warn`, `fail`, or
`n/a`), optional `value`, `threshold`, `found`, and `reason`. A `reject` means
at least one check failed; read the failing checks' `reason` to decide what to
ask the user to fix.

### `POST /v1/verify` — compare two faces

Multipart fields: `image1`, `image2`; optional `threshold` (number from -1 to
1; defaults to the model threshold); optional `face1_bbox` and `face2_bbox`
as `"x,y,w,h"` pixels to choose a face; optional `include_crops` (default
`true`).

Returns `verified` (boolean), `similarity` (0-1, rounded to 4 places),
`threshold`, `margin` (`similarity - threshold`, rounded to 4 places), `faces`
(`image1` and `image2`, each with `index`, `bbox`, `confidence`,
`crop_base64`, and `alternatives`), and `processing_time_ms`. Comparison is
symmetric. A photo with no usable face returns `422 no_face`.

### Liveness: `POST /v1/liveness/challenge` then `POST /v1/liveness/session`

1. `POST /v1/liveness/challenge` (no body) returns `challenge_id`, a random
   `action` (`turn_head`, `smile`, or `move_closer`), and `expires_in_seconds`.
2. Ask the person to perform `action` while capturing three frames, then send
   multipart `challenge_id`, `frame1`, `frame2`, and `frame3` to
   `POST /v1/liveness/session`.
3. The response has `live` (boolean), `action`, `check` (`metric`, `value`,
   `threshold`, `passed`), `reason` (null when live), `signed_nose_shift`,
   `frames` (`frame`, `bbox`, `confidence`), and `processing_time_ms`. The
   action is decided from the first and last frames; the middle frame is
   checked for a usable face and size only. Thresholds: `turn_head` needs
   `nose_shift >= 0.12` eye-gap units, `smile` needs `mouth_ratio_change >= 0.15`,
   and `move_closer` needs `size_ratio >= 1.25`.
4. A challenge is one-use. An unknown, expired, or already-used id returns
   `410 challenge_expired`. Upload errors and `422 no_face` happen before the
   challenge is consumed.

### `GET /v1/health` — service readiness

Public. Returns `status` (`ok` or `degraded`), `version`, and, when detailed
access is allowed, `models` (readiness per capability), `redis`, `jobs`
(`queued`, `running`, `results_pending_claim`), `auth`, and `revision`.
`503` means the service is not ready. Hosted anonymous callers receive only
`status` and `version`.

## Errors

All failed requests use:

```json
{
  "error": {
    "code": "stable_code",
    "message": "What happened and what to do next",
    "details": {"field": "context when available"}
  }
}
```

`details` is optional. Main statuses and retry behavior:

- `400 invalid_upload` — the file could not be read; fix the file.
- `400 engine_unavailable` — a requested engine is not ready (for example
  missing model weights or configuration; the message names the missing
  components); check `GET /v1/health` and fix the deployment before retrying.
- `401 invalid_api_key` — check the API key header.
- `403 plan_required` — the key has no active plan.
- `404 not_found` — wrong job id or a job owned by another organization.
- `408 request_timeout` — upload took too long; resend a smaller file.
- `410 result_expired` / `challenge_expired` — result or challenge window
  closed; submit a new job or challenge.
- `413 payload_too_large` — file exceeds the configured upload limit.
- `415 unsupported_media_type` — PDF sent to an image-only endpoint.
- `422 validation_error` — an invalid or missing request field; fix the request.
- `422 no_face` — no usable face in a photo or frame; capture a new photo.
- `429 rate_limited` / `auth_rate_limited` / `quota_exceeded` — slow down and
  wait for `Retry-After` when present; quota resets with the billing period.
- `503 queue_full`, `store_unavailable`, `model_error`, `auth_unavailable`, or
  `crop_unavailable` — temporarily unavailable; retry with backoff and
  `Retry-After` when present.

## Agent checklist

1. Pick only the analysis types needed; do not request irrelevant types.
2. Send `types` as repeated fields or a comma-separated value; at least one is
   required.
3. Use `poll_after_ms` from the `202` response. Do not hot-loop.
4. Check both the job `status` and each section's `status`; one failing
   section does not fail the job.
5. Treat `forensics` as a review hint, not a forged-document verdict. Combine
   it with `consistency` and `structured` fields.
6. Never log raw images, OCR text, names, document numbers, or face embeddings
   unless the user asks you to; they are personal data.
7. On `410`, submit a new job rather than rereading the old one. On `429` or
   `503`, retry with backoff. On input errors (`400`, `413`, `415`, `422`), fix
   the file or request before retrying.
"""
)


def build_llms_txt(*, web_url: str, api_url: str) -> str:
    """Render the agent guide with deployment URLs."""
    return _LLMS_TEMPLATE.substitute(
        web=web_url.rstrip("/"),
        api=api_url.rstrip("/"),
    )
