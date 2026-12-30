# API output review — 0.9.0 verification

Date: 2026-12-29  
Baseline: BlitzID API 0.9.0 and the generated `docs/openapi.json` contract.

## Status

This document replaces the earlier pre-0.9.0 audit. That audit described
response shapes and lifecycle behavior that have since shipped. Do not use its
old examples or implementation sequence as a migration plan.

The 0.9.0 output cleanup is a **breaking contract release**, not an additive
migration. Current behavior is defined by the API schemas,
`docs/integration.md`, `docs/openapi.json`, and the contract tests. The review
below records how the original findings map to the shipped contract; it is not
a new security audit.

## Verified contract decisions

### Submission and errors

- `POST /v1/analyze` returns a relative `status_path` and an absolute `Location`
  header. `expires_in` describes the submission lifetime; the redundant constant
  `status` field is gone.
- `ErrorResponse` is attached to declared error statuses. Handler failures use
  stable codes, and unexpected model failures map to `503 model_error` rather
  than leaking internal exception text through a 500 response.
- Validation failures occur before model execution or challenge consumption.

### Polling, ownership, and retention

- `GET /v1/jobs/{job_id}` is validated with `response_model=JobResponse`.
- Finished results remain readable for 60 seconds after the first read so
  retries are idempotent. That grace window is bounded by the remaining job
  TTL. Later reads return `410 result_expired`; unknown or expired jobs follow
  the documented 404 behavior.
- Unread results expire with the job TTL. `expires_at` reflects the actual
  remaining result lifetime.
- Job responses expose typed `input` metadata (`kind`, `types`, `page_count`).
  SaaS requests retain org-scoped ownership checks on both polling and
  cancellation.

### Section and page outcomes

- Sections use the shared `AnalysisSection` envelope with `status: "ok"` or
  `status: "error"`. Errors use `SectionError` with `code`, `message`, and
  optional `details`.
- A job whose requested sections all failed has `status: "failed"` while
  retaining the section errors. Unexpected per-section exceptions remain
  isolated from successful sections.
- Failed PDF pages return `pages.failed_page`. Other completed pages and
  sections remain available.

### Extraction and analysis shapes

| Area | Current 0.9.0 contract |
| --- | --- |
| MRZ | ISO 8601 dates, cleaned optional data, and advisory composite-only failures returned as a validated `MRZRecord` plus structured `MRZWarning` |
| Consistency | `code_value`, ISO-normalized MRZ comparisons, typed field enums, document-copy evidence, and explicit consistency summaries |
| Barcode | `issuer_id`, cleaned normalized fields, and a `height` object with `value` and `unit` |
| Face | Stable face `index`, `sex` labels (`M`, `F`, `X`), and optional crops through `include_crops` |
| Antispoof | One complementary `live_score`; the duplicate `spoof_score` is removed |
| Structured | `fields` keyed by field name, nullable confidence, explicit `empty`, and opt-in `raw_text` |
| Forensics | Advisory signals carry reasons and geometry; `metadata` is `null` when no encoded source was inspected |

### Verification, crop, and liveness

- `POST /v1/verify` returns both faces under `faces.image1` and `faces.image2`,
  alternative crops, a stable face `index`, request-wide timing, and
  `include_crops=false` support.
- `POST /v1/crop` returns typed per-check objects with measured values,
  thresholds, and reasons. Crop dimensions describe the encoded JPEG, and
  `include_crop=false` omits it.
- Liveness responses use typed challenges, checks, metrics, thresholds, and
  per-frame evidence. Invalid frames, missing faces, and geometry failures do
  not consume a challenge.

### Health and deployment metadata

- `/verify`, `/crop`, `/liveness/session`, and `/health` expose only their public
  contracts; internal detector backends and environment-specific paths are not
  part of those responses.
- Health reports `jobs: null` when Redis is unavailable, uses
  `results_pending_claim`, and types `auth` as `ready`, `unavailable`, or
  `disabled`. Anonymous responses omit unavailable optional fields.

## Compatibility policy for future changes

1. Treat field removal, renames, type changes, enum changes, and response-shape
   moves as breaking changes. Do not label them “value fixes” or non-breaking
   cleanup.
2. Prefer additive fields during a deprecation window. Otherwise version the
   API and document the migration before removing the old shape.
3. Keep `status_path` relative and `Location` absolute. Never reintroduce
   environment-specific URL construction into worker payloads.
4. Preserve the idempotent 60-second result-read window and actual remaining
   TTL in `expires_at`.
5. Preserve partial page and section results. A failed section must not discard
   unrelated successful output.
6. Keep schema examples, generated OpenAPI, integration documentation, and
   serialized contract tests in the same change.
7. Do not move metering to a second non-atomic completion path without a
   versioned payload and in-flight-job migration plan. Submission-time quota
   reservation remains atomic.

## Regression coverage

Run the contract and lifecycle suites before changing these responses:

```bash
uv run pytest tests/test_api_contract.py tests/test_api_store.py -q
uv run pytest tests/test_api_liveness.py tests/test_api_availability.py -q
uv run pytest tests/test_api_metering.py tests/test_api_auth.py -q
```

Contract review should include successful output, per-section failure,
partial-page failure, all-section failure, validation errors, expired results,
repeated reads within the grace window, and owner isolation. A happy-path
schema check alone does not cover those behaviors.

## Remaining work from the original audit

No items from the original pre-0.9.0 audit remain pending in this rebaseline.
Any new finding should cite the 0.9.0-or-later schema, a reproducible response,
and the affected client contract instead of reviving the superseded examples.
