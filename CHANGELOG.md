## [0.9.5] - 2027-01-01

### Changed

- The dashboard's key-created quickstart and the landing page code samples
  use the API URL configured for the website (`BLITZID_API_PUBLIC_URL`)
  instead of a hardcoded `https://api.blitzid.io`.
- The key-created page no longer labels its links "(opens in a new tab)".
- The dashboard's Daily activity chart is 10px taller.

## [0.9.4] - 2027-01-01

### Fixed

- The website's Stripe webhook test no longer depends on a fixed calendar
  date, which broke CI once that date passed.

## [0.9.3] - 2027-01-01

### Changed

- `GET /v1/jobs/{job_id}` no longer counts toward the per-minute rate limit.
  Job polling consumes no quota, usage, or rate budget; wait at least
  `poll_after_ms` between polls. Metered requests are rate limited as before.
- Documented the polling exemption in the README, integration guide, API
  reference, `llms.txt`, and the Terms of Service.

## [0.9.2] - 2026-12-30

### Changed

- Added `/llms.txt` (and `/llm.txt` alias): a plain-Markdown guide for agents
  covering endpoints, analysis types, inputs, integration flow, and errors.
- Rewrote the API reference in plain language: explained each endpoint and
  field by what it does, defined document and analysis terms, fixed response
  examples, and documented every public endpoint's result.
- Corrected error documentation (`422 validation_error` / `no_face`,
  `400 engine_unavailable`), field enumerations, consistency row keys, additive
  response fields, CORS notes, and integration recipe environment/auth
  guidance; aligned dev Compose's API public URL with the local dashboard.
- Grouped the internal API schemas, route handlers, and job store into
  `_schemas/`, `_handlers/`, and `_jobs/` subpackages and documented the
  multi-file module rule.

# Changelog

All notable changes to this project will be documented in this file.

## [0.9.1] - 2026-12-30

### Changed

- Refined the landing page, dashboard, and Playground with subdued surfaces,
  readable IBM Plex Sans interface text, IBM Plex Mono code, and direct copy.
  Self-hosted IBM Plex fonts replace JetBrains Mono; the favicon and share card
  match the refreshed palette.
- Enlarged the landing specimen and added a full-resolution view while keeping
  the demo interactive.
- Aligned Playground with the dashboard container, added a desktop workbench
  layout, and replaced the mobile sample carousel with a two-column grid.

## [0.9.0] - 2026-12-29

### Changed

- **API output contract cleanup:**
  - `POST /v1/analyze` returns `status_path` (relative) and `expires_in`,
    plus an absolute `Location` header; the redundant constant `status`
    field was removed.
  - `GET /v1/jobs/{job_id}` is now schema-validated (`response_model=JobResponse`),
    returns `input` (`kind`, `types`, `page_count`) and an `expires_at`
    matching the actual remaining TTL, and uses a 60-second idempotent read
    grace window instead of claim-once deletion; later reads return
    `410 result_expired`. Completed results still expire after the job TTL.
    A job whose requested sections all failed reports `status: "failed"`
    with the section errors kept. Failed PDF jobs return partial `pages`
    with `failed_page`; failed sections use `{"status": "error",
    "error": {"code", "message", "details"}}` and successful sections carry
    `status: "ok"`. Section failures are isolated even for unexpected
    exceptions; other sections and completed pages still return.
  - MRZ output now returns ISO 8601 dates, removes `<` fillers and
    extended-number overflow/check prefixes from `optional_data1/2`, and
    returns advisory composite-only failures as a validated record with a
    structured `MRZWarning` (`code`, `advisory`, `message`); a fully valid
    candidate still wins over an advisory one.
  - Consistency renames `mrz_value` to `code_value`, omits all-unavailable
    comparison/photo blocks, and exposes typed field enums; `BarcodeRecord.height`
    is structured as `{"value", "unit"}`, MRZ `optional_data1/2` are cleaned,
    and structured field names are restricted to snake_case.
  - `/verify` adds `margin` plus face/alternative `index` and alternative
    crops; `/liveness/session` adds `reason`, `signed_nose_shift`, and
    per-frame evidence; `/crop` checks include `reason`; job creation adds
    `poll_after_ms` and finished jobs expose `processing_time_ms`.
  - Consistency rows normalize MRZ dates to ISO 8601 and sex labels to
    `M`/`F`, add
    `document_consistent`, `photo_consistent`, and `summary`, and require
    document-copy evidence for `consistent: true`.
  - `face` faces include a stable `index`; `attributes` returns `sex`
    (`M`/`F`/`X`) instead of a display `gender`; `antispoof` returns one
    `live_score` (the complementary `spoof_score` was removed). Face crops
    are optional via `include_crops`; OCR lines are returned in reading
    order.
  - `structured` returns `fields` keyed by name with nullable
    `confidence`, adds `empty`, and makes `raw_text` opt-in via
    `include_raw_text`. `barcode` drops `symbology`/`extra_tags`, renames
    the raw IIN to `issuer_id`, and uses `null` for absent `middle_name`.
  - `forensics` drops the constant `advisory` and `analyzed_*` fields and
    returns `metadata: null` when no encoded source was inspected (PDF
    pages).
  - `POST /v1/crop` returns typed per-check objects with measured values
    and thresholds, a `crop` object matching the encoded JPEG dimensions,
    and `processing_time_ms`; `include_crop=false` omits the crop.
    `POST /v1/verify` returns both faces under `faces.image1` /
    `faces.image2`, rounds similarity, measures full request time,
    drops internal `backend`, and supports `include_crops=false`; its
    upload docs are direction-neutral.
  - `POST /v1/liveness/challenge` types `action` and returns integer
    `expires_in_seconds`. `POST /v1/liveness/session` returns the action-specific
    `check` (`metric`, `value`, `threshold`, `passed`), validates/decodes
    frames, picks faces, and checks landmark geometry before consuming the
    challenge (so validation/no-face/geometry errors do not burn it), and
    records request-wide timing. The middle frame is documented as
    geometry-validated only.
  - `GET /v1/health` omits null fields for anonymous callers, reports
    `jobs: null` when Redis is down, renames `stored` to
    `results_pending_claim`, aligns `models` with analysis types plus
    `verify`/`crop` (including `consistency`/`forensics`), and uses enum
    `auth: ready|unavailable|disabled`.
  - Stable error codes were added (`invalid_upload`, `payload_too_large`,
    `unsupported_media_type`, `engine_unavailable`, `crop_unavailable`,
    `no_face`, `challenge_expired`, `result_expired`, `queue_full`,
    `store_unavailable`, `model_error`, etc.); `ErrorResponse` is attached
    to every declared error status; 408 and 500 are documented; 413
    reports the per-file limit correctly; unhandled model failures map to
    `503 model_error` instead of 500.
  - Worker idle loops back off when the store returns immediately (e.g.
    fakeredis), avoiding a busy spin that could starve the event loop.

## [0.8.1] - 2026-12-28

### Fixed

- MRZ composite-only failures now raise `MRZError` with an `advisory`
  marker (exception attribute) so callers can soften their policy —
  e.g. accept Dominican cédulas whose printed composite follows the
  JCE's own convention while every other field check validates. The
  marker never appears when any other check digit failed, and the
  marker survives the aggregated "no valid MRZ" errors.

- MRZ overflow parsing now locates the extended-number check digit
  right after the overflow characters instead of at the end of the
  optional field, tolerating a `<` separator plus extra issuer data
  (e.g. Dominican cédulas that pack the national number behind the
  card serial). The plain extended-number form parses unchanged, and
  inconsistent overflow data still fails with the doc-number mismatch.

- The `structured` extraction's `id` prompt no longer steers models away
  from document serials that read like a personal ID: the number rule is
  format-agnostic (serial exactly as printed, separators and letter
  suffixes kept), the German Personalausweis disambiguation stays, and
  month-name dates in any language are called out. On a Dominican
  cédula the model previously dropped the printed serial.

## [0.8.0] - 2026-12-28

### Added

- `/dashboard/playground`: a signed-in playground that runs real identity
  checks through the public API from the browser using a free, automatically
  minted key in a hidden per-user `Playground` organization on a bounded
  `playground` plan (one-hour expiry, 20 runs/user/day, never charged to the
  user's plan). Pick a built-in sample ID,
  upload a photo, or capture with the camera; selfie and liveness steps are
  opt-in checks. Includes the nine analyses plus 1:1 verify and liveness, a
  result summary over expandable JSON with copy buttons, and a generated
  curl/Python reproduction snippet. Sample IDs ship as static assets so the
  quick path needs no camera; phone layout has a scroll-snap sample picker and
  sticky start bar.
- Opt-in browser CORS on the API via `BLITZID_API_CORS_ORIGINS`
  (comma-separated origins; allows `GET`/`POST`/`OPTIONS` and
  `Authorization`/`Content-Type` headers). Server-to-server requests are
  unchanged. The dev and Coolify compose files set their website origins;
  `BLITZID_API_PUBLIC_URL` configures the Playground's API base URL.
- Website settings and CSP now derive the API origin from
  `BLITZID_API_PUBLIC_URL` so the Playground's browser-direct calls are
  allowed; `docker-compose.dev.yml` points it at
  `http://127.0.0.1:17800`.
- API knobs `BLITZID_API_MAX_STORED_RESULTS` (default 200): unclaimed
  stored results beyond the cap are evicted oldest-first on every
  result write, bounding Redis result memory independently of the queue
  cap; polls of evicted results return `410`.
- API knob `BLITZID_API_MAX_QUEUED_PER_ORG` (default 0 = disabled): a
  per-organization cap on queued jobs so one tenant cannot occupy every
  queue slot; the Coolify stack defaults it to 25.
- API knob `BLITZID_API_LLM_CONCURRENCY` (default 2): bounds concurrent
  structured/consistency LLM extractions; the structured reader builds
  a fresh HTTP client per call, so the cap protects the LLM endpoint
  rather than serializing on a global lock.
- `RapidOCRReader(intra_op_threads=...)` caps the reader's OpenVINO/ONNX
  intra-op threads (default 16, clamped to usable CPUs); the API allocates
  each pooled reader a share of `BLITZID_API_CV_THREADS`.
- API knob `BLITZID_API_OCR_CONCURRENCY` (default 2, bounded by worker
  count): runs a small pool of independent RapidOCR readers, each
  allocated a share of the OpenCV thread budget and warmed at startup,
  so OCR-bound jobs can overlap instead of serializing on one reader.

### Changed

- API error responses now share one envelope,
  `{"error": {"code", "message"}}`, across auth, validation, upload,
  job, and 413/5xx paths (previously a mix of `{"detail": ...}` and the
  error envelope).
- Unhandled 500s now carry CORS headers for allowed origins (and
  no-store/nosniff), so browser-direct clients see the readable 500
  instead of an opaque network error.
- Multipart uploads admit at most `BLITZID_API_MAX_INGEST_CONCURRENCY`
  in-flight requests and release the parse slot once the body is parsed;
  body reads time out via `BLITZID_API_BODY_TIMEOUT_SECONDS` (default 30),
  so buffered forms and worker-pool waiters stay bounded.
- Worker claim loop uses a bounded blocking queue pop (~1 Redis round
  trip per idle worker per second instead of ~100) and abandons a job's
  result once consecutive lease-renewal failures span the lease window.
- Hosted auth: Postgres statements are bounded by a 5 s statement
  timeout on the auth pool, and per-request usage writes use a single
  pooled connection instead of two.
- API env knobs are validated at startup (non-positive values clamp to
  their minimums), and CORS origins/build revision are resolved through
  `ApiConfig` instead of being read directly in `create_app`.
- Startup logs the effective per-process concurrency budget (workers,
  branch pool, ingest, LLM concurrency, OCR readers, effective OpenCV
  threads honoring CPU limits).
- API concurrency defaults now target an 8 vCPU / 16 GB host: two
  concurrent jobs, four effective OpenCV/branch/OCR threads (`OCR` pool
  of two readers sharing four intra-op threads), and two concurrent LLM
  extractions; all remain env-overridable.
- Self-hosted and dev Compose stacks forward the new queue, result,
  LLM, OCR, and CORS knobs from `.env`.
- Engine construction moved to `blitzid.api._runtime` and pure
  entitlement rules to `blitzid.api._entitlement`; upload route
  descriptors (file fields, OpenAPI schema name) are centralized in
  `blitzid.api._routes` and covered by a contract test.
- CI adopts the manual quality and security checks as gates: radon
  (no C–F complexity), vulture dead code with the framework-hook
  whitelist in `pyproject.toml`, `bandit` (B101 skipped in `scripts/`
  only), and `pip-audit`; the tools are lockfile-pinned in the `dev`
  extra instead of fetched unpinned via `uvx`. `pip-audit` carries one
  documented ignore (CVE-2026-137940, unfixed upstream and unreachable
  from this package's pillow usage).

### Fixed

- `BLITZID_API_MAX_CONCURRENT_JOBS=0` silently produced zero workers
  (queue starved); non-positive knobs now clamp to their minimums.
- A sub-second blocking-claim timeout would have blocked forever
  (`BLMOVE` truncates to zero); fractional timeouts now clamp to one
  second.
- Per-organization queue accounting uses a paired per-job marker, so
  the pop→sweep→claim and expired-payload prune paths cannot leak or
  double-decrement an organization's slot; legacy unmarked jobs no
  longer drive counts negative.
- Unmatched routes and wrong HTTP methods return the uniform
  `{"error": ...}` envelope instead of FastAPI's `{"detail": ...}`.
- A result-eviction Redis error no longer turns a committed result into
  a logged result loss or skips analytics.
- Per-organization queue markers no longer expire while a job waits,
  expired queue entries are pruned on the sweeper and org-cap paths, and
  requeues respect the organization cap.
- A single OCR reader is always wrapped in the pool, closing the MRZ/OCR
  concurrent-use race.
- Worker lease heartbeats stop renewing once the job timeout passes;
  usage, last-used, and endpoint breakdown writes are isolated per
  statement so one failure does not roll back billing usage; unknown-prefix
  requests no longer write negative-cache keys, and expired/revoked prefixes
  are retired on first lookup.
- CORS origins normalize default ports and support `*`; Coolify derives
  `APP_BASE_URL`, `BLITZID_API_PUBLIC_URL`, and CORS origins from the
  required custom domains; OpenAPI 422 responses use the error envelope.
- Playground key creation is race-safe with a bounded plan, per-user
  organization, account export/delete coverage, and frontend fixes for
  camera cleanup, transient poll retries, cancellation, unmatched
  liveness/verify summaries, liveness snippets, and empty-analysis uploads.
- The multipart parser accepts nine repeated `types` fields: the
  text-field cap sits above the full analysis-type set instead of
  rejecting a valid all-types request.
- Playground reproduction snippets issue and use one challenge: the curl
  and Python snippets capture the fresh challenge id instead of
  replaying the one the run already consumed (which answered `410`).
- Result-cap eviction runs as one watched transaction, so a poll
  claiming a result between the size check and the delete no longer
  evicts a result that is still within the cap.
- First-time playground key mints and account deletion serialize on the
  user row; minting after a concurrent delete answers a clear 503
  instead of an unhandled error, and a delete that lost the race
  redirects to the account-deleted page.

## [0.7.5] - 2026-12-26

### Changed

- Landing pricing headline leads with the free-tier fact instead of an
  abstract tagline; redundant all-caps kickers removed from app status
  pages; legal pages read in a serif text face; the hero headline drops
  the colored second line.


## [0.7.4] - 2026-12-26

### Fixed

- Golden OCR baselines compare recognition confidence with a tolerance,
  so real-engine float drift across hosts no longer fails the nightly
  model-backed suite.
- The Privacy Notice states the true 90-day rolling retention for usage
  aggregates instead of account-lifetime retention.
- Page metadata: explicit `og:locale`, per-page overridable image alt
  text, an `API Documentation | BlitzID` docs title, and SoftwareApplication
  JSON-LD on the landing page.


## [0.7.3] - 2026-12-26

### Fixed

- The Coolify compose no longer sets its own Caddy `header` label; Coolify
  generates that directive per application, and the merged argument/block
  forms previously discarded the `api.blitzid.io` site configuration.
- Model downloads retry transient network failures three times with backoff
  before surfacing an error, so a flaky CDN response no longer fails a
  request or a CI run.

## [0.7.2] - 2026-12-25

### Added

- The development Compose stack now has an opt-in `stripe` profile that runs
  the Stripe CLI webhook listener against a Stripe sandbox and forwards the
  handled billing events to the website. Set the sandbox keys and prices in
  `.env`, fetch `STRIPE_WEBHOOK_SECRET` once with
  `docker compose -f docker-compose.dev.yml --profile stripe run --rm --no-deps -T stripe listen --print-secret`,
  then start with `--profile stripe`; `STRIPE_DEVICE_NAME` pins the listener
  device so the signing secret survives restarts.
- `docs/openapi.json` now ships as the generated API contract snapshot
  (`uv run python scripts/export_openapi.py` refreshes it).
- `DocumentCropper.crop_classical(image_input, side="unknown")`: classical-only
  document localization, warp, and `QualityReport`; never invokes the
  DocAligner fallback or loads model weights.
- `RapidOCRReader` gains `det_limit_side_len` (default `736`) and
  `det_limit_type` (default `"min"`), with API env knobs
  `BLITZID_OCR_DET_LIMIT_SIDE_LEN` and `BLITZID_OCR_DET_LIMIT_TYPE`. Setting
  `max` with `960` or `640` caps the detection long side on large photos — a
  CPU speed lever per PaddleOCR benchmarks, opt-in with no default change.
- On-demand `.github/workflows/benchmark.yml` workflow (`workflow_dispatch`
  only) runs the benchmark suite and uploads the markdown table as an
  artifact.

### Changed

- Docker Compose stacks now default `BLITZID_OCR_USE_ANGLE_CLASSIFIER` to `0`
  (direct runs still default to `1`), skipping the 180-degree text-direction
  classifier: measured on one machine ~8-10% faster full-page OCR, with
  upright ID photos unaffected.
- The `/v1/analyze` pipeline now runs independent section branches
  (face/attributes/antispoof; OCR/MRZ/structured/consistency; barcode;
  forensics) concurrently on a pool bounded to at most four threads with the
  same per-section error isolation. `structured` and `consistency` reads that
  do not share an `ocr` section's full-page pass try a quality-gated
  classical document crop first and OCR the cropped document, falling back to
  full-page OCR when no acceptable quad is found; committed specimen readings
  are unchanged (pinned by `tests/fixtures/golden_reading_baseline.json`).
  Measured on one machine (not a guarantee): end-to-end p95 dropped from 334
  to 221 ms (TD1) and 353 to 193 ms (TD3), OCR license strip 164 to 130 ms,
  MRZ medians 15-21% lower, end-to-end medians about unchanged.
- API startup OCR warm-up now runs synthetic reads at four representative
  canvas shapes (small landscape, canonical ID crop, MRZ bottom strip,
  full-page portrait) so OpenVINO compiles each shape's inference graphs at
  startup instead of charging them to the first requests.
- The dashboard plan action now reads **Upgrade plan** on the Free plan and
  **Change plan** on paid plans.
- Postgres and Redis are pinned to exact patch versions and digests in the
  Compose stacks. The Coolify stack now gives `web`/`api` stop grace periods,
  Caddy active health checks with short retries, a faster container health
  interval, and an owner-safe log-cleanup service; it also documents the
  zero-downtime path and URL-encoded database URL overrides.
- The Coolify stack pins the one-shot models downloader to
  `BLITZID_MODELS_IMAGE_TAG` so app releases no longer rerun model
  preparation, and the release docs cover pre-pulling images on the server.
- The OpenAPI schema now marks `types` as required for `/v1/analyze` and
  documents `401`, `403`, and `429` (with `Retry-After`) on protected
  operations.
- The website adds a `/readyz` readiness endpoint that checks Postgres and
  Redis and returns `503` when either is unavailable.
- The website documents the contact convention: `support@` for user
  support, `sales@` for Enterprise and commercial matters, and `legal@`
  for legal and DPA matters.

### Fixed

- A job poll can no longer report `410` for a job whose result is committed
  while the poll is in flight; the completed result is claimed instead.
- Invoice webhooks now reconcile against the live Stripe subscription so an
  out-of-order `invoice.payment_failed` cannot re-arm grace on an `unpaid` or
  recovered subscription.
- A delayed `checkout.session.completed` event no longer replaces a live
  stored subscription or downgrades a paying organization.
- Scheduled cancellations now anchor the Free-floor quota budget at
  `cancel_at` instead of webhook arrival time, and usage on the cancellation
  date counts toward the Free quota.
- API shutdown now drains running analyses briefly and releases unfinished
  claims back to Redis for immediate pickup, and `/v1/health` can fail on
  missing required engines via `BLITZID_API_HEALTH_REQUIRE_ENGINES` (enabled
  for the core engines in the Coolify stack).
- Stripe billing now reads SDK `StripeObject` resources via safe field
  access, fails fast when the secret key is set without the webhook secret
  and all three price IDs, replaces an abandoned Checkout session when the
  customer chooses a different plan, and cancels orphaned subscriptions from
  malformed checkout completions. Invoice webhooks adopt the subscription id,
  ignore unrelated one-off invoices, and paused subscriptions serve Free
  limits while keeping their paid plan for resume. The launch docs cover the
  production webhook events, signing secret, and portal configuration.
- Oversized chunked request bodies are metered as `413` activity responses, and
  API lifespan startup now closes already-built resources when a later startup
  step fails.
- The MRZ fallback recognizer validates output shape, class count, time axis,
  and logit finiteness, failing closed with `ModelError`; structurize
  date-validation errors no longer embed raw field values.
- Enterprise organizations are no longer overwritten by subscription events
  carrying a known self-serve price. `incomplete` subscriptions now count as
  open: they block new checkout and are targeted for cancellation instead of
  being treated as closed, while returning self-serve organizations to the
  Free floor.
- Delayed `checkout.session.completed` events now cancel the now-orphaned live
  subscription they created instead of leaving it billable.
- Stripe configuration validation now rejects partial configuration without a
  secret key, whitespace-only values, and duplicate price IDs.
- A subscription moving from `unpaid` or `paused` to `canceled` keeps its
  Free-floor budget anchor, and past-anchored budget reopens exclude the anchor
  day from the recorded baseline.
- Dashboard key creation and rotation now fail cleanly without changes when
  key-prefix registration cannot reach Redis; account deletion unregisters key
  prefixes only after commit and clears pending key-reveal links; account
  export includes the provider account identifier.
- Website 500 pages now carry the same security headers as other responses.
- Privacy Notice wording now describes the single-use key reveal link,
  self-service deletion conditions, and the "Download account data" export
  label.

## [0.7.1] - 2026-12-24

### Fixed

- The development Compose stack now runs the complete hosted application with
  hot reload: website, PostgreSQL migrations and auth storage, Redis, models,
  and production-shaped API key/quota enforcement.
- Local website development now loads the root `.env`; the quickstart uses the
  correct `BLITZID_WEB_LOCAL_BILLING` setting and root-based launch commands.
- Hosted monthly quotas now reserve capacity atomically per organization.
  Concurrent requests cannot overshoot an allowance; successful responses
  complete reservations exactly once, failed responses release them, stale
  Redis counters reconcile from persisted usage, and abandoned reservations
  expire after 15 minutes.

### Changed

- Release version is 0.7.1. Refreshed the website dependency lockfile,
  including Authlib 1.10, FastAPI 0.168.4, Starlette 1.11.2, Stripe 17.2,
  psycopg 3.3.11, and python-multipart 0.0.37.
- Hosted plans aligned with ID verification API competitors: Starter is now
  $20/month for 2,500 requests and 60 requests/minute; Pro is $80/month for
  12,500 requests and 300 requests/minute; Scale is $300/month for 50,000
  requests and 600 requests/minute; Free remains $0/month for 100
  requests and 10 requests/minute. Landing and dashboard pricing now emphasize
  efficient inference and predictable monthly allowances. Every plan includes
  all hosted API analyses (OCR, MRZ, barcodes, structured extraction,
  consistency, face, antispoof, liveness, crop, and forensics). Terms version is
  `2026-12-24.2`. Support tiers are no direct support on Free, email on Starter,
  email and scheduled calls on Pro, and a private Discord channel on Scale.

## [0.7.0] - 2026-12-24

### Changed

- Project copyright and repository ownership moved to Teneq Consulting
  LLC; repository, documentation, website links, and container images now
  point to `github.com/TeneqConsulting/BlitzID` and
  `ghcr.io/teneqconsulting/blitzid*`; legal contacts use
  `legal@teneq.co`, support uses `support@teneq.co`, sales uses
  `sales@teneq.co`, and API/package contact uses `open@teneq.co`. The MIT
  license retains the original 2025 copyright notice alongside Teneq
  Consulting LLC's.
- The Privacy Notice and Terms of Service were updated for the Teneq
  contacts and trademark notice (Terms version `2026-12-24`).
- Documented local deployment keys and quotas: the self-hosted compose stack
  needs no API key and enforces no monthly quota, while local dashboard keys
  follow the Free/Starter/Pro plans and cannot self-serve Enterprise or custom
  quotas.
- The self-hosted `docker-compose.yml` stack is now API-only (`api`,
  `redis`, `models`, `logs`) and no longer ships the landing page,
  dashboard, migrations, or Postgres; the hosted website remains only in
  `docker-compose.coolify.yml`. Removed `docker-compose.local.yml`.

## [0.6.3] - 2026-12-24

### Added

- Benchmark script covers PDF417/AAMVA barcode reading, the pure
  consistency and liveness checks, FastFace Small, RapidOCR's
  onnxruntime and medium tiers, the full-image MRZ path, TD3 passport
  OCR/MRZ/end-to-end, and multi-face detection.
- The landing page's face ledger pairs its JSON sample with a detection-overlay
  diagram (bounding box, five landmarks, confidence).
- Advisory `forensics` analysis block: `analyze_forensics()` and the
  `/v1/analyze -F types=forensics` section return cheap classical
  copy-move (SIFT + RANSAC), multi-quality ELA, JPEG block-grid, and
  EXIF editing-software signals over a bounded 1000 px copy, with
  suspect regions mapped back to source pixels and an explicit
  "not proof of forgery" advisory. No models, weights, or engines. The
  landing page, Privacy Notice (section 5.8), and Terms (version 2026-12-23)
  describe the advisory signals and their limitations; the API smoke script
  covers a `forensics` job.
- Hosted pre-launch audit fixes: same-origin billing handoff page for
  Stripe Checkout, portal, plan switching, and cancellation under
  `form-action 'self'`; syncing and scheduled-change dashboard states;
  first-use Free dashboard flow with direct section navigation; key
  rotation/replacement expiry labels and grouped inactive keys; separate
  current-plan quota and calendar-month usage; separate seven-day activity
  and retained backlog; docs specimen quickstart with executable curl,
  Python, and Node.js examples; and dashboard/docs navigation with an
  OpenAPI fallback.

### Changed

- Dependency refresh in `uv.lock`.
- API workers poll the job queue every 10 ms instead of 100 ms while
  idle, removing most queue-start delay without changing analysis
  results.
- API startup runs one synthetic OCR warm-up read so OpenVINO graph
  compilation is not charged to the first job, and MRZ-only jobs use the
  bottom-zone fast path instead of full-image OCR. Jobs that also request
  OCR, structured, or consistency output still share one full OCR pass.
- Visual identity across landing, dashboard, and legal pages: passport-ink and
  ultramarine with a security-print mint accent, a new logo (capture brackets
  and mint bolt) on the favicon and social card, full-bordered alerts and plan
  cards instead of one-sided bars, and slightly larger mono labels.
- The hero scan runs one sweep when the demo enters view and replays only when
  returning to the Result tab instead of looping.
- Dashboard key-expiry labels omit the year unless it differs from the current
  one, and the activity chart explains each day's requests, metered quota, and
  job-outcome bars.
- Landing, dashboard, privacy, and docs copy now match enforced billing,
  key-limit, free-fallback, shared-organization deletion, billing-record
  retention, hosted-versus-self-hosted data handling, model-provider text
  (not image) sending, benchmark, document coverage, retry, and Terms
  version behavior. Paid plan intent survives OAuth to an explicit
  confirmation, active-key limits appear in pricing, and Enterprise/support
  claims are qualified.

- Hosted per-minute rate limits are keyed per organization instead of
  per API key, so multiple keys and rotation overlap cannot multiply the
  published limit. Exhausting the shared cache-miss lookup cap now
  returns `auth_rate_limited`, distinct from the tenant `rate_limited`.
- Unknown API-key prefixes are rejected from a Redis set synced at API
  startup, so random-key floods cannot consume the shared Postgres
  lookup budget. The set is replaced atomically and marked ready only
  after a complete sync; a flushed Redis falls back to the budgeted
  lookup instead of rejecting valid keys.
- The hosted web app rejects request bodies larger than 1 MB with 413
  before handlers buffer them, including unauthenticated Stripe
  webhooks.
- Production startup rejects placeholder or short `SESSION_SECRET`
  values and `.env.example` ships empty secret placeholders.

### Fixed

- Deleting an account cancels live Stripe subscriptions and expires open
  Checkout sessions before local rows are removed; completed checkouts
  for already-deleted organizations cancel the orphaned subscription.
- Stripe subscription events for replaced subscriptions are ignored,
  stale or malformed invoice events do not clear grace, and re-purchasing
  the same plan after a paid period ended reopens the quota budget.
- An `unpaid` subscription keeps the paid plan for recovery in the
  customer portal, serves the Free floor with a fresh quota budget, and
  the dashboard shows payment-recovery guidance.
- Completed checkouts for deleted organizations retry cancellation on
  failure instead of leaving an orphaned subscription billable.
- Dashboard and docs regressions: Chromium now follows the Stripe billing
  handoff, key actions stay reachable at mobile/tablet widths, and the docs
  quickstart/Python/Node examples run against the documented flow.
- `scripts/api_smoke.py` disables hosted key auth and the activity sink
  in-process, so its documented `uv run --env-file .env` run works even
  when `.env` enables hosted auth and a SaaS database.

## [0.6.2] - 2026-12-19

### Fixed

- DocAligner weights download from the official GitHub release asset
  instead of the rate-limited docsaid.org endpoint.
- When a paid subscription's period ends before the subscription events
  land, existing keys keep working at the Free plan's limits instead of
  returning 403 until the webhook arrives; the dashboard says so.
- A plan change now grants the new plan's full monthly quota from the
  change; usage metered under the previous plan no longer consumes it.
  The budget is snapshotted at the change, so the dashboard meter and
  the quota seed stay exact even across Redis restarts and same-day
  plan changes.
- A paid plan that has already ended enforces the Free plan's API-key
  limit when creating or rotating keys instead of the stored paid plan's
  limit.
- Subscription events that end or leave a paid subscription unusable no
  longer clear an Enterprise organization's plan; self-serve
  organizations still return to the Free plan.
- The local compose overlay no longer publishes the API on `0.0.0.0:17800`,
  which duplicated the loopback `BLITZID_API_HOST_PORT` mapping and
  clashed with the dev stack's port. The host port comes from
  `BLITZID_API_HOST_PORT` as documented.
- The dev compose stack binds its host ports to loopback only, matching
  the deploy stack's no-TLS posture.
- The Free-plan dashboard note no longer says "Cancel anytime in Stripe":
  the Free plan is not billed and has nothing to cancel.

## [0.6.1] - 2026-12-18

### Added

- Hosted Free plan: 100 requests per month, 10 requests per minute, and
  1 API key. New organizations start on it automatically; upgrades go
  through Stripe Checkout. Canceled or ended paid subscriptions, including
  lapsed local preview plans, return to Free with existing keys staying
  valid at Free limits. Existing organizations without a paid plan move to
  Free via an Alembic data migration. Landing pricing, dashboard copy,
  Terms of Service, and the web guide are updated.

## [0.6.0] - 2026-12-17

### Changed

- Passive anti-spoofing now uses the retrained MiniFASNetV2-SE model
  (facenox, Apache-2.0, INT8, ~0.6 MB, 2025 training on CelebA-Spoof)
  instead of the 2020 MiniFASNetV2 export. **Breaking:**
  `AntiSpoofResult` carries the binary `live_score`/`spoof_score`
  (printed photo and screen replay both score as spoof);
  `paper_score` and `screen_score` are removed from the record, the
  API `antispoof` section, and the smoke script. Preprocessing now
  follows the upstream reference exactly (1.5x square reflect-padded
  crop, 128x128, RGB [0,1]) and faces are classified in one batched
  session call.
- MRZ reading gained a bottom-zone fast path and a dedicated fallback
  recognizer. `MRZReader.read` OCRs the bottom 40% of the image first
  (the code strip lives in the lower third of TD1/TD2/TD3 documents)
  and falls back to the full image when the zone holds no valid MRZ —
  median MRZ read drops from ~305 ms to ~194 ms on the audit specimen
  with identical results. On a parse failure, a dedicated
  37-character CTC recognizer (FastMRZ weights, Apache-2.0, ~2.4 MB,
  pinned digest) re-reads the candidate strips and its output goes
  through the same strict ICAO 9303 check-digit gates; a fallback that
  still does not validate raises the primary error. `MRZReader` gains
  `fast_crop`/`deep_fallback`/`model_dir`/`allow_downloads` options
  and `parse()` accepts the source image to arm the fallback.
- OCR quality escalation: a weak primary read (fewer than two lines
  or mean recognition confidence below 0.75) is retried with the
  PP-OCRv6 medium engine and the stronger result is returned
  (~+1.2 pp card-text accuracy at ~2.4x latency, paid only when
  needed). `RapidOCRReader` gains `fallback_model_type` (default
  `"medium"`, `None` disables), `use_angle_classifier` (default on;
  disable for guaranteed-upright crops, ~3% faster), and
  `inference_precision` (OpenVINO `bf16` hint for AVX-512-BF16 hosts).
  New env knobs: `BLITZID_OCR_FALLBACK_MODEL_TYPE`,
  `BLITZID_OCR_USE_ANGLE_CLASSIFIER`, `BLITZID_OCR_PRECISION`.
- RapidOCR model files are now pinned independently: every ONNX file
  is verified against a blitzid-pinned SHA-256 after download and a
  mismatch fails the reader before any inference runs.
- Face attributes gained a `model_type="small"` preset: FastFace
  Small 112 (MobileNetV3-Small, ~4.9 MB, parity with the default on
  ID portraits). The upstream INT8 static variants were evaluated and
  rejected — static quantization shifts the age head by several bands
  on ID portraits (e.g. 50-59 read as 3-9).
- Consistency analysis now cross-checks the PDF417/AAMVA barcode
  against the printed (visual-zone) fields — and against the MRZ
  where both copies exist. New `barcode_comparisons` rows in the
  report and API `consistency` section; `cross_check` accepts
  `barcode=` and an optional `mrz=` (a US-style license back with no
  MRZ now reports barcode rows instead of failing the section).
- Benchmark script reports the end-to-end ID-read flow
  (detect → OCR+MRZ → verify) as median and p95 rows: ~221 ms median /
  ~222 ms p95 warm on the audit host.
- CI gained a permissive-licenses-only gate
  (`scripts/check_licenses.py`) over the full dependency set (all
  extras), and a nightly workflow runs the model-backed test suite
  (`BLITZID_OCR_INTEGRATION=1`), verifies every model downloads and
  loads standalone, and smoke-runs the benchmark.
- Third-party notices now record the 2026-12-17 license verification
  against primary sources (OpenCV Zoo, Hugging Face, GitHub LICENSE
  files, and the FastMRZ wheel's LICENSE), and the new model entries.
- OCR runtime: OpenVINO is now a core dependency (Apache-2.0, free) and
  the default CPU backend for RapidOCR, cutting OCR median latency on
  the audit specimen from ~492 ms to ~297 ms; onnxruntime remains
  selectable explicitly. `RapidOCRReader` accepts
  `engine="auto"|"onnxruntime"|"openvino"` and
  `model_type="small"|"medium"`. Added `BLITZID_OCR_ENGINE` and
  `BLITZID_OCR_MODEL_TYPE` env knobs (compose forwards them; `models`
  service pre-fetches the selected PP-OCRv6 size;
  `download_models.py --ocr-model-type medium` for manual prefetch).
  PP-OCRv6 medium is a slower, slightly more accurate tier (~892 ms with
  OpenVINO on the same host).
- Face attributes now use FastFace Large 128 (MobileNetV3-Large,
  Apache-2.0) instead of FairFace. Age bands are derived from the model's
  0-100 age distribution (reported confidence is the winning band's
  probability mass). **Breaking:** `race` and `race_confidence` are
  removed from `FaceAttributes` and the API `attributes` section, and
  `RACES` is no longer exported; web privacy/terms copy updated.
- Document-corner fallback upgraded from DocAligner LC100 to DocAligner
  FastViT-T8 (Apache-2.0, ~13 MB): higher SmartDoc 2015 JI and lower CPU
  latency on the audit benchmark.
- Dependency cleanup: core now depends on `pydantic-ai-slim[openai]`
  instead of the `pydantic-ai` metapackage, dropping unused MCP,
  Anthropic, Google, evals, CLI, and web packages (including
  `fastmcp-slim`); `omegaconf` moved from core to the `scripts` extra.
- API/runtime Docker images are now weight-free: they ship code and
  dependencies only, with no third-party model weights. The build strips
  wheel-bundled weights and fails if any remain under the virtualenv.
  Compose adds a one-shot `models` service that pre-populates the
  persistent `blitzid_models` volume before the API starts; both services
  mount it read-write so `BLITZID_API_CROP_ALLOW_DOWNLOADS=1` can fetch
  missing crop weights into the volume at request time.
- `.gitignore` and `.dockerignore` exclude common model weight files
  (`*.onnx`, `*.pt`, `*.pth`, `*.safetensors`, `*.tflite`, `*.gguf`)
  anywhere. Docs and third-party notices state that weights are not
  part of the repository or Docker image and keep their upstream
  licenses.

### Hosted service

- Dashboard UX: key create/rotate now use a one-time reveal redirect
  (refresh-safe PRG), revocation has a server-side confirmation step,
  rotate has a confirmation and visible 24-hour overlap hint, key/account
  actions redirect to their sections with alert placement and hash focus,
  rotating keys are distinguished from primary keys, usage/quota/activity
  copy matches post-2xx metering, usage chart has accessible per-day data,
  mobile key tables keep timestamps, UTC labels and copy fallback were
  clarified, and analysis outcomes are collapsed by default.
- API metering now charges the monthly quota and records usage only after
  a successful 2xx response; failed validation, errors, and over-limit
  rejections are not counted. Concurrent requests may overshoot the quota
  by a few requests before the next pre-check rejects. Quota seeding from
  Postgres no longer fails open or drops a single-request month.
- Stripe lifecycle webhooks refresh the current subscription state from
  Stripe for update events, repeated `invoice.payment_failed` events no
  longer extend the grace period, unknown price IDs fail closed, and
  checkout runs under an organization row lock with open-checkout and
  live-subscription guards to prevent duplicate subscriptions. Webhook
  processing uses its own database session in the worker thread.
- Key rotation at a plan's key limit now allows rotating additional keys
  while capping rotating overlap at the plan's key allowance; rotating an
  already-rotating key is rejected. `/v1/health` tolerates a missing auth
  resolver instead of raising.
- Hosted accounts now record Terms of Service acceptance (`terms_accepted_at`,
  `terms_version`) at account creation via migration `d1a6f0c9b2e4`; the
  account export includes the record. Privacy Notice and Terms updated
  (16 December 2026): removed stale race/temp-file wording, describe
  EU-based GDPR model providers without naming the routing vendor, and
  document the new log retention.
- Application logs now write to daily-rotating files in the shared
  `blitzid_logs` volume with a `logs` sidecar pruning files older than
  14 days; container runtime stdout logging is disabled for the stack so
  no unrotated log copy is retained.

## [0.5.3] - 2026-12-16

### Added

- Hosted API uploads use a bounded in-memory multipart parser that
  runs after auth, so protected routes reject invalid keys before
  reading the body and upload bytes are never spooled to temporary
  files. Per-file, per-field (64 KiB), part-header (64 KiB), and part
  count caps reject abuse with `400`/`413`; non-multipart bodies return
  `422`; malformed parts return `400`. A per-process upload semaphore
  sized by `BLITZID_API_MAX_INGEST_CONCURRENCY` caps concurrent
  multipart parses, the multipart charset is restricted to
  UTF-8/Latin-1 (unsupported charsets return `400`), and multipart
  text that fails to decode under the declared charset returns `400`.
  OpenAPI still documents the four multipart bodies as named component
  schemas.
- API responses carry `Cache-Control: no-store` and
  `X-Content-Type-Options: nosniff`, including unhandled `500` responses;
  the health detail check with a valid key is now quota- and rate-free.
- `BLITZID_API_CV_THREADS` (default 8, clamped to usable CPUs,
  accounting for affinity and cgroup quotas) pins OpenCV's thread pool
  for the API process and restores it on shutdown.
- `/v1/analyze` validates image uploads with a 1/4-scale decode (the
  worker still does the full decode), cutting request-path decode work
  and memory while keeping the eager `400` for undecodable or
  out-of-bounds images.

### Changed

- CPU profiling: in-house onnxruntime sessions cap intra-op threads at
  `min(16, usable CPUs)` (4 for MiniFASNet/DocAligner), use sequential
  execution with all graph optimizations, and keep spin-waiting off.
  Usable CPUs honor `sched_getaffinity` and cgroup v2 quotas, so
  container limits are respected. RapidOCR sessions cap intra-op
  threads at `min(16, usable CPUs)` with one inter-op thread (PP-OCRv6
  small is ~10% faster than ORT's default thread count on large hosts).
  The classical document cropper skips contours whose bounding box
  cannot beat the current best quad.
- `StructuredOCRReader.read` now works when called from inside a running
  asyncio event loop (it runs the extraction on a dedicated thread with
  its own loop), and the system prompt marks OCR text as untrusted data
  that must not be followed as instructions.
- API `FaceItem.landmarks` is documented as floating-point subpixel
  coordinates, matching the values the library returns.

### Fixed

- Anti-spoof and attribute crops now reject face boxes fully outside the
  image with `ImageError` instead of silently sliding the crop onto the
  image corner; OpenCV crop failures are wrapped in `BlitzIDError`
  subclasses instead of leaking raw `cv2.error`.
- Detector and verifier `processing_time` use the monotonic
  `time.perf_counter()` clock.
- Malformed `/v1/jobs/{job_id}` ids return `404` without touching the
  job store.
- Lifespan startup failures no longer mask the original error or skip
  privacy-header/auth cleanup and OpenCV thread restoration.
- Classifier benchmark rows report reader construction time in `Init`
  (matching the README methodology) instead of first-read latency.
- The compose files now forward all documented API knobs
  (`BLITZID_API_MAX_INGEST_CONCURRENCY`,
  `BLITZID_API_JOB_TIMEOUT_SECONDS`,
  `BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE`, `BLITZID_API_CV_THREADS`)
  to the `api` service.

## [0.5.2] - 2026-12-10

### Added

- New public API symbols, all exported from the package root:
  `pick_face` (face-selection policy: best overlap with a pinned box,
  else highest confidence), liveness (`verify_action`,
  `LivenessAction`, `MotionEvidence`, `LIVENESS_ACTIONS`), and
  `crop_with_padding` — all previously private internals the HTTP API
  depended on.
- `printed_lines` (`blitzid.reading.mrz`): the visual-zone filter that
  excludes only a validated MRZ code-strip group from OCR lines.
- `document_photo` (`blitzid.reading.consistency`): the document
  portrait's attributes (its highest-confidence face) for
  `cross_check`'s `photo` argument.
- `BarcodeRecord.to_dict()`: JSON-safe serialization (dates as ISO 8601
  strings), replacing the private `_record_dict`.
- `BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE` configures the shared
  per-minute cap on cache-miss API-key lookups (default 1200), so the
  Postgres-protection dial scales with tenant count instead of living
  in code.
- Pre-parse request body limits: a middleware rejects bodies whose
  `Content-Length` exceeds the route's file budget with `413` before
  Starlette parses the multipart body, and aborts chunked uploads while
  they stream — a client can no longer spool unlimited multipart data
  to temp files. New knobs: `BLITZID_API_MAX_INGEST_CONCURRENCY`
  (default 2) bounds simultaneous upload reads/decodes/crops per
  process, and `BLITZID_API_JOB_TIMEOUT_SECONDS` (default 300) gives
  each analysis job a wall-clock budget checked between sections and
  PDF pages; an expired budget fails the job with `analysis deadline
  exceeded` instead of an opaque internal error.
- Encoded images (file paths and upload bytes) are dimension-checked
  from their headers before a decoder allocates pixels, with a 40 MP
  decoded-pixel budget; a small compressed image can no longer force a
  large decoded allocation. Pillow is now a core dependency for this
  header check (still lazy-imported).

### Changed

- The API package no longer imports private library internals
  (`_motion`, `mrz._parse`/`_select_mrz_lines`/`_normalize_mrz_line`,
  `barcode._record_dict`): face selection, printed-text filtering, and
  photo selection moved into the `face`/`reading` domains, and
  `api/_app.py` was split (`_config.py`, `_workers.py`).
- Liveness challenges are Redis-backed instead of per-process RAM:
  any number of API replicas behind a load balancer now share one
  challenge store, and an unreachable store fails closed with `503`
  (never `410` or a false verify). Multi-replica deployments no longer
  need the single-process constraint for liveness.
- `GET /v1/health` hides engine flags, job counts, build revision, and
  backend readiness from anonymous callers when hosted key auth is
  enabled; they are visible with a valid API key (quota-free) or when
  auth is disabled (self-hosted). Load balancers keep the `200`/`503`
  verdict either way.
- Job results for unexpected worker failures report
  `internal error (<ExceptionType>)` instead of the exception text, and
  `StructuredOCRReader` failures likewise report a category plus the
  configuration hint: third-party exception messages can embed OCR
  output and document fields, which must not reach customers or logs.
- The hosted-auth quota re-seed after a Redis restart adds the
  persisted month count instead of overwriting it, so a concurrent
  first request stays counted (the month total is approximate ±1 at
  that seam, as before).
- `FaceVerifier.similarity` computes true cosine similarity (dot
  product over the embeddings' L2 norms) instead of assuming
  pre-normalized vectors; a zero-norm embedding now fails closed with
  `FaceVerificationError`.
- `BarcodeReader.read` decodes only PDF417 symbologies: other barcodes
  (for example a QR code carrying AAMVA text) are ignored instead of
  parsed, and cached model weights are digest-verified on use and
  re-downloaded when corrupt (a corrupt cache previously loaded
  silently).
- Float image arrays (`float32`/`float64`) are normalized to `uint8` on
  load — `[0, 1]`-ranged arrays are scaled to `[0, 255]`, others are
  taken as `[0, 255]` — and arrays with non-finite values are rejected.
- Crop and face-crop JPEG responses (`/v1/crop`, verify, liveness, and
  analyze face sections) are downscaled so their longest side is at
  most 2400 px; full-resolution 40 MP crops produced multi-megabyte
  base64 fields that QC does not need.
- Error and log hygiene: package errors no longer echo raw OCR text,
  AAMVA element lines, MRZ field values, or user file paths (exception
  categories or field names are reported instead), MRZ name fields
  reject digits that are not a known OCR confusion, and the MRZ
  parser's candidate set and error message are bounded against
  OCR-line floods.

### Fixed

- Active and trialing subscriptions fail closed one hour after their
  last Stripe-reported billing period ends: a lost or unprocessed
  renewal event can no longer keep API access and key creation open on
  a subscription that never renewed. The one-hour buffer absorbs
  normal in-flight event delivery at the period boundary, and the
  dashboard and API enforce the same rule (contract-tested). An
  unknown period end still leaves the status and grace rules in charge.
- The document cropper fails closed when the classical quad fails the
  aspect gate and no DocAligner fallback is available: the request
  returns no crop (verdict `reject`) instead of an already-implausible
  warp. DocAligner corner output is validated (shape, finiteness)
  before use, and detection-side OpenCV passes run on a bounded
  1600 px work copy so a 40 MP input cannot balloon memory or runtime.
- Liveness (`verify_action`) rejects unknown actions and degenerate
  landmark geometry (coincident eyes, non-finite measurements,
  zero-height boxes) instead of computing meaningless evidence, and
  the face-detection LRU cache is thread-safe under concurrent
  `get`/`put`/`clear`.
- Model outputs are validated before use: YuNet rows (finiteness,
  confidence range), FairFace/MiniFASNet logits, OCR confidences, and
  SFace alignment points raise specific `ModelError` /
  `FaceVerificationError` failures instead of propagating garbage
  (NaN boxes, out-of-range scores) into verification decisions.

## [0.5.1] - 2026-12-09

### Added

- `DocumentCropper` now enables a DocAligner LC100 fallback by default
  when the classical detector finds no plausible document quad. This
  fixes false rejects on low-contrast or white-background captures,
  including the committed NYS/TLC driver-license fixtures. The Apache
  2.0 model is ~4.7 MB, runs on the existing onnxruntime CPU path, and
  is only loaded when needed. New constructor arguments:
  `deep_fallback` (default True), `model_dir`, `allow_downloads`, and
  `deep_detector`. `scripts/download_models.py` prefetches the weights
  for Docker. The API disables request-time downloads by default and
  returns `503` when the fallback is required but its weights are
  missing; set `BLITZID_API_CROP_ALLOW_DOWNLOADS=1` to opt in.
- Hosted API calls are metered per endpoint (route templates only), and
  the dashboard shows a "Requests by endpoint" table with usage bars.
  Backed by the new `usage_endpoint_daily` table.
- The dashboard heading shows the OAuth avatar with an initials
  fallback and the account creation month.
- The dashboard gains a compact "API activity · Last 7 days (UTC)"
  panel: daily aggregates per organization and route template show
  successful responses (2xx) and service errors (5xx) with counts and
  percentages, 202s labeled as accepted submissions (not completed
  analyses), separate invalid-input, rate-limit, and quota-limit hit
  counts, and completed/partial/failed analyses counted once when the
  worker records the result. Job polls and health checks are excluded
  and unauthenticated requests are never attributed to an organization.
  Collection is limited to date, organization id, route template, and
  bounded outcome counts (no bodies, OCR text, images, IPs, raw URLs,
  tokens, job ids, or exception text); rows are retained for 90 days
  and days before an organization's collection start are shown as
  "No data yet"/gaps, never backfilled zeros. Metrics failures never
  fail API requests. Quota accounting is unchanged and separate. Backed
  by the new `api_request_daily` and `analysis_outcome_daily` tables.
- The API activity panel compares against the previous 7 days (delta
  chips), charts job outcomes per day behind the submissions-to-results
  funnel, and flags bounded callouts (elevated service errors,
  rate-limit and quota-limit hits). The quota panel projects the
  month-to-date pace toward the limit, and both panels state exactly
  what they count so metered attempts and outcome totals reconcile.
- Dashboard Account section with self-service privacy controls:
  "Export data" downloads everything the account stores as JSON (user,
  sign-in identities, organizations, API key names and prefixes — never
  secrets — usage counts, and audit events), and "Delete account" removes
  the account, its sole-member organizations, keys, and history after a
  confirmation step. Deletion is blocked while a plan is active (unless
  it is already scheduled to end) or while the user is the only owner of
  a shared organization; shared organizations survive. The privacy
  notice's rights section (§11) now points at these controls.

### Changed

- **Breaking (API):** every HTTP API route now lives under `/v1` instead
  of `/api` — for example `https://api.blitzid.io/v1/health` and
  `/v1/analyze`. The `status_url` returned by `POST /v1/analyze` points
  at `/v1/jobs/{id}`; update clients and container health probes before
  upgrading.
- Job status polling (`GET /v1/jobs/{job_id}`) consumes no quota and is
  not recorded as usage: monthly quotas now cover only the endpoints that
  do work (analyze, crop, verify, liveness). Polling stays rate limited.
- Every response now carries a `Content-Security-Policy`; the docs page's
  inline bootstrap script moved to `/static/docs.js` so `script-src`
  stays `'self'`.
- Dashboard polish: HTML usage bars, slim left-accent alerts, keys panel
  states (empty/limit/suspended) render where the create form would be,
  site footer on app pages, and keys stay visible with a "Suspended"
  status while a plan lapses.
- The privacy, terms, and legal placeholder pages list
  `legal@blitzid.io` as the contact address, and the sign-in consent
  line says "Privacy Notice" to match the document title.
- The privacy notice and terms of service are published at `/privacy`
  and `/terms` (production now serves them instead of a placeholder).
  Every open "Draft note" is resolved into firm text: the hosted model
  provider (Requesty) and a reference to its terms, the BIPA § 15(a)
  biometric retention and destruction schedule (templates are never
  stored; request copies are deleted within 15 minutes), daily database
  backups deleted after 7 days, a DPA/SCCs available on request,
  concrete retention periods (support email 24 months, operational logs
  14 days), a full mutual indemnity clause, Wyoming venue (Sheridan
  County and the District of Wyoming), and 30-day advance notice for
  price and Terms changes. Both pages carry canonical URLs and are
  indexable.
- Legal pages use the shared container width and type scale like the
  rest of the site instead of a narrow 720px column.
- The GitHub link is out of the top navigation (the footers keep it,
  with the GitHub icon), and the footer Changelog link is removed.

### Fixed

- Job reads are tenant-scoped when API-key auth is enabled: a job binds
  to the organization resolved by authentication (never a client-supplied
  header, parameter, or body field), and `GET /v1/jobs/{job_id}` from
  another organization returns the same `404` as an unknown id — without
  claiming the result or revealing `queued`/`running`/`gone` state.
  Another valid key of the same organization keeps access after key
  rotation. Jobs submitted before owners existed (pre-rollout, or with
  auth off) carry no owner and fail closed (`404`) once auth is enabled;
  drain them before rollout: stop submissions, wait until the `jobs`
  counts in `/v1/health` reach zero, then wait out twice
  `BLITZID_API_JOB_TTL_SECONDS` so stale results expire.
- Document crop QC accepts ID-1/ID-3 aspect ratios in portrait
  orientation, so vertical US under-21 licenses are not rejected solely
  because the card is rotated. Portrait uses a tighter 5%/8% pass/warn
  band than landscape so spaced front/back composites are still
  rejected.
- DocAligner postprocessing now works at a bounded resolution and exits
  on the first empty corner channel, avoiding full-resolution heatmap
  memory/CPU cost at the 10000×10000 upload bound.
- Deep DocAligner quads must be convex before they are warped, and
  aspect plausibility is checked from corner geometry before any
  full-resolution warp.
- The monthly quota counter rehydrates from persisted usage after a
  Redis restart, so a cache flush can no longer silently reset quotas.
- Key creation and rotation serialize on an organization row lock, so
  concurrent requests cannot exceed the plan's active-key limit.
- The key-created page heading stacks its kicker and title instead of
  splitting them to opposite edges of the heading row.
- Legal pages keep alert tone in body copy, style section subheads from
  the type scale, and render bold labels in ink instead of muted gray.
- Uncaught server errors render the branded error page with retry copy
  instead of a plain-text response.
- Endpoint usage bars tolerate all-zero counts instead of raising a
  division-by-zero error while rendering the dashboard.
- Revoking an API key asks for confirmation first and lands on a clear
  "API key revoked" notice; key-row action buttons get 44px touch
  targets on touch screens.
- Landing demo tab controls appear only when JavaScript runs, so
  no-JavaScript visitors no longer see tabs that do nothing.
- Compose fails fast with a clear message when `POSTGRES_PASSWORD` is
  unset (previously an empty password let Postgres crash-loop), the
  web image build-arg precedence now matches the image-tag precedence,
  and the Coolify file no longer overrides the image-baked
  `BLITZID_WEB_VERSION`/`BLITZID_BUILD_REVISION` with empty runtime
  defaults (production `/healthz` and `/v1/health` now report the
  release version and revision again).
- Docker image builds use BuildKit cache mounts for UV wheels and
  model weights, so code edits no longer re-download every weight set,
  and the API image precompiles bytecode for faster cold starts; the
  web schema stage stops installing dev tools.
- Rotating a revoked or expired API key through a direct request created
  a new live key and re-armed the old key's expiry; rotation now requires
  an active key, matching the dashboard.
- Deleting an account deleted API keys the user had created in shared
  organizations (the creator foreign key cascades on user deletion);
  those keys now transfer to a remaining member and keep working.
- SQLite connections now enforce foreign keys (`PRAGMA
  foreign_keys=ON`), so tests and local SQLite runs apply the same
  cascades and reference checks as production Postgres — the drift had
  hidden the cascading key deletion above.
- Account deletion was refused while a plan was already scheduled to
  end, pointing at a Cancel button the dashboard hides in that state;
  deletion now proceeds there because no renewal remains.
- Stripe cancellation and plan changes no longer fail for customers
  with a closed leftover subscription (for example an abandoned
  checkout's `incomplete_expired` entry): only open subscriptions count
  toward the one-subscription check.

## [0.5.0] - 2026-11-24

### Added

- `/api/analyze` accepts PDFs of at most 10 pages (size-capped like
  images). Pages are rasterized at 200 DPI in the worker and analyzed
  through the same per-image path; PDF job results report one entry per
  page under `"pages"`. Image uploads and the image-only endpoints are
  unchanged; `/api/crop` still answers `415` for PDFs. Requires the
  `api` extra's new `pypdfium2` dependency (BSD-3-Clause).
- Hosted API-key authentication for the HTTP API, off by default.
  `BLITZID_API_AUTH_REQUIRED=1` plus `BLITZID_SAAS_DATABASE_URL` require
  `Authorization: Bearer <key>` on every route except `/api/health`, and
  enforce plan entitlement, per-minute rate limits, and monthly quotas
  (new `psycopg`/`psycopg-pool` dependencies in the `api` extra,
  LGPL-3.0-only). Self-hosted deployments are unchanged.
- OpenAPI documentation for every route: operation tags, summaries,
  per-status responses, typed job results (`JobResponse` and the
  analysis-section models), and a bearer-auth security scheme.
  `scripts/export_openapi.py` writes the schema as JSON for SDK
  generators and doc tooling.
- [`web/`](web/): public site and hosted dashboard (landing page, OAuth
  sign-in, API keys, Stripe plans, usage), served by its own container
  and backed by the new `postgres` compose service. It bakes the API's
  OpenAPI document at image build time for an interactive reference.
- Hosted dashboard plan changes and cancellation. **Change plan** opens
  Stripe's subscription-update confirmation for the existing subscription;
  **Cancel plan** opens Stripe's cancellation flow (immediate in local
  preview). Webhooks sync `cancel_at`, and the API and dashboard both stop
  entitlement once the scheduled end passes.
- The release workflow publishes `ghcr.io/malvavisc0/blitzid-web` and can
  trigger an optional Coolify deployment after the images are pushed
  (`COOLIFY_DEPLOY_ENABLED`, `COOLIFY_WEBHOOK`, `COOLIFY_TOKEN`).
- `docker-compose.coolify.yml` provides a pull-only Coolify stack with Caddy
  domain labels, no host ports, and memory caps sized for an 8 vCPU / 16 GB
  server.

### Changed

- The API docs page renders Scalar without the site header. The site
  header is ink like the footer and links to the GitHub repository on
  every page except sign-in and docs; the pricing and FAQs links show
  only to signed-out visitors.
- `web/` redesigned around the document artifact: storm-blue ink with
  lightning-yellow accents, the bundled JetBrains Mono for all text, a
  specimen-passport result demo, an extraction ledger, and a
  three-call job timeline. Dashboard, billing, key-created, login, legal,
  and error pages share one header and footer.
- Hosted billing defaults to production in the base compose stack. Local
  development opts in explicitly with
  `docker compose -f docker-compose.yml -f docker-compose.local.yml`, which
  sets `development` plus `BLITZID_WEB_LOCAL_BILLING=1` for no-charge
  preview plans. A one-shot `migrate` service applies web migrations before
  the API and web start.
- The API container receives only the API variables from the compose
  environment; it no longer inherits the website's Postgres, session,
  OAuth, and billing secrets.

### Fixed

- OpenAPI description and license links pointed at `blob/main`, which
  does not exist on a `master`-only repository; they now use `blob/HEAD`
  like the rest of the site. Description text uses US spelling
  ("Analyze", "Randomized").
- PyPI sdists no longer include the separate `web/` application, its
  generated assets, or local SQLite databases; the publish workflow rejects
  an sdist that contains them.

## [0.4.3] - 2026-11-20

### Fixed

- Model downloads reject non-HTTP(S) URL schemes before fetching, and the
  MIDV-500 dataset helper applies the same check. A custom model URL can
  no longer reach an unsupported `file:` or other scheme.

### Documentation

- Expanded the coding standard with an agent contract, verification gates,
  clean-code/typing/testing rules, security/PII guidance, and source
  references.
- Corrected the contribution branch name to `master`.

## [0.4.2] - 2026-11-20

### Fixed

- Face verification fails closed on non-finite recognizer output instead
  of treating it as a perfect match. OpenCV/ONNX inference exceptions
  and malformed FairFace/MiniFASNet outputs are normalized to package
  errors, preserving API section isolation.
- Document corner ordering preserves all four corners for symmetric
  quads, ID-3 QC uses the standard 125×88 aspect ratio, palette/BGRA
  images preserve channel colors, and malformed array shapes fail early.
- Concurrent model downloads use independent temporary files and atomic
  replacement. Non-finite scale factors and failed visualization writes
  now raise package errors instead of leaking backend exceptions.
- TD1/TD2 extended document numbers reconstruct the complete value,
  exclude the overflow's trailing check digit, and verify that check;
  TD3 no longer treats personal/optional data as document-number
  overflow or accepts an unsupported filler document-number check.
- Date coercion requires exact supported formats and adds day-first
  slash dates. Date-named structured fields reject malformed values,
  and native structured output requests a strict JSON schema.
- AAMVA parsing rejects malformed-width dates, duplicate or malformed
  elements, and empty legacy given names.
- Consistency reports with no usable comparison evidence are no longer
  marked consistent. Unavailable individual rows still do not invalidate
  other usable evidence.
- Visual-zone filtering removes only a validated MRZ group, preserving
  grouped printed serials and headings. Pinned face selection favors
  contained faces, shared successful or failed work runs once per job,
  and upload reads stop at the configured cap plus one byte.
- Expired queue entries no longer consume capacity. Full-queue pruning
  batches payload checks, status reads prune only the requested expired
  registry member instead of the whole registry on every poll, and lease
  requeue watches per-job claim/payload and queue keys—not the shared
  processing list—while retaining duplicate-recovery protection.

### Documentation

- Clarified multipart temporary-file spooling, geometric-only liveness
  limits, health-check semantics, and usable-evidence requirements for
  `consistent: true`.

## [0.4.1] - 2026-11-20

### Fixed

- Docker images now bake all RapidOCR weights and make `/models`
  writable by the runtime user. The production compose uses the baked
  weights instead of mounting an empty named volume, so cold starts no
  longer fail with `PermissionError: /models/rapidocr`.

## [0.4.0] - 2026-11-20

### Changed

- **Breaking (models and API):** replaced the InsightFace SCRFD-2.5G
  detector and ArcFace `buffalo_m` recognizer with YuNet (MIT) and SFace
  (Apache 2.0) from OpenCV Zoo, both running through OpenCV's CPU DNN
  backend. This removes the non-commercial InsightFace weights from the
  default path and cuts 1:1 verification from ~207 ms to ~27 ms and
  detection from ~30 ms to ~8 ms on the reference CPU (11th Gen Intel
  Core i7-11850H). `FaceVerifier.embed()` now returns 128-d vectors
  instead of 512-d, the default verification threshold is 0.363 instead
  of 0.4, `DetectionMetrics.backend` reports
  `"OpenCV DNN (YuNet)"`, and `VerificationResult.backend` reports
  `"OpenCV DNN (SFace)"`. Existing `scrfd_2.5g.onnx` and
  `arcface_buffalo_m.onnx` caches are no longer read and can be deleted.
  Model notices live in `THIRD_PARTY_NOTICES.md`.
- **Breaking (packaging):** removed the `ocr` and `structured` extras and
  moved their dependencies (`rapidocr`, `pydantic-ai>=2.71`, `httpx2`,
  `langfuse`) into the core install, and moved `zxing-cpp` out of the
  `barcode` extra. `pip install blitzid` now always includes text
  reading, MRZ parsing, PDF417 barcode reading, and structured
  extraction; the only remaining runtime extra is `api` (plus `scripts`
  and `dev` for contributors). This also removes the `opentelemetry-api<1.44`
  hold: pydantic-ai 2.x no longer imports the private
  `opentelemetry._events` module removed in OpenTelemetry 1.44. The
  lockfile is refreshed (pydantic-ai 2.71, OpenTelemetry 1.45.2, Langfuse
  5.2), and the structured reader passes an `httpx2` client to the
  provider as pydantic-ai now deprecates legacy `httpx` clients.

## [0.3.6] - 2026-10-07

### Added

- `/api/health` reports the installed package version and image build revision.
  Release images bake in the Git commit SHA, and the release smoke verifies both
  values. Local and pip installs report `revision: null` when unspecified.

### Fixed

- OpenAPI uses the installed package version instead of FastAPI's default
  `0.1.0`.

## [0.3.5] - 2026-10-07

### Changed

- Removed unused `backend` attributes from `FaceAttributeReader` and
  `AntiSpoofReader`. Detector/verifier metadata and HTTP responses are unchanged.
- Simplified internal helpers and shared image, classifier, date, and API
  normalization without changing package exports or response schemas.

### Fixed

- Empty API image uploads return the documented HTTP 400 instead of an uncaught
  OpenCV assertion.
- Smoke tests check the current liveness routes, all liveness actions, exact
  specimen extraction values, automatic document classification, and verification
  threshold boundaries. The release smoke rejects failed analysis sections and
  always cleans up its Compose stack.
- Structured extraction owns and closes its HTTP client per call, avoiding
  cached transports bound to a different API worker's event loop.
- Extraction instructions preserve two-character MRZ document codes, separate
  issuer/check-digit fields, retain expired dates, and distinguish document
  serials from card access numbers in forced and automatic extraction.

## [0.3.4] - 2026-10-06

### Fixed

- `BarcodeReader.read` failed the whole read on the first
  AAMVA-looking barcode in the image: a corrupt or truncated
  candidate next to a valid PDF417 raised `BarcodeError` instead of
  falling through. Every decoded barcode is now tried and the first
  payload that parses wins; a candidate's validation error is only
  raised when nothing else parses.
- A non-standard `DBC` sex code (anything outside 1/2/9) aborted the
  whole record. It now maps to `X` (unspecified) with the raw code
  preserved in `extra_tags`; a missing `DBC` is still a hard error.
- Subfile directory entries with a zero-length region passed
  validation through an off-by-one on the segment-terminator check,
  and non-letter designators were accepted. Lengths below the
  designator + terminator minimum and non-letter designators are now
  rejected.

## [0.3.3] - 2026-10-06

### Fixed

- The `structured` engine failed to build in the v0.3.2 image (and
  any fresh install of the `ocr` extra): `opentelemetry-api` 1.44+
  removed the private `._events` module that `pydantic-ai` 0.8.1 still
  imports, so `import pydantic_ai` raised `ModuleNotFoundError` and
  `/health` reported `structured: false` even with `BLITZID_LLM_*`
  configured. `opentelemetry-api` is now pinned `<1.44` in the `ocr`
  extra until pydantic-ai catches up.

## [0.3.2] - 2026-10-06

### Added

- PDF417 barcode reading for US and Canadian driver's licenses
  (`blitzid[barcode]` extra, zxing-cpp): `BarcodeReader` /
  `BarcodeRecord` / `BarcodeError` decode the back-of-card PDF417 and
  parse the AAMVA DL/ID payload (versions 02–14). The parser validates
  the header's subfile offsets, lengths, and number-of-entries count,
  gates the mandatory fields with per-edition tag maps pinned by
  fixture tests, and keeps every un-mapped tag raw in `extra_tags`.
  The HTTP API gains a `barcode` analysis type and a `/health` flag;
  a missing `barcode` extra degrades to the per-engine `400`.

## [0.3.1] - 2026-10-06

### Fixed

- Container healthchecks (Dockerfile, `docker-compose.yml`,
  `docker-compose.dev.yml`) probe `/api/health`; they still hit the
  pre-`/api` `/health` path and marked v0.3.0 containers unhealthy,
  which timed out the release smoke test's `compose up --wait`.

## [0.3.0] - 2026-10-06

### Changed

- **Breaking (API):** every HTTP API route now lives under the `/api`
  prefix — `/api/analyze`, `/api/jobs/{id}`, `/api/crop`, `/api/verify`,
  `/api/liveness/challenge`, `/api/liveness/session`, `/api/health`.
  The `status_url` returned by `/api/analyze` now points at
  `/api/jobs/{id}`. Update any client before upgrading.
- Deployment hardening in `docker-compose.yml`: the API binds to
  `127.0.0.1` only (no authentication; a TLS proxy must front it),
  Redis gets a 2 GB `noeviction` memory cap as clean 503 backpressure,
  engine weights persist in the `blitzid-models` named volume, both
  services get `mem_limit`s and log rotation, and the queue defaults
  are tuned for the production box (5 concurrent jobs, 100-slot queue,
  10 MB uploads). The CI smoke test matches the loopback binding.

## [0.2.1] - 2026-10-02

### Added

- The dev stack (`docker-compose.dev.yml`) now ships a local llama.cpp
  `llm` service serving Qwythos-9B-v2 (MTP Q5_K_M) in non-thinking
  greedy mode, downloaded once into `./models/llm` and reused; a CUDA
  override (`docker-compose.gpu.yml`) swaps to the GPU build. The API's
  structured extraction defaults to it (internal `http://llm:8080/v1`,
  model `qwythos-9b-v2`); a remote endpoint is a `.env` change away.
- `MRZReader.parse(lines)` parses already-read OCR text lines, and
  `FaceAttributeReader.read_faces(img, faces)` /
  `AntiSpoofReader.read_faces(img, faces)` classify already-detected
  faces, so callers that ran the OCR pass or the detector once reuse
  the result instead of repeating the inference.

### Changed

- The `structured` / `consistency` jobs no longer feed machine-readable
  code-strip lines (lines of `A-Z`/`0-9`/`<`) to the LLM: the code strip
  is parsed deterministically by the `mrz` section, and including it in
  the visual-zone prompt made small models glue code-strip values into
  printed fields (e.g. `document_number` coming back as
  `SPECI20142999999990`).
- The `auto` extraction prompt now classifies by text shape (an MRZ is
  only `A-Z`/`0-9`/`<` lines with no words; text with labels such as
  "Name"/"Surname"/"Personalausweis" is an `id`), so small local
  models stop mistaking visual-zone ID OCR for a machine-readable
  zone.
- `/analyze` jobs now really run each model once per image: the `mrz`
  section parses the `ocr` section's text lines (previously a second
  full RapidOCR pass, ~1 s), and `attributes` / `antispoof` classify
  the `face` section's detections (previously a second and third SCRFD
  pass). Outputs are unchanged.
- Every in-house onnxruntime session (SCRFD, ArcFace, FairFace,
  MiniFASNet) is created with `session.intra_op.allow_spinning=0`
  (`blitzid._models.session_options()`): thread pools no longer
  busy-wait between kernels, which matters when several sessions share
  one process. Measured detect + embed: ~260 ms to ~180 ms, bit-identical
  outputs.
- SCRFD input blobs are built with `cv2.dnn.blobFromImage` (one pass
  instead of a NumPy swap/transpose/normalize chain; bit-identical).
- `create_fast_detector` infers at 480x480 instead of 640x640 (about
  40% less inference time on document images; the default,
  `balanced`, and `accurate` detectors stay at 640x640).

## [0.2.0] - 2026-10-02

### Added

- Challenge-response liveness (`/liveness/challenge` +
  `/liveness/session`): one random action per signup (`turn_head`,
  `smile`, `move_closer`), verified from SCRFD landmarks across three
  frames (`verify_action`, `MotionEvidence`), with one-use short-lived
  challenges. A printed or screen photo cannot perform the action.
- Passive face anti-spoofing (`antispoof` analysis type):
  `AntiSpoofReader` / `AntiSpoofResult` (MiniFASNetV2 weights with a
  pinned digest), scoring each face as live, printed photo, or screen
  photo.

## [0.1.1] - 2026-10-01

### Added

- 1:1 face verification: `FaceVerifier` aligns detected faces to the
  canonical ArcFace template via their five SCRFD landmarks, embeds
  them with the ArcFace recognizer (InsightFace `buffalo_m` recognition
  weights, ~174 MB, 512-d, downloaded on first use into the models dir
  — `BLITZID_MODELS_DIR` when set), and compares the L2-normalized
  vectors by cosine similarity against a decision threshold (default
  `0.4`). API: `verify(image1, image2)` (best face per image),
  `verify_faces(image1, face1, image2, face2)` (reuses detections),
  `embed(image, face=None)`, and static `similarity(e1, e2)`; exports
  `FaceVerifier`, `VerificationResult`, and `FaceVerificationError`
  from the package root. The ArcFace weights load from `model_dir`,
  defaulting to a supplied detector's models directory, else the
  default models dir (`FaceVerifier.model_manager` mirrors the
  detector's). `ModelManager` gained `filename`/`url`/
  `sha256` constructor overrides (SCRFD defaults unchanged) and now
  verifies downloads against a pinned digest (SCRFD and ArcFace both);
  `FaceDetectorDNN` / `FaceVerifier` expose `allow_downloads`;
  `scripts/download_models.py` pre-fetches the recognition weights too.
  Smoke test: `scripts/verify_smoke.py` (specimen ID portrait, rescaled
  copy, and two distinct faces from the conference fixture).
- Face attributes (`age`, `gender`, `race` per face):
  `FaceAttributeReader` / `FaceAttributes` (FairFace weights with a
  pinned digest) and an `attributes` analysis type in the HTTP API.
- Document self-consistency: the `consistency` analysis type
  cross-checks the printed fields against the machine-readable zone
  (`cross_check`, `ConsistencyReport`, `FieldComparison`) and the
  portrait's age band and gender against the birth date and sex
  (`PhotoComparison`), with per-field verdicts and both values.
- LLM-backed structured extraction (`ocr` extra): `StructuredOCRReader`
  rebuilds a typed record from OCR text lines via an OpenAI-compatible
  chat endpoint (pydantic-ai; endpoint via `BLITZID_LLM_BASE_URL` /
  `BLITZID_LLM_API_KEY` / `BLITZID_LLM_MODEL` or the matching
  constructor arguments — all required, no baked-in defaults). Exports `StructuredOCRReader`, `StructuredOCR`,
  and `ExtractedField` from the package root; `pydantic` becomes a core
  dependency for the exported schemas. `document_type` is a closed
  vocabulary (`id`, `plate`, `mrz`, `unknown`); date-named fields come
  back as `datetime.date`; the reader stamps `raw_text` from the actual
  prompt, upper-cases text values itself, and collapses duplicate field
  names to the highest-confidence entry. The endpoint call is bounded
  by `timeout` (default 180 s). `read(texts, kind=...)` selects a
  specialized per-kind prompt (`id` / `plate` / `mrz`, stamping
  `document_type`) or `kind="auto"` for model classification. Optional
  Langfuse tracing of the LLM calls (`langfuse` in the `ocr` extra),
  opt-in via the standard `LANGFUSE_PUBLIC_KEY` /
  `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` environment variables.
  Smoke test: `scripts/structurize_smoke.py` (MRZ lines, specimen ID
  image, specimen license-plate image).

### Changed

- The MRZ reader resolves obvious OCR confusions (0/O, 1/I, 2/Z,
  5/S, 6/G, 8/B) per field alphabet before check-digit validation
  instead of rejecting them; unresolvable input still raises
  `MRZError`. Structured extraction builds its agent per call (a
  reused agent's HTTP client broke on later calls from other threads),
  and one job's sections share detection, OCR, and LLM work.
- `Face.landmarks` now carry subpixel float coordinates (previously
  truncated to integers), so ArcFace alignment uses the detector's full
  keypoint precision. `FaceDetectorDNN.detect_from_array` is public
  (was the private `_detect_from_array`); `ModelError` messages for a
  missing model now name the full path looked up.

## [0.1.0] - 2026-10-01

### Added

- HTTP API (`blitzid[api]` extra: fastapi, uvicorn, python-multipart,
  redis) exposing the analyses as async jobs: `POST /analyze`
  (multipart upload + `types` form field; eager validation with
  422/400/413/415/503), `GET /jobs/{id}` (claim-once results via
  GETDEL — later reads get `410 Gone`; TTL-bounded), `GET /health`
  for orchestration (`503` when the job store is unreachable). Jobs
  run in per-process worker threads bounded by
  `BLITZID_API_MAX_CONCURRENT_JOBS` with per-engine locks; a Redis
  queue (persistence off — RAM only) with an atomically enforced cap,
  TTL, raw-byte job payloads, and token-owned claims: worker
  heartbeats extend the claim lease, a lost claim discards that
  worker's result (the re-claimed worker's result wins), and the
  claim-lease sweeper re-runs only jobs whose worker actually died. Env
  knobs: `BLITZID_API_REDIS_URL`, `BLITZID_API_MAX_UPLOAD_MB`,
  `BLITZID_API_JOB_TTL_SECONDS`, `BLITZID_API_MAX_QUEUED_JOBS`,
  `BLITZID_API_MAX_CONCURRENT_JOBS`, `BLITZID_API_JOB_LEASE_SECONDS`.
- Docker deployment: multi-stage `Dockerfile` (weights baked to
  `/models`, non-root, python-urllib HEALTHCHECK) and
  `docker-compose.yml` (api + RAM-only `redis:8-alpine` with
  persistence disabled). Tag pushes publish
  `ghcr.io/malvavisc0/blitzid` via `.github/workflows/docker.yml`,
  gated on the (now reusable) CI gate plus a compose smoke test that
  submits a real face/ocr/mrz job and polls it to completion.
- PyPI publishing: tag pushes matching the package version build and
  upload the sdist/wheel to PyPI via `.github/workflows/publish.yml`
  (trusted publishing — no API tokens), gated on the same CI matrix.
- `DocumentCropper` / `QualityReport` (reading domain, pure CV):
  locates the largest plausible document quad via Canny edges +
  contour approximation, warps it into an axis-aligned canonical crop
  at the quad's own aspect, and quality-checks it (`document_found`,
  `aspect_ratio` near ID-1/ID-3, `resolution`, `sharpness`,
  `brightness`, side-aware `face_present` — never fails a document).
  Optional `FaceDetectorDNN` injection powers the face check
  (`front` + no face → warn; `back` → not expected) without adding a
  runtime `reading → face` dependency; an optional `detector_lock`
  serializes the check against other users of a shared detector. The
  `POST /crop` API endpoint wraps it: QC verdict plus the canonical
  `crop_base64` JPEG.
- `BLITZID_MODELS_DIR` environment variable: relocates all model-weight
  downloads (SCRFD + RapidOCR) when set; defaults to the platformdirs
  user cache as before. `scripts/download_models.py` pre-fetches all
  weights into a directory (default `models/`) for Docker images.
- `MRZReader` / `MRZRecord` / `MRZError`: ICAO 9303 machine-readable zone
  reading on top of the `ocr` extra. Selects MRZ lines from OCR output
  (30/36/44 chars over the MRZ charset, reassembled by bbox position),
  validates every check digit plus the letter-only fields (document
  code, issuer, nationality — the ones without check-digit protection),
  and parses TD1, TD2, and TD3 layouts. No fuzzy OCR-error correction:
  an unreadable zone raises `MRZError` with the failing field.
  Document numbers longer than their field follow the ICAO
  convention — no printed check digit, overflow at the start of
  `optional_data1` — and are accepted (the composite check digit
  still covers the full number).
- `RapidOCRReader` / `OCRText` and the `blitzid[ocr]` extra: OCR text
  reading for ID documents via RapidOCR (PP-OCR ONNX models on
  onnxruntime CPU). Models download on first use to
  `user_cache_dir("blitzid")/models/rapidocr`; `read()` returns text
  lines sorted by confidence. Core installs stay OCR-free.
  `scripts/ocr_demo.py` demonstrates the reader from the CLI.
- `detect_face_landmarks()`, returning the new frozen `Face` dataclass
  (`bbox`, `confidence`, `landmarks`). SCRFD decodes its 5-point keypoint
  head — right eye, left eye, nose tip, right mouth corner, left mouth
  corner — previously discarded. Existing `detect_face()` tuples are
  unchanged.
- Positive-path tests on repo image fixtures: the specimen ID card (exactly
  one face — its portrait) and the 1927 conference photo (29 people). Also
  fails fast with `ModelError` on an unexpected SCRFD ONNX output layout.
- Public `FaceDetectorDNN.cache_enabled` property (scripts no longer read
  the private `_cache` attribute).
- `face_detector_demo.py` validates `--run` demo names and exits with the
  valid set on typos; cache CLI knobs are documented as custom-preset-only.
- Detection caching with configurable LRU cache.
- Multi-scale detection for improved recall on small faces.
- Typed package (`py.typed` marker).

### Changed

- Replaced the SSD ResNet-10 Caffe detector with **SCRFD-2.5G** (InsightFace
  `buffalo_m` ONNX weights) running on **onnxruntime CPU**. OpenCV 5 removed
  the Caffe importer; inference now fails fast with `ModelError` instead of
  falling back to other models or providers.
- `FaceDetectorDNN` gains a `det_size` parameter (default `640x640`, multiples
  of 32) and letterboxes input images so detections map back to original image
  coordinates without aspect distortion.
- `DetectionMetrics.backend` now reports `"ONNXRuntime"`.
- `detect_faces_batch()` now omits failed images from the result dict; an
  empty list always means "processed, zero faces". Failed images are still
  logged. Previously failures were indistinguishable from legitimate
  zero-face results.
- `DetectionMetrics.faces` now carries `Face` records (landmarks
  accessible) instead of legacy `(x, y, w, h, confidence)` tuples.
  **Breaking** for consumers unpacking metrics entries as tuples.
- Cache hits report real elapsed cache-lookup time in
  `DetectionMetrics.processing_time` instead of a hardcoded `0.0`.
- `scales` runs exactly as configured: `_normalize_scales` no longer
  silently injects a `1.0` pass, so `scales=(1.5,)` costs one inference,
  not two.
- Model downloads stream to a `.tmp` file in 64 KB chunks instead of
  reading the whole file into memory; the socket timeout now bounds the
  transfer.

### Fixed

- Model download no longer raises `ModelError` after a successful transfer:
  the post-download size log stat'ed the already-renamed `.tmp` file. Only
  affected fresh installs (cached models never re-downloaded).
- Detection cache keys now cover image `shape` and `dtype` in addition to
  pixel bytes — arrays sharing byte content but differing in layout no
  longer collide on one cached result.
- Restored the 10000px `MAX_DIMENSION` guard in image validation, lost in
  the SCRFD migration; oversized inputs fail fast with `ImageError`
  instead of allocating multi-GB arrays.
- `midv500_face_test.py` face counts now match the crops actually
  considered for saving when `--max-faces-per-image` truncates the list.

### Removed

- The DeepFace backend entirely: `FaceDetectorDeepFace`,
  `blitzid[deepface]` extra, the `deepface`/`tf-keras` dependencies,
  `tests/test_deepface.py`, and the `analyze()` API. SCRFD via onnxruntime
  is the single detection backend.
- CUDA backend support: `require_cuda` parameters, the CUDA/CPU auto-fallback
  chain in `ModelManager.load_network`, the `CUDAConfigError` alias, and
  `scripts/cuda_diagnostics.py`.
- Dead dataset-annotation helpers in `scripts/midv500_download.py` with zero
  call sites (`list_annotation_paths_recursively`, `calculate_intersect_area`,
  `get_bbox_inside_image`).
- `FaceDetectorDNN.backend_type` compat alias (superseded by `backend`).

[0.5.0]: https://github.com/TeneqConsulting/BlitzID/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/TeneqConsulting/BlitzID/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/TeneqConsulting/BlitzID/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/TeneqConsulting/BlitzID/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/TeneqConsulting/BlitzID/compare/v0.3.6...v0.4.0
[0.3.6]: https://github.com/TeneqConsulting/BlitzID/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/TeneqConsulting/BlitzID/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/TeneqConsulting/BlitzID/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/TeneqConsulting/BlitzID/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/TeneqConsulting/BlitzID/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/TeneqConsulting/BlitzID/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/TeneqConsulting/BlitzID/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/TeneqConsulting/BlitzID/compare/v0.1.0...v0.2.1
[0.1.0]: https://github.com/TeneqConsulting/BlitzID/releases/tag/v0.1.0
