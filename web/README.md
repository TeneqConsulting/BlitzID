# BlitzID website and hosted dashboard

The public site and the hosted product:

- Landing, login, legal pages, and one `/docs` page with the quickstart and the
  interactive Scalar reference.
- Google/GitHub OAuth, personal organizations, and signed sessions.
- API keys (create once, rotate, revoke) with plan limits and audit rows.
- A Free plan by default (100 requests/month, 10/minute, 1 key), with paid
  Starter ($20/month, 2,500 requests, 60/minute, 1 key), Pro ($80/month,
  12,500 requests, 300/minute, 5 keys), and Scale ($300/month, 50,000 requests,
  600/minute, 10 keys) upgrades through Stripe Checkout and the Customer Portal.
  Every plan includes all hosted API analyses.
- Usage for the current month, read from `usage_daily`.
- `/dashboard/playground`: real ID checks from the browser with a
  short-lived, free Playground key in a hidden per-user `Playground`
  organization on a bounded `playground` plan (20 runs per user per day).
  Run against a built-in sample ID in one tap, or capture a document,
  selfie, and liveness challenge with the camera.

Self-hosting the API does not require any of this: `docker-compose.yml`
runs only the API stack (`api`, `redis`, `models`, `logs`). The hosted
website and dashboard are deployed only through `docker-compose.coolify.yml`.

```
web/
  alembic.ini
  migrations/          # schema owned by the web app
  app/
    main.py            # app, sessions, middleware, routes, health
    config.py          # environment settings
    db.py models.py    # SQLAlchemy/Postgres
    auth.py            # OAuth providers, sessions, CSRF, provisioning
    keys.py plans.py   # key format/hash/status, plan limits
    billing.py         # Stripe adapter, entitlements, event handling
    cache.py           # Redis key-cache invalidation shared with the API
    audit.py
    routes/            # pages, docs, auth, dashboard, billing, webhooks
    templates/         # public + dashboard/key templates
    static/            # app.css, app.js, fonts, images, baked docs assets
  tests/
  Dockerfile
```

`app/static/passport-specimen.webp` is a web-sized copy of
`images/td3_passport_specimen.jpg` — an ICAO sample data page with
synthetic content (no real person), attributed in `images/README.md`.
`app/static/nl_td1_id_specimen.jpg` and
`app/static/nys_driver_license_sample.webp` are copies of the sample
fixtures in `images/`, attributed there too, used by the Playground.

## Local development

The docs pages need two generated files in `app/static/`: the OpenAPI schema
(from the API source) and the Scalar bundle. Neither is committed.

```bash
# from the repo root
uv run python scripts/export_openapi.py web/app/static/openapi.json
curl -L -o web/app/static/scalar.js \
  https://cdn.jsdelivr.net/npm/@scalar/api-reference@1.83.0/dist/browser/standalone.js

# from the repo root; this loads the root .env
uv sync --project web
uv run --project web alembic upgrade head  # SQLite by default: ./web.db
PYTHONPATH=web uv run --env-file .env --project web uvicorn app.main:app --reload --port 18081
```

Open <http://localhost:18081/>, `/docs`, and `/login`.

Without OAuth credentials the login page has no sign-in button, so you cannot
create an account or API key locally yet. To sign in locally, create
Google/GitHub OAuth apps with the redirect URI
`http://localhost:18081/auth/callback/{provider}` and set the four
`GOOGLE_*`/`GITHUB_*` variables. For real billing, set the Stripe variables and
forward webhooks with the same event list the Compose listener uses:

```bash
stripe listen \
  --events checkout.session.completed,customer.subscription.created,customer.subscription.updated,customer.subscription.deleted,invoice.paid,invoice.payment_failed \
  --forward-to localhost:18081/webhooks/stripe
```

With the Docker dev stack, use the built-in `stripe` profile described below.

For local no-charge preview billing, set `ENVIRONMENT=development` and
`BLITZID_WEB_LOCAL_BILLING=1` in the root `.env` before `uv run uvicorn`. Accounts without a
Stripe customer can then upgrade from the Free plan to Starter, Pro, or Scale
and switch between paid plans locally without a charge. They can also cancel
the preview plan immediately without deleting their account or keys; the
organization returns to the Free plan. These shortcuts are disabled in
production, whenever `BLITZID_WEB_LOCAL_BILLING` is unset, and whenever
`STRIPE_SECRET_KEY` enables real Stripe billing.

### Stripe sandbox in the Docker dev stack

`docker-compose.dev.yml` can forward a Stripe sandbox's webhooks into the
website with the Stripe CLI through the optional `stripe` Compose profile. Put
the sandbox secret key (`sk_test_...`) and the three price IDs in the root
`.env`, then fetch the listener's webhook signing secret once:

```bash
docker compose -f docker-compose.dev.yml --profile stripe run --rm --no-deps -T stripe listen --print-secret
```

Set the printed `whsec_...` as `STRIPE_WEBHOOK_SECRET` in the root `.env` (use
the listener's secret, not a Dashboard webhook destination's secret), then
start the stack with the profile:

```bash
docker compose -f docker-compose.dev.yml --profile stripe up --build
```

The service forwards `checkout.session.completed`,
`customer.subscription.created`/`updated`/`deleted`, `invoice.paid`, and
`invoice.payment_failed` to `http://web:8080/webhooks/stripe`. It keeps the
fixed `STRIPE_DEVICE_NAME` (default `blitzid-dev`) so the signing secret
survives container restarts; re-run `--print-secret` if the sandbox, API key,
or device name changes. Configure the sandbox's Customer Portal (prices, plan
switching, cancellation) as described below before testing upgrades.

API keys are created from the dashboard after sign-in. New workspaces start on
Free (100 requests/month, 10/minute, 1 key); the local preview billing flags
above let the dashboard activate Starter (2,500 requests/month, 60/minute,
1 key), Pro (12,500 requests/month, 300/minute, 5 keys), or Scale (50,000
requests/month, 600/minute, 10 keys) without a charge.
Enterprise (unlimited requests) is contract-managed and not selectable locally,
and there is no per-key custom quota or key-management CLI. For local API work
without accounts or quotas, use the self-hosted API stack (`docker-compose.yml`).
For the full hosted application locally, use `docker-compose.dev.yml`: it runs
this website plus PostgreSQL, Redis, migrations, models, and the authenticated
API with production-shaped key and quota enforcement. Use
`http://localhost:8001` for the website and `http://localhost:17800/docs` for
the API documentation.

In Stripe's default Customer Portal configuration, enable **Switch plan** and
add all three configured monthly prices. Configure proration and effective timing
there. Disable **Subscription pause**: paused subscriptions serve Free limits
until resumed, and this product's flow is pause-free. **Upgrade plan** (Free) or **Change plan** (paid) shows the available plans. Selecting **Switch to Scale**,
**Switch to Pro**, or **Switch to Starter** opens Stripe to confirm the change to the existing
subscription. Existing keys and calendar-month history are retained; a new
quota window starts when the new limits take effect. **Manage billing** opens the
portal for payment methods and invoices.

Enable **Cancel subscriptions** in the default Stripe Customer Portal and
select **At the end of the billing period**. **Cancel plan** opens Stripe's
confirmation for the existing subscription. The `customer.subscription.updated`
and `customer.subscription.deleted` webhooks sync the scheduled end date and
final status. API access continues on the paid plan until the scheduled end
date, then the organization returns to the Free plan and keys stay valid
within Free limits; login and invoice history remain available. Run
`alembic upgrade head` against the shared database before updating the hosted
API so it can enforce scheduled cancellation dates.

The Stripe price IDs must match the published `PLANS` amounts ($20 Starter,
$80 Pro, $300 Scale). When changing published prices, create new Stripe prices and
update `STRIPE_PRICE_STARTER_MONTHLY`, `STRIPE_PRICE_PRO_MONTHLY`, and
`STRIPE_PRICE_SCALE_MONTHLY`; the Customer Portal and plan switching read those IDs.
Leave pause disabled in the portal configuration.

Stripe Checkout collects the billing address, optional company name, and
optional VAT/tax ID where supported. Stripe generates subscription invoices.
Keep **Invoice history** visible in the portal and let customers update their
name, billing address, and tax ID for future invoices. Before taking payments,
configure your seller details, invoice tax IDs, and applicable Stripe Tax
registrations, and verify a business invoice in a Stripe sandbox. Keep purchase
orders and payment terms sales-assisted through Stripe Invoicing; paying a
standalone invoice does not automatically activate a BlitzID subscription.

Both docs assets are baked into the Docker image at build time, so the deployed
schema always matches the API release in the same build context.

## Settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite+pysqlite:///./web.db` | Postgres in production (`postgresql+psycopg://…`) |
| `SESSION_SECRET` | random per process | Signs the session cookie; required in production (32+ chars, no placeholders) |
| `APP_BASE_URL` | `http://localhost:18081` | OAuth redirect base and Stripe return URLs; Coolify derives it from `BLITZID_WEB_DOMAIN` |
| `BLITZID_API_PUBLIC_URL` | `https://api.blitzid.io` | API origin used by the Playground's browser calls and page CSP `connect-src`; Coolify derives it from `BLITZID_API_DOMAIN`, dev Compose sets `http://localhost:17800` |
| `REDIS_URL` | `redis://localhost:6379/0` | API-key cache invalidation; Compose passes it to the API as `BLITZID_API_REDIS_URL` |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | empty | Enables Google OIDC |
| `GITHUB_CLIENT_ID` / `GITHUB_CLIENT_SECRET` | empty | Enables GitHub OAuth |
| `STRIPE_SECRET_KEY` | empty | Enables checkout/portal |
| `STRIPE_WEBHOOK_SECRET` | empty | Verifies `/webhooks/stripe` |
| `STRIPE_PRICE_STARTER_MONTHLY` | empty | $20/month price ID |
| `STRIPE_PRICE_PRO_MONTHLY` | empty | $80/month price ID |
| `STRIPE_PRICE_SCALE_MONTHLY` | empty | $300/month price ID |
| `ENVIRONMENT` | `production` in Coolify compose | `production` forces secure cookies; local `uv run` defaults to `development` |
| `BLITZID_WEB_LOCAL_BILLING` | off | Enables no-charge plan activation in development |
| `BLITZID_WEB_OPENAPI_PATH` | `app/static/openapi.json` | Bundled schema path |
| `BLITZID_WEB_VERSION` | `0.0.0` | Reported by `/healthz` |

The Compose `stripe` listener also reads `STRIPE_DEVICE_NAME` (default
`blitzid-dev`) to pin its CLI device name and webhook signing secret; the
website itself does not read it.

Hosted API enforcement (API service):

```dotenv
BLITZID_SAAS_DATABASE_URL=postgresql://...
BLITZID_API_AUTH_REQUIRED=1
BLITZID_API_CORS_ORIGINS=https://blitzid.io
```

`BLITZID_API_CORS_ORIGINS` is read by the API service (comma-separated
browser origins allowed to call it directly; default ports are normalized
and `*` allows any origin; dev Compose sets the two `localhost:8001`
origins, Coolify derives it from `BLITZID_WEB_DOMAIN`). Requests without
an `Origin` header are unchanged.

## Docker

The website image is built from `web/Dockerfile` and ships only in the hosted
Coolify deployment (`docker-compose.coolify.yml`). To verify the image
locally:

```bash
docker build -f web/Dockerfile -t blitzid-web:dev .
```

Set `SESSION_SECRET` for anything you sign into. Production refuses to
start without a strong random value (at least 32 characters, no
placeholders; generate one with `openssl rand -hex 32`); development falls
back to a per-process random key.

The Dockerfile has two stages: a schema stage that installs the API project
and runs `scripts/export_openapi.py` (no model weights or Redis needed), and a
runtime stage that installs only the web dependencies, downloads the pinned
Scalar bundle, and runs `alembic upgrade head` before Uvicorn.

## Deploy (Coolify)

On a `v*` tag, `.github/workflows/docker.yml` builds and pushes
`ghcr.io/teneqconsulting/blitzid` and `ghcr.io/teneqconsulting/blitzid-web`.
Before a manual release, wait for both packages to publish and pre-pull them
on the Coolify server (Coolify → Servers → Terminal, or SSH) so the deploy
does not spend the maintenance window downloading:

```bash
docker pull ghcr.io/teneqconsulting/blitzid:v0.8.0
docker pull ghcr.io/teneqconsulting/blitzid-web:v0.8.0
```

Then set `BLITZID_IMAGE_TAG=v0.8.0` in Coolify and deploy. Leave
`BLITZID_WEB_IMAGE_TAG` unset unless you intentionally pin it too, and leave
`BLITZID_MODELS_IMAGE_TAG` pinned to the first release whose weights you need
so the one-shot `models` service is not recreated on every app release; bump
it and run the downloader manually (`docker compose -f docker-compose.coolify.yml run --rm models`) only when weights, the download script, or the OCR model-type settings (`BLITZID_OCR_MODEL_TYPE`, `BLITZID_OCR_FALLBACK_MODEL_TYPE`) change.
When deploying automatically from CI, pre-pull in a server step or accept the
registry pull inside the deploy; keep the previous image locally for rollback.
To trigger a Coolify deployment from CI, set the repository variable
`COOLIFY_DEPLOY_ENABLED=true`, secrets `COOLIFY_WEBHOOK` (the full Coolify
deploy hook URL, including its UUID) and `COOLIFY_TOKEN`, and optionally
`PUBLIC_WEB_URL` and `PUBLIC_API_URL` for non-default public origins. The hook
does not set or update the Coolify image tag; arrange for the release tag to
be set before the hook runs, or use the manual release path. CI checks both
public endpoints for the expected release rather than accepting an old deployment.

Use `docker-compose.coolify.yml` for the Coolify resource — a pull-only
file that joins the external Caddy proxy network (`coolify` by default), publishes no host ports, and
routes `BLITZID_WEB_DOMAIN` to `web:8080` and `BLITZID_API_DOMAIN` to
`api:8000` through Coolify's Caddy labels. On the target server, verify that
the proxy is **Caddy**, not Coolify's default Traefik, and is attached to
that network. Set `BLITZID_PROXY_NETWORK` only if the proxy uses a different
existing network. Enable **Raw Compose deployment**
so Coolify runs the file verbatim. Do not use `docker-compose.yml` (the
API-only self-hosted stack) or `docker-compose.dev.yml`.

Set `POSTGRES_PASSWORD` and `SESSION_SECRET` (generate each with
`openssl rand -hex 32` for a fresh install), set `BLITZID_WEB_DOMAIN`
to the HTTPS web origin and `BLITZID_API_DOMAIN` to the API's HTTPS
origin; `APP_BASE_URL`, CORS, and the Playground API origin derive from
them unless overridden. `BLITZID_IMAGE_TAG` and
`BLITZID_MODELS_IMAGE_TAG` are required; use the published `v*` tag (keep
`BLITZID_MODELS_IMAGE_TAG` pinned across app releases). Existing deployments
upgrading to the pinned downloader must add `BLITZID_MODELS_IMAGE_TAG`
before their first deploy with this change. Keep existing
database credentials, session secret, and volume names on upgrades. The hosted file always enforces API
keys and keeps Langfuse tracing off. Configure at least one OAuth provider
for sign-in, all five Stripe variables for paid billing (secret key, webhook
signing secret, and the three price IDs; startup fails fast when billing is
partially configured), and the optional
`BLITZID_LLM_*` trio only for an approved hosted model endpoint. Verify
the Stripe webhook and portal in test mode before enabling paid plans.
Make both GHCR packages public or authenticate Coolify to GHCR.

The file is capped for an 8 vCPU / 16 GB server: API 8g, Redis 2.5g,
Postgres 2g, web 768m; add 4–8 GB swap because model loading peaks before
steady state. API concurrency defaults to 2 jobs, 4 OpenCV/branch/OCR
threads, 2 OCR readers, and 2 LLM calls; raise with matching CPU/memory
headroom.

A raw Compose deploy stops and replaces changed containers in place, so it
is not zero-downtime; `web` and `api` get `stop_grace_period` and Caddy
active health checks/retries to shorten the gap, but for zero-downtime
releases deploy `web` and `api` as standalone Coolify Docker Image resources
with rolling updates, keep Postgres and Redis outside the per-release
stack, and run backward-compatible migrations before switching traffic.
Redis is intentionally RAM-only: never let a deploy recreate its container
while jobs are queued, or queued jobs are lost. Keep `POSTGRES_PASSWORD`
URL-safe (or provide percent-encoded `BLITZID_DATABASE_URL` and
`BLITZID_SAAS_DATABASE_URL` overrides), because it is embedded in URLs.
The API health check requires the core engines (`BLITZID_API_HEALTH_REQUIRE_ENGINES`)
so a rolling proxy will not route to a degraded container.

## Checks

```bash
cd web
uv run ruff check app tests
uv run ruff format --check app tests
uv run mypy .
DATABASE_URL=sqlite+pysqlite:///./ci.db uv run alembic upgrade head
DATABASE_URL=sqlite+pysqlite:///./ci.db uv run alembic check
uv run pytest
```

## Routing

Route `blitzid.io` to the `web` service (`web:8080` through Coolify's Caddy
labels). Keep `api.blitzid.io` routed to the separate `api`
service. Set `ENVIRONMENT=production` and `APP_BASE_URL=https://blitzid.io` on
the web service. Register `https://blitzid.io/auth/callback/google` and
`https://blitzid.io/auth/callback/github` in the respective OAuth apps, and use
`https://blitzid.io/webhooks/stripe` for the web's Stripe endpoint. In the
Stripe Dashboard (live mode), subscribe that endpoint to
`checkout.session.completed`, `customer.subscription.created`,
`customer.subscription.updated`, `customer.subscription.deleted`,
`invoice.paid`, and `invoice.payment_failed`, then put **that endpoint's**
signing secret in `STRIPE_WEBHOOK_SECRET` (the CLI listener secret in a local
`.env` will not verify Dashboard webhooks). Configure the live Customer Portal
with the three live prices, plan switching, cancellation at period end,
subscription pause disabled, customer updates/invoice history, and return link
`https://blitzid.io/dashboard`.

The session cookie is host-only. HTML responses are `no-store` because the
shared header shows the session's navigation and logout form; the one-time key
page is never cached. Keep `/static/` and `/openapi.json` cacheable as usual.
The web container serves the schema locally, so docs don't need to reach the
API at runtime. API and website logs are written to rotating files in the
shared `blitzid_logs` volume (`api.log`, `web.log`, plus start/model logs);
a lightweight `logs` service deletes files older than 14 days and container
runtime stdout logging is disabled for the stack.

## Contacts

User support: `support@teneq.co`. Enterprise and commercial inquiries:
`sales@teneq.co`. Legal and DPA matters: `legal@teneq.co`.
