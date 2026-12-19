# Launch Readiness Review: Billing/Revenue and Security/Abuse

- Review date: 2026-12-19 (fact-checked and revised against the code the same day)
- Revision reviewed: `c5f2c39` (`v0.6.2`)
- Scope: web billing/entitlements/account lifecycle, API authentication and
  rate/quota enforcement, the Stripe webhook entry point, and the related
  tests, configuration, and legal pages.
- Verdict: **not ready to launch** while the blocker items below are open.

Severity levels used throughout:

- **Blocker** — must be fixed before public launch or before taking real
  payments/traffic.
- **Major** — material revenue, abuse, or customer-impact risk that should be
  fixed before launch.
- **Minor** — correctness or completeness gap worth tracking, but not by
  itself a launch gate.

Every code reference below was re-verified against `c5f2c39`, and the
affected suites were re-run at that revision: `web/tests` (128 passed) and
`tests/test_api_auth.py` + `tests/test_limits.py` (49 passed). The findings
stand; a few details were corrected in this revision of the document (noted
inline where relevant).

> **Fix status (2026-12-19, same day):** all nine findings have since been
> implemented and verified on top of `c5f2c39` — web suite 156 passed,
> API suite 807 passed, `ruff`/`mypy`/`alembic check` clean for both
> packages. Where each fix landed:
>
> - **B1** — `organizations.stripe_subscription_id` (migration
>   `c8d2a6f0b3e9`), subscription and invoice event guards in
>   `web/app/billing.py` (missing ids fail closed once an org has adopted
>   a subscription).
> - **B2** — `assign_plan(..., force=)` plus reactivation detection in
>   `apply_subscription()` and the local checkout route.
> - **B3** — `cancel_subscription()` / `cancel_customer_billing()` on the
>   billing gateway; deletion-time cleanup in `delete_account()`; orphaned
>   checkout cancel in `_apply_checkout_completed()` whose failures
>   propagate so Stripe retries.
> - **B4** — `unpaid` keeps the paid plan in `apply_subscription()`,
>   blocks checkout in `can_checkout()`, starts a fresh Free-floor budget,
>   and shows payment recovery in the dashboard template (Option A).
> - **B5** — `grace_until`, `plan_changed_at`, `usage_base`,
>   `stripe_subscription_id` added to the account export.
> - **S1** — `web/app/body_limit.py` installed in `create_app()`.
> - **S2** — `keyprefixes` Redis set replaced atomically at startup with
>   a readiness marker, dashboard register/unregister, API membership
>   check, and a distinct `auth_rate_limited` error code.
> - **S3** — per-minute counter keyed `rl:{org_id}:{minute}`.
> - **S4** — production startup rejects placeholder/short
>   `SESSION_SECRET`; `.env.example` ships empty values.

## Executive summary

| ID | Severity | Area | Issue |
| --- | --- | --- | --- |
| B1 | Blocker | Billing | A late `customer.subscription.deleted` (or `updated`) event for a replaced subscription downgrades a newly reactivated paid organization, because nothing records which Stripe subscription the org is on. |
| B2 | Blocker | Billing | Re-buying the same plan after the paid period ends does not reset `plan_changed_at`/`usage_base`, so the customer pays for a cycle that is already out of quota. |
| B3 | Blocker | Billing | Account deletion never touches Stripe: a pending checkout or live subscription keeps billing a customer whose organization (and self-service way to cancel) no longer exists. |
| B4 | Major | Billing | An `unpaid` subscription is downgraded to Free locally but still counts as live in Stripe, so the dashboard's Upgrade buttons always fail with "already". |
| B5 | Minor | Billing/privacy | The account export omits billing fields the Privacy Notice says are stored, including `grace_until`. |
| S1 | Blocker | Security/abuse | The unauthenticated Stripe webhook buffers the whole request body before checking the signature, allowing trivial memory-exhaustion of the single web process. |
| S2 | Blocker | Security/abuse | One global cap on cache-miss key lookups can be exhausted with unauthenticated random keys, so valid API keys get `429` on their next cache refresh. |
| S3 | Blocker | Security/abuse | Per-minute rate limits are keyed per API key, not per organization, so an org multiplies its published limit by its key count (5x normally, 10x during Pro rotation overlap). |
| S4 | Major | Security/config | `.env.example` ships `change-me` secrets and production startup only requires `SESSION_SECRET` to be non-empty, so a copied example config is silently accepted in production. |

These items are independent of each other. The existing tests pass because
they cover the single-key, single-subscription happy paths only; each finding
below names the tests that would need to grow to catch it.

---

## Part 1 — Billing and revenue issues

### B1. A stale subscription event can cancel a paying customer

**Severity:** Blocker
**Where:** `web/app/models.py:68-85`, `web/app/billing.py:43-49`, `:418-451`,
`:463-478`, `:481-493`, `:496-552`, `web/app/routes/webhooks.py:27-55`

#### What happens

The organization table stores *a Stripe customer id and one mutable snapshot*
of that customer's billing state. It never stores *which subscription* is
driving the plan. Stripe delivers events at least once and does not guarantee
ordering, so a late event for a subscription the customer already replaced is
processed as if it were current — and it downgrades or overwrites the paying
plan.

#### The details

- `Organization` has `stripe_customer_id`, `plan`, `subscription_status`,
  `current_period_end`, `cancel_at`, `grace_until`, `plan_changed_at`, and
  `usage_base` — but no subscription id (`web/app/models.py:68-85`).
- `SubscriptionSnapshot` carries only `status`, `price_id`,
  `current_period_end`, `customer_id`, and `cancel_at`
  (`web/app/billing.py:43-49`); `snapshot_from_object()` discards the
  object's `id` (`web/app/billing.py:463-478`).
- `apply_event()` resolves the organization purely from
  `event.object["customer"]` (`web/app/billing.py:481-493`,
  `_org_for_customer()` at `:526-532`).
- On `customer.subscription.deleted`, the event's snapshot is applied with no
  check of *which* subscription was deleted (`web/app/billing.py:543-545`).
- On `created`/`updated`, the event's subscription id is used only to fetch
  the current state from Stripe; nothing compares it to the subscription the
  org is actually on (`web/app/billing.py:546-552`).
- Any unusable status (`canceled`, `incomplete`, `incomplete_expired`,
  `unpaid`) on a non-Enterprise organization calls `downgrade_to_free()`,
  which resets the plan to Free, clears the billing fields, and stamps a new
  budget (`web/app/billing.py:418-424`, `:431-433`).
- De-duplication is by Stripe event id only (`StripeEvent` at
  `web/app/models.py:124-129`, `web/app/routes/webhooks.py:34-44`). That
  correctly absorbs Stripe's redeliveries — Stripe keeps the same event id
  across retries — but it cannot recognize an event that belongs to a
  subscription the org no longer uses.

#### How it plays out

1. An organization is on Starter with Stripe subscription `sub_1`, scheduled
   to cancel at period end.
2. The period ends. Until the webhook lands, the org is served on the Free
   floor while `org.plan` still says `starter`
   (`effective_plan()`, `web/app/entitlement.py:51-78`).
3. The customer re-subscribes to Pro. Stripe creates `sub_2`;
   `checkout.session.completed` arrives, `_apply_checkout_completed()`
   fetches `sub_2` and applies Pro/active with a fresh budget
   (`web/app/billing.py:496-523`). So far, correct.
4. The `customer.subscription.deleted` event for `sub_1` — emitted earlier
   but delivered late — now arrives. Its event id has never been seen, so
   de-duplication does not apply, and no code knows `sub_1` is no longer
   the org's subscription.
5. The deleted object's status is `canceled`, so `apply_subscription()` calls
   `downgrade_to_free()`: `plan` and `subscription_status` become `free`, the
   billing fields are cleared, a new Free budget is stamped, and the API key
   cache is invalidated (`web/app/routes/webhooks.py:54-55`).
6. The customer is now on a Free dashboard while Stripe keeps billing
   `sub_2`.

The same missing identity check lets a late `updated` event for the old
subscription do the equivalent damage: the code fetches the old subscription's
*current* (canceled) state and applies it over the new plan
(`web/app/billing.py:546-552`).

#### Why the tests miss it

`test_webhook_subscription_uses_fetched_current_state`
(`web/tests/test_saas.py:1807-1843`) verifies that one subscription's event
uses the fetched state rather than the event body — but it only ever models a
single subscription. `test_webhook_activates_and_is_idempotent`
(`web/tests/test_saas.py:1586`) replays the same event id. `FakeBilling`
(`web/tests/test_saas.py:78-147`) returns the same shared snapshot for every
`fetch_subscription()` call regardless of the id, so two subscriptions are
indistinguishable in tests.

#### Impact

- A customer who re-subscribes after a cancellation can be silently
  downgraded by an in-flight event for the old subscription: lost paid
  service, API access cut to the Free quota, support and refund cost, churn.
- Stripe keeps charging `sub_2` while the app shows Free — direct
  billing-support and chargeback exposure.
- The downgrade also stamps a fresh Free budget and evicts the API key cache,
  so enforcement picks up the wrong state immediately.

#### Fix (grounded in this codebase)

1. Add a nullable `stripe_subscription_id` column to `Organization` (an
   Alembic migration under `web/migrations/`; CI already runs
   `alembic upgrade head` and `alembic check` on the web package, so the
   migration path is established). Add `subscription_id` to
   `SubscriptionSnapshot` and populate it from `obj["id"]` in
   `snapshot_from_object()`.
2. Persist the subscription id where the app already has it:
   `_apply_checkout_completed()` holds `obj.get("subscription")` at
   `web/app/billing.py:516` — store it on the org there (this makes the
   new checkout authoritative for the id, so a re-purchase supersedes the old
   one), and likewise when a `created`/`updated` event is accepted.
3. In `_apply_subscription_event()` (`web/app/billing.py:535-552`), ignore
   subscription events whose `event.object["id"]` does not match the stored
   id — except when the org has no stored id yet (first adoption).
4. `invoice.paid` / `invoice.payment_failed` mutate `grace_until`
   (`web/app/billing.py:555-562`, `:579-582`) and are resolved by customer
   only; apply the same subscription-id guard there once invoice objects can
   be tied to a subscription.
5. Note that checkout already tags subscriptions with the org id
   (`subscription_data.metadata.org_id`, `web/app/billing.py:288`); the
   stored id is the local mirror of that link.
6. Regression tests: late `deleted` for `sub_1` after
   `checkout.session.completed` for `sub_2`; late `updated` for the old
   subscription; redelivery of an already-processed event id; an org with no
   stored id adopting its first subscription. `FakeBilling` needs to return
   per-id snapshots for these.

---

### B2. Re-buying the same plan after fallback leaves the quota already spent

**Severity:** Blocker
**Where:** `web/app/billing.py:89-95`, `:427-451`, `:496-523`,
`web/app/routes/billing.py:62-69`, `web/app/entitlement.py:132-195`,
`src/blitzid/api/_auth.py:169-209`, `:477-506`

#### What happens

While the org sits on the Free floor after its paid period ended, the stored
plan name still says Starter/Pro. When the customer re-purchases *that same
plan*, `assign_plan()` sees "no change" and returns early — so the new paid
cycle keeps the old budget window and inherits all usage metered since then.
The customer pays and is immediately over quota.

#### The details

`assign_plan()` (`web/app/billing.py:89-95`):

```python
if org.plan == plan:
    return
org.plan = plan
org.plan_changed_at = datetime.now(UTC)
org.usage_base = month_requests(db, org.id, org.plan_changed_at)
```

- On webhook activation, `apply_subscription()` calls
  `assign_plan(db, org, plan)` (`web/app/billing.py:438-439`); local checkout
  does the same (`web/app/routes/billing.py:63`).
- The budget consumed is computed from `plan_changed_at` + `usage_base`
  (`budget_since()`/`budget_used()` in `web/app/entitlement.py:132-195`,
  mirrored in `src/blitzid/api/_auth.py:169-209`), and the API's Redis quota
  counter is keyed on that same anchor (`_quota_key()` /
  `_budget_anchor()` at `src/blitzid/api/_auth.py:477-486`).
- `can_checkout()` allows a new checkout exactly in this fallback state
  (`web/app/billing.py:98-103`), so the scenario is reachable through the
  normal dashboard flow.

#### How it plays out

1. An org on Starter has `plan_changed_at` from its original signup and a
   `usage_base` from that date. The subscription ends; the org is served at
   the Free floor while `org.plan` stays `"starter"`.
2. The customer buys **Starter again**. `checkout.session.completed` applies
   the new active snapshot; `assign_plan(db, org, "starter")` sees
   `org.plan == "starter"` and returns without touching
   `plan_changed_at`/`usage_base`.
3. The new cycle inherits the old budget:
   - If `plan_changed_at` was earlier in the *same* month, `budget_used()`
     returns `month_total - usage_base`. With `usage_base = 0` from the
     original signup and 1,000 requests metered at the Free floor, that is
     1,000 — exactly Starter's monthly quota, so the first request after
     paying returns `429 quota_exceeded`.
   - If `plan_changed_at` was in an *earlier* month, `budget_used()` returns
     the whole month's usage, which can equally exhaust the new quota.
   - The API Redis quota key still contains the old anchor, so the old
     counter keeps being used instead of a fresh budget.
4. The local billing preview path has the same hole:
   `start_checkout()` calls `assign_plan()` directly after serving the org
   on Free (`web/app/routes/billing.py:62-69`).

Ordinary monthly renewal is *not* affected: `budget_used()` already resets at
calendar-month boundaries without needing `plan_changed_at` to move. The bug
is specific to opening a new subscription cycle after an ended/fallback
state.

#### Why the tests miss it

`test_assign_plan_stamps_a_fresh_budget_base`
(`web/tests/test_billing.py:99-126`) explicitly asserts that a second
`assign_plan(db, org, "free")` leaves `plan_changed_at`/`usage_base`
unchanged. That no-op is right for duplicate downgrades — and it is exactly
what hides the reactivation bug. No test covers paid plan → Free fallback →
checkout of the same plan; the local checkout tests
(`web/tests/test_saas.py:1420`, `:1484`) start from Free and buy
Starter/Pro, never the same plan twice.

#### Impact

A customer who fixes an ended subscription by paying again can receive a paid
plan that is already out of quota until the next calendar month. The first
paid cycle is wasted — a high-risk refund/support/churn scenario.

#### Fix (grounded in this codebase)

- Make `assign_plan()` able to force a fresh budget (e.g. a `force=False`
  parameter), or detect reactivation in `apply_subscription()`
  (`web/app/billing.py:427-451`) before calling it: if the incoming snapshot
  is `active`/`trialing` and the org was effectively over just before
  (`subscription_over(org.subscription_status, org.cancel_at, now)` from
  `web/app/entitlement.py:34-48`, or an unusable status), stamp
  `plan_changed_at = now` and `usage_base = month_requests(...)` even when
  the plan name is unchanged. `month_requests()`
  (`web/app/billing.py:76-86`) already computes the base.
- Pass the same force flag from the local checkout path
  (`web/app/routes/billing.py:63`).
- No API-side change is needed: the quota Redis key embeds the anchor
  (`_quota_key()`, `src/blitzid/api/_auth.py:477-486`), so a new
  `plan_changed_at` automatically starts a new counter once the cached key
  record is refreshed — and both paths already invalidate the cache
  (`web/app/routes/webhooks.py:54-55`, `web/app/routes/billing.py:68`).
- Regression tests (Starter and Pro): after same-plan reactivation,
  `plan_changed_at`/`usage_base` are refreshed; `budget_used()` is zero;
  the API quota check passes on a fresh key record and seeds a fresh Redis
  key; old usage in the same calendar month does not consume the new budget.

---

### B3. Account deletion can orphan a live Stripe subscription

**Severity:** Blocker
**Where:** `web/app/routes/dashboard.py:706-748`, `:751-767`, `:789-823`,
`web/app/routes/billing.py:70-101`, `web/app/billing.py:496-523`,
`web/app/routes/webhooks.py:27-55`

#### What happens

Account deletion checks only the local snapshot, never Stripe. Because
checkout stores the Stripe customer id *before* payment and the local state
lags Stripe until the webhook arrives, deletion can be allowed while a
checkout is open or a subscription is live — and the app then deletes every
local record needed to identify or cancel it.

#### The details

The deletion gate is purely local (`web/app/routes/dashboard.py:731-735`):

```python
if (
    org.subscription_status in CHECKOUT_BLOCKING_STATUSES
    and org.cancel_at is None
):
    return set(), "delete-billing"
```

`delete_account()` then removes keys, usage, memberships, audit rows,
identities, the organizations, and the user, with no call into Stripe
(`web/app/routes/dashboard.py:751-767`, `:789-823`).

Meanwhile checkout creation persists the customer id on the org before the
customer pays (`ensure_customer` → `stripe_customer_id = ...` → `db.flush()`,
`web/app/routes/billing.py:80-85`), and the local org stays `free` until
`checkout.session.completed` is processed. If that webhook arrives after the
org row is gone, `_apply_checkout_completed()` finds no org and returns
(`web/app/billing.py:510-512`), but `_process_webhook()` still marks the
event processed and commits (`web/app/routes/webhooks.py:34-44`) — the link
between the Stripe customer/subscription and any organization is lost.

#### How it plays out

1. **Paid checkout, then deletion:** a Free org completes Stripe Checkout;
   the redirect lands on `/dashboard?checkout=success`; the user deletes the
   account before the webhook is consumed. Local state was still
   `subscription_status == "free"`, so deletion is allowed. The later webhook
   finds no org; the paid subscription stays live on an orphaned customer.
2. **Open checkout, deletion in another tab:** the customer id is already
   stored; the open Checkout session can still complete and create a
   subscription for the deleted org.
3. **Expired plan, pending resubscribe:** `cancel_at` in the past bypasses
   the guard (`cancel_at is None` fails), but a checkout started moments ago
   may already have a live subscription Stripe-side that nothing local
   reflects.

#### Why the tests miss it

`test_delete_account_is_blocked_by_an_active_plan` and
`test_delete_account_is_allowed_when_the_plan_is_already_ending`
(`web/tests/test_saas.py:935-970`) exercise only local
`subscription_status`/`cancel_at`. They never simulate an open checkout, a
pending webhook, or a Stripe customer with a live subscription;
`FakeBilling` has no deletion or cancel hook.

#### Impact

- Customers can be charged after deleting their account, with no self-service
  way to cancel from the app.
- Stripe customers and subscriptions become permanently orphaned from any
  organization record.
- The Privacy Notice's "Delete account removes your account and its data
  immediately" (section 11) is contradicted in the worst way: a live billing
  relationship and recurring charges survive the "deleted" account.
- Refunds, chargebacks, tax records, and support load all grow; repeated
  occurrences mean uncancelled recurring charges.

#### Fix (grounded in this codebase)

- Extend the `BillingGateway` protocol (`web/app/billing.py:127-159`) with
  two operations — cancel the customer's live subscriptions and expire open
  checkout sessions. `StripeBilling` already lists subscriptions
  (`stripe.Subscription.list(customer=...)` in `_open_subscription()` and
  `has_live_subscription()`, `web/app/billing.py:301-315`, `:408-415`) and
  lists open checkout sessions (`find_open_checkout()`,
  `web/app/billing.py:389-406`), so the implementations follow existing
  patterns.
- In `delete_account()`, before deleting a sole org that has a
  `stripe_customer_id`, call those operations and only proceed once Stripe
  reports nothing live; on gateway failure, block with a clear
  "cancel billing first" message rather than deleting anyway. Keep
  `_plan_deletion()` a pure local policy helper and do the gateway calls in
  the route, inside the same request/transaction flow.
- Add a defensive path in `_apply_checkout_completed()` for the
  org-not-found case: the event object carries the subscription id
  (`obj.get("subscription")`, `web/app/billing.py:516`), so the gateway can
  cancel the just-created subscription and log the orphan without storing
  customer PII.
- Tests: extend `FakeBilling` with a "live subscriptions / open checkouts"
  stub; assert deletion is blocked or cancels them first; a completed
  checkout whose webhook lands after deletion does not leave a live
  subscription.

---

### B4. `unpaid`: a Free dashboard whose Upgrade buttons always fail

**Severity:** Major
**Where:** `web/app/billing.py:26-32`, `:98-103`, `:301-315`, `:408-415`,
`:418-433`, `web/app/routes/billing.py:57-79`,
`web/app/templates/dashboard.html:122-133`, `:150-184`

#### What happens

Two status sets disagree about `unpaid`. The webhook path treats it as
"ended" and wipes the local plan to Free; the checkout gate treats it as
"still a live subscription". The customer lands on a Free dashboard with
Upgrade buttons that fail every time with "You already have a subscription"
(`error=already`, `web/app/routes/dashboard.py:64`).

#### The details

- `_CLOSED_SUBSCRIPTION_STATUSES` = `canceled`, `incomplete`,
  `incomplete_expired` (`web/app/billing.py:26-28`);
  `_UNUSABLE_SUBSCRIPTION_STATUSES` adds `unpaid` (`:29-32`).
- On an `unpaid` event, `apply_subscription()` calls `downgrade_to_free()`:
  `org.plan = "free"` and `org.subscription_status = "free"`
  (`web/app/billing.py:431-433`, `:418-424`). The dashboard therefore
  renders the Free plan, and `can_checkout()` returns true because the local
  status is now `"free"` (`web/app/billing.py:98-103`) — so the plan-options
  section with "Upgrade to Starter/Pro" buttons renders
  (`web/app/templates/dashboard.html:150`, `:180-184`).
- But `start_checkout()` then calls `gateway.has_live_subscription()`
  (`web/app/routes/billing.py:77`), which counts every subscription whose
  Stripe status is not in `_CLOSED_SUBSCRIPTION_STATUSES` as live
  (`web/app/billing.py:408-415`). `unpaid` is not closed, so the route
  redirects to `/dashboard?error=already` every time
  (`web/app/routes/billing.py:77-79`).
- `_open_subscription()` also treats `unpaid` as open
  (`web/app/billing.py:301-315`), while `can_cancel_plan()` /
  `can_switch_plan()` require `org.plan in SELF_SERVE_PLANS`
  (`web/app/billing.py:219-244`) — after the local wipe the plan is `free`,
  so those actions are unavailable. The "Manage billing" portal button is
  still shown when a customer id exists
  (`web/app/templates/dashboard.html:127-128`).

#### Impact

A customer whose payment failed past grace enters `unpaid`, is shown a Free
dashboard with Upgrade CTAs, and every upgrade attempt errors with
"already". There is no in-app flow that clears the unpaid subscription; the
only working path is ignoring the broken CTA and using "Manage billing" to
fix the payment method inside Stripe's portal. This is a broken paid-recovery
funnel, not a copy bug.

#### Fix (grounded in this codebase)

Pick one policy for `unpaid` and make every predicate agree:

- **Option A — keep the status, hide the checkout.** In
  `apply_subscription()` (`web/app/billing.py:431-433`), stop calling
  `downgrade_to_free()` for `unpaid`; keep
  `org.subscription_status = "unpaid"`. The entitlement layer already serves
  the Free floor for unusable statuses (`effective_plan()`,
  `web/app/entitlement.py:51-78` — `unpaid` is in `UNUSABLE_STATUSES`), so
  access behaves exactly as today. Then make `can_checkout()` treat
  `unpaid` as blocking, and show the payment-recovery note the dashboard
  already renders for `past_due` (`web/app/templates/dashboard.html:97-98`,
  covered by `test_past_due_account_shows_payment_recovery` at
  `web/tests/test_saas.py:1407`) extended to `unpaid`. Because
  `org.plan` stays a paid plan, `can_cancel_plan()` also becomes available,
  giving the customer a way to end the unpaid subscription and check out
  cleanly.
- **Option B — allow a replacement checkout.** Treat `unpaid` as not-live in
  `has_live_subscription()` so a new checkout can be created. This also
  needs cleanup of the old subscription first, because with two open
  subscriptions `_open_subscription()` raises "Expected one open Stripe
  subscription" (`web/app/billing.py:313-314`) and later plan changes or
  cancellations break.
- Either way, document the status policy in one place — which statuses grant
  paid access, which block checkout, which require Stripe portal recovery —
  and add a test for the `unpaid` dashboard covering both the checkout and
  portal paths, so `_CLOSED_SUBSCRIPTION_STATUSES`,
  `_UNUSABLE_SUBSCRIPTION_STATUSES`, `can_checkout()`,
  `has_live_subscription()`, and the template flags cannot drift again.

---

### B5. Account export omits stored billing fields

**Severity:** Minor
**Where:** `web/app/routes/dashboard.py:647-659`,
`web/app/templates/privacy.html:171-181`, `:586-599`, `web/app/models.py:68-85`

The Privacy Notice section 4.4 says the service stores the plan, subscription
status, current billing period end, any scheduled cancellation, and "a grace
date after failed payments" (`web/app/templates/privacy.html:176-180`);
section 11 says "Export data" downloads your organizations
(`web/app/templates/privacy.html:589-592`). `_account_export()` currently
includes `plan`, `subscription_status`, `stripe_customer_id`,
`current_period_end`, `cancel_at`, and `created_at` — but omits
`grace_until`, which the notice explicitly claims, plus `plan_changed_at` and
`usage_base` (quota bookkeeping, `web/app/models.py:79-82`).

Not a launch blocker by itself, but the export should list every
organization field the notice claims to store — or the notice should be
narrowed. The one-line fix is to add the missing fields to the organizations
dict in `_account_export()` (`web/app/routes/dashboard.py:647-659`) and
update `_assert_export_payload` in the export test
(`web/tests/test_saas.py:891-905`), which currently asserts the present
fields only.

---

## Part 2 — Security and abuse issues

### S1. Unauthenticated webhook buffers an unbounded request body

**Severity:** Blocker (availability/DoS)
**Where:** `web/app/routes/webhooks.py:69-81`, `web/app/main.py:83-115`,
`src/blitzid/api/_limits.py:39-107`, `web/Dockerfile:51`,
`docker-compose.coolify.yml:104-111`

#### What happens

The webhook endpoint reads the entire request body into memory *before* the
Stripe signature is verified. Anyone — no key, no session, no signature — can
POST a huge body to `/webhooks/stripe` and take down the only web process.

#### The details

```python
payload = await request.body()
signature = request.headers.get("stripe-signature", "")
...
event = gateway.parse_event(payload, signature)
```

(`web/app/routes/webhooks.py:72-76`.) The signature is only checked inside
`parse_event()`, after the full body has been buffered. The web app installs
no body-size middleware: `create_app()` adds only `SessionMiddleware` and the
security-headers middleware (`web/app/main.py:83-115`). The API *does* have a
byte-counting `BodySizeLimitMiddleware` with a chunked-body guard
(`src/blitzid/api/_limits.py:39-107`), but it is installed only in the API
app (`src/blitzid/api/_app.py:449`) — and the web package does not depend on
`blitzid` at all (`web/pyproject.toml`), so it cannot simply import it.

Production runs a single `uvicorn` process in the web container
(`web/Dockerfile:51`) with `mem_limit: 768m`
(`docker-compose.coolify.yml:109`), and the Coolify Caddy labels reverse-proxy
straight to `{{upstreams 8080}}` with no request-body cap
(`docker-compose.coolify.yml:104-108`).

#### How it plays out

An unauthenticated client POSTs to `/webhooks/stripe` with a huge declared
`Content-Length`, or a chunked stream with no declared length. Starlette's
`request.body()` accumulates all chunks in memory before any signature check.
A body larger than the container's available memory OOMs the only web
process — login, dashboard, checkout, and webhooks all go down. Even without
an OOM, repeated large uploads cause memory pressure and worker restarts.
The API protects itself with an explicit size limit; the web route does not.

#### Fix (grounded in this codebase)

- Add a small body-limit middleware to the web app — modeled on the API's
  `BodySizeLimitMiddleware` (`src/blitzid/api/_limits.py:39-107`), which
  already demonstrates both needed guards: reject an oversized declared
  `Content-Length` up front, and count streamed bytes for chunked bodies,
  returning `413` before buffering past the cap. Stripe events are tiny, so
  a 1 MB named constant leaves generous headroom.
- Alternatively (or additionally), bound the read in the webhook route itself
  by consuming `request.stream()` with a byte counter instead of
  `await request.body()`.
- Keep the signature check after the bounded read and keep returning a
  generic `400`/`413` without echoing payload content.
- Defense in depth: add a Caddy `request_body max_size` cap via the existing
  labels in `docker-compose.coolify.yml:104-108`, but do not rely on the
  proxy alone.
- Tests: oversized declared `Content-Length`, oversized chunked body, and a
  normal-sized event that still processes — mirroring
  `tests/test_limits.py`, which already tests the API middleware this way.

---

### S2. One global lookup cap lets anonymous noise lock out valid API keys

**Severity:** Blocker (authentication availability)
**Where:** `src/blitzid/api/_auth.py:35-38`, `:79-90`, `:315-333`,
`:384-429`, `.env.example:101-105`, `docker-compose.coolify.yml:153`,
`tests/test_api_auth.py:326-357`

#### What happens

Every cache-miss key lookup — from any tenant, valid or not — increments one
global per-minute counter. Once that counter is full, *valid* keys whose
cache entry has expired are also refused, because the counter is checked
before the database can prove the key is real. An attacker needs nothing but
random key-shaped strings to keep the counter permanently full.

#### The details

- `_resolve_record()` (`src/blitzid/api/_auth.py:315-333`): positive cache →
  negative cache → `_allow_lookup(now)` → Postgres lookup. Valid records are
  cached for 60 seconds (`ex=60` at `:394`); unknown prefixes are negatively
  cached for 30 seconds (`_MISS_CACHE_SECONDS = 30` at `:37`).
- `_allow_lookup()` (`:411-429`) increments a single Redis key
  `authlookup:{minute}` for **every** miss across all tenants. Over the cap
  (`_lookup_limit_per_minute`, default 1200, set via
  `BLITZID_API_AUTH_LOOKUP_LIMIT_PER_MINUTE` — `.env.example:101-105`,
  `docker-compose.coolify.yml:153`), it raises `429 rate_limit_exceeded`
  ("Too many authentication attempts.") with no organization id —
  indistinguishable, in the dashboard's activity rollup, from tenant rate
  limiting (`src/blitzid/api/_activity.py:77-78` buckets both
  `rate_limited` and `rate_limit_exceeded` into the same `rate_limited`
  column).
- The key format is trivial to generate: `parse_authorization()` accepts any
  `Bearer blz_live_<8 chars>.<20+ chars>` (`:79-90`), and a fresh random
  prefix is never in the negative cache, so each probe is a guaranteed miss.
- A plan-change webhook or key operation evicts valid keys' `apikey:`
  entries immediately (`KeyCache.invalidate_org()`, `web/app/cache.py:32-42`,
  called from `web/app/routes/webhooks.py:54-55`), making those tenants hit
  the lookup path sooner.
- `tests/test_api_auth.py:326-357` covers one repeated unknown prefix
  (`test_unknown_prefix_is_negatively_cached`) and that the cap raises
  (`test_lookup_flood_is_rate_limited`) — never that a valid key still works
  during or after a flood.

#### How it plays out

1. The attacker sends requests with random `blz_live_XXXXXXXX.<random>`
   headers from a single client. Every new prefix is a miss: the global
   counter increments and a Postgres lookup runs.
2. After 1,200 lookups in the minute, the counter is over the cap.
3. Each legitimate key's 60-second cache entry expires independently; on its
   next request `_resolve_record()` calls `_allow_lookup()` *before* the DB
   lookup and receives `429 rate_limit_exceeded`.
4. Repeat every minute. Valid keys work only until their next cache refresh.
   Webhook-driven invalidation makes paying tenants fail sooner. The attack
   requires no valid key, no session, and no Stripe access — the Postgres
   pool protection has become a shared kill switch for paying traffic.

#### Fix (grounded in this codebase)

- **Make unknown prefixes cheap to reject.** The resolver already maintains
  per-org prefix sets in Redis (`orgkeys:{org_id}`, populated in
  `_cache_set()` at `src/blitzid/api/_auth.py:396`), and the dashboard
  already touches Redis on every key create/revoke/rotate
  (`web/app/cache.py:23-30`, `web/app/routes/dashboard.py:549`). The same
  hooks can maintain a global set of live key prefixes, so
  `_resolve_record()` can answer "prefix unknown" from Redis without
  consuming lookup budget or hitting Postgres. (Rotating/revoked keys need
  set hygiene — e.g. re-add on lookup miss as a fallback path.)
- **Separate the error contract.** Today the lookup-cap failure shares the
  activity rollup with tenant rate limiting
  (`src/blitzid/api/_activity.py:77-78`); give it its own code so
  dashboards and clients can tell "we are under attack" from "you are
  rate limited", and so monitoring can alert on it.
- **Regression test** (extend `test_lookup_flood_is_rate_limited`,
  `tests/test_api_auth.py:346-357`): after saturating the counter with
  unknown prefixes, a valid key still authenticates — including after its
  cache entry has expired or been invalidated.
- Edge/per-IP rate limiting is reasonable defense in depth but is not the
  fix, and per-IP state would need to respect the Privacy Notice's
  no-IP-retention commitments; the prefix-set approach above avoids that
  entirely.

---

### S3. Per-minute limits are enforced per key, not per organization

**Severity:** Blocker (contract/revenue/abuse)
**Where:** `src/blitzid/api/_auth.py:431-475`, `web/app/plans.py:30-46`,
`web/app/templates/terms.html:241-248`,
`web/app/routes/dashboard.py:236-253`, `:519-527`,
`web/tests/test_saas.py:2305-2340`

#### What happens

The Terms of Service promise: "Monthly request quotas and per-minute rate
limits are enforced **per organization**" (`web/app/templates/terms.html:241-243`).
The quota is indeed keyed by org — but the per-minute counter is keyed by
`key_id`, so each API key gets its own full allowance.

#### The details

Published limits (`web/app/plans.py:30-46`, mirrored in `PLAN_LIMITS` at
`src/blitzid/api/_auth.py:42-47` and locked together by the contract test at
`tests/test_api_auth.py:469-475`):

| Plan | Quota/month | Per minute | Max keys |
| --- | --- | --- | --- |
| Free | 100 | 10 | 1 |
| Starter | 1,000 | 30 | 1 |
| Pro | 10,000 | 120 | 5 |
| Enterprise | unlimited | unlimited | unlimited |

The enforcement key (`src/blitzid/api/_auth.py:438-454`):

```python
key_id = str(record["key_id"])
org_id = str(record["org_id"])
...
rate_key = f"rl:{key_id}:{minute}"
```

while the quota path is correctly org-keyed (`_quota_used(org_id, ...)` at
`:456`, `:488`).

The multiplier is real, not theoretical: a Pro org can hold 5 permanent keys
(600 requests/minute, 5x the published limit), and `_rotation_blocked()`
(`web/app/routes/dashboard.py:236-253`, used by the rotate route at
`:519-527`) explicitly allows `max_keys` permanent *plus* `max_keys` rotating
keys during the 24-hour rotation window — 10 active keys for Pro, i.e.
1,200 requests/minute, 10x the advertised limit. The rotation behavior is
covered by `test_rotating_multiple_keys_allowed_at_plan_limit`
(`web/tests/test_saas.py:2305-2340`), which asserts the key counts but never
the rate-limit dimension.

#### Impact

- Customers can exceed — accidentally or deliberately — the capacity they
  paid for, multiplying OCR CPU cost per plan relative to its price.
- The Terms' per-organization promise is factually wrong in production,
  which is a contract exposure independent of the abuse angle.
- The API contract test (`tests/test_api_auth.py:469-475`) verifies the
  numbers match between web and API but not the keying dimension; only
  `rate_limited` existence is checked
  (`tests/test_api_auth.py:139-168`).

#### Fix (grounded in this codebase)

- One-line core change: `rate_key = f"rl:{org_id}:{minute}"` in
  `_enforce_limits()` (`src/blitzid/api/_auth.py:443`) — `org_id` is already
  in hand at `:439`. A per-key ceiling can remain as an optional, separately
  documented tighter bound, but the published limit must bind the org.
- Update/extend tests to assert: two keys of the same org share one
  per-minute budget; different orgs stay independent; the rotation overlap
  does not multiply the org limit.
- Two product decisions to settle while there: job polling
  (`UNMETERED_ENDPOINTS`, `src/blitzid/api/_routes.py:21-27` — quota-free
  but rate-limited) will now share the org budget, which matches the
  submit-poll-claim contract's intent but deserves an explicit test; and
  Enterprise's `None` limit already skips the counter entirely.

---

### S4. Placeholder secrets from `.env.example` pass production validation

**Severity:** Major (deployment misconfiguration trap)
**Where:** `.env.example:109-118`, `web/app/main.py:41-45`,
`web/app/config.py:14-71`, `docker-compose.coolify.yml:74-91`,
`web/app/auth.py:190-195`

`.env.example` ships working-looking placeholders (`.env.example:110`,
`:118`):

```
POSTGRES_PASSWORD=change-me
SESSION_SECRET=change-me
```

Production startup checks only that the secret exists
(`web/app/main.py:44-45`):

```python
if resolved.environment == "production" and not resolved.session_secret:
    raise RuntimeError("SESSION_SECRET must be set in production")
```

The Compose interpolations (`${SESSION_SECRET:?...}`,
`${POSTGRES_PASSWORD:?...}` — `docker-compose.coolify.yml:77`, `:39`, `:159`,
`:225`) likewise require only a non-empty value. An operator who copies the
example file or keeps the placeholder gets a production deployment signed
with a publicly known secret.

Impact: session cookies carry `user_id`, `org_id`, and the CSRF token
(`sign_in_session()`, `web/app/auth.py:190-195`). With the known signing
secret, an attacker can mint valid session cookies for any user id and
satisfy the CSRF check; a known database password is unacceptable wherever
the Postgres network is reachable. This is a configuration trap rather than
a vulnerability in a correctly configured deployment — but it should gate
launch until startup refuses the trap.

#### Fix (grounded in this codebase)

- Extend the production check in `create_app()` (`web/app/main.py:44-45`)
  to reject known placeholders (`change-me`, `changeme`, `secret`, …) and
  secrets below a minimum length (32 chars matches the `openssl rand -hex
  32` guidance the compose file already prints at
  `docker-compose.coolify.yml:77`).
- Ship `.env.example` with empty values plus comments instead of
  working-looking defaults (`.env.example:110`, `:118`).
- Add a startup test in the existing style: `create_app(Settings(
  environment="production", session_secret="change-me"))` raises
  `RuntimeError`. The test suite already builds apps with injected
  `Settings` and `replace(app.state.settings, ...)` (e.g.
  `web/tests/test_saas.py:1443`), so this fits the current patterns.

---

## Cross-cutting observations and launch gate

1. **The webhook model needs a subscription identity.** B1 and B3 both stem
   from storing one mutable customer/plan snapshot with no Stripe
   subscription id. Store the id, make `checkout.session.completed`
   authoritative for adopting a new one, and define what happens for events
   from old subscriptions, out-of-order deliveries, and deleted
   organizations.
2. **Status policy is duplicated and drifting.** The web `entitlement.py`
   and API `_auth.py` mirrors are held together by a contract test
   (`tests/test_api_auth.py:469-519`), but the billing-gateway predicates
   (`_CLOSED_SUBSCRIPTION_STATUSES` vs `_UNUSABLE_SUBSCRIPTION_STATUSES`,
   `can_checkout()`, `has_live_subscription()`) and the dashboard flags have
   no such test — that drift is exactly what B4 is. Write the status-policy
   matrix once and test every transition.
3. **Abuse controls must not be shared kill switches.** S1 and S2 are both
   unauthenticated paths that can take down *paying* traffic (webhook body
   buffering, unknown-key lookup cap). Every new limit should come with a
   test proving a valid key/session still works under hostile input.
4. **Tests to extend first:** `web/tests/test_saas.py` (`test_webhook_*`,
   `test_delete_account_*`, `test_rotating_multiple_keys_allowed_at_plan_limit`,
   `FakeBilling`), `web/tests/test_billing.py` (`assign_plan` budget
   stamping), `tests/test_api_auth.py` (lookup flood with a valid key, rate
   key keying, quota keys).
5. **Release gate:** the suites pass at this revision (web: 128 tests;
   API auth/limits: 49 tests, re-run during this review) — passing is not
   evidence of readiness for the gaps above. Fix B1–B3 and S1–S3, re-run the
   full CI checks (lint, mypy, `alembic upgrade head` + `alembic check`,
   both test suites), then do a cold-deployment smoke test covering the
   Stripe test-mode lifecycle, webhook replay/out-of-order delivery, a
   two-key org sharing one rate budget, a valid key authenticating during an
   unknown-key flood, and an oversized webhook body returning `413`.

The findings above were implemented on 2026-12-19 (see the fix-status note
near the top); this document remains the record of what was wrong, why it
mattered, and how each fix was grounded in this codebase.
