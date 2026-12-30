# BlitzID web design system

The reference for humans and agents changing `web/`. If a prompt says "make it
pop", read this file instead. Source of truth for tokens is
`app/static/app.css` `:root`; this document explains how to use them.

## Brand

- Passport ink (`--ink` #111c28) carries structure. Use ultramarine
  (`--accent` #2f5aa8) for links and primary actions on light surfaces, and
  soft blue (`--accent-on-dark` #c7d7f2) for the wordmark, focus, and accents
  on ink. Dashboard meters reuse `--accent` on `--usage-track` #e4e9ee; plan
  selection uses `--accent`.
- Security-print mint (`--data` #52d3be on dark, `--data-on-light` #16756b on
  light) is the brand spark: logo bolt, scan sweep, extracted data, and live
  matches. Keep mint off action buttons and links. Verified green
  (`--success` #1c6b45) marks success and active states; amber
  (`--warning` #8a4b12) warnings; stamp red (`--danger` #b42318) errors and
  destructive actions only.
- Paper is muted cool grey (`--paper` #e6ebef), with soft-white panels
  (`--surface` #f8fafc). This keeps large app surfaces subdued without reducing
  text contrast. Borders are `--border` #d9e0e7, `--border-strong` #bcc8d3,
  `--border-control` #718194.
- Logo: ink tile, paper capture brackets (top-left + bottom-right, 2px on a
  32 grid), mint bolt at 0.78 scale. Do not add more corners. Favicon, header
  mark, and `og.svg` use the same geometry and tokens; OG is rasterized to
  `og.png` after artwork changes.
- IBM Plex Sans (`--font-body`) carries the wordmark, headlines, prose,
  controls, data, legal text, and social artwork. IBM Plex Mono (`--font-code`)
  is reserved for request/response examples, JSON, and inline code; do not use
  it for labels or prose. Create hierarchy through size, weight, spacing, and
  color. Body and supporting copy are 16px; leads are 19px. Keep dense metadata
  at 14px and reserve 12px for short technical labels. Important calls to action
  use at least 16px of supporting text; do not shrink explanatory copy to fit a
  card.
- The voice is short and declarative ("ID documents as structured JSON.").
  Product-true over promotional. No aspirational marketing lines on app
  surfaces (`dashboard`, `login`, key pages): utility copy only.
- The social card is `app/static/og.svg`. Rasterize it to `app/static/og.png`
  with `rsvg-convert` and IBM Plex Sans available to Fontconfig.
  Bump the share image version in `app/templating.py` when the artwork changes.

## Composition

- Poster-first hero: brand, one headline, one supporting sentence, one CTA
  group, one dominant visual. The hero demo (sample + JSON) is that visual
  and is product, not decoration. Give the specimen the larger result-pane
  share and link it to the full-resolution asset with a keyboard-visible focus
  state.
- One job per section; the page must be understood by scanning headlines.
- No card grids as filler, no cards in the hero, no pill/label soup. The mono
  eyebrow labels (`app-kicker`, section labels) are a closed system: reuse the
  existing ones, do not invent new label styles.
- No one-sided colored bars on rounded boxes. Alerts and callouts use a full
  border plus a tinted surface; recommended plans use a full border or tint,
  never an inset top bar.
- No gradient-text, no floating badges or promo stickers over hero media.
- Dashboard and Playground share the same `--content-max` container and app
  header. On desktop, Playground uses a wide document column beside analysis
  and run controls; on mobile, samples use a two-column grid and the run action
  remains sticky. Do not reintroduce a separate narrow Playground container.

## Motion

- Budget: 2–3 intentional motions per page — one entrance, one scroll-linked
  effect, one hover/reveal. Motion exists to create presence, hierarchy, or
  affordance; if a reviewer cannot say which, remove it. The hero scan runs
  one sweep when it first enters view and replays only when the person
  returns to the Result tab; it never loops.
- Tokens: `--t-fast` 140ms (hover feedback), `--t-med` 320ms (state changes),
  `--t-slow` 480ms (entrance); `--ease-out-expo` for reveals,
  `--ease-spring` for tactile returns. Never linear.
- Everything animates transform, opacity, or clip-path only. All motion is
  gated on `prefers-reduced-motion: no-preference`; scroll-driven effects also
  require `@supports (animation-timeline: ...)`. The static fallback must look
  complete.

## Copy

Banned in new strings (AI-slop lint): delve, tapestry, realm, landscape,
leverage, utilize, seamless, robust, vibrant, crucial, pivotal, multifaceted,
elevate, unlock, empower, journey, game-changer, testament; "in today's
fast-paced world", "it's worth noting", "a testament to", "harness the power",
"unlock the potential", "not just X, it's Y". No em-dash spam, no reflexive
lists of three.

## Litmus checks (run before shipping any visual change)

- Is the brand unmistakable in the first screen, even with the nav hidden?
- Is there one strong visual anchor?
- Can the page be understood by scanning headlines only?
- Does each section have one job?
- Is every card necessary as an interaction container?
- Does every motion improve hierarchy or affordance?
- Would the design still feel premium with decorative shadows removed?
- Does anything in the diff look like it could ship on any other product's
  site unchanged? If yes, make it ours or cut it.
