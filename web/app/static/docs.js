(() => {
  const target = document.getElementById("api-reference-root");
  const fallback = document.getElementById("docs-fallback");
  if (!target) return;

  const showFallback = () => {
    if (fallback) fallback.hidden = false;
    target.innerHTML = "";
  };

  if (!window.Scalar) {
    showFallback();
    return;
  }

  fetch("/openapi.json", { headers: { Accept: "application/json" } })
    .then(async (response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const schema = await response.json();
      if (!schema || typeof schema !== "object" || !schema.paths) {
        throw new Error("invalid schema");
      }
      return schema;
    })
    .then(() => {
      window.Scalar.createApiReference("#api-reference-root", {
        url: "/openapi.json",
        theme: "default",
        showDeveloperTools: "never",
        hideTestRequestButton: true,
        withDefaultFonts: false,
        hideDarkModeToggle: true,
        agent: { disabled: true },
        metaData: { title: "BlitzID API docs" },
        customCss: `
          :root {
            --scalar-font: var(--font-body);
            --scalar-font-code: var(--font-code);
          }
          .light-mode {
            --scalar-color-1: var(--ink);
            --scalar-color-2: var(--muted);
            --scalar-color-accent: var(--accent);
            --scalar-background-1: var(--surface);
            --scalar-background-2: var(--paper);
            --scalar-background-accent: var(--accent-soft);
            --scalar-border-color: var(--border);
            --scalar-sidebar-background-1: var(--paper);
          }
          .dark-mode {
            --scalar-color-1: var(--paper);
            --scalar-color-2: var(--muted-dark);
            --scalar-color-accent: var(--accent-on-dark);
            --scalar-background-1: var(--ink);
            --scalar-background-2: var(--ink-2);
            --scalar-background-accent: color-mix(in srgb, var(--accent-on-dark) 12%, transparent);
            --scalar-border-color: var(--border-dark);
            --scalar-sidebar-background-1: var(--ink-2);
          }
          .dark-mode :focus-visible {
            outline-color: var(--accent-on-dark);
          }
          .references-rendered pre {
            font-size: 13px;
          }
          .introduction-description pre code {
            white-space: pre-wrap !important;
          }
          .darklight-reference {
            display: none !important;
          }
        `,
      });
    })
    .catch(() => showFallback());
})();
