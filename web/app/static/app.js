document.querySelectorAll("[data-tabs]").forEach((tabList) => {
  const tabs = [...tabList.querySelectorAll('[role="tab"]')];

  function selectTab(active) {
    for (const tab of tabs) {
      const selected = tab === active;
      const panel = document.getElementById(tab.getAttribute("aria-controls"));
      const wasSelected = tab.getAttribute("aria-selected") === "true";
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (panel) panel.hidden = !selected;
      if (selected && !wasSelected) tab.dispatchEvent(new Event("tabselect"));
    }
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (event) => {
      let next;
      if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
      else if (event.key === "ArrowLeft") next = (index + tabs.length - 1) % tabs.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = tabs.length - 1;
      else return;

      event.preventDefault();
      selectTab(tabs[next]);
      tabs[next].focus();
    });
  });

  tabList.hidden = false;
});

document.querySelectorAll("[data-copy]").forEach((button) => {
  const container = document.getElementById(button.dataset.copy);
  if (!container) return;

  const original = button.textContent;
  let reset;

  button.addEventListener("click", async () => {
    // A container of language panes copies the one on screen.
    const target = container.matches("pre") ? container : container.querySelector("pre:not([hidden])");
    if (!target) return;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(target.textContent);
      } else {
        const range = document.createRange();
        range.selectNodeContents(target);
        const selection = window.getSelection();
        selection?.removeAllRanges();
        selection?.addRange(range);
        const copied = document.execCommand("copy");
        selection?.removeAllRanges();
        if (!copied) throw new Error("Clipboard unavailable");
      }
      button.textContent = "Copied";
      button.setAttribute("data-copied", "true");
      window.clearTimeout(reset);
      reset = window.setTimeout(() => {
        button.textContent = original;
        button.removeAttribute("data-copied");
      }, 1500);
    } catch {
      button.textContent = "Copy failed — select the text manually";
      window.clearTimeout(reset);
      reset = window.setTimeout(() => {
        button.textContent = original;
      }, 4000);
    }
  });

  button.hidden = false;
});

document.querySelectorAll("form[data-confirm]").forEach((form) => {
  form.addEventListener("submit", (event) => {
    if (!window.confirm(form.dataset.confirm)) event.preventDefault();
  });
});

const dashboardLinks = document.querySelectorAll(".dashboard-nav a");
const focusHashTarget = () => {
  for (const link of dashboardLinks) {
    if (link.hash === window.location.hash) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
  if (!window.location.hash) return;
  const target = document.getElementById(window.location.hash.slice(1));
  if (!target) return;
  if (!target.hasAttribute("tabindex")) target.setAttribute("tabindex", "-1");
  target.focus({ preventScroll: true });
};
focusHashTarget();
window.addEventListener("hashchange", focusHashTarget);

const header = document.querySelector(".site-header");
if (header) {
  const markScrolled = () => header.toggleAttribute("data-scrolled", window.scrollY > 0);
  markScrolled();
  window.addEventListener("scroll", markScrolled, { passive: true });
}

const year = document.querySelector("[data-year]");
if (year) year.textContent = String(new Date().getFullYear());

// Hero scan: one sweep when the demo becomes visible; returning to the Result
// tab replays it. Never loops. JSON text keeps full contrast throughout.
// Skipped under reduced motion, where the static page already shows everything.
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const demo = document.querySelector(".demo");
const demoDoc = document.querySelector(".demo__doc");
if (demo && demoDoc && !reduceMotion.matches) {
  const SCAN_START_MS = 400;
  const SCAN_MS = 2600;
  const SCAN_END_MS = SCAN_START_MS + SCAN_MS + 200;
  const lines = [...demo.querySelectorAll(".demo__line")];
  const marks = [...demo.querySelectorAll(".demo__hit path[data-at]")];
  const timers = [];
  let started = false;

  const runScan = () => {
    started = true;
    for (const timer of timers) window.clearTimeout(timer);
    timers.length = 0;
    demo.classList.add("is-syncing");
    demoDoc.classList.remove("is-scanning");
    void demoDoc.offsetWidth; // restart the sweep
    demoDoc.classList.add("is-scanning");
    for (const item of [...lines, ...marks]) {
      item.classList.remove("is-lit");
      const at = Number(item.dataset.at || 0);
      timers.push(
        window.setTimeout(() => item.classList.add("is-lit"), SCAN_START_MS + at * SCAN_MS),
      );
    }
    timers.push(
      window.setTimeout(() => {
        demo.classList.remove("is-syncing");
        demoDoc.classList.remove("is-scanning");
      }, SCAN_END_MS),
    );
  };

  // Hovering a JSON row brightens the matching bracket on the card.
  for (const line of lines) {
    const field = line.dataset.field;
    const bracket = marks.find((mark) => mark.dataset.field === field);
    if (!bracket) continue;
    line.addEventListener("pointerenter", () => bracket.classList.add("is-hot"));
    line.addEventListener("pointerleave", () => bracket.classList.remove("is-hot"));
  }

  if (window.matchMedia("(pointer: fine)").matches) {
    demoDoc.addEventListener("pointermove", (event) => {
      const rect = demoDoc.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width - 0.5;
      const y = (event.clientY - rect.top) / rect.height - 0.5;
      demoDoc.style.setProperty("--tilt-x", `${(-y * 4).toFixed(2)}deg`);
      demoDoc.style.setProperty("--tilt-y", `${(x * 5).toFixed(2)}deg`);
    });
    demoDoc.addEventListener("pointerleave", () => {
      demoDoc.style.setProperty("--tilt-x", "0deg");
      demoDoc.style.setProperty("--tilt-y", "0deg");
    });
  }

  const startOnce = () => {
    if (started) return;
    runScan();
  };
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        startOnce();
      },
      { threshold: 0.2 },
    );
    observer.observe(demo);
  } else {
    window.setTimeout(startOnce, 600);
  }

  // Returning to Result after viewing Request replays the sweep. Selecting the
  // already-open Result tab again does not count as returning.
  demo.querySelector("#tab-result")?.addEventListener("tabselect", () => {
    window.setTimeout(runScan, 0);
  });
}
