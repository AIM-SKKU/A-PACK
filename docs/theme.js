// Set the initial palette before the stylesheet paints the page.
(() => {
  const color = window.PAPER?.themeColor;
  if (typeof color === "string" && /^#[0-9a-f]{6}$/i.test(color)) {
    document.documentElement.style.setProperty("--brand", color);
  }

  const key = "paper-template.theme";
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  let manual;
  try { manual = localStorage.getItem(key); } catch { /* Storage can be unavailable for local files. */ }

  function applyTheme() {
    const active = manual === "dark" || manual === "light" ? manual : system.matches ? "dark" : "light";
    const dark = active === "dark";
    document.documentElement.dataset.theme = active;
    const themeMeta = document.querySelector('meta[name="theme-color"]');
    if (themeMeta) themeMeta.content = dark ? "#141718" : "#ffffff";
    document.dispatchEvent(new CustomEvent("theme-change", { detail: { theme: active, dark } }));
    const button = document.getElementById("theme-toggle");
    if (!button) return;

    button.setAttribute("aria-pressed", String(dark));
    button.title = dark ? "Switch to light mode" : "Switch to dark mode";
    button.querySelector(".theme-label").textContent = dark ? "Light" : "Dark";
    for (const source of document.querySelectorAll("source[data-dark-srcset]")) {
      source.srcset = dark ? source.dataset.darkSrcset : source.dataset.lightSrcset;
    }
    for (const img of document.querySelectorAll("img[data-dark-src]")) {
      const src = dark ? img.dataset.darkSrc : img.dataset.lightSrc;
      if (img.getAttribute("src") !== src) img.setAttribute("src", src);
    }
  }

  applyTheme();
  system.addEventListener("change", applyTheme);
  window.addEventListener("storage", event => {
    if (event.key === key || event.key === null) {
      manual = event.newValue;
      applyTheme();
    }
  });
  document.addEventListener("paper-ready", () => {
    applyTheme();
    document.getElementById("theme-toggle")?.addEventListener("click", () => {
      manual = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      try { localStorage.setItem(key, manual); } catch { /* Keep the selection for this page. */ }
      applyTheme();
    });
  });
})();
