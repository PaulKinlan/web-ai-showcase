// newsletter/newsletter.js — Client behavior for /newsletter/ (subscribe, ideas, live preview).
// No innerHTML usage, strict same-origin safe URLs via ../lib/safe-url.js,
// and accessible :user-invalid / aria-invalid validation per modern-web-guidance.

import { mountSiteShell } from "../lib/site-shell.js";
import { safeSourceHref } from "../lib/safe-url.js";

function setupFormAccessibility(form) {
  if (!form) return;
  const syncAria = (el) => {
    if (!el || typeof el.checkValidity !== "function") return;
    if (!el.checkValidity()) {
      el.setAttribute("aria-invalid", "true");
      if (!CSS.supports?.("selector(:user-invalid)")) {
        el.classList.add("user-invalid-fallback");
      }
    } else {
      el.removeAttribute("aria-invalid");
      el.classList.remove("user-invalid-fallback");
    }
  };

  form.addEventListener(
    "blur",
    (e) => {
      if (
        e.target?.matches?.(
          "input[required], textarea[required], input[type='email'], input[type='url']",
        )
      ) {
        syncAria(e.target);
      }
    },
    true,
  );

  form.addEventListener("input", (e) => {
    if (e.target?.hasAttribute?.("aria-invalid") && e.target.checkValidity?.()) {
      e.target.removeAttribute("aria-invalid");
      e.target.classList.remove("user-invalid-fallback");
    }
  });

  form.addEventListener("submit", () => {
    for (const el of form.querySelectorAll("input, textarea")) {
      syncAria(el);
    }
  });
}

function setStatus(el, message, tone = "") {
  if (!el) return;
  el.textContent = message;
  if (tone) el.dataset.tone = tone;
  else delete el.dataset.tone;
}

function wireSubscribeForm() {
  const form = document.getElementById("subscribe-form");
  const status = document.getElementById("sub-status");
  const submitBtn = document.getElementById("sub-submit");
  if (!form || !status || !submitBtn) return;

  setupFormAccessibility(form);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!form.reportValidity()) return;

    const email = document.getElementById("sub-email")?.value?.trim() || "";
    const name = document.getElementById("sub-name")?.value?.trim() || "";
    const website = form.querySelector('input[name="website"]')?.value || "";

    submitBtn.disabled = true;
    setStatus(status, "Sending confirmation email…");

    try {
      const res = await fetch("/api/newsletter/subscribe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, name, website, source: "newsletter-page" }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setStatus(status, data.error || `Subscription failed (${res.status}).`, "err");
      } else {
        setStatus(
          status,
          data.message ||
            "Check your inbox — click the confirmation link to activate your subscription.",
          "ok",
        );
        form.reset();
        for (const el of form.querySelectorAll("[aria-invalid]")) {
          el.removeAttribute("aria-invalid");
          el.classList.remove("user-invalid-fallback");
        }
      }
    } catch {
      setStatus(status, "Network error while subscribing. Please try again.", "err");
    } finally {
      submitBtn.disabled = false;
    }
  });
}

function wireIdeaForm() {
  const form = document.getElementById("idea-form");
  const status = document.getElementById("idea-status");
  const submitBtn = document.getElementById("idea-submit");
  if (!form || !status || !submitBtn) return;

  setupFormAccessibility(form);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!form.reportValidity()) return;

    const url = document.getElementById("idea-url")?.value?.trim() || "";
    const subject = document.getElementById("idea-subject")?.value?.trim() || "";
    const body = document.getElementById("idea-body")?.value?.trim() || "";
    const email = document.getElementById("idea-email")?.value?.trim() || "";
    const website = form.querySelector('input[name="website"]')?.value || "";

    submitBtn.disabled = true;
    setStatus(status, "Submitting your idea…");

    try {
      const res = await fetch("/api/ideas", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, subject, body, email, website }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setStatus(status, data.error || `Unable to submit idea (${res.status}).`, "err");
      } else {
        const count = Array.isArray(data.extractedUrls) ? data.extractedUrls.length : 0;
        const urlNote = count > 0 ? ` (${count} link${count === 1 ? "" : "s"} captured)` : "";
        setStatus(status, `Thanks! Your demo idea has been sent to Paul${urlNote}.`, "ok");
        form.reset();
        for (const el of form.querySelectorAll("[aria-invalid]")) {
          el.removeAttribute("aria-invalid");
          el.classList.remove("user-invalid-fallback");
        }
      }
    } catch {
      setStatus(status, "Network error — you can also email ideas@webai.show directly.", "err");
    } finally {
      submitBtn.disabled = false;
    }
  });
}

function resolvePreviewHref(rawHref, fallbackPath) {
  try {
    const parsed = new URL(rawHref || fallbackPath, location.href);
    if (parsed.origin === location.origin || parsed.origin === "https://webai.show") {
      return `${parsed.pathname}${parsed.search}${parsed.hash}`;
    }
  } catch {
    /* ignore */
  }
  return safeSourceHref(fallbackPath, location.href) || "../";
}

function renderStats(container, stats) {
  const items = [
    { num: String(stats.builtCount ?? "—"), label: "Built demos" },
    { num: String(stats.showcaseCount ?? "—"), label: "Visual showcases" },
    { num: String(stats.subdomainCount ?? "—"), label: "Standalone apps" },
  ];
  const nodes = items.map((it) => {
    const box = document.createElement("div");
    box.className = "preview-stat";
    const numEl = document.createElement("span");
    numEl.className = "preview-stat-num";
    numEl.textContent = it.num;
    const lblEl = document.createElement("span");
    lblEl.className = "preview-stat-label";
    lblEl.textContent = it.label;
    box.append(numEl, lblEl);
    return box;
  });
  container.replaceChildren(...nodes);
}

function renderShowcasesPreview(container, showcases) {
  const cards = showcases.slice(0, 4).map((s) => {
    const card = document.createElement("a");
    card.className = "preview-showcase-card";
    card.href = resolvePreviewHref(s.href, `../showcases/${s.slug}/`);

    const media = document.createElement("div");
    media.className = "preview-showcase-media";
    const img = document.createElement("img");
    img.src = resolvePreviewHref(
      s.thumb,
      `../showcases/thumbs/${encodeURIComponent(s.slug)}.webp`,
    );
    img.width = 720;
    img.height = 480;
    img.loading = "lazy";
    img.decoding = "async";
    img.alt = s.title || s.slug;
    media.append(img);

    const copy = document.createElement("div");
    copy.className = "preview-showcase-copy";
    const kicker = document.createElement("p");
    kicker.className = "eyebrow";
    kicker.textContent = s.kicker || "Signature Showcase";
    const h4 = document.createElement("h4");
    h4.textContent = s.title || s.slug;
    const desc = document.createElement("p");
    desc.textContent = s.description || "";
    copy.append(kicker, h4, desc);

    card.append(media, copy);
    return card;
  });
  container.replaceChildren(...cards);
}

function renderModelsPreview(container, models) {
  const cards = models.slice(0, 6).map((m) => {
    const card = document.createElement("a");
    card.className = "preview-model-card";
    card.href = resolvePreviewHref(m.href, `../models/${encodeURIComponent(m.slug)}/`);

    const h4 = document.createElement("h4");
    h4.textContent = m.name || m.slug;

    const tags = document.createElement("div");
    tags.className = "tags";
    const taskTag = document.createElement("span");
    taskTag.className = "tag";
    taskTag.textContent = m.task || "model";
    const backendTag = document.createElement("span");
    backendTag.className = m.backend === "webgpu" ? "tag tag-webgpu" : "tag tag-run";
    backendTag.textContent = m.backend === "webgpu" ? "WebGPU" : "WASM";
    tags.append(taskTag, backendTag);
    if (typeof m.sizeMB === "number") {
      const sizeTag = document.createElement("span");
      sizeTag.className = "tag";
      sizeTag.textContent = `~${m.sizeMB} MB`;
      tags.append(sizeTag);
    }

    const blurb = document.createElement("p");
    blurb.textContent = m.blurb || m.unlocks || m.hfId || "";

    card.append(h4, tags, blurb);
    return card;
  });
  container.replaceChildren(...cards);
}

async function hydrateDigestPreview() {
  const statsEl = document.getElementById("preview-stats");
  const showcasesEl = document.getElementById("preview-showcases");
  const modelsEl = document.getElementById("preview-models");
  const metaEl = document.getElementById("preview-summary-meta");
  if (!statsEl || !showcasesEl || !modelsEl) return;

  try {
    let feed = null;
    const res = await fetch("../newsletter-feed.json");
    if (res.ok) {
      feed = await res.json();
    } else {
      const builtRes = await fetch("../models-built.json");
      if (builtRes.ok) {
        const builtData = await builtRes.json();
        feed = {
          stats: {
            builtCount: builtData?.counts?.built ?? builtData?.built?.length ?? 0,
            showcaseCount: 36,
            subdomainCount: 25,
          },
          showcases: [],
          models: builtData?.built || [],
        };
      }
    }

    if (!feed) {
      if (metaEl) metaEl.textContent = "Snapshot unavailable offline";
      return;
    }

    renderStats(statsEl, feed.stats || {});
    if (Array.isArray(feed.showcases) && feed.showcases.length > 0) {
      renderShowcasesPreview(showcasesEl, feed.showcases);
    } else {
      const note = document.createElement("p");
      note.className = "muted";
      note.textContent = "Browse all Signature Showcases on /showcases/.";
      showcasesEl.replaceChildren(note);
    }
    const models = Array.isArray(feed.models) ? feed.models : [];
    renderModelsPreview(modelsEl, models.slice(-6).reverse());
    if (metaEl) {
      metaEl.textContent = `${feed.stats?.builtCount ?? models.length} built · ${
        feed.stats?.showcaseCount ?? 0
      } showcases`;
    }
  } catch {
    if (metaEl) metaEl.textContent = "Preview unavailable";
  }
}

mountSiteShell({ active: "newsletter", rootPrefix: "../" });
wireSubscribeForm();
wireIdeaForm();
void hydrateDigestPreview();
