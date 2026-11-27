// lib/show-code.js — Zero-dependency, zero-CLS "</> Show the code" disclosure helper.
// Hydrates <details class="show-code" data-src="..."> lazily on first open, fetches the real
// ES module / HTML source file, displays it with line counts and a clipboard copy button, and
// surfaces fetch or copy errors visibly inside the panel. Uses public/styles.css tokens strictly.

const STYLE_ID = "webai-show-code-styles";

export const SHOW_CODE_STYLES = `
details.show-code {
  margin: 1rem 0;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--bg-raised);
  box-shadow: var(--shadow-sm);
  overflow: hidden;
}
details.show-code > summary {
  list-style: none;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem;
  min-block-size: 2.75rem;
  padding: 0.6rem 0.95rem;
  cursor: pointer;
  font-family: var(--font-body);
  font-size: 0.9rem;
  font-weight: 500;
  color: var(--color);
  user-select: none;
  transition: background-color 0.15s ease, color 0.15s ease;
}
details.show-code > summary::-webkit-details-marker {
  display: none;
}
details.show-code > summary:hover {
  background: var(--bg-secondary);
  color: var(--accent);
}
details.show-code[open] > summary {
  border-bottom: 1px solid var(--border);
  background: var(--bg-secondary);
}
details.show-code .sc-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono);
  font-size: 0.74rem;
  font-weight: 600;
  padding: 0.14rem 0.45rem;
  border-radius: 6px;
  border: 1px solid color-mix(in srgb, var(--accent) 32%, var(--border));
  background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised));
  color: var(--accent);
}
details.show-code .sc-hint {
  margin-inline-start: auto;
  font-family: var(--font-mono);
  font-size: 0.74rem;
  color: var(--muted);
}
details.show-code .sc-chevron {
  display: inline-block;
  font-size: 0.78rem;
  color: var(--muted);
  transition: transform 0.16s ease;
}
details.show-code[open] .sc-chevron {
  transform: rotate(90deg);
}
details.show-code .sc-body {
  padding: 0.85rem 0.95rem 0.95rem;
  background: var(--bg-raised);
}
details.show-code .sc-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem 0.75rem;
  margin-bottom: 0.65rem;
}
details.show-code .sc-meta {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  font-family: var(--font-mono);
  font-size: 0.76rem;
  color: var(--muted);
  min-inline-size: 0;
}
details.show-code .sc-meta a {
  color: var(--accent);
  text-decoration: underline;
  word-break: break-all;
}
details.show-code .sc-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}
details.show-code .sc-copy,
details.show-code .sc-retry {
  min-block-size: 2.75rem;
  padding: 0.4rem 0.85rem;
  font-size: 0.82rem;
}
details.show-code .sc-status {
  font-family: var(--font-mono);
  font-size: 0.78rem;
  color: var(--muted);
  margin: 0;
}
details.show-code .sc-status.ok {
  color: var(--good);
}
details.show-code .sc-status.err {
  color: var(--bad);
}
details.show-code .sc-pre {
  margin: 0;
  max-block-size: min(26rem, 65vh);
  overflow: auto;
  white-space: pre;
  overflow-wrap: normal;
  font-size: 0.8rem;
  line-height: 1.5;
  background: var(--bg-secondary);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 0.85rem 1rem;
  box-shadow: none;
}
details.show-code .sc-pre code {
  white-space: pre;
  overflow-wrap: normal;
}
@media (prefers-reduced-motion: reduce) {
  details.show-code > summary,
  details.show-code .sc-chevron {
    transition: none;
  }
}
`;

/**
 * Validate and resolve a data-src URL relative to baseUrl.
 * Refuses javascript:, data:, blob:, and cross-origin URLs when baseUrl is http(s).
 */
export function resolveSourceUrl(rawSrc, baseUrl = "https://webai.show/") {
  if (typeof rawSrc !== "string") return null;
  const trimmed = rawSrc.trim();
  if (!trimmed) return null;
  if (/^(?:javascript|data|vbscript|blob):/i.test(trimmed)) return null;
  try {
    const base = new URL(baseUrl);
    const resolved = new URL(trimmed, base);
    if (resolved.protocol !== "http:" && resolved.protocol !== "https:") return null;
    if (resolved.origin !== base.origin) return null;
    return resolved.href;
  } catch {
    return null;
  }
}

/**
 * Slice a source file by optional 1-based inclusive "start-end" range.
 * Returns { text, startLine, endLine, totalLines, truncated }.
 */
export function extractSourceSnippet(sourceText, { lines } = {}) {
  const normalized = String(sourceText ?? "").replace(/\r\n?/g, "\n").replace(/\n+$/, "");
  const allLines = normalized ? normalized.split("\n") : [];
  const totalLines = allLines.length;

  if (!lines || typeof lines !== "string") {
    return {
      text: normalized,
      startLine: totalLines ? 1 : 0,
      endLine: totalLines,
      totalLines,
      truncated: false,
    };
  }

  const m = lines.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/);
  if (!m) {
    return {
      text: normalized,
      startLine: totalLines ? 1 : 0,
      endLine: totalLines,
      totalLines,
      truncated: false,
    };
  }

  const start = Math.max(1, Math.min(totalLines || 1, Number(m[1])));
  const rawEnd = m[2] ? Number(m[2]) : start;
  const end = Math.max(start, Math.min(totalLines, rawEnd));
  const slice = allLines.slice(start - 1, end);

  return {
    text: slice.join("\n"),
    startLine: totalLines ? start : 0,
    endLine: totalLines ? end : 0,
    totalLines,
    truncated: start > 1 || end < totalLines,
  };
}

export function ensureShowCodeStyles(doc = typeof document !== "undefined" ? document : null) {
  if (!doc || !doc.head) return null;
  const existing = doc.getElementById(STYLE_ID);
  if (existing) return existing;
  const style = doc.createElement("style");
  style.id = STYLE_ID;
  style.textContent = SHOW_CODE_STYLES;
  doc.head.append(style);
  return style;
}

function getAttr(el, name) {
  return typeof el.getAttribute === "function" ? el.getAttribute(name) : el.dataset?.[name];
}

function upgradeSummary(detailsEl, doc) {
  let summary = detailsEl.querySelector("summary");
  if (!summary) {
    summary = doc.createElement("summary");
    summary.textContent = "Show the code";
    detailsEl.prepend(summary);
  }
  if (summary.dataset && summary.dataset.scUpgraded === "1") return summary;

  if (!summary.querySelector(".sc-badge")) {
    const badge = doc.createElement("span");
    badge.className = "sc-badge";
    badge.setAttribute("aria-hidden", "true");
    badge.textContent = "</>";
    summary.prepend(badge);
  }
  const rawSrc = getAttr(detailsEl, "data-src");
  if (rawSrc && !summary.querySelector(".sc-hint")) {
    const hint = doc.createElement("span");
    hint.className = "sc-hint";
    hint.textContent = rawSrc.replace(/^(?:\.\.\/)+/, "");
    summary.append(hint);
  }
  if (!summary.querySelector(".sc-chevron")) {
    const chev = doc.createElement("span");
    chev.className = "sc-chevron";
    chev.setAttribute("aria-hidden", "true");
    chev.textContent = "▸";
    summary.append(chev);
  }
  if (summary.dataset) summary.dataset.scUpgraded = "1";
  return summary;
}

/**
 * Wire a single <details class="show-code"> element for lazy source hydration + copy button.
 */
export function setupShowCodePanel(
  detailsEl,
  {
    fetchImpl = typeof fetch !== "undefined" ? fetch : null,
    clipboard = typeof navigator !== "undefined" ? navigator.clipboard : null,
    doc = typeof document !== "undefined" ? document : null,
    baseUrl = typeof location !== "undefined" ? location.href : "https://webai.show/",
  } = {},
) {
  if (!detailsEl || !doc) return null;
  if (detailsEl.dataset && detailsEl.dataset.scHydrated === "1") return null;
  if (detailsEl.dataset) detailsEl.dataset.scHydrated = "1";

  upgradeSummary(detailsEl, doc);

  const rawSrc = getAttr(detailsEl, "data-src");
  const linesSpec = getAttr(detailsEl, "data-lines");
  const inlineCodeEl = !rawSrc ? detailsEl.querySelector("pre > code, code") : null;
  const inlineText = inlineCodeEl ? inlineCodeEl.textContent : null;

  let loaded = false;
  let loading = false;
  let bodyEl = null;

  function ensureBody() {
    if (bodyEl) return bodyEl;
    bodyEl = doc.createElement("div");
    bodyEl.className = "sc-body";
    detailsEl.append(bodyEl);
    return bodyEl;
  }

  function renderCodeView({ text, label, rawHref, lineNote }) {
    const body = ensureBody();
    body.textContent = "";

    const toolbar = doc.createElement("div");
    toolbar.className = "sc-toolbar";

    const meta = doc.createElement("div");
    meta.className = "sc-meta";
    if (rawHref) {
      const link = doc.createElement("a");
      link.href = rawHref;
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = label;
      meta.append(link);
    } else {
      const span = doc.createElement("span");
      span.textContent = label;
      meta.append(span);
    }
    if (lineNote) {
      const note = doc.createElement("span");
      note.textContent = `· ${lineNote}`;
      meta.append(note);
    }

    const actions = doc.createElement("div");
    actions.className = "sc-actions";

    const status = doc.createElement("p");
    status.className = "sc-status";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");
    status.setAttribute("aria-atomic", "true");

    const copyBtn = doc.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "secondary sc-copy";
    copyBtn.textContent = "Copy code";
    copyBtn.addEventListener("click", async () => {
      try {
        if (!clipboard || typeof clipboard.writeText !== "function") {
          throw new Error("Clipboard API unavailable");
        }
        await clipboard.writeText(text);
        status.className = "sc-status ok";
        status.textContent = "Copied to clipboard";
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy code";
        }, 1800);
      } catch {
        status.className = "sc-status err";
        status.textContent = "Copy failed — select and copy from the code block below.";
      }
    });

    actions.append(status, copyBtn);
    toolbar.append(meta, actions);

    const pre = doc.createElement("pre");
    pre.className = "sc-pre";
    pre.setAttribute("tabindex", "0");
    const code = doc.createElement("code");
    code.textContent = text;
    pre.append(code);

    body.append(toolbar, pre);
  }

  function renderError(message) {
    const body = ensureBody();
    body.textContent = "";

    const msg = doc.createElement("p");
    msg.className = "status err sc-status err";
    msg.setAttribute("role", "alert");
    msg.textContent = message;

    const retry = doc.createElement("button");
    retry.type = "button";
    retry.className = "secondary sc-retry";
    retry.textContent = "Retry loading source";
    retry.addEventListener("click", () => {
      loaded = false;
      loadSource();
    });

    body.append(msg, retry);
  }

  async function loadSource() {
    if (loaded || loading) return;

    if (!rawSrc) {
      if (inlineText !== null) {
        const existingPre = detailsEl.querySelector("pre");
        if (existingPre) existingPre.remove();
        const snippet = extractSourceSnippet(inlineText, { lines: linesSpec });
        const lineNote = `${snippet.totalLines} line${snippet.totalLines === 1 ? "" : "s"}`;
        renderCodeView({
          text: snippet.text,
          label: getAttr(detailsEl, "data-label") || "Inline example",
          rawHref: null,
          lineNote,
        });
        loaded = true;
      }
      return;
    }

    const resolvedUrl = resolveSourceUrl(rawSrc, baseUrl);
    if (!resolvedUrl) {
      renderError(`Refused to load invalid or cross-origin source path: ${rawSrc}`);
      return;
    }
    if (typeof fetchImpl !== "function") {
      renderError("Fetch API is unavailable in this environment.");
      return;
    }

    loading = true;
    const body = ensureBody();
    body.textContent = "";
    const loadingP = doc.createElement("p");
    loadingP.className = "status sc-status";
    loadingP.textContent = `Loading ${rawSrc}…`;
    body.append(loadingP);

    try {
      const res = await fetchImpl(resolvedUrl);
      if (!res || !res.ok) {
        throw new Error(`HTTP ${res ? res.status : "error"} fetching ${rawSrc}`);
      }
      const rawText = await res.text();
      const snippet = extractSourceSnippet(rawText, { lines: linesSpec });
      const displayLabel = getAttr(detailsEl, "data-label") || rawSrc.replace(/^(?:\.\.\/)+/, "");
      const lineNote = snippet.truncated
        ? `lines ${snippet.startLine}–${snippet.endLine} of ${snippet.totalLines}`
        : `${snippet.totalLines} line${snippet.totalLines === 1 ? "" : "s"}`;

      renderCodeView({
        text: snippet.text,
        label: displayLabel,
        rawHref: rawSrc,
        lineNote,
      });
      loaded = true;
    } catch (err) {
      renderError(`Couldn't load source code (${rawSrc}): ${err?.message || err}`);
    } finally {
      loading = false;
    }
  }

  detailsEl.addEventListener("toggle", () => {
    if (detailsEl.open) loadSource();
  });

  if (detailsEl.open) {
    loadSource();
  }

  return { loadSource };
}

/**
 * Hydrate all <details class="show-code"> panels inside root.
 */
export function hydrateShowCode(root = typeof document !== "undefined" ? document : null, options = {}) {
  if (!root || typeof root.querySelectorAll !== "function") return [];
  const doc = options.doc || (root.nodeType === 9 ? root : root.ownerDocument || (typeof document !== "undefined" ? document : null));
  ensureShowCodeStyles(doc);
  const panels = [...root.querySelectorAll("details.show-code")];
  return panels.map((el) => setupShowCodePanel(el, { ...options, doc }));
}

if (typeof document !== "undefined") {
  const boot = () => hydrateShowCode(document);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    boot();
  }
}
