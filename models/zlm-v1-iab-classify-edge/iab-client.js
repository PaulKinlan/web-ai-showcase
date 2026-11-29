// Front-end lifecycle-safe Web Worker clients, pure-DOM rendering helpers (createElement + replaceChildren,
// strictly DOM APIs without raw HTML string injection), HiDPI canvas visualizers (reading CSS custom properties — zero raw hex),
// WordPiece token window inspector, drag-and-drop/paste wiring, and OWASP-safe export helpers
// for ZLM v1 IAB Classify Edge.

import {
  DEFAULT_MAX_PER_HEAD,
  DEFAULT_MAX_TOKENS,
  DEFAULT_THRESHOLD,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./iab-core.mjs";

const IAB_WORKER_URL = new URL("./worker.js", import.meta.url);
const SST2_WORKER_URL = new URL(
  "../distilbert-base-uncased-finetuned-sst-2-english/worker.js",
  import.meta.url,
);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

/** Yield back to the main thread using scheduler.yield() with setTimeout fallback (break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── 1. ZLM v1 IAB Classify Edge Worker Client ────────────────────────────────

export class ZlmIabEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerUrl = IAB_WORKER_URL;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.labelCount = 2271;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "ZLM IAB worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("ZLM IAB worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);

    if (this._inFlight) {
      const cur = this._inFlight;
      this._inFlight = null;
      cur.reject(err);
    }
    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") this.onProgress(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB || WASM_SIZE_MB;
      if (msg.labelCount) this.labelCount = msg.labelCount;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) {
        w.resolve({
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          labelCount: this.labelCount,
        });
      }
      this._pump();
      return;
    }
    if (msg.type === "batchItem") {
      const p = this._pending.get(msg.id);
      if (p && typeof p.onItem === "function") {
        p.onItem(msg);
      }
      return;
    }
    if (msg.type === "result" || msg.type === "compareResult" || msg.type === "batchResult") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pump();
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || "Worker inference failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        p.reject(err);
        this._pump();
      } else {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        labelCount: this.labelCount,
      });
    }
    const w = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        w.postMessage({ type: "load" });
      }
    });
  }

  _enqueue(payload, { onItem = null } = {}) {
    if (!this.worker) {
      return Promise.reject(makeDisposedError("Model is not initialized"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject, onItem });
      this._pump();
    });
  }

  _pump() {
    if (this._inFlight || !this._queue.length || !this.worker) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    this.worker.postMessage(next.payload);
  }

  classify(
    text,
    {
      threshold = DEFAULT_THRESHOLD,
      maxPerHead = DEFAULT_MAX_PER_HEAD,
      maxLength = DEFAULT_MAX_TOKENS,
      fixedPad128 = false,
      includeTokens = true,
    } = {},
  ) {
    return this._enqueue({
      type: "classify",
      text: String(text ?? ""),
      threshold,
      maxPerHead,
      maxLength,
      fixedPad128,
      includeTokens,
    });
  }

  compareModes(text, { threshold = DEFAULT_THRESHOLD, maxPerHead = DEFAULT_MAX_PER_HEAD } = {}) {
    return this._enqueue({
      type: "compareModes",
      text: String(text ?? ""),
      threshold,
      maxPerHead,
    });
  }

  classifyBatch(
    items,
    {
      threshold = DEFAULT_THRESHOLD,
      maxPerHead = DEFAULT_MAX_PER_HEAD,
      maxLength = DEFAULT_MAX_TOKENS,
      onItem = null,
    } = {},
  ) {
    return this._enqueue(
      {
        type: "classifyBatch",
        items,
        threshold,
        maxPerHead,
        maxLength,
      },
      { onItem },
    );
  }

  cancelActiveBatch() {
    if (!this.worker || !this._inFlight) return;
    if (this._inFlight.payload?.type === "classifyBatch") {
      try {
        this.worker.postMessage({ type: "cancelBatch", targetId: this._inFlight.id });
      } catch {
        // Ignore if worker already terminated.
      }
    }
  }

  async dispose() {
    this._teardownWorker(makeDisposedError("ZLM IAB model released from memory"), {
      sendDispose: true,
    });
  }
}

// ── 2. Sibling Stage 2 SST-2 Sentiment Client ────────────────────────────────

export class SiblingSst2Client {
  constructor({ workerFactory = null } = {}) {
    this._workerUrl = SST2_WORKER_URL;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "SST-2 sentiment worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("SST-2 sentiment worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    const waiters = this._loadWaiters.splice(0);
    for (const wt of waiters) wt.reject(err);
    if (this._inFlight) {
      const cur = this._inFlight;
      this._inFlight = null;
      cur.reject(err);
    }
    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") this.onProgress(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || STAGE2_DTYPE;
      this.sizeMB = msg.sizeMB || STAGE2_SIZE_MB;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) {
        w.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
      }
      this._pump();
      return;
    }
    if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pump();
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || "Stage 2 sentiment inference failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        p.reject(err);
        this._pump();
      } else {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const w = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        w.postMessage({ type: "load" });
      }
    });
  }

  _pump() {
    if (this._inFlight || !this._queue.length || !this.worker) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    this.worker.postMessage(next.payload);
  }

  classify(text) {
    if (!this.worker) {
      return Promise.reject(makeDisposedError("Stage 2 sentiment model is not initialized"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: {
          type: "classify",
          id,
          text: String(text ?? ""),
          includeTokens: false,
          includeLogits: true,
        },
        resolve,
        reject,
      });
      this._pump();
    });
  }

  async dispose() {
    this._teardownWorker(makeDisposedError("Stage 2 sentiment model released from memory"), {
      sendDispose: true,
    });
  }
}

// ── 3. Pure-DOM Helpers ──────────────────────────────────────────────────────

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "textContent") node.textContent = String(v);
    else if (k === "class" || k === "className") node.className = String(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k === "checked") node.checked = Boolean(v);
    else if (k === "value") node.value = String(v);
    else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
    else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  const kids = Array.isArray(children) ? children : [children];
  for (const child of kids) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number"
      ? document.createTextNode(String(child))
      : child);
  }
  return node;
}

export function clearChildren(node) {
  if (node) node.replaceChildren();
}

export function fmtPct(prob, digits = 1) {
  const n = Number(prob);
  if (!Number.isFinite(n)) return "–";
  return `${(n * 100).toFixed(digits)}%`;
}

export function fmtSignedPct(delta, digits = 1) {
  const n = Number(delta);
  if (!Number.isFinite(n)) return "–";
  const sign = n > 0 ? "+" : n < 0 ? "−" : "";
  return `${sign}${(Math.abs(n) * 100).toFixed(digits)} pp`;
}

export function formatSafetyLabel(status) {
  if (status === "sensitive-flagged") return "Sensitive Flagged";
  if (status === "review") return "Needs Review";
  return "Brand-Safe";
}

// ── 4. Editorial Score Bars & Taxonomy Renderers ─────────────────────────────

export function renderTaxonomyList(
  container,
  items,
  {
    showHierarchy = true,
    showLogits = true,
    emptyText = "No labels exceed the active sigmoid threshold.",
  } = {},
) {
  if (!container) return;
  if (!items || !items.length) {
    container.replaceChildren(el("p", { class: "iab-empty", textContent: emptyText }));
    return;
  }

  const frag = document.createDocumentFragment();
  for (const item of items) {
    const pct = Math.max(0, Math.min(100, item.score * 100));
    const fillClass = item.isSensitive
      ? "iab-bar-fill is-warn"
      : item.head === "audience"
        ? "iab-bar-fill is-audience"
        : "iab-bar-fill";

    const metaParts = [];
    if (showHierarchy && item.head === "audience" && item.hierarchyPath && item.hierarchyPath !== item.displayName) {
      metaParts.push(item.hierarchyPath);
    } else if (item.head === "audience") {
      metaParts.push(`Audience · ${item.branch}`);
    } else {
      metaParts.push("Content 3.0");
    }
    if (item.isSensitive) metaParts.push("Sensitive category");
    if (item.isDemographic) metaParts.push("Contextual hint only");
    if (showLogits && Number.isFinite(item.logit)) {
      metaParts.push(`z = ${item.logit >= 0 ? "+" : ""}${item.logit.toFixed(2)}`);
    }

    const row = el("div", { class: "iab-score-row" }, [
      el("div", { class: "iab-score-head" }, [
        el("div", { class: "iab-score-titles" }, [
          el("span", { class: "iab-score-name", textContent: item.displayName }),
          el("span", { class: "iab-score-path", textContent: metaParts.join(" · ") }),
        ]),
        el("span", { class: "iab-score-val", textContent: fmtPct(item.score, 1) }),
      ]),
      el("div", { class: "iab-bar-track", role: "presentation" }, [
        el("div", { class: fillClass, style: { width: `${pct.toFixed(1)}%` } }),
      ]),
    ]);
    frag.append(row);
  }
  container.replaceChildren(frag);
}

export function renderDeltaList(container, diffs, { emptyText = "Edit text or apply a perturbation to measure shifts." } = {}) {
  if (!container) return;
  if (!diffs || !diffs.length) {
    container.replaceChildren(el("p", { class: "iab-empty", textContent: emptyText }));
    return;
  }

  const frag = document.createDocumentFragment();
  for (const d of diffs) {
    const dirClass = d.delta > 0.005 ? "is-up" : d.delta < -0.005 ? "is-down" : "is-flat";
    const statusText = d.status === "added"
      ? "Crossed ≥ threshold"
      : d.status === "dropped"
        ? "Dropped < threshold"
        : d.status === "retained"
          ? "Active in both"
          : "Sub-threshold";

    frag.append(
      el("div", { class: "iab-delta-row" }, [
        el("div", { class: "iab-delta-info" }, [
          el("span", { class: "iab-score-name", textContent: d.displayName }),
          el("span", {
            class: "iab-score-path",
            textContent: `${d.head === "content" ? "Content" : d.branch} · ${fmtPct(d.baseScore, 1)} → ${fmtPct(d.editScore, 1)} · ${statusText}`,
          }),
        ]),
        el("span", { class: `iab-delta-val ${dirClass}`, textContent: fmtSignedPct(d.delta, 1) }),
      ]),
    );
  }
  container.replaceChildren(frag);
}

export function renderTokenRibbon(container, tokenInfo, maxLength = DEFAULT_MAX_TOKENS) {
  if (!container) return;
  if (!tokenInfo || !tokenInfo.pieces?.length) {
    container.replaceChildren(
      el("p", { class: "iab-empty", textContent: "Run classification to inspect uncased BERT WordPiece tokens." }),
    );
    return;
  }

  const frag = document.createDocumentFragment();
  for (const p of tokenInfo.pieces) {
    const cls = ["iab-tok"];
    if (p.isSpecial) cls.push("is-special");
    else if (p.isUnknown) cls.push("is-unk");
    else if (p.isSubword) cls.push("is-subword");
    if (p.clipped) cls.push("is-clipped");

    frag.append(
      el("span", {
        class: cls.join(" "),
        title: `Token #${p.index} (id ${p.id})${p.clipped ? ` — past ${maxLength}-token cutoff` : ""}`,
        textContent: p.token,
      }),
    );
  }
  if (tokenInfo.fullTokenCount > tokenInfo.pieces.length) {
    frag.append(
      el("span", {
        class: "iab-tok is-special",
        textContent: `+${tokenInfo.fullTokenCount - tokenInfo.pieces.length} more tokens`,
      }),
    );
  }
  container.replaceChildren(frag);
}

// ── 5. HiDPI Canvas Visualizers (CSS-Token Driven, Zero Raw Hex) ─────────────

function readThemeColors() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: pick("--bg-raised", "Canvas"),
    surface: pick("--bg-secondary", "Canvas"),
    border: pick("--border", "GrayText"),
    ink: pick("--color", "CanvasText"),
    muted: pick("--muted", "GrayText"),
    accent: pick("--accent", "Highlight"),
    good: pick("--good", "CanvasText"),
    warn: pick("--warn", "CanvasText"),
    bad: pick("--bad", "CanvasText"),
    fontMono: pick("--font-mono", "ui-monospace, monospace"),
    fontBody: pick("--font-body", "system-ui, sans-serif"),
  };
}

function setupHiDpiCanvas(canvas, heightCss = 220) {
  const rect = canvas.getBoundingClientRect();
  const widthCss = Math.max(260, Math.round(rect.width || canvas.clientWidth || 560));
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  canvas.width = Math.round(widthCss * dpr);
  canvas.height = Math.round(heightCss * dpr);
  canvas.style.height = `${heightCss}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: widthCss, height: heightCss };
}

/**
 * Draw log-scaled 10-bin sigmoid probability histogram across all 2,271 labels
 * (704 Content 3.0 vs 1,567 Audience 1.1). Log scale makes both the 2,200+ near-zero tail
 * and the handful of high-confidence active tags legible at once.
 */
export function renderSigmoidHistogramCanvas(canvas, histogram, activeThreshold = DEFAULT_THRESHOLD) {
  if (!canvas || !histogram) return;
  const colors = readThemeColors();
  const { ctx, width, height } = setupHiDpiCanvas(canvas, 224);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, width, height);

  const pad = { top: 28, right: 16, bottom: 38, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const content = histogram.content || [];
  const audience = histogram.audience || [];
  const maxVal = Math.max(10, ...content, ...audience);
  const logMax = Math.log10(maxVal + 1);

  // Horizontal log gridlines (1, 10, 100, 1000)
  ctx.font = `11px ${colors.fontMono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of [1, 10, 100, 1000]) {
    if (tick > maxVal * 1.4 && tick > 10) continue;
    const y = pad.top + plotH - (Math.log10(tick + 1) / logMax) * plotH;
    ctx.strokeStyle = colors.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();
    ctx.fillStyle = colors.muted;
    ctx.fillText(String(tick), pad.left - 6, y);
  }

  // Bars
  const nBins = 10;
  const groupW = plotW / nBins;
  const barW = Math.max(4, Math.floor((groupW - 8) / 2));

  for (let i = 0; i < nBins; i++) {
    const gx = pad.left + i * groupW + 4;
    const cVal = content[i] || 0;
    const aVal = audience[i] || 0;

    if (cVal > 0) {
      const h = Math.max(2, (Math.log10(cVal + 1) / logMax) * plotH);
      ctx.fillStyle = colors.accent;
      ctx.fillRect(gx, pad.top + plotH - h, barW, h);
    }
    if (aVal > 0) {
      const h = Math.max(2, (Math.log10(aVal + 1) / logMax) * plotH);
      ctx.fillStyle = colors.good;
      ctx.fillRect(gx + barW + 2, pad.top + plotH - h, barW, h);
    }

    // X-axis labels (every 2nd on narrow screens)
    if (width >= 420 || i % 2 === 0 || i === nBins - 1) {
      ctx.fillStyle = colors.muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`.${i}`, gx + barW, pad.top + plotH + 8);
    }
  }

  // Active threshold marker line
  const tx = pad.left + Math.min(1, Math.max(0, activeThreshold)) * plotW;
  ctx.save();
  ctx.strokeStyle = colors.warn;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(tx, pad.top - 4);
  ctx.lineTo(tx, pad.top + plotH);
  ctx.stroke();
  ctx.restore();

  // Legend
  ctx.font = `11px ${colors.fontMono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillStyle = colors.accent;
  ctx.fillRect(pad.left, 10, 10, 8);
  ctx.fillStyle = colors.ink;
  ctx.fillText("Content (704)", pad.left + 14, 14);

  const leg2 = pad.left + 118;
  ctx.fillStyle = colors.good;
  ctx.fillRect(leg2, 10, 10, 8);
  ctx.fillStyle = colors.ink;
  ctx.fillText("Audience (1,567)", leg2 + 14, 14);

  if (width >= 380) {
    ctx.fillStyle = colors.warn;
    ctx.textAlign = "right";
    ctx.fillText(`τ = ${activeThreshold.toFixed(2)}`, width - pad.right, 14);
  }
}

/**
 * Draw threshold sweep curve (Content & Audience active tag counts at τ = 0.1..0.9).
 */
export function renderThresholdSweepCanvas(canvas, sweep, activeThreshold = DEFAULT_THRESHOLD) {
  if (!canvas || !Array.isArray(sweep) || !sweep.length) return;
  const colors = readThemeColors();
  const { ctx, width, height } = setupHiDpiCanvas(canvas, 224);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, width, height);

  const pad = { top: 28, right: 18, bottom: 38, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxCount = Math.max(6, ...sweep.map((p) => Math.max(p.content, p.audience)));
  const xFor = (t) => pad.left + ((t - 0.1) / 0.8) * plotW;
  const yFor = (v) => pad.top + plotH - (v / maxCount) * plotH;

  // Grid
  ctx.font = `11px ${colors.fontMono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const val = Math.round((maxCount * i) / 4);
    const y = yFor(val);
    ctx.strokeStyle = colors.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();
    ctx.fillStyle = colors.muted;
    ctx.fillText(String(val), pad.left - 6, y);
  }

  const drawSeries = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    sweep.forEach((pt, idx) => {
      const x = xFor(pt.threshold);
      const y = yFor(pt[key]);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    for (const pt of sweep) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(xFor(pt.threshold), yFor(pt[key]), 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  drawSeries("content", colors.accent);
  drawSeries("audience", colors.good);

  // X ticks
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillStyle = colors.muted;
  sweep.forEach((pt, idx) => {
    if (width >= 420 || idx % 2 === 0) {
      ctx.fillText(pt.threshold.toFixed(1), xFor(pt.threshold), pad.top + plotH + 8);
    }
  });

  // Active threshold vertical rule
  const clamped = Math.min(0.9, Math.max(0.1, activeThreshold));
  const tx = xFor(clamped);
  ctx.save();
  ctx.strokeStyle = colors.warn;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(tx, pad.top);
  ctx.lineTo(tx, pad.top + plotH);
  ctx.stroke();
  ctx.restore();

  // Legend
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillStyle = colors.accent;
  ctx.fillRect(pad.left, 10, 10, 8);
  ctx.fillStyle = colors.ink;
  ctx.fillText("Content ≥ τ", pad.left + 14, 14);

  ctx.fillStyle = colors.good;
  ctx.fillRect(pad.left + 108, 10, 10, 8);
  ctx.fillStyle = colors.ink;
  ctx.fillText("Audience ≥ τ", pad.left + 122, 14);
}

// ── 6. File Drop, Paste & Blob Download Helpers ──────────────────────────────

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 15_000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    URL.revokeObjectURL(url);
  }
  pendingBlobUrls.clear();
}

export function wireDropAndPaste({ dropZone, fileInput, onFileText, onPasteText }) {
  if (fileInput) {
    fileInput.addEventListener("change", async () => {
      const file = fileInput.files?.[0];
      if (!file) return;
      try {
        const text = await file.text();
        onFileText?.(text, file.name);
      } finally {
        fileInput.value = "";
      }
    });
  }

  if (dropZone) {
    const setDrag = (on) => dropZone.classList.toggle("is-dragover", on);
    dropZone.addEventListener("dragenter", (e) => {
      e.preventDefault();
      setDrag(true);
    });
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      setDrag(true);
    });
    dropZone.addEventListener("dragleave", (e) => {
      if (!dropZone.contains(e.relatedTarget)) setDrag(false);
    });
    dropZone.addEventListener("drop", async (e) => {
      e.preventDefault();
      setDrag(false);
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        const text = await file.text();
        onFileText?.(text, file.name);
      }
    });
  }

  if (typeof onPasteText === "function") {
    window.addEventListener("paste", (e) => {
      const target = e.target;
      if (target && (target.tagName === "TEXTAREA" || target.tagName === "INPUT" || target.isContentEditable)) {
        return;
      }
      const clip = e.clipboardData?.getData("text/plain");
      if (clip && clip.trim()) {
        onPasteText(clip);
      }
    });
  }
}
