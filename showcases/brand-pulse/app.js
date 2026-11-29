// Brand Pulse Studio Controller (/showcases/brand-pulse/, standalone PWA: pulse.webai.show)
// Chains 3 audited on-device CPU WASM Web Workers off the main thread with zero duplicate runtimes:
//   1. Social Sentiment (125.91 MB q8 WASM):    ../../models/twitter-roberta-base-sentiment-latest/worker.js
//   2. Financial Sentiment (82.76 MB q8 WASM):  ../../models/distilroberta-finetuned-financial-news-sentiment-analysis/worker.js
//   3. Zero-Shot Topic Triage (87.25 MB q8):    ../../models/zero-shot-text/worker.js (returns res.classNames)
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, and registerBrandPulseWebMcpTools cleanly.

import {
  BRAND_PRESETS,
  buildTopicSentimentHeatmap,
  computeSignalDivergence,
  DEFAULT_SIMULATOR_TEXT,
  DEFAULT_TOPICS,
  DISCLAIMER_TEXT,
  filterSignalRows,
  formatPulseCsv,
  formatPulseJson,
  formatPulseMarkdown,
  getPresetById,
  mapNliClassProbabilities,
  MAX_TOPICS,
  MAX_UPLOAD_BYTES,
  MIN_TOPICS,
  normalizeThreeClassSentiment,
  normalizeTopics,
  parseBrandPulseInput,
  preprocessSocialText,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  STAGE3_DTYPE,
  STAGE3_SIZE_MB,
  summarizePulseMetrics,
} from "./pulse-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL(
    "../../models/twitter-roberta-base-sentiment-latest/worker.js",
    import.meta.url,
  ),
  stage2: new URL(
    "../../models/distilroberta-finetuned-financial-news-sentiment-analysis/worker.js",
    import.meta.url,
  ),
  stage3: new URL("../../models/zero-shot-text/worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Lifecycle-Safe FIFO Stage Worker Client ──────────────────────────────────

export class StageWorkerClient {
  constructor({ label, workerUrl, workerFactory = null, resultTypes = ["result"] }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this.disposeSeq += 1;
      this._teardown(worker, err, { sendDispose: false });
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    if (worker) {
      if (sendDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        worker.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    this._inFlight = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length > 0) {
      const job = this._queue.shift();
      if (!this.worker || !this.ready || job.worker !== this.worker) {
        job.reject(makeDisposedError(`${this.label} was released before job started`));
        continue;
      }
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        job.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.readyInfo = { ...msg, device: msg.device || "wasm" };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.readyInfo);
      this._pumpQueue();
      return;
    }
    if (this._resultTypes.has(msg.type)) {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this.disposeSeq += 1;
        this._teardown(worker, err, { sendDispose: false });
      } else if (this._inFlight != null && this._pending.has(this._inFlight)) {
        const job = this._pending.get(this._inFlight);
        this._pending.delete(this._inFlight);
        this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { device: "wasm" });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this.disposeSeq += 1;
          this._teardown(worker, err instanceof Error ? err : new Error(String(err)), {
            sendDispose: false,
          });
        }
      }
    });
  }

  request(type, payload = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const msg = { ...payload, type, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── WebMCP Progressive Registration (2-Arg registerTool + AbortController) ───

export function registerBrandPulseWebMcpTools(
  api,
  { nav = globalThis.navigator, controller = null } = {},
) {
  const mc = nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;
  const toolDefs = [
    {
      name: "brand_pulse_get_snapshot",
      description:
        "Return the current Brand Pulse feed summary, Topic x Sentiment heatmap, divergence alerts, and active model states.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "brand_pulse_select_preset",
      description:
        "Switch Brand Pulse to one of the 4 curated signal feeds (saas-launch, earnings-analyst, outage-tickets, oss-release).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: ["saas-launch", "earnings-analyst", "outage-tickets", "oss-release"],
          },
        },
        required: ["presetId"],
      },
      execute: async ({ presetId } = {}) => api.selectPreset(presetId),
    },
    {
      name: "brand_pulse_simulate_signal",
      description:
        "Score a single brand mention or earnings headline across all ready Social, Financial, and Zero-Shot Topic models.",
      inputSchema: {
        type: "object",
        properties: {
          text: { type: "string" },
          preprocess: { type: "boolean" },
        },
        required: ["text"],
      },
      execute: async ({ text, preprocess } = {}) => api.simulateSignal(text, preprocess),
    },
    {
      name: "brand_pulse_export",
      description:
        "Generate a formula-safe CSV ledger, escaped Markdown Executive Signal Brief, or JSON telemetry export.",
      inputSchema: {
        type: "object",
        properties: {
          kind: { type: "string", enum: ["csv", "md", "json"] },
        },
        required: ["kind"],
      },
      execute: async ({ kind } = {}) => api.buildExport(kind),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Progressive enhancement: ignore unsupported signature or duplicate name.
    }
  }

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      if (!ac.signal.aborted) ac.abort();
    } catch {
      // Ignore abort errors.
    }
    if (typeof mc.unregisterTool === "function") {
      for (const name of registered) {
        try {
          mc.unregisterTool(name);
        } catch {
          // Ignore unregister errors.
        }
      }
    }
  };
  signal.addEventListener("abort", cleanup, { once: true });
  return { registered, controller: ac, cleanup };
}

// ── Pure-DOM & Token-Probed HiDPI Canvas Helpers (Zero Raw Hex) ──────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k.startsWith("data-")) node.setAttribute(k, String(v));
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

const pendingBlobUrls = new Set();

function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 60_000);
}

function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  pendingBlobUrls.clear();
}

function hasFileTransfer(ev) {
  const dt = ev.dataTransfer;
  if (!dt) return false;
  const types = dt.types;
  if (types && typeof types.includes === "function") return types.includes("Files");
  if (types && typeof types.contains === "function") return types.contains("Files");
  return Boolean(dt.files && dt.files.length > 0);
}

function resolveTokenRgb(tokenName, fallbackCss = "rgb(63 53 232)") {
  const cs = getComputedStyle(document.documentElement);
  const val = cs.getPropertyValue(tokenName).trim() || fallbackCss;
  const probe = document.createElement("canvas");
  probe.width = 1;
  probe.height = 1;
  const pctx = probe.getContext("2d");
  if (!pctx) return [63, 53, 232];
  pctx.fillStyle = val;
  pctx.fillRect(0, 0, 1, 1);
  const d = pctx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

function rgbStr(rgb, alpha = 1) {
  return alpha >= 1
    ? `rgb(${rgb[0]} ${rgb[1]} ${rgb[2]})`
    : `rgb(${rgb[0]} ${rgb[1]} ${rgb[2]} / ${alpha})`;
}

export function drawDivergenceCanvas(canvas, rows, { selectedRowId = null } = {}) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(280, Math.round(rect.width || 560));
  const compact = cssW < 440;
  const cssH = compact ? 228 : 210;
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);

  if (canvas.style) canvas.style.blockSize = `${cssH}px`;
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const cs = getComputedStyle(document.documentElement);
  const fontMono = cs.getPropertyValue("--font-mono").trim() || "ui-monospace, monospace";
  const rgbRaised = resolveTokenRgb("--bg-raised", "rgb(255 255 255)");
  const rgbSecondary = resolveTokenRgb("--bg-secondary", "rgb(242 239 232)");
  const rgbBorder = resolveTokenRgb("--border", "rgb(226 221 211)");
  const rgbBorderStrong = resolveTokenRgb("--border-strong", "rgb(133 126 116)");
  const rgbInk = resolveTokenRgb("--color", "rgb(25 24 22)");
  const rgbMuted = resolveTokenRgb("--muted", "rgb(87 83 78)");
  const rgbAccent = resolveTokenRgb("--accent", "rgb(63 53 232)");
  const rgbGood = resolveTokenRgb("--good", "rgb(21 108 50)");
  const rgbWarn = resolveTokenRgb("--warn", "rgb(138 90 0)");
  const rgbBad = resolveTokenRgb("--bad", "rgb(180 35 24)");

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = rgbStr(rgbRaised);
  ctx.fillRect(0, 0, cssW, cssH);

  const padTop = compact ? 34 : 30;
  const padBottom = 26;
  const padLeft = compact ? 38 : 46;
  const padRight = 14;
  const plotW = Math.max(120, cssW - padLeft - padRight);
  const plotH = Math.max(80, cssH - padTop - padBottom);
  const zeroY = padTop + plotH * 0.5;

  // Legend row
  ctx.font = `600 10.5px ${fontMono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillStyle = rgbStr(rgbAccent);
  ctx.beginPath();
  ctx.arc(padLeft + 5, 13, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = rgbStr(rgbInk);
  ctx.fillText(compact ? "Social" : "Social (Twitter)", padLeft + 14, 13);

  const leg2X = padLeft + (compact ? 66 : 126);
  ctx.fillStyle = rgbStr(rgbGood);
  ctx.save();
  ctx.translate(leg2X + 5, 13);
  ctx.rotate(Math.PI / 4);
  ctx.fillRect(-4, -4, 8, 8);
  ctx.restore();
  ctx.fillStyle = rgbStr(rgbInk);
  ctx.fillText(compact ? "Financial" : "Financial (PhraseBank)", leg2X + 14, 13);

  const leg3X = leg2X + (compact ? 78 : 162);
  ctx.strokeStyle = rgbStr(rgbBad);
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(leg3X, 13);
  ctx.lineTo(leg3X + 12, 13);
  ctx.stroke();
  ctx.fillStyle = rgbStr(rgbInk);
  ctx.fillText("Divergence", leg3X + 16, 13);

  // Subtle positive/negative zone shading
  ctx.fillStyle = rgbStr(rgbGood, 0.05);
  ctx.fillRect(padLeft, padTop, plotW, plotH * 0.5);
  ctx.fillStyle = rgbStr(rgbBad, 0.05);
  ctx.fillRect(padLeft, zeroY, plotW, plotH * 0.5);

  // Grid lines (+1, 0, -1)
  ctx.strokeStyle = rgbStr(rgbBorder);
  ctx.lineWidth = 1;
  for (const [val, label] of [[1, "+1"], [0, "0"], [-1, "-1"]]) {
    const y = zeroY - val * (plotH * 0.45);
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(cssW - padRight, y);
    ctx.stroke();
    ctx.font = `500 10px ${fontMono}`;
    ctx.fillStyle = rgbStr(rgbMuted);
    ctx.textAlign = "right";
    ctx.fillText(label, padLeft - 6, y);
  }
  ctx.strokeStyle = rgbStr(rgbBorderStrong, 0.65);
  ctx.beginPath();
  ctx.moveTo(padLeft, zeroY);
  ctx.lineTo(cssW - padRight, zeroY);
  ctx.stroke();

  const list = Array.isArray(rows) ? rows : [];
  if (!list.length) {
    ctx.font = `500 11.5px ${fontMono}`;
    ctx.fillStyle = rgbStr(rgbMuted);
    ctx.textAlign = "center";
    ctx.fillText(
      "Load a feed to plot Social vs Financial polarity divergence",
      padLeft + plotW / 2,
      zeroY - 12,
    );
    ctx.restore();
    return;
  }

  const xFor = (i) =>
    list.length === 1
      ? padLeft + plotW * 0.5
      : padLeft + (i / (list.length - 1)) * (plotW - 20) + 10;
  const yFor = (pol) => zeroY - Math.max(-1, Math.min(1, pol)) * (plotH * 0.45);

  // Social polyline
  const socialPts = list
    .map((r, i) => (r.social ? { x: xFor(i), y: yFor(r.social.netPolarity), r } : null))
    .filter(Boolean);
  if (socialPts.length > 1) {
    ctx.strokeStyle = rgbStr(rgbAccent, 0.65);
    ctx.lineWidth = 2;
    ctx.beginPath();
    socialPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.stroke();
  }

  // Financial polyline
  const finPts = list
    .map((r, i) => (r.financial ? { x: xFor(i), y: yFor(r.financial.netPolarity), r } : null))
    .filter(Boolean);
  if (finPts.length > 1) {
    ctx.strokeStyle = rgbStr(rgbGood, 0.65);
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    finPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Per-signal divergence bridges + markers + x-axis index labels
  for (let i = 0; i < list.length; i++) {
    const row = list[i];
    const x = xFor(i);
    const isSel = selectedRowId && row.id === selectedRowId;

    if (isSel) {
      ctx.fillStyle = rgbStr(rgbSecondary, 0.85);
      ctx.fillRect(x - 10, padTop, 20, plotH);
    }

    if (row.social && row.financial) {
      const sy = yFor(row.social.netPolarity);
      const fy = yFor(row.financial.netPolarity);
      const tier = row.divergence?.tier;
      ctx.strokeStyle = tier === "divergent"
        ? rgbStr(rgbBad)
        : tier === "shift"
        ? rgbStr(rgbWarn)
        : rgbStr(rgbBorderStrong, 0.55);
      ctx.lineWidth = tier === "divergent" ? 3 : tier === "shift" ? 2 : 1.25;
      ctx.beginPath();
      ctx.moveTo(x, sy);
      ctx.lineTo(x, fy);
      ctx.stroke();
    }

    if (row.social) {
      const sy = yFor(row.social.netPolarity);
      ctx.fillStyle = rgbStr(rgbAccent);
      ctx.beginPath();
      ctx.arc(x, sy, isSel ? 5.5 : 4.5, 0, Math.PI * 2);
      ctx.fill();
      if (isSel) {
        ctx.strokeStyle = rgbStr(rgbInk);
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }

    if (row.financial) {
      const fy = yFor(row.financial.netPolarity);
      ctx.fillStyle = rgbStr(rgbGood);
      ctx.save();
      ctx.translate(x, fy);
      ctx.rotate(Math.PI / 4);
      const sz = isSel ? 9 : 7.5;
      ctx.fillRect(-sz / 2, -sz / 2, sz, sz);
      ctx.restore();
    }

    const step = list.length > 14 ? 2 : 1;
    if (i % step === 0 || i === list.length - 1 || isSel) {
      ctx.font = `${isSel ? "700" : "500"} 10px ${fontMono}`;
      ctx.fillStyle = isSel ? rgbStr(rgbAccent) : rgbStr(rgbMuted);
      ctx.textAlign = "center";
      ctx.fillText(`#${row.index}`, x, cssH - 10);
    }
  }

  ctx.restore();
}

// ── Main Studio Initialiser ──────────────────────────────────────────────────

export function initBrandPulse({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const presetRow = $("presetRow");
  const feedFileInput = $("feedFileInput");
  const workspaceFrame = $("workspaceFrame");
  const statusEl = $("pulseStatus");
  const batchProgressEl = $("batchProgress");
  const sourceMetaPill = $("sourceMetaPill");

  const csvColWrap = $("csvColWrap");
  const csvColSelect = $("csvColSelect");
  const preprocessToggle = $("preprocessToggle");
  const analyzeBtn = $("analyzeBtn");
  const cancelBtn = $("cancelBtn");

  const topicPillsEl = $("topicPills");
  const topicInput = $("topicInput");
  const addTopicBtn = $("addTopicBtn");
  const restoreTopicsBtn = $("restoreTopicsBtn");

  const diagFeedEl = $("diagFeed");
  const diagSocialEl = $("diagSocial");
  const diagFinancialEl = $("diagFinancial");
  const diagDivergenceEl = $("diagDivergence");
  const diagTimingEl = $("diagTiming");

  const heroSocialScore = $("heroSocialScore");
  const heroSocialBar = $("heroSocialBar");
  const heroSocialSub = $("heroSocialSub");
  const heroFinancialScore = $("heroFinancialScore");
  const heroFinancialBar = $("heroFinancialBar");
  const heroFinancialSub = $("heroFinancialSub");
  const heroDivergenceDelta = $("heroDivergenceDelta");
  const heroDivergenceCount = $("heroDivergenceCount");

  const pulseCanvas = $("pulseCanvas");
  const heatmapBody = $("heatmapBody");
  const heatmapSummary = $("heatmapSummary");
  const clearFilterBtn = $("clearFilterBtn");
  const divergentOnlyBtn = $("divergentOnlyBtn");
  const ledgerSummary = $("ledgerSummary");
  const ledgerList = $("ledgerList");

  const rawFeedEditor = $("rawFeedEditor");
  const applyFeedBtn = $("applyFeedBtn");

  const simInput = $("simInput");
  const simPreprocessToggle = $("simPreprocessToggle");
  const simRunBtn = $("simRunBtn");
  const simSocialScore = $("simSocialScore");
  const simFinancialScore = $("simFinancialScore");
  const simDivergenceCard = $("simDivergenceCard");
  const simDivergenceHeadline = $("simDivergenceHeadline");
  const simDivergenceDetail = $("simDivergenceDetail");
  const simNliOrder = $("simNliOrder");
  const simNliBody = $("simNliBody");

  const exportCsvBtn = $("exportCsvBtn");
  const exportMdBtn = $("exportMdBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const disclaimerText = $("disclaimerText");

  const clients = {
    stage1: new StageWorkerClient({
      label: "Stage 1 · Social Sentiment (Twitter-RoBERTa)",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result", "batchResult"],
    }),
    stage2: new StageWorkerClient({
      label: "Stage 2 · Financial Sentiment (DistilRoBERTa)",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result", "attrResult"],
    }),
    stage3: new StageWorkerClient({
      label: "Stage 3 · Zero-Shot Topic Triage (DeBERTa-v3)",
      workerUrl: WORKER_URLS.stage3,
      resultTypes: ["result"],
    }),
  };

  const STAGE_LABELS = {
    stage1: "Social Sentiment (Twitter-RoBERTa)",
    stage2: "Financial Sentiment (DistilRoBERTa)",
    stage3: "Zero-Shot Topic Triage (DeBERTa-v3)",
  };

  const state = {
    presetId: BRAND_PRESETS[0].id,
    feedTitle: BRAND_PRESETS[0].label,
    fileName: BRAND_PRESETS[0].fileName,
    rawText: BRAND_PRESETS[0].rawText,
    format: "csv",
    csvColumns: [],
    selectedCsvColumn: null,
    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,

    preprocess: true,
    topics: [...DEFAULT_TOPICS],
    rows: [],
    selectedRowId: null,
    activeFilter: null,

    uploadSeq: 0,
    batchSeq: 0,
    simSeq: 0,
    sourceVersion: 0,
    busy: { batch: false, sim: false },
    cancelledPartial: false,

    ready: { stage1: false, stage2: false, stage3: false },
    stageSnap: { stage1: null, stage2: null, stage3: null },
    stageInfo: { stage1: null, stage2: null, stage3: null },
    timings: { stage1Ms: null, stage2Ms: null, stage3Ms: null },
    packing: false,
    autoRunTimer: null,
    simResult: null,
  };

  const loaders = {};
  let packBar = null;

  disclaimerText.textContent = DISCLAIMER_TEXT;
  simInput.value = DEFAULT_SIMULATOR_TEXT;

  function anyStageReady() {
    return state.ready.stage1 || state.ready.stage2 || state.ready.stage3;
  }

  function anyScoresPresent() {
    return state.rows.some((r) => Boolean(r.social || r.financial || r.topic));
  }

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Invalid signal feed input.";
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function setBatchProgress(done, total) {
    if (!total || done >= total) {
      batchProgressEl.hidden = true;
      batchProgressEl.value = 0;
      batchProgressEl.max = 100;
      return;
    }
    batchProgressEl.hidden = false;
    batchProgressEl.max = total;
    batchProgressEl.value = done;
  }

  function syncControls() {
    const validFeed = !state.hasInputError && !state.readingFile && state.rows.length > 0;
    const readyAny = anyStageReady();
    const packSnap = packBar?.getSnapshot?.() || null;
    const packState = packSnap?.state || "idle";

    if (readyAny) {
      analyzeBtn.textContent = state.busy.batch ? "Analyzing…" : "Analyze Feed";
      analyzeBtn.disabled = !validFeed || state.busy.batch;
    } else if (packState === "busy" || state.packing) {
      const pct = packSnap?.progress?.percent;
      analyzeBtn.textContent = Number.isFinite(pct) ? `Downloading… ${pct}%` : "Loading models…";
      analyzeBtn.disabled = true;
    } else if (packState === "unsupported") {
      analyzeBtn.textContent = "Unsupported device";
      analyzeBtn.disabled = true;
    } else {
      const kind = packSnap?.primaryAction?.kind;
      if (kind === "load") analyzeBtn.textContent = "Load & Analyze";
      else if (kind === "retry") analyzeBtn.textContent = "Retry & Analyze";
      else {
        analyzeBtn.textContent = `Download & Analyze (~${
          Math.round(STAGE1_SIZE_MB + STAGE2_SIZE_MB + STAGE3_SIZE_MB)
        } MB)`;
      }
      analyzeBtn.disabled = !validFeed || state.busy.batch;
    }

    cancelBtn.disabled = !state.busy.batch;
    cancelBtn.hidden = !state.busy.batch;
    simRunBtn.disabled = !readyAny || state.busy.sim || !simInput.value.trim();

    const canExport = validFeed;
    exportCsvBtn.disabled = !canExport;
    exportMdBtn.disabled = !canExport;
    exportJsonBtn.disabled = !canExport;

    csvColWrap.hidden = state.csvColumns.length < 2;
    addTopicBtn.disabled = state.topics.length >= MAX_TOPICS;
    restoreTopicsBtn.disabled = state.topics.length === DEFAULT_TOPICS.length &&
      state.topics.every((t, i) => t === DEFAULT_TOPICS[i]);

    const divActive = state.activeFilter?.sentiment === "divergent" && !state.activeFilter?.topic;
    divergentOnlyBtn.setAttribute("aria-pressed", String(Boolean(divActive)));
    divergentOnlyBtn.disabled = !validFeed;
    clearFilterBtn.disabled = !state.activeFilter;

    for (const btn of presetRow.querySelectorAll("button[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.presetId));
    }
  }

  function renderTopics() {
    topicPillsEl.replaceChildren(
      ...state.topics.map((topic) => {
        const removeBtn = el("button", {
          type: "button",
          class: "secondary bp-topic-remove",
          "aria-label": `Remove topic ${topic}`,
          disabled: state.topics.length <= MIN_TOPICS,
          textContent: "×",
        });
        removeBtn.addEventListener("click", () => {
          if (state.topics.length <= MIN_TOPICS) return;
          state.topics = state.topics.filter((t) => t !== topic);
          if (state.activeFilter?.topic === topic) state.activeFilter = null;
          for (const row of state.rows) {
            if (row.topic) {
              row.topic = null;
              row.topicStatus = "pending";
            }
          }
          renderAll();
          if (state.ready.stage3 && !state.busy.batch && state.rows.length) {
            void runSignalPipeline();
          }
        });
        return el(
          "span",
          { class: "bp-topic-chip" },
          el("span", { class: "bp-topic-name", textContent: topic }),
          removeBtn,
        );
      }),
    );
  }

  function setBipolarBar(barEl, polarity) {
    if (!barEl) return;
    if (polarity == null || !Number.isFinite(polarity)) {
      barEl.style.insetInlineStart = "50%";
      barEl.style.inlineSize = "0%";
      barEl.dataset.tone = "neutral";
      return;
    }
    const clamped = Math.max(-1, Math.min(1, polarity));
    const widthPct = Math.round(Math.abs(clamped) * 50);
    if (clamped >= 0) {
      barEl.style.insetInlineStart = "50%";
      barEl.style.inlineSize = `${widthPct}%`;
      barEl.dataset.tone = clamped > 0.1 ? "good" : "neutral";
    } else {
      barEl.style.insetInlineStart = `${50 - widthPct}%`;
      barEl.style.inlineSize = `${widthPct}%`;
      barEl.dataset.tone = clamped < -0.1 ? "bad" : "neutral";
    }
  }

  function renderDiagnostics() {
    const valid = !state.hasInputError && state.rows.length > 0;
    diagFeedEl.textContent = valid ? `${state.rows.length} · ${state.format.toUpperCase()}` : "0";
    const summary = summarizePulseMetrics(state.rows);

    if (summary.meanSocialPolarity != null) {
      const s = summary.meanSocialPolarity;
      const sTxt = `${s >= 0 ? "+" : ""}${(s * 100).toFixed(1)} pts`;
      diagSocialEl.textContent = sTxt;
      diagSocialEl.className = s > 0.1 ? "good" : s < -0.1 ? "bad" : "";
      if (heroSocialScore) {
        heroSocialScore.textContent = sTxt;
        heroSocialScore.className = `bp-meter-val ${s > 0.1 ? "good" : s < -0.1 ? "bad" : ""}`;
      }
      if (heroSocialSub) {
        heroSocialSub.textContent = `${summary.socialCount}/${state.rows.length} signals scored`;
      }
      setBipolarBar(heroSocialBar, s);
    } else {
      diagSocialEl.textContent = "–";
      diagSocialEl.className = "";
      if (heroSocialScore) {
        heroSocialScore.textContent = "–";
        heroSocialScore.className = "bp-meter-val";
      }
      if (heroSocialSub) {
        heroSocialSub.textContent = valid
          ? `${state.rows.length} headlines queued`
          : "Awaiting feed analysis";
      }
      setBipolarBar(heroSocialBar, null);
    }

    if (summary.meanFinancialPolarity != null) {
      const f = summary.meanFinancialPolarity;
      const fTxt = `${f >= 0 ? "+" : ""}${(f * 100).toFixed(1)} pts`;
      diagFinancialEl.textContent = fTxt;
      diagFinancialEl.className = f > 0.1 ? "good" : f < -0.1 ? "bad" : "";
      if (heroFinancialScore) {
        heroFinancialScore.textContent = fTxt;
        heroFinancialScore.className = `bp-meter-val ${f > 0.1 ? "good" : f < -0.1 ? "bad" : ""}`;
      }
      if (heroFinancialSub) {
        heroFinancialSub.textContent = `${summary.finCount}/${state.rows.length} signals scored`;
      }
      setBipolarBar(heroFinancialBar, f);
    } else {
      diagFinancialEl.textContent = "–";
      diagFinancialEl.className = "";
      if (heroFinancialScore) {
        heroFinancialScore.textContent = "–";
        heroFinancialScore.className = "bp-meter-val";
      }
      if (heroFinancialSub) {
        heroFinancialSub.textContent = valid
          ? `${state.rows.length} headlines queued`
          : "Awaiting feed analysis";
      }
      setBipolarBar(heroFinancialBar, null);
    }

    if (summary.socialCount > 0 && summary.finCount > 0) {
      diagDivergenceEl.textContent = `${summary.divergentCount} high · ${summary.shiftCount} shift`;
      diagDivergenceEl.className = summary.divergentCount > 0 ? "warn" : "good";
      const delta = (summary.meanFinancialPolarity ?? 0) - (summary.meanSocialPolarity ?? 0);
      if (heroDivergenceDelta) {
        heroDivergenceDelta.textContent = `Δ ${delta >= 0 ? "+" : ""}${
          (delta * 100).toFixed(1)
        } pts`;
        heroDivergenceDelta.className = `bp-spread-val ${
          summary.divergentCount > 0 ? "bad" : "good"
        }`;
      }
      if (heroDivergenceCount) {
        heroDivergenceCount.textContent =
          `${summary.divergentCount} divergent · ${summary.shiftCount} shift across ${state.rows.length} headlines`;
      }
    } else {
      diagDivergenceEl.textContent = "–";
      diagDivergenceEl.className = "";
      if (heroDivergenceDelta) {
        heroDivergenceDelta.textContent = "Awaiting analysis";
        heroDivergenceDelta.className = "bp-spread-val";
      }
      if (heroDivergenceCount) {
        heroDivergenceCount.textContent = valid
          ? `Click Download & Analyze to score ${state.rows.length} headlines`
          : "0 divergent headlines detected";
      }
    }

    const tParts = [];
    if (state.timings.stage1Ms != null) tParts.push(`S1 ${state.timings.stage1Ms} ms`);
    if (state.timings.stage2Ms != null) tParts.push(`S2 ${state.timings.stage2Ms} ms`);
    if (state.timings.stage3Ms != null) tParts.push(`S3 ${state.timings.stage3Ms} ms`);
    if (anyScoresPresent()) tParts.push(`${summary.nanTotal} NaN`);
    diagTimingEl.textContent = tParts.length ? tParts.join(" · ") : "–";
  }

  function renderHeatmap() {
    const hm = buildTopicSentimentHeatmap(state.rows, state.topics);
    if (!state.rows.length || state.hasInputError) {
      heatmapSummary.textContent = "Awaiting feed";
      heatmapBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "6",
            class: "muted",
            textContent: "Load a signal feed to populate the Topic × Sentiment matrix.",
          }),
        ),
      );
      return;
    }

    heatmapSummary.textContent = state.activeFilter
      ? `Filter: ${state.activeFilter.topic || "All topics"} · ${state.activeFilter.sentiment}`
      : `${hm.totalScored} triaged · ${hm.divergentTotal} divergent`;

    const toggleCellFilter = (topic, sentiment) => {
      const same = state.activeFilter &&
        state.activeFilter.topic === topic &&
        state.activeFilter.sentiment === sentiment;
      state.activeFilter = same ? null : { topic, sentiment };
      renderHeatmap();
      renderLedger();
      syncControls();
    };

    const rowEls = hm.rows.map((r) => {
      const topicBtn = el("button", {
        type: "button",
        class: "secondary bp-heat-topic-btn",
        "aria-pressed": String(
          Boolean(state.activeFilter?.topic === r.topic && state.activeFilter?.sentiment === "all"),
        ),
        textContent: r.topic,
      });
      topicBtn.addEventListener("click", () => toggleCellFilter(r.topic, "all"));

      const makeCellBtn = (sentiment, count, tone) => {
        const pressed = Boolean(
          state.activeFilter?.topic === r.topic && state.activeFilter?.sentiment === sentiment,
        );
        const btn = el("button", {
          type: "button",
          class: `secondary bp-heatmap-cell tone-${tone}`,
          "data-heat-topic": r.topic,
          "data-heat-sentiment": sentiment,
          "aria-pressed": String(pressed),
          "aria-label": `Filter ${r.topic} ${sentiment} (${count})`,
          textContent: String(count),
        });
        btn.addEventListener("click", () => toggleCellFilter(r.topic, sentiment));
        return el("td", {}, btn);
      };

      return el(
        "tr",
        {},
        el("th", { scope: "row" }, topicBtn),
        makeCellBtn("negative", r.negative, "bad"),
        makeCellBtn("neutral", r.neutral, "warn"),
        makeCellBtn("positive", r.positive, "good"),
        makeCellBtn("divergent", r.divergent, "accent"),
        el("td", { class: "bp-mono bp-heat-total", textContent: String(r.total) }),
      );
    });
    heatmapBody.replaceChildren(...rowEls);
  }

  function renderStagePill(prefix, result, stageStatus) {
    if (result) {
      const pct = (result.topScore * 100).toFixed(0);
      const tone = result.topLabel === "positive"
        ? "good"
        : result.topLabel === "negative"
        ? "bad"
        : "warn";
      return el("span", {
        class: `bp-pill tone-${tone}`,
        textContent: `${prefix}: ${result.topLabel} ${pct}%`,
      });
    }
    const label = stageStatus === "cancelled"
      ? "Cancelled — partial"
      : stageStatus === "running"
      ? "Scoring…"
      : "Pending";
    return el("span", { class: "bp-pill tone-muted", textContent: `${prefix}: ${label}` });
  }

  function renderLedger() {
    if (state.hasInputError) {
      ledgerSummary.textContent = "Invalid input";
      ledgerList.replaceChildren(
        el("p", {
          class: "bp-empty-msg bad",
          textContent: state.inputErrorMsg || "Could not parse signal feed.",
        }),
      );
      return;
    }

    const filtered = filterSignalRows(state.rows, state.activeFilter);
    ledgerSummary.textContent = state.activeFilter
      ? `Showing ${filtered.length} of ${state.rows.length} signals`
      : `${state.rows.length} signal${state.rows.length === 1 ? "" : "s"}`;

    if (!filtered.length) {
      ledgerList.replaceChildren(
        el("p", {
          class: "bp-empty-msg muted",
          textContent: state.rows.length
            ? "No signals match the active heatmap/divergence filter. Clear filter to inspect all rows."
            : "Load a preset or upload a file to analyze signals.",
        }),
      );
      return;
    }

    const cards = filtered.map((row) => {
      const isSelected = row.id === state.selectedRowId;
      const div = row.divergence;
      const divClass = div?.tier === "divergent"
        ? "tone-bad"
        : div?.tier === "shift"
        ? "tone-warn"
        : div?.ready
        ? "tone-good"
        : "tone-muted";
      const divLabel = div?.ready
        ? `${div.badge} (${div.deltaFinMinusSocial >= 0 ? "+" : ""}${
          (div.deltaFinMinusSocial * 100).toFixed(0)
        } pts)`
        : row.socialStatus === "cancelled" || row.financialStatus === "cancelled"
        ? "Cancelled — partial"
        : "Divergence: awaiting both sentiment models";

      const topicLabel = row.topic
        ? `Topic: ${row.topic.topLabel} (${(row.topic.topScore * 100).toFixed(0)}%)`
        : row.topicStatus === "cancelled"
        ? "Topic: Cancelled — partial"
        : row.topicStatus === "running"
        ? "Topic: Scoring…"
        : "Topic: Pending";

      const inspectBtn = el("button", {
        type: "button",
        class: "secondary bp-row-inspect-btn",
        textContent: "Inspect",
      });
      inspectBtn.addEventListener("click", () => {
        state.selectedRowId = row.id;
        simInput.value = row.text;
        renderLedger();
        drawDivergenceCanvas(pulseCanvas, state.rows, { selectedRowId: state.selectedRowId });
        if (anyStageReady()) void runSimulator(row.text);
        else syncControls();
      });

      return el(
        "article",
        {
          class: `bp-signal-card${div?.tier === "divergent" ? " is-divergent" : ""}`,
          "data-selected": String(isSelected),
          "data-row-id": row.id,
        },
        el(
          "div",
          { class: "bp-signal-head" },
          el(
            "div",
            { class: "bp-signal-meta" },
            el("span", { class: "bp-row-num", textContent: `#${row.index}` }),
            el("strong", { textContent: row.author }),
            el("span", { class: "tag", textContent: row.channel }),
          ),
          inspectBtn,
        ),
        el("p", { class: "bp-signal-text", textContent: row.text }),
        el(
          "div",
          { class: "bp-signal-badges" },
          renderStagePill("Social", row.social, row.socialStatus),
          renderStagePill("Financial", row.financial, row.financialStatus),
          el("span", {
            class: `bp-pill ${row.topic ? "tone-accent" : "tone-muted"}`,
            textContent: topicLabel,
          }),
          el("span", { class: `bp-pill ${divClass}`, textContent: divLabel }),
        ),
      );
    });
    ledgerList.replaceChildren(...cards);
  }

  function renderSimulator() {
    const sim = state.simResult;
    if (!sim) {
      simSocialScore.textContent = state.ready.stage1 ? "Click Simulate" : "Model not loaded";
      simFinancialScore.textContent = state.ready.stage2 ? "Click Simulate" : "Model not loaded";
      simDivergenceCard.dataset.tier = "idle";
      simDivergenceHeadline.textContent = "Awaiting simulation";
      simDivergenceDetail.textContent =
        "Edit the text above or click Inspect on any signal to compare social vs. financial framing.";
      simNliOrder.textContent = "Ready when loaded";
      simNliBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "5",
            class: "muted",
            textContent: "Click Download & Analyze above to score topic confidence.",
          }),
        ),
      );
      return;
    }

    if (sim.social) {
      const s = sim.social;
      simSocialScore.textContent = `${s.topLabel.toUpperCase()} ${
        (s.topScore * 100).toFixed(1)
      }% (net ${s.netPolarity >= 0 ? "+" : ""}${
        (s.netPolarity * 100).toFixed(1)
      } pts · ${sim.socialMs} ms${sim.socialPreprocess?.changed ? " · @user/http" : ""})`;
    } else {
      simSocialScore.textContent = "Model not loaded";
    }

    if (sim.financial) {
      const f = sim.financial;
      simFinancialScore.textContent = `${f.topLabel.toUpperCase()} ${
        (f.topScore * 100).toFixed(1)
      }% (net ${f.netPolarity >= 0 ? "+" : ""}${
        (f.netPolarity * 100).toFixed(1)
      } pts · ${sim.financialMs} ms)`;
    } else {
      simFinancialScore.textContent = "Model not loaded";
    }

    const div = computeSignalDivergence(sim.social, sim.financial);
    simDivergenceCard.dataset.tier = div.tier;
    simDivergenceHeadline.textContent = div.badge;
    simDivergenceDetail.textContent = div.framing;

    if (sim.nliMapped) {
      simNliOrder.textContent = sim.nliMapped.classNames.join(" / ");
      const scoreMap = new Map((sim.topicScored || []).map((t) => [t.label, t.score]));
      simNliBody.replaceChildren(
        ...sim.nliMapped.rows.map((row) =>
          el(
            "tr",
            {},
            el("td", { textContent: row.label }),
            el("td", {
              class: "bp-mono",
              textContent: `${((scoreMap.get(row.label) ?? row.entailment) * 100).toFixed(1)}%`,
            }),
            el("td", {
              class: "bp-mono good",
              textContent: `${(row.entailment * 100).toFixed(1)}%`,
            }),
            el("td", { class: "bp-mono", textContent: `${(row.neutral * 100).toFixed(1)}%` }),
            el("td", {
              class: "bp-mono bad",
              textContent: `${(row.contradiction * 100).toFixed(1)}%`,
            }),
          )
        ),
      );
    } else {
      simNliOrder.textContent = "Topic model not loaded";
      simNliBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "5",
            class: "muted",
            textContent: "Topic classifier not loaded yet.",
          }),
        ),
      );
    }
  }

  function renderAll() {
    renderTopics();
    renderDiagnostics();
    renderHeatmap();
    renderLedger();
    renderSimulator();
    drawDivergenceCanvas(pulseCanvas, state.rows, { selectedRowId: state.selectedRowId });
    syncControls();
  }

  // ── Input Ingestion (Presets, Upload, Column Picker, Drag-Drop, Paste) ─────

  function loadSignalFeed({
    rawText,
    fileName,
    title,
    presetId = null,
    selectedColumn = null,
  }) {
    const parsed = parseBrandPulseInput(rawText, fileName, { selectedColumn });
    state.uploadSeq += 1;
    state.batchSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.hasInputError = false;
    state.inputErrorMsg = null;
    state.busy.batch = false;
    state.cancelledPartial = false;

    state.presetId = presetId;
    state.feedTitle = title;
    state.fileName = fileName;
    state.rawText = rawText;
    state.format = parsed.format;
    state.csvColumns = parsed.columns;
    state.selectedCsvColumn = parsed.selectedColumn;
    state.activeFilter = null;
    state.timings = { stage1Ms: null, stage2Ms: null, stage3Ms: null };
    state.rows = parsed.items.map((item) => ({
      ...item,
      social: null,
      financial: null,
      topic: null,
      divergence: computeSignalDivergence(null, null),
      socialStatus: "pending",
      financialStatus: "pending",
      topicStatus: "pending",
    }));
    state.selectedRowId = state.rows[0]?.id || null;

    if (parsed.columns.length >= 2) {
      csvColSelect.replaceChildren(
        ...parsed.columns.map((c) => el("option", { value: String(c.index), textContent: c.name })),
      );
      csvColSelect.value = String(parsed.selectedColumn);
    } else {
      csvColSelect.replaceChildren();
    }

    rawFeedEditor.value = rawText;
    sourceMetaPill.textContent =
      `${parsed.format.toUpperCase()} · ${state.rows.length} signals · 0 bytes uploaded`;
    setBatchProgress(0, 0);
    renderAll();

    if (anyStageReady() && !state.packing) {
      void runSignalPipeline();
    } else {
      setStatus(
        `${title} loaded (${state.rows.length} ${parsed.format.toUpperCase()} signals). Click Download & Analyze above to compare Social Buzz vs. Financial Signal.`,
      );
    }
  }

  function handleInputError(err) {
    state.uploadSeq += 1;
    state.batchSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.busy.batch = false;
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Unable to read signal feed.");
    state.rows = [];
    state.csvColumns = [];
    sourceMetaPill.textContent = "Invalid input";
    setBatchProgress(0, 0);
    renderAll();
    setStatus(state.inputErrorMsg, "err");
  }

  async function selectPreset(presetId) {
    const preset = getPresetById(presetId) || BRAND_PRESETS[0];
    try {
      loadSignalFeed({
        rawText: preset.rawText,
        fileName: preset.fileName,
        title: preset.label,
        presetId: preset.id,
      });
      return { ok: true, presetId: preset.id, count: state.rows.length };
    } catch (err) {
      handleInputError(err);
      return { ok: false, error: state.inputErrorMsg };
    }
  }

  async function handleIncomingFile(file) {
    if (!file) return;
    const myUploadSeq = ++state.uploadSeq;
    state.readingFile = true;
    syncControls();
    try {
      if (file.size > MAX_UPLOAD_BYTES) {
        throw new Error(`"${file.name}" exceeds the 2 MB local signal feed limit.`);
      }
      const lower = String(file.name || "").toLowerCase();
      if (
        /\.(png|jpe?g|webp|gif|avif|bmp|ico|pdf|zip|gz|tar|mp3|wav|ogg|mp4|webm|wasm|onnx|bin)$/i
          .test(lower)
      ) {
        throw new Error(
          `Unsupported binary file "${file.name}". Upload a .csv, .json, .txt, or .md signal feed.`,
        );
      }
      const text = await file.text();
      if (myUploadSeq !== state.uploadSeq) return;
      state.readingFile = false;
      loadSignalFeed({
        rawText: text,
        fileName: file.name || "",
        title: file.name || "Uploaded Signal Feed",
        presetId: null,
      });
    } catch (err) {
      if (myUploadSeq !== state.uploadSeq) return;
      handleInputError(err);
    } finally {
      if (myUploadSeq === state.uploadSeq) {
        state.readingFile = false;
        syncControls();
      }
    }
  }

  // ── 3-Model Off-Main-Thread Pipeline & Mid-Batch Cancel ────────────────────

  async function runSignalPipeline() {
    if (
      state.readingFile ||
      state.hasInputError ||
      !state.rows.length ||
      !anyStageReady()
    ) {
      return null;
    }

    const myBatchSeq = ++state.batchSeq;
    const mySourceVer = state.sourceVersion;
    const myDispose1 = clients.stage1.disposeSeq;
    const myDispose2 = clients.stage2.disposeSeq;
    const myDispose3 = clients.stage3.disposeSeq;
    const preprocess = Boolean(state.preprocess);
    const activeTopics = [...state.topics];

    state.busy.batch = true;
    state.cancelledPartial = false;
    const runS1 = state.ready.stage1;
    const runS2 = state.ready.stage2;
    const runS3 = state.ready.stage3;

    let s1Ms = 0;
    let s2Ms = 0;
    let s3Ms = 0;
    let completed = 0;
    syncControls();

    const isStale = () => myBatchSeq !== state.batchSeq || mySourceVer !== state.sourceVersion;

    try {
      for (let i = 0; i < state.rows.length; i++) {
        if (isStale()) return null;
        const row = state.rows[i];
        setBatchProgress(i, state.rows.length);
        setStatus(
          `Analyzing signal ${i + 1}/${state.rows.length} locally across ${
            [runS1 && "Social", runS2 && "Financial", runS3 && "Topic"].filter(Boolean).join(" + ")
          }…`,
        );

        if (runS1 && state.ready.stage1 && myDispose1 === clients.stage1.disposeSeq) {
          row.socialStatus = "running";
          try {
            const res1 = await clients.stage1.request("classify", {
              text: row.text,
              preprocess,
              comparePreprocess: false,
            });
            if (isStale() || myDispose1 !== clients.stage1.disposeSeq) return null;
            row.social = normalizeThreeClassSentiment(res1);
            row.socialStatus = "done";
            s1Ms += Number(res1.ms || 0);
          } catch (err) {
            if (isDisposedError(err) || myDispose1 !== clients.stage1.disposeSeq) {
              row.socialStatus = "pending";
            } else {
              throw err;
            }
          }
        }

        if (isStale()) return null;

        if (runS2 && state.ready.stage2 && myDispose2 === clients.stage2.disposeSeq) {
          row.financialStatus = "running";
          try {
            const res2 = await clients.stage2.request("classify", { text: row.text });
            if (isStale() || myDispose2 !== clients.stage2.disposeSeq) return null;
            row.financial = normalizeThreeClassSentiment(res2);
            row.financialStatus = "done";
            s2Ms += Number(res2.ms || 0);
          } catch (err) {
            if (isDisposedError(err) || myDispose2 !== clients.stage2.disposeSeq) {
              row.financialStatus = "pending";
            } else {
              throw err;
            }
          }
        }

        if (isStale()) return null;

        row.divergence = computeSignalDivergence(row.social, row.financial);

        if (runS3 && state.ready.stage3 && myDispose3 === clients.stage3.disposeSeq) {
          row.topicStatus = "running";
          try {
            const res3 = await clients.stage3.request("run", {
              text: row.text,
              labels: activeTopics,
              multiLabel: false,
            });
            if (isStale() || myDispose3 !== clients.stage3.disposeSeq) return null;
            const mapped = mapNliClassProbabilities(res3.nli, res3.classNames);
            const top = res3.scored?.[0] || { label: activeTopics[0], score: 0 };
            row.topic = {
              topLabel: String(top.label || activeTopics[0]),
              topScore: Number(top.score ?? 0),
              scored: res3.scored || [],
              classNames: mapped.classNames,
              nliRows: mapped.rows,
              nanCount: mapped.nanCount,
            };
            row.topicStatus = "done";
            s3Ms += Number(res3.ms || 0);
          } catch (err) {
            if (isDisposedError(err) || myDispose3 !== clients.stage3.disposeSeq) {
              row.topicStatus = "pending";
            } else {
              throw err;
            }
          }
        }

        completed += 1;
        if (runS1 && s1Ms > 0) state.timings.stage1Ms = s1Ms;
        if (runS2 && s2Ms > 0) state.timings.stage2Ms = s2Ms;
        if (runS3 && s3Ms > 0) state.timings.stage3Ms = s3Ms;

        renderDiagnostics();
        renderHeatmap();
        renderLedger();
        drawDivergenceCanvas(pulseCanvas, state.rows, { selectedRowId: state.selectedRowId });
        await yieldToMain();
      }

      if (isStale()) return null;
      setBatchProgress(state.rows.length, state.rows.length);
      const summary = summarizePulseMetrics(state.rows);
      setStatus(
        `Analyzed ${completed} signals (${summary.divergentCount} high divergence, ${summary.shiftCount} mild shift, ${summary.nanTotal} NaN).`,
        "ok",
      );
      return summary;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Brand Pulse analysis failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myBatchSeq === state.batchSeq) {
        state.busy.batch = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  function cancelBatchRun() {
    if (!state.busy.batch) return;
    state.batchSeq += 1;
    state.busy.batch = false;
    state.cancelledPartial = true;
    let scoredRows = 0;
    for (const row of state.rows) {
      const anyDone = Boolean(row.social || row.financial || row.topic);
      if (anyDone) scoredRows += 1;
      if (!row.social) row.socialStatus = "cancelled";
      if (!row.financial) row.financialStatus = "cancelled";
      if (!row.topic) row.topicStatus = "cancelled";
    }
    setBatchProgress(0, 0);
    renderAll();
    setStatus(
      `Analysis cancelled mid-batch (${scoredRows}/${state.rows.length} signals scored). Partial results kept cleanly.`,
    );
  }

  async function runSimulator(textOverride = null, preprocessOverride = null) {
    const text = String(textOverride ?? simInput.value ?? "").trim();
    if (!text) {
      setStatus("Enter text in the What-If Signal Simulator to score it.", "err");
      return null;
    }
    if (!anyStageReady()) return null;
    simInput.value = text;
    if (typeof preprocessOverride === "boolean") {
      simPreprocessToggle.checked = preprocessOverride;
    }

    const mySimSeq = ++state.simSeq;
    const usePreprocess = Boolean(simPreprocessToggle.checked);
    const topics = [...state.topics];
    state.busy.sim = true;
    syncControls();

    let social = null;
    let socialMs = 0;
    let socialPreprocess = preprocessSocialText(text);
    let financial = null;
    let financialMs = 0;
    let topicScored = null;
    let nliMapped = null;

    try {
      if (state.ready.stage1) {
        const res1 = await clients.stage1.request("classify", {
          text,
          preprocess: usePreprocess,
          comparePreprocess: false,
        });
        if (mySimSeq !== state.simSeq) return null;
        social = normalizeThreeClassSentiment(res1);
        socialMs = Number(res1.ms || 0);
      }
      if (state.ready.stage2) {
        const res2 = await clients.stage2.request("classify", { text });
        if (mySimSeq !== state.simSeq) return null;
        financial = normalizeThreeClassSentiment(res2);
        financialMs = Number(res2.ms || 0);
      }
      if (state.ready.stage3) {
        const res3 = await clients.stage3.request("run", {
          text,
          labels: topics,
          multiLabel: false,
        });
        if (mySimSeq !== state.simSeq) return null;
        topicScored = res3.scored || [];
        nliMapped = mapNliClassProbabilities(res3.nli, res3.classNames);
      }

      if (mySimSeq !== state.simSeq) return null;
      state.simResult = {
        text,
        social,
        socialMs,
        socialPreprocess,
        financial,
        financialMs,
        topicScored,
        nliMapped,
      };
      renderSimulator();
      return state.simResult;
    } catch (err) {
      if (isDisposedError(err) || mySimSeq !== state.simSeq) return null;
      setStatus(`What-If simulator failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (mySimSeq === state.simSeq) {
        state.busy.sim = false;
        syncControls();
      }
    }
  }

  // ── Loader & Pack Bar Lifecycle Handlers ───────────────────────────────────

  function scheduleAutoPipeline() {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    state.autoRunTimer = setTimeout(() => {
      state.autoRunTimer = null;
      if (
        state.packing ||
        state.hasInputError ||
        state.readingFile ||
        state.busy.batch ||
        !state.rows.length ||
        !anyStageReady()
      ) {
        return;
      }
      const needsWork = state.rows.some((r) =>
        (state.ready.stage1 && !r.social) ||
        (state.ready.stage2 && !r.financial) ||
        (state.ready.stage3 && !r.topic)
      );
      if (needsWork) {
        void runSignalPipeline();
      }
    }, 50);
  }

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    state.stageInfo[stageId] = info;
    syncControls();
    if (state.hasInputError || state.readingFile || state.packing) return;
    scheduleAutoPipeline();
  }

  function formatSiblingReleaseMessage(releasedId) {
    const remaining = Object.entries(STAGE_LABELS)
      .filter(([id]) => {
        if (id === releasedId) return false;
        const snap = loaders[id]?.getSnapshot?.();
        if (snap) {
          return (
            !snap.isReleased &&
            snap.operation !== "releasing" &&
            snap.operation !== "clearing" &&
            Boolean(snap.isReady)
          );
        }
        return Boolean(state.ready[id]);
      })
      .map(([, label]) => label);
    if (!remaining.length) {
      return "All loaded models released from memory. Weights stay cached on your device.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${
      remaining.join(" & ")
    } remain ready.`;
  }

  function onStageDispose(stageId) {
    state.ready[stageId] = false;
    state.stageInfo[stageId] = null;
    if (state.busy.batch) {
      state.batchSeq += 1;
      state.busy.batch = false;
      setBatchProgress(0, 0);
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId));
    }
    renderAll();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (state.busy.batch) {
      state.batchSeq += 1;
      state.busy.batch = false;
      setBatchProgress(0, 0);
    }
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · Social Sentiment (125.9 MB)",
    model: {
      modelId: "Xenova/twitter-roberta-base-sentiment-latest",
      runtime: "transformers.js",
      dtype: STAGE1_DTYPE,
      sizeMB: STAGE1_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: (info) => onStageReady("stage1", info),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 Social Sentiment released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · Financial Sentiment (82.8 MB)",
    model: {
      modelId: "Xenova/distilroberta-finetuned-financial-news-sentiment-analysis",
      runtime: "transformers.js",
      dtype: STAGE2_DTYPE,
      sizeMB: STAGE2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: (info) => onStageReady("stage2", info),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 Financial Sentiment released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  loaders.stage3 = createModelLoader({
    mount: $("loader-stage3"),
    group: false,
    label: "Stage 3 · Zero-Shot Topic Triage (87.3 MB)",
    model: {
      modelId: "Xenova/nli-deberta-v3-xsmall",
      runtime: "transformers.js",
      dtype: STAGE3_DTYPE,
      sizeMB: STAGE3_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage3.load(onProgress),
    onReady: (info) => onStageReady("stage3", info),
    onError: (err) => onStageError("stage3", err),
    dispose: () => clients.stage3.dispose("Stage 3 Zero-Shot Topic Triage released from memory"),
    onDispose: () => onStageDispose("stage3"),
  });

  for (const [id, ldr] of Object.entries(loaders)) {
    ldr.subscribe((snap) => {
      state.stageSnap[id] = snap;
      state.ready[id] = Boolean(snap?.isReady);
      syncControls();
    });
  }

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [loaders.stage1, loaders.stage2, loaders.stage3],
      title: "Brand Pulse Local Model Pack (~295.9 MB · CPU WASM)",
      description:
        "Downloads & initialises Social Sentiment (Twitter-RoBERTa), Financial Sentiment (DistilRoBERTa), and Zero-Shot Topic Triage (DeBERTa-v3 NLI) strictly off the main thread.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      const wasPacking = state.packing;
      const isBusy = packSnap.state === "busy";
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown && !state.busy.batch) {
          const pct = packSnap.progress?.percent;
          batchProgressEl.hidden = false;
          if (packSnap.progress?.indeterminate || pct == null) {
            batchProgressEl.removeAttribute("value");
          } else {
            batchProgressEl.max = 100;
            batchProgressEl.value = pct;
          }
          setStatus(packSnap.activeStageText || packSnap.statusText || "Loading local models…");
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        if (!state.busy.batch) setBatchProgress(0, 0);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) return;
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.readingFile || state.busy.batch) return;
          if (anyStageReady() && state.rows.length) {
            void runSignalPipeline();
          }
        });
      }
    });
  }

  // ── UI Event Bindings ──────────────────────────────────────────────────────

  presetRow.replaceChildren(
    ...BRAND_PRESETS.map((p) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "bp-preset-btn",
          "data-preset-id": p.id,
          "aria-pressed": String(p.id === state.presetId),
          title: `${p.label} — ${p.summary}`,
        },
        el("span", { class: "bp-preset-title", textContent: p.label }),
        el("span", { class: "bp-preset-badge", textContent: p.badge }),
      );
      btn.addEventListener("click", () => {
        void selectPreset(p.id);
      });
      return btn;
    }),
  );

  csvColSelect.addEventListener("change", () => {
    const colIdx = Number(csvColSelect.value);
    if (!Number.isInteger(colIdx) || state.hasInputError) return;
    try {
      loadSignalFeed({
        rawText: state.rawText,
        fileName: state.fileName || "feed.csv",
        title: state.feedTitle,
        presetId: state.presetId,
        selectedColumn: colIdx,
      });
    } catch (err) {
      handleInputError(err);
    }
  });

  preprocessToggle.checked = state.preprocess;
  preprocessToggle.addEventListener("change", () => {
    state.preprocess = Boolean(preprocessToggle.checked);
    simPreprocessToggle.checked = state.preprocess;
    if (state.ready.stage1 && !state.busy.batch && state.rows.length && !state.hasInputError) {
      void runSignalPipeline();
    }
  });

  analyzeBtn.addEventListener("click", async () => {
    if (anyStageReady()) {
      void runSignalPipeline();
      return;
    }
    if (packBar?.triggerPrimaryAction) {
      if (packBar.getSnapshot?.().state === "checking") {
        await new Promise((resolve) => {
          const timer = setTimeout(() => {
            unsub();
            resolve();
          }, 3000);
          const unsub = packBar.subscribe((s) => {
            if (s.state !== "checking") {
              clearTimeout(timer);
              unsub();
              resolve();
            }
          });
        });
      }
      if (anyStageReady()) {
        void runSignalPipeline();
        return;
      }
      setStatus("Starting local model download (~296 MB, cached for offline reuse)…");
      await packBar.triggerPrimaryAction();
    }
  });
  cancelBtn.addEventListener("click", cancelBatchRun);

  addTopicBtn.addEventListener("click", () => {
    const raw = topicInput.value.trim();
    if (!raw) return;
    const next = normalizeTopics([...state.topics, raw]);
    topicInput.value = "";
    if (next.length === state.topics.length) return;
    state.topics = next;
    for (const row of state.rows) {
      row.topic = null;
      row.topicStatus = "pending";
    }
    renderAll();
    if (state.ready.stage3 && !state.busy.batch && state.rows.length) {
      void runSignalPipeline();
    }
  });

  topicInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      addTopicBtn.click();
    }
  });

  restoreTopicsBtn.addEventListener("click", () => {
    state.topics = [...DEFAULT_TOPICS];
    state.activeFilter = null;
    for (const row of state.rows) {
      row.topic = null;
      row.topicStatus = "pending";
    }
    renderAll();
    if (state.ready.stage3 && !state.busy.batch && state.rows.length) {
      void runSignalPipeline();
    }
  });

  clearFilterBtn.addEventListener("click", () => {
    state.activeFilter = null;
    renderHeatmap();
    renderLedger();
    syncControls();
  });

  divergentOnlyBtn.addEventListener("click", () => {
    const isActive = state.activeFilter?.sentiment === "divergent" && !state.activeFilter?.topic;
    state.activeFilter = isActive ? null : { topic: null, sentiment: "divergent" };
    renderHeatmap();
    renderLedger();
    syncControls();
  });

  applyFeedBtn.addEventListener("click", () => {
    if (state.readingFile) return;
    try {
      loadSignalFeed({
        rawText: rawFeedEditor.value,
        fileName: "",
        title: "Custom Signal Feed",
        presetId: null,
      });
    } catch (err) {
      handleInputError(err);
    }
  });

  simInput.addEventListener("input", syncControls);
  simRunBtn.addEventListener("click", () => {
    void runSimulator();
  });

  function buildExport(kind) {
    if (state.readingFile || state.hasInputError || !state.rows.length) return null;
    if (kind === "csv") {
      return {
        filename: "brand-pulse-signals.csv",
        mime: "text/csv;charset=utf-8",
        content: formatPulseCsv(state.rows),
      };
    }
    if (kind === "md") {
      return {
        filename: "brand-pulse-executive-brief.md",
        mime: "text/markdown;charset=utf-8",
        content: formatPulseMarkdown({
          feedTitle: state.feedTitle,
          format: state.format,
          rows: state.rows,
          topics: state.topics,
          timings: state.timings,
          preprocess: state.preprocess,
        }),
      };
    }
    return {
      filename: "brand-pulse-telemetry.json",
      mime: "application/json;charset=utf-8",
      content: formatPulseJson({
        feedTitle: state.feedTitle,
        format: state.format,
        preprocess: state.preprocess,
        topics: state.topics,
        rows: state.rows,
        timings: state.timings,
        stageInfo: state.stageInfo,
      }),
    };
  }

  exportCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportMdBtn.addEventListener("click", () => {
    const exp = buildExport("md");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });

  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  feedFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = feedFileInput.files?.[0];
    feedFileInput.value = "";
    if (file) void handleIncomingFile(file);
  });

  // Drag-drop: preventDefault() WITHOUT stopPropagation() + capture-phase window drop & dragend cleanup.
  window.addEventListener("dragenter", (e) => {
    if (!hasFileTransfer(e)) return;
    dragDepth += 1;
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragover", (e) => {
    if (!hasFileTransfer(e)) return;
    e.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) delete workspaceFrame.dataset.dropHover;
  });
  window.addEventListener("dragend", clearDropHover, { capture: true });
  window.addEventListener("drop", clearDropHover, { capture: true });
  window.addEventListener("drop", (e) => {
    clearDropHover();
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    e.preventDefault();
    void handleIncomingFile(files[0]);
  });

  // Window paste: check e.defaultPrevented & ignore editable targets for plain text.
  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented) return;
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault();
      void handleIncomingFile(files[0]);
      return;
    }
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "TEXTAREA" || active.tagName === "INPUT" || active.isContentEditable)
    ) {
      return;
    }
    const text = e.clipboardData?.getData("text/plain");
    if (text && text.trim()) {
      e.preventDefault();
      try {
        loadSignalFeed({
          rawText: text,
          fileName: "",
          title: "Pasted Signal Feed",
          presetId: null,
        });
      } catch (err) {
        handleInputError(err);
      }
    }
  });

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        await handleIncomingFile(file);
      } catch (err) {
        handleInputError(err);
      }
    });
  }

  let resizeRaf = 0;
  let canvasObserver = null;
  const scheduleRedraw = () => {
    if (resizeRaf) return;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      drawDivergenceCanvas(pulseCanvas, state.rows, { selectedRowId: state.selectedRowId });
    });
  };
  window.addEventListener("resize", scheduleRedraw);
  if (typeof ResizeObserver === "function" && pulseCanvas?.parentElement) {
    canvasObserver = new ResizeObserver(scheduleRedraw);
    canvasObserver.observe(pulseCanvas.parentElement);
  }
  const darkMq = typeof matchMedia === "function"
    ? matchMedia("(prefers-color-scheme: dark)")
    : null;
  darkMq?.addEventListener?.("change", scheduleRedraw);

  const webMcp = registerBrandPulseWebMcpTools({
    getSnapshot: () => ({
      feedTitle: state.feedTitle,
      presetId: state.presetId,
      format: state.format,
      topics: [...state.topics],
      ready: { ...state.ready },
      summary: summarizePulseMetrics(state.rows),
      heatmap: buildTopicSentimentHeatmap(state.rows, state.topics),
      rows: state.rows,
    }),
    selectPreset: (id) => selectPreset(id),
    simulateSignal: (text, preprocess) => runSimulator(text, preprocess),
    buildExport: (kind) => buildExport(kind),
  });

  const scrollHints = setupTableScrollHints(document);

  window.addEventListener("pagehide", () => {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    canvasObserver?.disconnect();
    scrollHints.destroy();
    shell?.destroy?.();
    webMcp.cleanup();
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    clients.stage3.dispose("Page unloading");
    revokePendingDownloads();
  });

  // Boot initial preset
  void selectPreset(BRAND_PRESETS[0].id);
  scrollHints.refresh();

  return {
    state,
    clients,
    loaders,
    packBar,
    selectPreset,
    handleIncomingFile,
    runSignalPipeline,
    cancelBatchRun,
    runSimulator,
    buildExport,
  };
}

/**
 * Progressive horizontal scrollability affordances (edge shadows, visible directional cue,
 * and keyboard-focusable scroll region when overflowing) for `.bp-table-wrap`.
 */
export function setupTableScrollHints(root = globalThis.document) {
  if (!root || typeof root.querySelectorAll !== "function") {
    return { refresh: () => {}, destroy: () => {} };
  }
  const cleanups = [];
  const updaters = [];

  for (const shell of root.querySelectorAll("[data-scroll-shell]")) {
    const wrap = shell.querySelector("[data-scroll-wrap]");
    if (!wrap) continue;
    const table = wrap.querySelector("table");
    const hint = shell.querySelector("[data-scroll-hint]");
    const hintText = shell.querySelector("[data-scroll-hint-text]") || hint;
    const baseLabel = table?.getAttribute("aria-label") || "Scrollable data table";
    let rafId = 0;

    const update = () => {
      rafId = 0;
      const isHidden = Boolean(wrap.hidden);
      const maxScroll = Math.max(0, wrap.scrollWidth - wrap.clientWidth);
      const scrollable = !isHidden && maxScroll > 2;
      const left = wrap.scrollLeft;
      const canLeft = scrollable && left > 2;
      const canRight = scrollable && left < maxScroll - 2;

      shell.dataset.scrollable = scrollable ? "true" : "false";
      shell.dataset.canScrollLeft = canLeft ? "true" : "false";
      shell.dataset.canScrollRight = canRight ? "true" : "false";

      if (scrollable) {
        wrap.setAttribute("tabindex", "0");
        wrap.setAttribute("role", "region");
        wrap.setAttribute("aria-label", `${baseLabel} (horizontally scrollable)`);
        if (hint?.id) wrap.setAttribute("aria-describedby", hint.id);
        if (hint) hint.hidden = false;
        if (hintText) {
          hintText.textContent = canLeft && canRight
            ? "← Swipe or scroll columns →"
            : canRight
            ? "Scroll horizontally for all columns →"
            : "← Scrolled to last column";
        }
      } else {
        wrap.removeAttribute("tabindex");
        wrap.removeAttribute("role");
        wrap.removeAttribute("aria-label");
        wrap.removeAttribute("aria-describedby");
        if (hint) hint.hidden = true;
      }
    };

    const schedule = () => {
      if (rafId || typeof requestAnimationFrame !== "function") {
        if (!rafId) update();
        return;
      }
      rafId = requestAnimationFrame(update);
    };

    wrap.addEventListener("scroll", schedule, { passive: true });
    cleanups.push(() => wrap.removeEventListener("scroll", schedule));

    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(schedule);
      ro.observe(wrap);
      if (table) ro.observe(table);
      cleanups.push(() => ro.disconnect());
    }
    if (typeof MutationObserver === "function") {
      const mo = new MutationObserver(schedule);
      mo.observe(wrap, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["hidden"],
      });
      cleanups.push(() => mo.disconnect());
    }
    cleanups.push(() => {
      if (rafId && typeof cancelAnimationFrame === "function") cancelAnimationFrame(rafId);
    });

    updaters.push(update);
    update();
  }

  const onResize = () => {
    for (const fn of updaters) fn();
  };
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", onResize, { passive: true });
    cleanups.push(() => window.removeEventListener("resize", onResize));
  }

  return {
    refresh: onResize,
    destroy() {
      for (const fn of cleanups) fn();
    },
  };
}
