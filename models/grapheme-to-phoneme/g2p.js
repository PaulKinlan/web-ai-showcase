// Front-end controller & shared UI helpers for the Grapheme-to-Phoneme (CharsiuG2P byT5) 5-route family.
// Provides lifecycle-safe Web Worker clients:
//   - G2pEngine: strict FIFO outbound queue, coalesced load(), worker-identity guards, fatal
//     error/messageerror + load-phase error worker teardown for clean Retry, immediate-reject dispose().
//   - KittenTtsStageClient: strict FIFO outbound client reusing models/kitten-tts-nano-0-8/worker.js
//     (27.6 MB StyleTTS 2, 24 kHz) with zero weight duplication and zero edits to KittenTTS files.
// Also exports design-system-tokenized CSS (zero raw hex), XSS-safe DOM helpers (zero innerHTML),
// theme-aware Canvas 2D waveform drawing, and ObjectURL cleanup helpers.

import {
  ARTICULATORY_GROUPS,
  idsToText,
  LEGACY_OVERVIEW_LANGUAGES,
  textToIds,
} from "./g2p-core.mjs";

export { idsToText, textToIds };
export const LANGUAGES = LEGACY_OVERVIEW_LANGUAGES;

const G2P_WORKER_URL = new URL("./worker.js", import.meta.url);
const KITTEN_WORKER_URL = new URL("../kitten-tts-nano-0-8/worker.js", import.meta.url);

export function debounce(fn, ms) {
  let t = null;
  const wrapped = (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
  wrapped.cancel = () => {
    clearTimeout(t);
    t = null;
  };
  return wrapped;
}

/**
 * Lifecycle-safe client for models/grapheme-to-phoneme/worker.js (CharsiuG2P byT5, ~84 MB WASM fp32).
 * Enforces strict outbound FIFO serialization (<= 1 in-flight request), coalesced load(),
 * worker-identity guards, error/messageerror + load-phase error teardown so Retry always spawns a
 * clean fresh worker, unmatched msg.id isolation, and immediate-reject dispose().
 */
export class G2pEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(G2P_WORKER_URL)
      : new Worker(G2P_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "G2P worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("G2P worker message deserialization failed"));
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
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.device);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched or stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "G2P worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched or stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase worker error: terminate & null worker so Retry starts clean.
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  /** Coalesced worker load; safe to invoke concurrently and after dispose/crash retries. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.device);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Phonemize a word or whitespace-separated phrase in `code` (FIFO-serialized per worker). */
  phonemize(code, text, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("G2P model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      code: String(code ?? "eng-us"),
      text: String(text ?? ""),
      opts,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject all load/in-flight/queued promises cleanly. */
  dispose(reason = "G2P engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/kitten-tts-nano-0-8/worker.js (KittenTTS Nano 0.8,
 * ~27.6 MB int8 StyleTTS 2 + eSpeak-NG, zero weight duplication). Enforces strict outbound FIFO
 * serialization because the reused KittenTTS worker has no internal opQueue, plus worker-identity
 * guards, fatal error/messageerror + load-error teardown, unmatched id isolation, and clean dispose().
 */
export class KittenTtsStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.meta = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(KITTEN_WORKER_URL)
      : new Worker(KITTEN_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "KittenTTS Stage 2 worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("KittenTTS Stage 2 worker message deserialization failed"));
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
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.meta = {
        inputNames: msg.inputNames || [],
        outputNames: msg.outputNames || [],
        voiceKeys: msg.voiceKeys || [],
        speedPriors: msg.speedPriors || {},
        voiceAliases: msg.voiceAliases || {},
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.meta);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched or stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "KittenTTS Stage 2 worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched or stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.meta);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Synthesize speech with KittenTTS Nano 0.8 (strictly FIFO outbound). */
  synthesize(text, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("KittenTTS Nano 0.8 is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "synthesize",
      id,
      text: String(text ?? ""),
      opts: { voice: opts.voice || "Bella", speed: Number(opts.speed) || 1.0, normalize: opts.normalize !== false },
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "KittenTTS Stage 2 worker disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── Utility & Download / Audio Helpers (Zero innerHTML, Zero Raw Hex) ───────────────────────────

export function escapeHTML(s) {
  return String(s ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );
}

const pendingDownloads = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: null };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch { /* ignore */ }
  }
  pendingDownloads.clear();
}

export function wavObjectUrl(wavBuffer) {
  return URL.createObjectURL(new Blob([wavBuffer], { type: "audio/wav" }));
}

/**
 * Draw a symmetric theme-aware 24 kHz audio waveform using public/styles.css tokens only
 * (--bg-raised, --border, --accent) — zero raw hex colors.
 */
export function drawWaveform(canvas, pcm, { accentVar = "--accent" } = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue("--bg-raised").trim() || "Canvas";
  const line = cs.getPropertyValue("--border").trim() || "GrayText";
  const accent = cs.getPropertyValue(accentVar).trim() || "Highlight";

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;
  const bars = Math.min(180, Math.max(24, Math.floor(w / 3.5)));
  const step = pcm.length / bars;
  const peaks = new Float32Array(bars);
  let maxP = 0;
  for (let b = 0; b < bars; b++) {
    const i0 = Math.floor(b * step);
    const i1 = Math.min(pcm.length, Math.max(i0 + 1, Math.floor((b + 1) * step)));
    let p = 0;
    for (let i = i0; i < i1; i++) {
      const a = Math.abs(pcm[i]);
      if (a > p) p = a;
    }
    peaks[b] = p;
    if (p > maxP) maxP = p;
  }
  const norm = maxP > 1e-4 ? 1 / maxP : 1;
  const barW = w / bars;
  ctx.fillStyle = accent;
  for (let b = 0; b < bars; b++) {
    const bh = Math.max(2, peaks[b] * norm * (h - 14));
    ctx.fillRect(b * barW + 0.75, (h - bh) / 2, Math.max(1.5, barW - 1.5), bh);
  }
}

/** Build articulatory badge CSS strictly from ARTICULATORY_GROUPS tokens (zero raw hex). */
export function articulatoryStyleCSS() {
  let css = "";
  for (const [id, meta] of Object.entries(ARTICULATORY_GROUPS)) {
    css +=
      `.ipa-cat-${id} { --ipa-c: ${meta.color}; border-color: color-mix(in srgb, var(--ipa-c) 46%, var(--border)); background: color-mix(in srgb, var(--ipa-c) 12%, var(--bg-raised)); }\n`;
    css +=
      `.ipa-cat-${id} .ipa-cat-tag { color: var(--ipa-c); }\n`;
    css +=
      `@media (prefers-color-scheme: dark) { .ipa-cat-${id} { background: color-mix(in srgb, var(--ipa-c) 20%, var(--bg-raised)); border-color: color-mix(in srgb, var(--ipa-c) 56%, var(--border)); } }\n`;
  }
  return css;
}

// ── Shared Design-System-Tokenized Stylesheet (Zero Raw Hex) ────────────────────────────────────

export const G2P_CSS = `
  .model-loader button { min-block-size: 44px; }
  .model-loader summary { display: inline-flex; align-items: center; min-block-size: 44px; }
  .g2p-row { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: center; margin: 0.6rem 0; }
  .g2p-row input[type=text] { flex: 1; min-inline-size: min(100%, 12rem); min-block-size: 44px; padding: 0.5rem 0.7rem; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); font-size: 1rem; }
  .g2p-row label { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; font-size: 0.9rem; color: var(--muted); }
  .g2p-row select { min-block-size: 44px; padding: 0.5rem 0.65rem; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); }
  .g2p-out { font-size: clamp(1.35rem, 3vw, 1.75rem); margin: 0.7rem 0; min-block-size: 2.2rem; overflow-wrap: anywhere; color: var(--color); }
  .g2p-ipa { font-family: "Doulos SIL", "Charis SIL", "Gentium Plus", "DejaVu Serif", Georgia, serif; }
  .g2p-words { display: flex; flex-wrap: wrap; gap: 0.5rem 0.85rem; margin: 0.45rem 0; }
  .g2p-word { display: inline-flex; align-items: baseline; gap: 0.35rem; font-size: 0.95rem; padding: 0.25rem 0.55rem; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--bg-raised); }
  .g2p-word b { font-family: "Doulos SIL", "Charis SIL", "Gentium Plus", "DejaVu Serif", Georgia, serif; font-weight: 600; color: var(--accent); }
  .g2p-word span { color: var(--muted); }
  .g2p-chips { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.55rem 0; }
  .g2p-chips .chip, .g2p-chip { font: inherit; font-size: 0.86rem; min-block-size: 44px; padding: 0.42rem 0.85rem; border-radius: 999px; border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; box-shadow: var(--shadow-sm); }
  .g2p-chips .chip:hover, .g2p-chip:hover, .g2p-chips .chip:focus-visible, .g2p-chip:focus-visible { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
  .g2p-chip[aria-pressed="true"] { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 12%, var(--bg-raised)); color: var(--accent); font-weight: 600; }
  .g2p-status { font-family: var(--font-mono); font-size: 0.86rem; color: var(--muted); margin: 0.45rem 0; }
`;
