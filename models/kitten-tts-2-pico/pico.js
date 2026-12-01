// Front-end lifecycle-safe Web Worker clients, pure-DOM helpers, theme-aware Canvas 2D
// visualizers, and tracked WAV/SRT/CSV/JSON download utilities for Kitten TTS 2 Pico
// (KittenML/kitten-tts-2-pico, Apache-2.0).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Pure DOM rendering via createElement/createTextNode/replaceChildren (zero HTML string injection).
//   - Zero raw hex colors (Canvas 2D reads computed public/styles.css variables live).

import {
  ASR_SAMPLE_RATE,
  computeWaveformBins,
  encodeWavPcm16,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  MOONSHINE_DTYPE,
  MOONSHINE_SIZE_MB,
  SAMPLE_RATE,
} from "./pico-core.mjs";

const PICO_WORKER_URL = new URL("./worker.js", import.meta.url);
const MOONSHINE_STAGE2_WORKER_URL = new URL("../moonshine-tiny/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

// ── 1. Kitten TTS 2 Pico Worker Client ───────────────────────────────────────

/**
 * Lifecycle-safe FIFO Web Worker client for Kitten TTS 2 Pico (13.46 MB int8 CPU WASM).
 * Handles coalesced load(), strict serialization, fatal teardown, and clean dispose().
 */
export class KittenPicoEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = MODEL_DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.voices = [];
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
      ? this._workerFactory(PICO_WORKER_URL)
      : new Worker(PICO_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Kitten TTS 2 Pico worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Kitten TTS 2 Pico worker sent an unreadable message"));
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
    this.worker.postMessage(job.payload, job.transfer || []);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;

    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || MODEL_DTYPE;
      this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
      this.voices = Array.isArray(msg.voices) ? msg.voices : [];

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        voices: this.voices,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Kitten TTS 2 Pico worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        }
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
        voices: this.voices,
      });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  synthesize(text, { voice = "eleanor", speed = 1.0, normalize = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Kitten TTS 2 Pico is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "synthesize",
      id,
      text: String(text ?? ""),
      voice,
      speed,
      normalize,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Kitten TTS 2 Pico released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Moonshine Tiny Stage 2 Worker Client (Multi-Model Verification) ─

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../moonshine-tiny/worker.js
 * (onnx-community/moonshine-tiny-ONNX, 28.18 MB q8 WASM, MIT) with zero duplication.
 */
export class MoonshineStage2Client {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = MOONSHINE_DTYPE;
    this.sizeMB = MOONSHINE_SIZE_MB;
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
      ? this._workerFactory(MOONSHINE_STAGE2_WORKER_URL)
      : new Worker(MOONSHINE_STAGE2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Moonshine Tiny Stage 2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Moonshine Tiny Stage 2 worker sent an unreadable message"));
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
    this.worker.postMessage(job.payload, job.transfer || []);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;

    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || MOONSHINE_DTYPE;
      this.sizeMB = msg.sizeMB ?? MOONSHINE_SIZE_MB;

      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Moonshine Tiny Stage 2 worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  transcribe(pcm16k, { audioDur = null, numBeams = 1 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Moonshine Tiny Stage 2 is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm16k instanceof Float32Array ? pcm16k.slice() : Float32Array.from(pcm16k || []);
    const payload = {
      type: "transcribe",
      id,
      audio: copy,
      audioDur: audioDur ?? copy.length / ASR_SAMPLE_RATE,
      numBeams,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Moonshine Tiny Stage 2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. Pure DOM, Cooperative Main-Thread Yield & Status Formatting ───────────

export function yieldToMain() {
  if (typeof window !== "undefined" && window.scheduler && typeof window.scheduler.yield === "function") {
    return window.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  if (attrs && typeof attrs === "object") {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "className") node.className = String(v);
      else if (k === "textContent") node.textContent = String(v);
      else if (k === "dataset" && typeof v === "object") {
        for (const [dk, dv] of Object.entries(v)) {
          if (dv !== undefined && dv !== null) node.dataset[dk] = String(dv);
        }
      } else if (k === "style" && typeof v === "object") {
        Object.assign(node.style, v);
      } else if (k === "disabled" || k === "checked" || k === "hidden" || k === "open") {
        node[k] = Boolean(v);
      } else {
        node.setAttribute(k, String(v));
      }
    }
  }
  for (const child of children) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
  }
  return node;
}

export function formatDisposeStatus(stageLabel, reason = "", siblingNote = "") {
  const r = String(reason || "");
  if (/failed/i.test(r)) return null;
  const suffix = siblingNote ? ` ${siblingNote}` : "";
  if (/clear/i.test(r)) {
    return `${stageLabel} cached files cleared. Download again whenever ready.${suffix}`;
  }
  return `${stageLabel} released from memory. Reload from cache above whenever ready.${suffix}`;
}

// ── 4. Tracked ObjectURLs & File Export Helpers ──────────────────────────────

const pendingDownloadUrls = new Set();

export function pcmToWavUrl(pcm, sampleRate = SAMPLE_RATE) {
  const wavBuf = encodeWavPcm16(pcm, sampleRate);
  return URL.createObjectURL(new Blob([wavBuf], { type: "audio/wav" }));
}

export function revokeAudioUrl(url) {
  if (!url) return;
  try {
    URL.revokeObjectURL(url);
  } catch {
    // Ignore already revoked URL.
  }
}

export function triggerBlobDownload(filename, content, mimeType) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => {
    revokeAudioUrl(url);
    pendingDownloadUrls.delete(url);
  }, 4000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) revokeAudioUrl(url);
  pendingDownloadUrls.clear();
}

// ── 5. Theme-Aware Canvas 2D Visualizers (Zero Raw Hex Colors) ───────────────

function readThemeColors() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: pick("--bg-secondary", "Canvas"),
    bgRaised: pick("--bg-raised", "Canvas"),
    ink: pick("--color", "CanvasText"),
    muted: pick("--muted", "GrayText"),
    border: pick("--border", "GrayText"),
    accent: pick("--accent", "Highlight"),
    good: pick("--good", "Highlight"),
    warn: pick("--warn", "Highlight"),
    bad: pick("--bad", "Highlight"),
    mono: pick("--font-mono", "monospace"),
    body: pick("--font-body", "sans-serif"),
  };
}

function sizeCanvasDpr(canvas, logicalHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(240, Math.round(rect.width || canvas.width || 680));
  const cssH = Math.max(72, Math.round(rect.height || logicalHeight || canvas.height || 96));
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

/** Draw a DPR-scaled, theme-aware 24 kHz waveform with RMS envelope and clipping highlight. */
export function drawWaveform(canvas, pcm, { emptyLabel = "Synthesize speech to inspect 24 kHz waveform", accentVar = "accent" } = {}) {
  if (!canvas) return;
  const colors = readThemeColors();
  const { ctx, w, h } = sizeCanvasDpr(canvas, 96);

  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, w, h);

  const mid = h / 2;
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  if (!pcm || !pcm.length) {
    ctx.fillStyle = colors.muted;
    ctx.font = `12px ${colors.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(emptyLabel, w / 2, mid);
    return;
  }

  const bins = Math.min(180, Math.max(48, Math.floor(w / 4)));
  const { peaks, rmsBins } = computeWaveformBins(pcm, bins);
  const barStep = w / bins;
  const barW = Math.max(1.5, barStep - 1.2);
  const primary = colors[accentVar] || colors.accent;

  for (let i = 0; i < bins; i++) {
    const x = i * barStep + 0.5;
    const pkH = Math.max(2, peaks[i] * (h * 0.44));
    const rmsH = Math.max(1.5, rmsBins[i] * (h * 0.44));
    const clipped = peaks[i] >= 0.99;

    ctx.globalAlpha = 0.34;
    ctx.fillStyle = clipped ? colors.bad : primary;
    ctx.fillRect(x, mid - pkH, barW, pkH * 2);

    ctx.globalAlpha = 0.92;
    ctx.fillStyle = clipped ? colors.bad : primary;
    ctx.fillRect(x, mid - rmsH, barW, rmsH * 2);
  }
  ctx.globalAlpha = 1;
}

/** Draw an A vs B acoustic comparison chart (duration, RMS, centroid, RTF). */
export function drawComparisonChart(canvas, takeA, takeB) {
  if (!canvas) return;
  const colors = readThemeColors();
  const { ctx, w, h } = sizeCanvasDpr(canvas, 188);

  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, w, h);

  if (!takeA || !takeB) {
    ctx.fillStyle = colors.muted;
    ctx.font = `12px ${colors.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Synthesize Take A and Take B to plot acoustic deltas", w / 2, h / 2);
    return;
  }

  const metrics = [
    { label: "Duration (s)", a: takeA.durSec, b: takeB.durSec, fmt: (v) => `${v.toFixed(2)}s` },
    { label: "Centroid (Hz)", a: takeA.spectralCentroidHz, b: takeB.spectralCentroidHz, fmt: (v) => `${Math.round(v)}Hz` },
    { label: "RMS Energy", a: takeA.rms, b: takeB.rms, fmt: (v) => v.toFixed(3) },
    { label: "RTF (lower=faster)", a: takeA.rtf, b: takeB.rtf, fmt: (v) => `${v.toFixed(2)}×` },
  ];

  const padL = Math.min(138, Math.round(w * 0.34));
  const padR = 72;
  const padT = 26;
  const rowH = Math.floor((h - padT - 12) / metrics.length);
  const trackW = Math.max(60, w - padL - padR);

  // Legend
  ctx.font = `11px ${colors.mono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillStyle = colors.accent;
  ctx.fillRect(padL, 8, 12, 10);
  ctx.fillStyle = colors.ink;
  ctx.fillText(`A: ${takeA.voiceLabel} ${takeA.speed.toFixed(2)}×`, padL + 16, 13);

  const legendBX = Math.min(w - 130, padL + 150);
  ctx.fillStyle = colors.good;
  ctx.fillRect(legendBX, 8, 12, 10);
  ctx.fillStyle = colors.ink;
  ctx.fillText(`B: ${takeB.voiceLabel} ${takeB.speed.toFixed(2)}×`, legendBX + 16, 13);

  for (let i = 0; i < metrics.length; i++) {
    const m = metrics[i];
    const y = padT + i * rowH;
    const maxV = Math.max(1e-5, m.a, m.b);

    ctx.fillStyle = colors.muted;
    ctx.textAlign = "right";
    ctx.fillText(m.label, padL - 10, y + rowH * 0.45);

    const wA = Math.max(4, (m.a / maxV) * trackW);
    const wB = Math.max(4, (m.b / maxV) * trackW);
    const barH = Math.max(8, Math.floor(rowH * 0.3));

    ctx.fillStyle = colors.accent;
    ctx.fillRect(padL, y + 4, wA, barH);
    ctx.fillStyle = colors.ink;
    ctx.textAlign = "left";
    ctx.fillText(m.fmt(m.a), padL + wA + 6, y + 4 + barH / 2);

    ctx.fillStyle = colors.good;
    ctx.fillRect(padL, y + 6 + barH, wB, barH);
    ctx.fillStyle = colors.ink;
    ctx.fillText(m.fmt(m.b), padL + wB + 6, y + 6 + barH * 1.5);
  }
}

/** Draw the Practical stitched 24 kHz dialogue timeline with per-speaker color blocks. */
export function drawTimelineCanvas(canvas, segments, totalDuration) {
  if (!canvas) return;
  const colors = readThemeColors();
  const { ctx, w, h } = sizeCanvasDpr(canvas, 112);

  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, w, h);

  if (!segments || !segments.length || !(totalDuration > 0)) {
    ctx.fillStyle = colors.muted;
    ctx.font = `12px ${colors.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Render dialogue lines to inspect the 24 kHz stitched timeline", w / 2, h / 2);
    return;
  }

  const palette = [colors.accent, colors.good, colors.warn, colors.ink];
  const padX = 12;
  const usableW = Math.max(80, w - padX * 2);
  const trackY = 26;
  const trackH = 44;

  ctx.fillStyle = colors.bgRaised;
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.fillRect(padX, trackY, usableW, trackH);
  ctx.strokeRect(padX, trackY, usableW, trackH);

  ctx.font = `11px ${colors.mono}`;
  ctx.textBaseline = "middle";

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const x = padX + (seg.startSec / totalDuration) * usableW;
    const sw = Math.max(4, ((seg.endSec - seg.startSec) / totalDuration) * usableW);
    const fill = palette[i % palette.length];

    ctx.globalAlpha = 0.22;
    ctx.fillStyle = fill;
    ctx.fillRect(x, trackY + 2, sw, trackH - 4);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = fill;
    ctx.strokeRect(x, trackY + 2, sw, trackH - 4);

    if (sw >= 36) {
      ctx.fillStyle = colors.ink;
      ctx.textAlign = "center";
      ctx.fillText(`#${seg.index} ${seg.speaker.slice(0, 8)}`, x + sw / 2, trackY + trackH / 2);
    }
  }

  ctx.fillStyle = colors.muted;
  ctx.textAlign = "left";
  ctx.fillText("0.00 s", padX, h - 14);
  ctx.textAlign = "right";
  ctx.fillText(`${totalDuration.toFixed(2)} s · ${segments.length} takes @ 24 kHz`, w - padX, h - 14);
}

/** Draw Wild Pronunciation Stress Suite RTF & Peak Headroom bar chart. */
export function drawStressChart(canvas, rows) {
  if (!canvas) return;
  const colors = readThemeColors();
  const { ctx, w, h } = sizeCanvasDpr(canvas, 204);

  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, w, h);

  if (!rows || !rows.length) {
    ctx.fillStyle = colors.muted;
    ctx.font = `12px ${colors.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Run the 5-case Pronunciation Stress Suite to chart RTF and peak headroom", w / 2, h / 2);
    return;
  }

  const padL = Math.min(144, Math.round(w * 0.35));
  const padR = 76;
  const padT = 26;
  const rowH = Math.floor((h - padT - 12) / rows.length);
  const trackW = Math.max(60, w - padL - padR);
  const maxRtf = Math.max(1.0, ...rows.map((r) => r.rtf || 0));

  ctx.font = `11px ${colors.mono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillStyle = colors.accent;
  ctx.fillRect(padL, 8, 12, 10);
  ctx.fillStyle = colors.ink;
  ctx.fillText("RTF (vs 1.0× RT)", padL + 16, 13);

  const legendX2 = Math.min(w - 132, padL + 152);
  ctx.fillStyle = colors.good;
  ctx.fillRect(legendX2, 8, 12, 10);
  ctx.fillStyle = colors.ink;
  ctx.fillText("Peak (0..1)", legendX2 + 16, 13);

  // 1.0x real-time reference line
  const rtX = padL + (1.0 / maxRtf) * trackW;
  ctx.strokeStyle = colors.border;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(rtX, padT);
  ctx.lineTo(rtX, h - 10);
  ctx.stroke();
  ctx.setLineDash([]);

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const y = padT + i * rowH;
    const barH = Math.max(7, Math.floor(rowH * 0.3));
    const rtfW = Math.max(4, ((r.rtf || 0) / maxRtf) * trackW);
    const peakW = Math.max(4, Math.min(1, r.peak || 0) * trackW);

    ctx.fillStyle = colors.muted;
    ctx.textAlign = "right";
    ctx.fillText(r.category.slice(0, 18), padL - 10, y + rowH * 0.45);

    ctx.fillStyle = r.rtf >= 1.0 ? colors.warn : colors.accent;
    ctx.fillRect(padL, y + 3, rtfW, barH);
    ctx.fillStyle = colors.ink;
    ctx.textAlign = "left";
    ctx.fillText(`${(r.rtf || 0).toFixed(2)}×`, padL + rtfW + 6, y + 3 + barH / 2);

    ctx.fillStyle = r.peak >= 0.99 ? colors.bad : colors.good;
    ctx.fillRect(padL, y + 5 + barH, peakW, barH);
    ctx.fillStyle = colors.ink;
    ctx.fillText(`pk ${(r.peak || 0).toFixed(2)}`, padL + peakW + 6, y + 5 + barH * 1.5);
  }
}
