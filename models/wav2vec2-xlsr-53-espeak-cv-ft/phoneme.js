// Shared front-end controller, Web Worker clients, Web Audio decoders, theme-aware Canvas 2D
// visualizations, and XSS-safe DOM helpers (zero innerHTML, zero raw hex) for the 5-route
// wav2vec2-xlsr-53-espeak-cv-ft IPA phoneme recognition showcase.

import { SAMPLE_RATE } from "./phoneme-core.mjs";

const PHONEME_WORKER_URL = new URL("./worker.js", import.meta.url);
const G2P_WORKER_URL = new URL("../grapheme-to-phoneme/worker.js", import.meta.url);

/**
 * Lifecycle-safe client for ./worker.js (air-air/xlsr-53-espeak-student-ONNX, 76.81 MB q4 WASM).
 * Enforces strict FIFO outbound queueing, coalesced load(), worker-identity guards, fatal
 * error/messageerror teardown so Retry spawns a clean worker, and immediate-reject dispose().
 */
export class PhonemeEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.dtype = "q4";
    this.vocabSize = 392;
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
      ? this._workerFactory(PHONEME_WORKER_URL)
      : new Worker(PHONEME_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "XLSR phoneme worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("XLSR phoneme worker message deserialization failed"));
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
      this.dtype = msg.dtype || "q4";
      this.vocabSize = msg.vocabSize || 392;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "XLSR phoneme worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load", id: ++this._id });
      }
    });
  }

  transcribe(pcm, audioDur, opts = {}) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("XLSR phoneme model is not loaded yet"));
    }
    const copy = new Float32Array(pcm);
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        resolve,
        reject,
        payload: { type: "run", id, audio: copy, audioDur, opts },
        transfer: [copy.buffer],
      });
      this._pumpQueue();
    });
  }

  dispose(reason = "XLSR phoneme model released") {
    const err = new Error(reason);
    err.cancelled = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

/**
 * Lifecycle-safe client reusing models/grapheme-to-phoneme/worker.js (CharsiuG2P byT5, ~84 MB WASM fp32)
 * with zero weight duplication and zero edits to models/grapheme-to-phoneme/.
 */
export class G2pStageClient {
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
      onFatal(new Error(e?.message || "CharsiuG2P worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("CharsiuG2P worker message deserialization failed"));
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
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "CharsiuG2P worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  phonemize(code, text, opts = {}) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("CharsiuG2P model is not loaded yet"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        resolve,
        reject,
        payload: {
          type: "run",
          id,
          code,
          text,
          opts: { maxWords: 32, numBeams: 1, stripPunct: true, ...opts },
        },
      });
      this._pumpQueue();
    });
  }

  dispose(reason = "CharsiuG2P model released") {
    const err = new Error(reason);
    err.cancelled = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── Web Audio decoding, resampling to 16 kHz mono, and WAV encoding ──────────

let sharedAudioCache = new Map();

export async function decodeArrayBufferToMono16k(arrayBuffer) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Web Audio API is unavailable in this browser");
  }
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const targetLen = Math.max(1, Math.ceil(decoded.duration * SAMPLE_RATE));
    const offline = new OfflineAudioContext(1, targetLen, SAMPLE_RATE);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    const pcm = new Float32Array(rendered.getChannelData(0));
    return { pcm, duration: pcm.length / SAMPLE_RATE, sampleRate: SAMPLE_RATE };
  } finally {
    try {
      await ctx.close();
    } catch { /* ignore */ }
  }
}

export async function fetchAudioToMono16k(url) {
  const key = String(url);
  if (sharedAudioCache.has(key)) {
    const hit = sharedAudioCache.get(key);
    return { pcm: new Float32Array(hit.pcm), duration: hit.duration, sampleRate: hit.sampleRate };
  }
  const res = await fetch(key);
  if (!res.ok) {
    throw new Error(`Could not load audio (${res.status}): ${key}`);
  }
  const buf = await res.arrayBuffer();
  const decoded = await decodeArrayBufferToMono16k(buf);
  sharedAudioCache.set(key, decoded);
  return { pcm: new Float32Array(decoded.pcm), duration: decoded.duration, sampleRate: decoded.sampleRate };
}

export async function decodeBlobToMono16k(blob) {
  const buf = await blob.arrayBuffer();
  return decodeArrayBufferToMono16k(buf);
}

/**
 * Encode a 16 kHz mono Float32Array into a 16-bit PCM WAV Blob for <audio controls> playback.
 */
export function pcmToWavBlob(pcm, sampleRate = SAMPLE_RATE) {
  const len = pcm.length;
  const buffer = new ArrayBuffer(44 + len * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + len * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, len * 2, true);

  let offset = 44;
  for (let i = 0; i < len; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export class MicRecorder {
  static supported() {
    return (
      typeof navigator !== "undefined" &&
      Boolean(navigator.mediaDevices?.getUserMedia) &&
      typeof MediaRecorder !== "undefined"
    );
  }

  constructor() {
    this._stream = null;
    this._recorder = null;
    this._chunks = [];
  }

  async start() {
    if (!MicRecorder.supported()) {
      throw new Error("Microphone recording is not available in this browser context.");
    }
    this._stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this._chunks = [];
    this._recorder = new MediaRecorder(this._stream);
    this._recorder.addEventListener("dataavailable", (e) => {
      if (e.data && e.data.size > 0) this._chunks.push(e.data);
    });
    this._recorder.start();
  }

  stop() {
    return new Promise((resolve, reject) => {
      if (!this._recorder) {
        reject(new Error("Recorder is not running"));
        return;
      }
      const rec = this._recorder;
      const stream = this._stream;
      this._recorder = null;
      this._stream = null;

      rec.addEventListener(
        "stop",
        () => {
          for (const t of stream?.getTracks?.() || []) t.stop();
          const mime = rec.mimeType || "audio/webm";
          resolve(new Blob(this._chunks, { type: mime }));
        },
        { once: true },
      );
      rec.stop();
    });
  }

  abort() {
    try {
      this._recorder?.stop?.();
    } catch { /* ignore */ }
    for (const t of this._stream?.getTracks?.() || []) {
      try {
        t.stop();
      } catch { /* ignore */ }
    }
    this._recorder = null;
    this._stream = null;
    this._chunks = [];
  }
}

// ── Theme-aware Canvas 2D Visualizations (Design-system CSS tokens only) ─────

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: get("--bg-raised", "Canvas"),
    bgSub: get("--bg-secondary", "Canvas"),
    border: get("--border", "CanvasText"),
    borderStrong: get("--border-strong", "CanvasText"),
    ink: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    accent: get("--accent", "Highlight"),
    good: get("--good", "Highlight"),
    warn: get("--warn", "Highlight"),
    bad: get("--bad", "Highlight"),
    mono: get("--font-mono", "monospace"),
    body: get("--font-body", "sans-serif"),
  };
}

/**
 * Draw audio waveform + aligned IPA phoneme spans + interactive playhead on a responsive Canvas 2D.
 */
export function drawWaveformWithPhonemes(
  canvas,
  pcm,
  { phonemes = [], duration = 0, playheadSec = 0, selectedIndex = -1 } = {},
) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(240, canvas.clientWidth || canvas.width || 640);
  const cssH = Math.max(120, canvas.clientHeight || canvas.height || 160);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  const t = readThemeTokens();

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const labelBandH = phonemes.length > 0 ? 32 : 0;
  const waveTop = 10;
  const waveH = cssH - labelBandH - waveTop - 10;
  const midY = waveTop + waveH / 2;

  // Baseline hairline
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(cssW, midY);
  ctx.stroke();

  const dur = duration || (pcm ? pcm.length / SAMPLE_RATE : 0);

  // Selected phoneme highlight column
  if (selectedIndex >= 0 && phonemes[selectedIndex] && dur > 0) {
    const seg = phonemes[selectedIndex];
    const sx = (seg.startSec / dur) * cssW;
    const sw = Math.max(4, ((seg.endSec - seg.startSec) / dur) * cssW);
    ctx.save();
    ctx.globalAlpha = 0.14;
    ctx.fillStyle = t.accent;
    ctx.fillRect(sx, 0, sw, cssH);
    ctx.restore();
  }

  // Waveform peaks
  if (pcm && pcm.length > 0) {
    const step = Math.max(1, Math.floor(pcm.length / cssW));
    ctx.fillStyle = t.accent;
    ctx.globalAlpha = 0.65;
    for (let x = 0; x < cssW; x++) {
      const start = Math.floor((x / cssW) * pcm.length);
      const end = Math.min(pcm.length, start + step);
      let maxAbs = 0;
      for (let i = start; i < end; i++) {
        const a = Math.abs(pcm[i]);
        if (a > maxAbs) maxAbs = a;
      }
      const barH = Math.max(1.5, maxAbs * waveH * 0.92);
      ctx.fillRect(x, midY - barH / 2, 1.2, barH);
    }
    ctx.globalAlpha = 1;
  }

  // Bottom aligned IPA phoneme band
  if (phonemes.length > 0 && dur > 0) {
    const bandY = cssH - labelBandH;
    ctx.fillStyle = t.bgSub;
    ctx.fillRect(0, bandY, cssW, labelBandH);
    ctx.strokeStyle = t.border;
    ctx.beginPath();
    ctx.moveTo(0, bandY);
    ctx.lineTo(cssW, bandY);
    ctx.stroke();

    ctx.font = `600 12px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    let lastLabelRight = -100;
    for (let i = 0; i < phonemes.length; i++) {
      const seg = phonemes[i];
      const x0 = (seg.startSec / dur) * cssW;
      const x1 = (seg.endSec / dur) * cssW;
      const cx = (x0 + x1) / 2;

      // Subtle tick mark at phoneme onset
      ctx.strokeStyle = i === selectedIndex ? t.accent : t.border;
      ctx.beginPath();
      ctx.moveTo(x0, bandY);
      ctx.lineTo(x0, bandY + 6);
      ctx.stroke();

      const labelW = Math.max(16, ctx.measureText(seg.symbol).width + 6);
      if (i === selectedIndex || cx - labelW / 2 > lastLabelRight + 2) {
        ctx.fillStyle = i === selectedIndex ? t.accent : t.ink;
        ctx.fillText(seg.symbol, Math.max(10, Math.min(cssW - 10, cx)), bandY + labelBandH / 2 + 1);
        lastLabelRight = cx + labelW / 2;
      }
    }
  }

  // Playhead needle
  if (dur > 0 && playheadSec > 0) {
    const px = Math.max(0, Math.min(cssW, (playheadSec / dur) * cssW));
    ctx.strokeStyle = t.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, cssH);
    ctx.stroke();
  }

  ctx.restore();
}

/**
 * Draw per-frame CTC posterior emission strip (blank vs phone confidence height) on Canvas 2D.
 */
export function drawCtcFrameStrip(canvas, frames, selectedFrame = -1) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(240, canvas.clientWidth || canvas.width || 640);
  const cssH = Math.max(76, canvas.clientHeight || canvas.height || 88);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  const t = readThemeTokens();

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const list = Array.isArray(frames) ? frames : [];
  if (list.length === 0) {
    ctx.restore();
    return;
  }

  const colW = cssW / list.length;
  const padB = 16;
  const chartH = cssH - padB - 8;

  for (let i = 0; i < list.length; i++) {
    const f = list[i];
    const x = i * colW;
    const h = Math.max(2, (f.prob || 0) * chartH);
    ctx.fillStyle = f.isBlank ? t.border : t.accent;
    ctx.globalAlpha = f.isBlank ? 0.55 : 0.88;
    ctx.fillRect(x, cssH - padB - h, Math.max(1, colW - 0.35), h);
  }
  ctx.globalAlpha = 1;

  if (selectedFrame >= 0 && selectedFrame < list.length) {
    const sx = (selectedFrame + 0.5) * colW;
    ctx.strokeStyle = t.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(sx, 0);
    ctx.lineTo(sx, cssH - padB);
    ctx.stroke();
  }

  ctx.fillStyle = t.muted;
  ctx.font = `500 10px ${t.mono}`;
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText("Frame 0", 4, cssH - 2);
  ctx.textAlign = "right";
  ctx.fillText(`Frame ${list.length - 1} (~20 ms/frame)`, cssW - 4, cssH - 2);

  ctx.restore();
}

// ── XSS-Safe DOM & Export Helpers (Zero innerHTML) ───────────────────────────

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k.startsWith("data-")) node.setAttribute(k, String(v));
    else if (k.startsWith("aria-")) node.setAttribute(k, String(v));
    else node.setAttribute(k, String(v));
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

export function fmtSec(sec) {
  const s = Math.max(0, Number(sec) || 0);
  return `${s.toFixed(2)}s`;
}

export function fmtPct(ratio) {
  const r = Number(ratio);
  if (!Number.isFinite(r)) return "–";
  return `${(r * 100).toFixed(1)}%`;
}

const pendingBlobUrls = new Set();

export function triggerTextDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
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
  }, 5000);
}

export function revokeTrackedUrls(extraUrls = []) {
  for (const u of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(u);
    } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
  for (const u of extraUrls) {
    if (!u) continue;
    try {
      URL.revokeObjectURL(u);
    } catch { /* ignore */ }
  }
}
