// Lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers (16 kHz waveform,
// VITS 192-ch latent spectrogram summary, Silero VAD v5 probability & pause timeline),
// drag-drop/paste wiring, and tracked Blob URL cleanup for Meta MMS-TTS Maithili.
//
// Zero HTML string injection and zero raw hex color literals anywhere.

import {
  encodeWavBlob,
  SAMPLE_RATE,
  SILERO_DTYPE,
  SILERO_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./mms-mai-core.mjs";

const MAI_WORKER_URL = new URL("./worker.js", import.meta.url);
const SILERO_WORKER_URL = new URL("../silero-vad/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

class BaseFifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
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
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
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
          // Ignore postMessage failure during teardown.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate failure.
      }
    }

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of waiters) lw.reject(err);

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

  _handleError(msg) {
    const err = new Error(msg.message || `${this._name} worker error`);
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

export class MmsMaiEngine extends BaseFifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: MAI_WORKER_URL,
      name: "MMS-TTS Maithili",
    });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.sampleRate = SAMPLE_RATE;
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.sampleRate = msg.sampleRate ?? SAMPLE_RATE;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        sampleRate: this.sampleRate,
        vocabSize: msg.vocabSize ?? 66,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "audio") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        sampleRate: this.sampleRate,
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

  speak(text, { tempo = 1.0 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MMS-TTS Maithili is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "speak", id, text: String(text ?? ""), tempo };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "MMS-TTS Maithili released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

export class SileroVadStageClient extends BaseFifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: SILERO_WORKER_URL,
      name: "Silero VAD v5",
    });
    this.device = "wasm (onnxruntime-web)";
    this.dtype = SILERO_DTYPE;
    this.sizeMB = SILERO_SIZE_MB;
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm (onnxruntime-web)";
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
      this._handleError(msg);
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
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

  analyze(pcm, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Silero VAD v5 is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = { type: "run", id, pcm: copy, opts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Silero VAD v5 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: false });
  }
}

// ── Design-token reader & HiDPI Canvas visualizers ──────────────────────────

function readTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fb) => cs.getPropertyValue(name).trim() || fb;
  return {
    bg: get("--background", "Canvas"),
    bgRaised: get("--bg-raised", "Canvas"),
    bgSecondary: get("--bg-secondary", "Canvas"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    border: get("--border", "GrayText"),
    accent: get("--accent", "Highlight"),
    good: get("--good", "Highlight"),
    bad: get("--bad", "Mark"),
    warn: get("--warn", "Mark"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
  };
}

function setupCanvas(canvas, cssHeight) {
  const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(220, Math.round(rect.width || canvas.clientWidth || 600));
  const h = Math.max(64, Math.round(cssHeight));
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.blockSize = `${h}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export function renderWaveformCanvas(canvas, pcm, progress = 0, { height = 96 } = {}) {
  if (!canvas || !pcm?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const mid = h / 2;
  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  const step = Math.max(1, Math.floor(pcm.length / w));
  const playX = Math.max(0, Math.min(1, progress)) * w;

  for (let x = 0; x < w; x++) {
    let min = 1;
    let max = -1;
    const base = x * step;
    for (let j = 0; j < step && base + j < pcm.length; j++) {
      const v = pcm[base + j];
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    if (min > max) {
      min = 0;
      max = 0;
    }
    ctx.strokeStyle = x <= playX ? tokens.accent : tokens.muted;
    ctx.beginPath();
    ctx.moveTo(x + 0.5, mid + min * mid * 0.9);
    ctx.lineTo(x + 0.5, mid + max * mid * 0.9);
    ctx.stroke();
  }
}

export function renderSpectrogramCanvas(canvas, spec, { height = 148 } = {}) {
  if (!canvas) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  if (!spec?.data?.length || !spec.frames || !spec.bands) {
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 12px ${tokens.fontMono}`;
    ctx.fillText(
      "Synthesise Maithili speech to inspect VITS 192-channel flow spectrogram.",
      12,
      h / 2,
    );
    return;
  }

  const padL = 8;
  const padR = 8;
  const padT = 8;
  const padB = 22;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);
  const cellW = plotW / spec.frames;
  const cellH = plotH / spec.bands;
  const span = Math.max(1e-5, spec.max - spec.min);

  for (let f = 0; f < spec.frames; f++) {
    for (let b = 0; b < spec.bands; b++) {
      const val = spec.data[f * spec.bands + b];
      const norm = Math.max(0, Math.min(1, (val - spec.min) / span));
      const y = padT + (spec.bands - 1 - b) * cellH;
      ctx.globalAlpha = 0.08 + norm * 0.9;
      ctx.fillStyle = norm > 0.68 ? tokens.good : tokens.accent;
      ctx.fillRect(padL + f * cellW, y, Math.ceil(cellW), Math.ceil(cellH));
    }
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = tokens.muted;
  ctx.font = `500 11px ${tokens.fontMono}`;
  ctx.fillText(
    `${spec.rawChannels} VITS latent channels × ${spec.rawFrames} acoustic frames (16 ms/frame)`,
    padL,
    h - 6,
  );
}

export function renderVadTimelineCanvas(
  canvas,
  pcm,
  vadAudit,
  threshold = 0.5,
  { height = 160 } = {},
) {
  if (!canvas) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  if (!vadAudit || !vadAudit.probs?.length) {
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 12px ${tokens.fontMono}`;
    ctx.fillText(
      "Run Stage 1 + Stage 2 to inspect frame-level speech vs silence probabilities.",
      12,
      h / 2,
    );
    return;
  }

  const padX = 10;
  const padTop = 14;
  const padBot = 24;
  const plotW = Math.max(40, w - padX * 2);
  const plotH = Math.max(40, h - padTop - padBot);
  const dur = Math.max(0.01, vadAudit.durationS || 1);

  // Highlight active speech regions
  for (const seg of vadAudit.segments || []) {
    const x1 = padX + (seg.start / dur) * plotW;
    const x2 = padX + (seg.end / dur) * plotW;
    ctx.save();
    ctx.globalAlpha = 0.14;
    ctx.fillStyle = tokens.good;
    ctx.fillRect(x1, padTop, Math.max(2, x2 - x1), plotH);
    ctx.restore();
  }

  // Faint background waveform
  if (pcm?.length) {
    const mid = padTop + plotH * 0.52;
    const step = Math.max(1, Math.floor(pcm.length / plotW));
    ctx.save();
    ctx.globalAlpha = 0.35;
    ctx.strokeStyle = tokens.muted;
    for (let x = 0; x < plotW; x++) {
      let peak = 0;
      const base = x * step;
      for (let j = 0; j < step && base + j < pcm.length; j++) {
        const av = Math.abs(pcm[base + j] || 0);
        if (av > peak) peak = av;
      }
      ctx.beginPath();
      ctx.moveTo(padX + x + 0.5, mid - peak * plotH * 0.42);
      ctx.lineTo(padX + x + 0.5, mid + peak * plotH * 0.42);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Threshold line
  const threshY = padTop + (1 - threshold) * plotH;
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = tokens.warn;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(padX, threshY);
  ctx.lineTo(padX + plotW, threshY);
  ctx.stroke();
  ctx.restore();

  // Silero probability curve
  const probs = vadAudit.probs;
  ctx.strokeStyle = tokens.accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < probs.length; i++) {
    const x = padX + ((i + 0.5) / probs.length) * plotW;
    const y = padTop + (1 - Math.max(0, Math.min(1, probs[i]))) * plotH;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = tokens.muted;
  ctx.font = `500 11px ${tokens.fontMono}`;
  ctx.fillText(
    `0.00 s → ${dur.toFixed(2)} s · threshold ${
      threshold.toFixed(2)
    } · ${vadAudit.segments.length} speech segment(s)`,
    padX,
    h - 6,
  );
}

// ── File Upload, Drag-Drop, Paste, Yield & Tracked Blob URLs ────────────────

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((r) => setTimeout(r, 0));
  }
}

export async function readTextFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size > 10 * 1024 * 1024) {
    throw new Error(`File "${file.name}" exceeds the 10 MB browser text import safety limit.`);
  }
  return file.text();
}

export function insertAtCursor(textarea, snippet) {
  if (!textarea) return;
  const start = Number.isInteger(textarea.selectionStart)
    ? textarea.selectionStart
    : textarea.value.length;
  const end = Number.isInteger(textarea.selectionEnd) ? textarea.selectionEnd : start;
  const next = textarea.value.slice(0, start) + snippet + textarea.value.slice(end);
  textarea.value = next;
  const pos = start + snippet.length;
  textarea.focus();
  textarea.setSelectionRange?.(pos, pos);
}

/**
 * Accessible file input, drag-and-drop (NO stopPropagation + capture-phase window cleanup),
 * and window paste (respecting e.defaultPrevented and editable controls).
 */
export function wireFileDropAndPaste({
  input,
  dropZone,
  onFiles,
  onTextPaste = null,
  isLocked = () => false,
  onError = () => {},
}) {
  const clearHover = () => {
    dropZone?.classList.remove("is-dragover");
  };

  if (input) {
    input.addEventListener("change", async () => {
      const files = [...(input.files || [])];
      input.value = "";
      if (!files.length) return;
      if (isLocked()) {
        onError("Wait for the active synthesis or file read to finish before uploading.");
        return;
      }
      await onFiles(files, "file");
    });
  }

  if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!isLocked()) dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", (e) => {
      if (!e.relatedTarget || !dropZone.contains(e.relatedTarget)) {
        clearHover();
      }
    });
    dropZone.addEventListener("drop", async (e) => {
      e.preventDefault();
      clearHover();
      if (isLocked()) {
        onError("Wait for the active synthesis or file read to finish before dropping files.");
        return;
      }
      const files = [...(e.dataTransfer?.files || [])];
      if (files.length) await onFiles(files, "drop");
    });
  }

  if (typeof window !== "undefined") {
    window.addEventListener("dragend", clearHover, true);
    window.addEventListener("drop", clearHover, true);
    window.addEventListener("paste", async (e) => {
      if (e.defaultPrevented || isLocked()) return;

      const files = [...(e.clipboardData?.files || [])];
      if (files.length) {
        e.preventDefault();
        await onFiles(files, "paste");
        return;
      }

      const target = e.target;
      const isEditable = target instanceof HTMLElement &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);
      if (isEditable || !onTextPaste) return;

      const txt = e.clipboardData?.getData("text/plain") || "";
      if (txt.trim()) {
        e.preventDefault();
        await onTextPaste(txt);
      }
    });
  }
}

const managedAudioUrls = new Set();
const pendingDownloadUrls = new Set();

export function createManagedWavUrl(samples, rate = SAMPLE_RATE) {
  const url = URL.createObjectURL(encodeWavBlob(samples, rate));
  managedAudioUrls.add(url);
  return url;
}

export function revokeManagedUrl(url) {
  if (!url) return;
  try {
    URL.revokeObjectURL(url);
  } catch {
    // Ignore revoke error.
  }
  managedAudioUrls.delete(url);
}

export function triggerBlobDownload(filename, content, mimeType) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
    pendingDownloadUrls.delete(url);
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
  }
  pendingDownloadUrls.clear();
  for (const url of managedAudioUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
  }
  managedAudioUrls.clear();
}
