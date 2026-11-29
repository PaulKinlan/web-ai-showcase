// Meta MMS-TTS Akan (facebook/mms-tts-aka → onnx-community/mms-tts-aka-ONNX) shared
// worker clients (including Stage 2 SileroVadStageClient reusing ../silero-vad/worker.js),
// drop/paste wiring, tracked WAV/Blob downloads, and pure DOM / Canvas 2D renderers.
// Pure DOM node construction, zero raw hex colours (design tokens read from public/styles.css).

import {
  DEVICE,
  DTYPE,
  encodeWavBytes,
  MODEL_SIZE_MB,
  SAMPLING_RATE,
  STAGE2_SIZE_MB,
} from "./mms-tts-akan-core.mjs";

const AKAN_WORKER_URL = new URL("./worker.js", import.meta.url);
const SILERO_VAD_WORKER_URL = new URL("../silero-vad/worker.js", import.meta.url);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/** Cooperative main-thread yield per modern-web-guidance (break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── Shared FIFO Worker Client ────────────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadId = 0;
    this._activeLoadId = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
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
    this._activeLoadId = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch {
          // Worker already closed.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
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
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        this.worker.postMessage(job.payload, job.transfer || []);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _resolveReady(info) {
    this.ready = true;
    this._activeLoadId = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    if (
      msg.id == null &&
      msg.loadId != null &&
      this._activeLoadId != null &&
      msg.loadId !== this._activeLoadId
    ) {
      return;
    }
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err);
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId });
    });
  }

  _enqueue(payload, extraMeta = {}, transfer = []) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── MmsAkanEngine (./worker.js) ──────────────────────────────────────────────

export class MmsAkanEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: AKAN_WORKER_URL,
      name: "MMS-TTS Akan",
    });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.samplingRate = SAMPLING_RATE;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      samplingRate: this.samplingRate,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
        this.samplingRate = msg.samplingRate ?? SAMPLING_RATE;
        this._resolveReady(this._info());
        break;
      case "batchProgress":
        if (msg.id != null && this._pending.has(msg.id)) {
          this._pending.get(msg.id).onStep?.(msg);
        }
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve(msg));
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  speak(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} model is not initialised yet.`));
    }
    const id = ++this._id;
    return this._enqueue({ type: "speak", id, payload });
  }

  compareStochastic(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} model is not initialised yet.`));
    }
    const id = ++this._id;
    return this._enqueue({ type: "compareStochastic", id, payload });
  }

  compareRates(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} model is not initialised yet.`));
    }
    const id = ++this._id;
    return this._enqueue({ type: "compareRates", id, payload });
  }

  synthBatch(payload, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error(`${this._name} model is not initialised yet.`)),
      };
    }
    const id = ++this._id;
    const promise = this._enqueue({ type: "synthBatch", id, payload }, { onStep });
    return { jobId: id, promise };
  }

  cancelBatch(jobId) {
    const idx = this._queue.findIndex((j) => j.id === jobId);
    if (idx >= 0) {
      const [removed] = this._queue.splice(idx, 1);
      removed.resolve({
        type: "result",
        mode: "synthBatch",
        id: jobId,
        results: [],
        completed: 0,
        total: removed.payload?.payload?.items?.length || 0,
        totalMs: 0,
        nanCount: 0,
        cancelled: true,
        device: this.device,
      });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch {
        // Worker already closed.
      }
    }
  }
}

// ── Stage 2 Client: Silero VAD v5 (reuses ../silero-vad/worker.js) ───────────

export class SileroVadStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: SILERO_VAD_WORKER_URL,
      name: "Silero VAD v5",
    });
    this.device = "wasm (onnxruntime-web)";
    this.dtype = "fp32";
    this.sizeMB = STAGE2_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || "wasm (onnxruntime-web)";
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve(msg));
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  analyzeClip(pcm, opts = { threshold: 0.5, minSilenceMs: 100 }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} model is not initialised yet.`));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    return this._enqueue({ type: "run", id, pcm: copy, opts }, {}, [copy.buffer]);
  }
}

// ── Drop-Zone & Window Paste Interop ─────────────────────────────────────────

const DEFAULT_TEXT_EXTS = [".txt", ".md", ".csv", ".tsv", ".json"];

function isAllowedTextFile(file, allowedExts) {
  if (!file) return false;
  const name = String(file.name || "").toLowerCase();
  const type = String(file.type || "").toLowerCase();
  if (allowedExts.some((ext) => name.endsWith(ext))) return true;
  if (
    type.startsWith("text/") ||
    type === "application/csv" ||
    type === "application/json"
  ) {
    return true;
  }
  return false;
}

/**
 * Full-hitbox drag-and-drop wiring on a text/document drop zone + <input type="file">.
 * Calls e.preventDefault() WITHOUT e.stopPropagation() and clears hover state via
 * window capture-phase drop + dragend listeners.
 */
export function wireDropZone(
  zone,
  input,
  onFile,
  {
    allowedExts = DEFAULT_TEXT_EXTS,
    multiple = false,
    onReject = null,
    win = typeof window !== "undefined" ? window : null,
  } = {},
) {
  if (!zone || !input) return () => {};
  const clearHover = () => zone.classList.remove("is-dragover");
  const onOver = (e) => {
    e.preventDefault();
    if (!input.disabled) zone.classList.add("is-dragover");
  };
  const onLeave = (e) => {
    if (!e.relatedTarget || !zone.contains(e.relatedTarget)) clearHover();
  };
  const handleFiles = (rawList) => {
    const files = [...(rawList || [])];
    if (!files.length) return;
    if (multiple) {
      const invalid = files.find((f) => !isAllowedTextFile(f, allowedExts));
      if (invalid) {
        onReject?.(
          `Unsupported file "${invalid.name || invalid.type || "unknown"}". Expected ${
            allowedExts.join(", ")
          }.`,
        );
        return;
      }
      onFile(files);
      return;
    }
    const file = files[0];
    if (!isAllowedTextFile(file, allowedExts)) {
      onReject?.(
        `Unsupported file "${file.name || file.type || "unknown"}". Expected ${
          allowedExts.join(", ")
        }.`,
      );
      return;
    }
    onFile(file);
  };
  const onDrop = (e) => {
    e.preventDefault();
    clearHover();
    if (input.disabled) return;
    handleFiles(e.dataTransfer?.files);
  };
  const onChange = () => {
    clearHover();
    const selected = [...(input.files || [])];
    input.value = "";
    handleFiles(selected);
  };

  zone.addEventListener("dragenter", onOver);
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  input.addEventListener("change", onChange);
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("drop", clearHover, true);
    win.addEventListener("dragend", clearHover, true);
  }
  return () => {
    zone.removeEventListener("dragenter", onOver);
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
    input.removeEventListener("change", onChange);
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("drop", clearHover, true);
      win.removeEventListener("dragend", clearHover, true);
    }
  };
}

/**
 * Window-level paste handler checking e.defaultPrevented and skipping editable targets.
 */
export function wirePasteTextOrFile({
  onText = null,
  onFile = null,
  onReject = null,
  allowedExts = DEFAULT_TEXT_EXTS,
  isBusy = () => false,
  win = typeof window !== "undefined" ? window : null,
  doc = typeof document !== "undefined" ? document : null,
} = {}) {
  const target = win && typeof win.addEventListener === "function" ? win : doc;
  if (!target || typeof target.addEventListener !== "function") return () => {};
  const onPaste = (e) => {
    if (e.defaultPrevented || isBusy()) return;
    const active = doc?.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.isContentEditable) &&
      active.type !== "file"
    ) {
      return;
    }
    const cd = e.clipboardData;
    if (!cd) return;
    const file = [...(cd.files || [])][0];
    if (file) {
      e.preventDefault();
      if (!isAllowedTextFile(file, allowedExts)) {
        onReject?.(
          `Pasted file "${file.name || file.type}" is not a supported text/CSV/JSON file.`,
        );
        return;
      }
      onFile?.(file);
      return;
    }
    const text = cd.getData?.("text/plain");
    if (text && text.trim() && onText) {
      e.preventDefault();
      onText(text);
    }
  };
  target.addEventListener("paste", onPaste);
  return () => target.removeEventListener("paste", onPaste);
}

// ── Tracked ObjectURLs & Downloads ───────────────────────────────────────────

const activeObjectUrls = new Set();

export function revokeUrl(url) {
  if (!url) return;
  activeObjectUrls.delete(url);
  try {
    URL.revokeObjectURL(url);
  } catch {
    // Ignore revoke errors.
  }
}

export function revokeAllUrls() {
  for (const url of activeObjectUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  activeObjectUrls.clear();
}

export function wavUrl(samples, rate = SAMPLING_RATE) {
  const bytes = encodeWavBytes(samples, rate);
  const blob = new Blob([bytes], { type: "audio/wav" });
  const url = URL.createObjectURL(blob);
  activeObjectUrls.add(url);
  return url;
}

export function triggerBlobDownload(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  activeObjectUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => revokeUrl(url), 60000);
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", revokeAllUrls);
}

// ── Pure DOM & Theme-Aware Canvas 2D Renderers (No Raw Hex, No innerHTML) ────

export function readToken(name, fallback = "currentColor") {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

/** Render 16 kHz Float32 waveform into a Canvas 2D element using design-system tokens only. */
export function drawWaveform(canvas, pcm, progress = 0) {
  if (!canvas || !pcm || pcm.length === 0) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(200, canvas.clientWidth || 560);
  const h = Math.max(52, canvas.clientHeight || 96);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bgRaised = readToken("--bg-raised", "Canvas");
  const accent = readToken("--accent", "Highlight");
  const border = readToken("--border", "GrayText");

  ctx.fillStyle = bgRaised;
  ctx.fillRect(0, 0, w, h);

  const mid = h / 2;
  const step = Math.max(1, Math.floor(pcm.length / w));
  const playX = Math.max(0, Math.min(w, progress * w));

  for (let x = 0; x < w; x++) {
    let min = 1;
    let max = -1;
    const base = x * step;
    for (let j = 0; j < step; j++) {
      const v = pcm[base + j];
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    if (min > max) {
      min = 0;
      max = 0;
    }
    ctx.strokeStyle = x <= playX ? accent : border;
    ctx.beginPath();
    ctx.moveTo(x + 0.5, mid + min * mid * 0.92);
    ctx.lineTo(x + 0.5, mid + max * mid * 0.92);
    ctx.stroke();
  }
}

/** Render HiDPI Canvas 2D comparison bars for stochastic runs or speaking rates. */
export function drawDurationBarChart(
  canvas,
  rows = [],
  { valueKey = "durationS", unit = "s" } = {},
) {
  if (!canvas || !Array.isArray(rows) || rows.length === 0) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(280, canvas.clientWidth || 520);
  const h = Math.max(140, rows.length * 44 + 28);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bgRaised = readToken("--bg-raised", "Canvas");
  const color = readToken("--color", "CanvasText");
  const muted = readToken("--muted", "GrayText");
  const border = readToken("--border", "GrayText");
  const accent = readToken("--accent", "Highlight");
  const good = readToken("--good", "Highlight");
  const warn = readToken("--warn", "Highlight");
  const fontMono = readToken("--font-mono", "ui-monospace, monospace");

  ctx.fillStyle = bgRaised;
  ctx.fillRect(0, 0, w, h);

  const maxVal = Math.max(0.1, ...rows.map((r) => Number(r[valueKey]) || 0));
  const padX = 14;
  const barLeft = 104;
  const barMaxW = Math.max(64, w - barLeft - padX - 115);
  const colors = [good, accent, warn];

  ctx.font = `600 12px ${fontMono}`;
  ctx.textBaseline = "middle";

  rows.forEach((row, idx) => {
    const y = 22 + idx * 44;
    const val = Number(row[valueKey]) || 0;
    const barW = Math.max(6, (val / maxVal) * barMaxW);

    ctx.fillStyle = color;
    ctx.fillText(String(row.label || `#${idx + 1}`), padX, y + 10);

    ctx.fillStyle = border;
    ctx.fillRect(barLeft, y + 2, barMaxW, 16);

    ctx.fillStyle = colors[idx % colors.length];
    ctx.fillRect(barLeft, y + 2, barW, 16);

    ctx.fillStyle = muted;
    ctx.fillText(`${val.toFixed(2)} ${unit} · ${row.sub || ""}`, barLeft + barMaxW + 8, y + 10);
  });
}

/** Render Silero VAD v5 per-frame speech probability curve + threshold line + detected segments. */
export function drawVadCurve(
  canvas,
  probs,
  { threshold = 0.5, segments = [], durationS = 0 } = {},
) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(280, canvas.clientWidth || 560);
  const h = 136;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bgRaised = readToken("--bg-raised", "Canvas");
  const border = readToken("--border", "GrayText");
  const accent = readToken("--accent", "Highlight");
  const good = readToken("--good", "Highlight");
  const muted = readToken("--muted", "GrayText");
  const fontMono = readToken("--font-mono", "ui-monospace, monospace");

  ctx.fillStyle = bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padT = 12;
  const padB = 22;
  const plotH = h - padT - padB;

  if (durationS > 0 && Array.isArray(segments)) {
    ctx.fillStyle = `color-mix(in srgb, ${good} 16%, transparent)`;
    for (const seg of segments) {
      const x0 = Math.max(0, (seg.start / durationS) * w);
      const x1 = Math.min(w, (seg.end / durationS) * w);
      ctx.fillRect(x0, padT, Math.max(2, x1 - x0), plotH);
    }
  }

  const threshY = padT + (1 - threshold) * plotH;
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = muted;
  ctx.beginPath();
  ctx.moveTo(0, threshY);
  ctx.lineTo(w, threshY);
  ctx.stroke();
  ctx.restore();

  if (probs && probs.length > 0) {
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < probs.length; i++) {
      const x = probs.length > 1 ? (i / (probs.length - 1)) * w : w / 2;
      const p = Number.isFinite(probs[i]) ? Math.max(0, Math.min(1, probs[i])) : 0;
      const y = padT + (1 - p) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  ctx.fillStyle = border;
  ctx.fillRect(0, h - padB, w, 1);
  ctx.fillStyle = muted;
  ctx.font = `500 11px ${fontMono}`;
  ctx.fillText(`p >= ${threshold.toFixed(2)}`, 6, Math.max(11, threshY - 4));
  if (durationS > 0) {
    ctx.fillText(`0.0s`, 6, h - 7);
    const endLbl = `${durationS.toFixed(2)}s`;
    ctx.fillText(endLbl, Math.max(40, w - 44), h - 7);
  }
}

/** Render Akan vocab character chips (kept tokens + dropped OOV characters). */
export function renderTokenChips(container, tokInfo, { maxVisible = 72 } = {}) {
  container.textContent = "";
  const kept = tokInfo?.kept || [];
  const dropped = tokInfo?.dropped || [];

  if (kept.length === 0 && dropped.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Synthesize Akan text to inspect character IDs and OOV drops.";
    container.append(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  const visible = kept.slice(0, maxVisible);
  for (const item of visible) {
    const chip = document.createElement("span");
    chip.className = "akan-tok-chip";
    if (item.ch === "ɛ" || item.ch === "ɔ" || item.ch === "á" || item.ch === "ʼ") {
      chip.classList.add("is-akan");
    }
    const charSpan = document.createElement("span");
    charSpan.lang = "ak";
    charSpan.textContent = item.ch === " " ? "␣" : item.ch;
    const idSpan = document.createElement("span");
    idSpan.className = "akan-tok-id";
    idSpan.textContent = `#${item.id}`;
    chip.append(charSpan, idSpan);
    frag.append(chip);
  }

  if (kept.length > visible.length) {
    const more = document.createElement("span");
    more.className = "akan-tok-chip";
    more.textContent = `+${kept.length - visible.length} more kept`;
    frag.append(more);
  }

  for (const d of dropped.slice(0, 24)) {
    const chip = document.createElement("span");
    chip.className = "akan-tok-chip is-oov";
    chip.title = `${d.reason} (${d.codePoint})`;
    const charSpan = document.createElement("span");
    charSpan.textContent = d.ch;
    const tagSpan = document.createElement("span");
    tagSpan.className = "akan-tok-id";
    tagSpan.textContent = "OOV";
    chip.append(charSpan, tagSpan);
    frag.append(chip);
  }

  if (dropped.length > 24) {
    const moreDrop = document.createElement("span");
    moreDrop.className = "akan-tok-chip is-oov";
    moreDrop.textContent = `+${dropped.length - 24} more OOV`;
    frag.append(moreDrop);
  }

  container.append(frag);
}
