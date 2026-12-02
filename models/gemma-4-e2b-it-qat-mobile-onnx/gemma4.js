// Front-end lifecycle-safe Web Worker clients (Gemma 4 E2B WebGPU engine + reused Silero VAD CPU
// WASM stage), first-party zero-person procedural Canvas plates, ledgered image/audio loaders,
// user-initiated microphone recorder, design-token Canvas renderers, the live text / <|image|> /
// <|audio|> token breakdown bar, safe Markdown → DOM renderer, drop-zone wiring, and tracked Blob
// downloads for models/gemma-4-e2b-it-qat-mobile-onnx/.
//
// Zero top-level DOM access (Node 22 tests import the worker clients). DOM-only node construction —
// no HTML string sinks — zero raw hex colours, strict FIFO worker queues, err.isDisposed = true.

import {
  AUDIO_CLIPS,
  AUDIO_SAMPLE_RATE,
  boundedDimensions,
  CATALOGUE_SIZE_MB,
  classifyUpload,
  clampNumber,
  computeWaveformBars,
  IMAGE_ASSETS,
  MAX_MIC_SECONDS,
  parseWavToMono16k,
  PLATES,
  resampleLinear,
  SILERO_VAD_SIZE_MB,
  tokenBreakdown,
} from "./gemma4-core.mjs";

export const GEMMA4_WORKER_URL = new URL("./worker.js", import.meta.url);
export const SILERO_VAD_WORKER_URL = new URL("../silero-vad/worker.js", import.meta.url);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true));
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") return globalThis.scheduler.yield();
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export async function probeWebGpuCapability() {
  if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
    return { supported: false, shaderF16: false, label: "No WebGPU API in this browser" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { supported: false, shaderF16: false, label: "No GPU adapter granted (CPU-only browser)" };
    const shaderF16 = Boolean(adapter.features?.has?.("shader-f16"));
    const info = adapter.info || {};
    const parts = [info.vendor, info.architecture].filter(Boolean);
    return { supported: true, shaderF16, label: parts.length ? parts.join(" / ") : "WebGPU adapter" };
  } catch {
    return { supported: false, shaderF16: false, label: "WebGPU adapter probe failed" };
  }
}

// ── Shared FIFO Worker Client Base ─────────────────────────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name, supportsDispose = true }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this._supportsDispose = Boolean(supportsDispose);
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
    const worker = this._workerFactory ? this._workerFactory(this._url) : new Worker(this._url, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err, { sendDispose: false });
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => onFatal(new Error(`${this._name} worker sent an unreadable message`)));
    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._activeLoadId = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose && this._supportsDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of loadWaiters) lw.reject(err);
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
        if (job.transfer && job.transfer.length) this.worker.postMessage(job.payload, job.transfer);
        else this.worker.postMessage(job.payload);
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
    if (msg.id == null && msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) return;
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err, { sendDispose: false });
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress, extra = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => this._loadWaiters.push({ resolve, reject }));
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId, ...extra });
    });
  }

  _enqueue(payload, transfer = [], extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  get busy() {
    return this._inFlight != null || this._queue.length > 0;
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── Gemma4Engine (./worker.js) ─────────────────────────────────────────────────────────────────

export class Gemma4Engine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: GEMMA4_WORKER_URL, name: "Gemma 4 E2B" });
    this.device = "webgpu";
    this.dtype = "q2f16 / fp16";
    this.sizeMB = CATALOGUE_SIZE_MB;
    this.adapterInfo = null;
    this.hasShaderF16 = false;
    this.sessions = [];
    this.loadMs = null;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      adapterInfo: this.adapterInfo,
      hasShaderF16: this.hasShaderF16,
      sessions: this.sessions,
      loadMs: this.loadMs,
    };
  }

  adapterLabel() {
    const a = this.adapterInfo;
    if (!a) return "WebGPU";
    return [a.vendor, a.architecture].filter(Boolean).join(" ") || "WebGPU";
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) break;
        this.device = msg.device || "webgpu";
        this.dtype = msg.dtype || "q2f16 / fp16";
        this.adapterInfo = msg.adapterInfo || null;
        this.hasShaderF16 = Boolean(msg.hasShaderF16);
        this.sessions = Array.isArray(msg.sessions) ? msg.sessions : [];
        if (Number.isFinite(msg.loadMs)) this.loadMs = msg.loadMs;
        this._resolveReady(this._info());
        break;
      case "prefill": {
        const job = this._pending.get(msg.id);
        job?.onPrefill?.(msg);
        break;
      }
      case "token": {
        const job = this._pending.get(msg.id);
        job?.onToken?.(msg);
        break;
      }
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve(msg));
        break;
      case "error":
        this._handleError(msg);
        break;
      default:
        break;
    }
  }

  /**
   * Stream one Gemma 4 turn. `image` = { rgba: ArrayBuffer, width, height } (transferred),
   * `audioPcm` = Float32Array 16 kHz mono (copied + transferred).
   */
  generate(
    { messages, image = null, audioPcm = null, enableThinking = false, imageTokenBudget = 280, maxNewTokens = 160, doSample = false, temperature = 0.7 },
    { onPrefill = null, onToken = null } = {},
  ) {
    if (!this.worker || !this.ready) return Promise.reject(new Error("Gemma 4 E2B is not initialised yet."));
    if (!Array.isArray(messages) || messages.length === 0) {
      return Promise.reject(new Error("generate() requires a non-empty messages array."));
    }
    const id = ++this._id;
    const payload = {
      type: "generate",
      id,
      messages,
      enableThinking: Boolean(enableThinking),
      imageTokenBudget: Number(imageTokenBudget) || 280,
      maxNewTokens: Math.round(clampNumber(maxNewTokens, 16, 512)),
      doSample: Boolean(doSample),
      temperature: Number(temperature),
    };
    const transfer = [];
    if (image && image.rgba && image.width > 0 && image.height > 0) {
      const buf = image.rgba instanceof ArrayBuffer ? image.rgba.slice(0) : new Uint8ClampedArray(image.rgba).buffer.slice(0);
      payload.rgba = buf;
      payload.width = image.width;
      payload.height = image.height;
      transfer.push(buf);
    }
    if (audioPcm && audioPcm.length) {
      const copy = Float32Array.from(audioPcm);
      payload.audioPcm = copy;
      transfer.push(copy.buffer);
    }
    const promise = this._enqueue(payload, transfer, { onPrefill, onToken });
    promise.runId = id;
    return promise;
  }

  stop(id = null) {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "stop", id: id ?? this._inFlight });
    } catch { /* ignore */ }
  }
}

// ── SileroVadStageClient (reuses ../silero-vad/worker.js, 2.2 MB CPU WASM) ─────────────────────

export class SileroVadStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: SILERO_VAD_WORKER_URL, name: "Silero VAD", supportsDispose: false });
    this.device = "wasm (onnxruntime-web)";
    this.dtype = "fp32";
    this.sizeMB = SILERO_VAD_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  _onMessage(msg) {
    if (!msg) return;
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
        this._settle(msg.id, (job) =>
          job.resolve({
            probs: msg.probs instanceof Float32Array ? msg.probs : new Float32Array(msg.probs || []),
            frameSec: Number(msg.frameSec) || 512 / AUDIO_SAMPLE_RATE,
            segments: Array.isArray(msg.segments) ? msg.segments : [],
            ms: Number(msg.ms) || 0,
            durationS: Number(msg.durationS) || 0,
            speechRatio: Number(msg.speechRatio) || 0,
            device: msg.device || this.device,
          }),
        );
        break;
      case "error":
        this._handleError(msg);
        break;
      default:
        break;
    }
  }

  run(pcm16k, opts = {}) {
    if (!this.worker || !this.ready) return Promise.reject(new Error("Silero VAD is not initialised yet."));
    if (!pcm16k || !pcm16k.length) return Promise.reject(new Error("16 kHz mono PCM audio is required for Silero VAD."));
    const id = ++this._id;
    const copy = Float32Array.from(pcm16k);
    return this._enqueue(
      {
        type: "run",
        id,
        pcm: copy,
        opts: {
          threshold: clampNumber(opts.threshold ?? 0.5, 0.1, 0.9),
          minSpeechMs: Number(opts.minSpeechMs ?? 250),
          minSilenceMs: Number(opts.minSilenceMs ?? 120),
          speechPadMs: Number(opts.speechPadMs ?? 40),
        },
      },
      [copy.buffer],
    );
  }
}

// ── First-party procedural Canvas plates (zero people, zero raster files, zero raw hex) ────────

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function plateFrame(ctx, w, h, title, subtitle) {
  ctx.fillStyle = "rgb(246 244 238)";
  ctx.fillRect(0, 0, w, h);
  roundRect(ctx, 24, 20, w - 48, 70, 12);
  ctx.fillStyle = "rgb(27 32 48)";
  ctx.fill();
  ctx.fillStyle = "rgb(249 248 244)";
  ctx.font = "700 26px system-ui, -apple-system, sans-serif";
  ctx.fillText(title, 46, 58);
  ctx.fillStyle = "rgb(186 202 232)";
  ctx.font = "500 15px ui-monospace, Menlo, monospace";
  ctx.fillText(subtitle, 46, 80);
}

function card(ctx, x, y, w, h) {
  roundRect(ctx, x, y, w, h, 10);
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fill();
  ctx.strokeStyle = "rgb(212 206 196)";
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

function badge(ctx, x, y, w, text, fill) {
  roundRect(ctx, x, y, w, 34, 7);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.font = "700 16px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText(text, x + w / 2, y + 23);
  ctx.textAlign = "left";
}

function drawStationBoard(ctx, w, h) {
  plateFrame(ctx, w, h, "ALPINE SOLAR STATION B-07", "FIELD INSPECTION PLATE · ELEV 2,410 M");
  badge(ctx, w - 230, 38, 180, "STATUS: NOMINAL", "rgb(21 108 50)");
  const metrics = [
    { label: "BATTERY CHARGE", value: "94%", sub: "48.6 V LiFePO4", accent: "rgb(21 108 50)" },
    { label: "SOLAR OUTPUT", value: "3.8 kW", sub: "ARRAY ANGLE 38°", accent: "rgb(63 53 232)" },
    { label: "PANEL TEMP", value: "18.4°C", sub: "ALERT LIMIT 45°C", accent: "rgb(180 83 9)" },
  ];
  const cw = (w - 48 - 28) / 3;
  metrics.forEach((m, i) => {
    const cx = 24 + i * (cw + 14);
    card(ctx, cx, 110, cw, 120);
    ctx.fillStyle = m.accent;
    ctx.fillRect(cx + 16, 126, 46, 5);
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "600 14px ui-monospace, Menlo, monospace";
    ctx.fillText(m.label, cx + 16, 154);
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "700 38px system-ui, -apple-system, sans-serif";
    ctx.fillText(m.value, cx + 16, 196);
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "500 14px ui-monospace, Menlo, monospace";
    ctx.fillText(m.sub, cx + 16, 218);
  });
  card(ctx, 24, 250, w - 48, h - 274);
  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = "700 18px system-ui, -apple-system, sans-serif";
  ctx.fillText("Subsystem check", 44, 282);
  const checks = [
    ["Inverter bus A", "OK", "rgb(21 108 50)"],
    ["Anemometer 14 kt", "OK", "rgb(21 108 50)"],
    ["Relay fuse F4", "CHECK", "rgb(180 83 9)"],
    ["Satellite uplink", "OK", "rgb(21 108 50)"],
  ];
  checks.forEach(([name, state, color], i) => {
    const col = i % 2;
    const row = Math.floor(i / 2);
    const x = 44 + col * ((w - 88) / 2);
    const y = 300 + row * 52;
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "600 17px system-ui, -apple-system, sans-serif";
    ctx.fillText(name, x, y + 24);
    badge(ctx, x + 210, y + 2, 90, state, color);
  });
}

function drawPumpGauge(ctx, w, h) {
  plateFrame(ctx, w, h, "PUMP P-14 · DISCHARGE GAUGE", "SITE: NORTH LIFT STATION · LINE 3");
  badge(ctx, w - 230, 38, 180, "OVER LIMIT", "rgb(180 35 24)");
  card(ctx, 24, 110, 400, h - 134);
  const cx = 224;
  const cy = 330;
  const r = 150;
  ctx.lineWidth = 18;
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, 2 * Math.PI);
  ctx.stroke();
  ctx.strokeStyle = "rgb(180 35 24)";
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI + Math.PI * 0.75, 2 * Math.PI);
  ctx.stroke();
  const angle = Math.PI + Math.PI * (6.2 / 8);
  ctx.strokeStyle = "rgb(25 24 22)";
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + Math.cos(angle) * (r - 26), cy + Math.sin(angle) * (r - 26));
  ctx.stroke();
  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = "700 44px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("6.2 bar", cx, cy + 56);
  ctx.font = "600 16px ui-monospace, Menlo, monospace";
  ctx.fillText("0", cx - r, cy + 24);
  ctx.fillText("8 bar", cx + r - 8, cy + 24);
  ctx.textAlign = "left";
  card(ctx, 444, 110, w - 468, h - 134);
  const rows = [
    ["ASSET", "PUMP P-14"],
    ["PRESSURE", "6.2 bar"],
    ["LIMIT", "6.0 bar"],
    ["VALVE", "V-3 OPEN"],
    ["SEAL", "WEEPING"],
  ];
  rows.forEach(([k, v], i) => {
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "600 15px ui-monospace, Menlo, monospace";
    ctx.fillText(k, 466, 152 + i * 66);
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "700 26px system-ui, -apple-system, sans-serif";
    ctx.fillText(v, 466, 182 + i * 66);
  });
}

function drawPanelLabel(ctx, w, h) {
  plateFrame(ctx, w, h, "ELECTRICAL PANEL EP-2", "LEVEL 3 PLANT ROOM · 400 V 3-PHASE");
  badge(ctx, w - 230, 38, 180, "BREAKER TRIPPED", "rgb(180 83 9)");
  card(ctx, 24, 110, w - 48, h - 134);
  ctx.fillStyle = "rgb(180 83 9)";
  ctx.font = "700 22px ui-monospace, Menlo, monospace";
  ctx.fillText("FAULT: B12 TRIPPED · 32 A · HVAC-2", 48, 142);
  const cols = 6;
  const bw = (w - 96) / cols;
  for (let i = 0; i < 12; i++) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = 48 + col * bw;
    const y = 160 + row * 160;
    const tripped = i === 11;
    roundRect(ctx, x, y, bw - 16, 140, 8);
    ctx.fillStyle = tripped ? "rgb(252 232 214)" : "rgb(240 238 232)";
    ctx.fill();
    ctx.strokeStyle = tripped ? "rgb(180 83 9)" : "rgb(198 192 182)";
    ctx.lineWidth = tripped ? 4 : 1.5;
    ctx.stroke();
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "700 20px ui-monospace, Menlo, monospace";
    ctx.fillText(`B${i + 1}`, x + 12, y + 32);
    ctx.font = "600 15px ui-monospace, Menlo, monospace";
    ctx.fillText(tripped ? "32 A" : i % 2 ? "16 A" : "20 A", x + 12, y + 60);
    ctx.fillText(tripped ? "HVAC-2" : `L${i + 1}`, x + 12, y + 86);
    ctx.fillStyle = tripped ? "rgb(180 83 9)" : "rgb(21 108 50)";
    ctx.fillText(tripped ? "TRIPPED" : "ON", x + 12, y + 116);
  }
}

function drawRoofHatch(ctx, w, h) {
  plateFrame(ctx, w, h, "ROOF HATCH RH-9 · ACCESS AUDIT", "BLOCK C ROOF · FALL-PROTECTION CHECK");
  badge(ctx, w - 230, 38, 180, "STATUS: UNSAFE", "rgb(180 35 24)");
  card(ctx, 24, 110, 420, h - 134);
  ctx.fillStyle = "rgb(120 128 140)";
  ctx.fillRect(84, 170, 300, 240);
  ctx.strokeStyle = "rgb(25 24 22)";
  ctx.lineWidth = 6;
  ctx.strokeRect(84, 170, 300, 240);
  ctx.strokeStyle = "rgb(180 35 24)";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(110, 200);
  ctx.lineTo(160, 260);
  ctx.lineTo(140, 320);
  ctx.lineTo(196, 390);
  ctx.stroke();
  ctx.fillStyle = "rgb(249 248 244)";
  ctx.font = "700 18px ui-monospace, Menlo, monospace";
  ctx.fillText("SEAL CRACK", 200, 300);
  card(ctx, 464, 110, w - 488, h - 134);
  const items = [
    ["HATCH SEAL", "CRACKED", "rgb(180 35 24)"],
    ["GUARD RAIL", "MISSING BOLT", "rgb(180 83 9)"],
    ["LADDER", "OK", "rgb(21 108 50)"],
    ["SIGNAGE", "OK", "rgb(21 108 50)"],
  ];
  items.forEach(([k, v, c], i) => {
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "600 15px ui-monospace, Menlo, monospace";
    ctx.fillText(k, 486, 156 + i * 84);
    ctx.fillStyle = c;
    ctx.font = "700 26px system-ui, -apple-system, sans-serif";
    ctx.fillText(v, 486, 188 + i * 84);
  });
}

function drawWizardSign(ctx, w, h) {
  ctx.fillStyle = "rgb(236 232 222)";
  ctx.fillRect(0, 0, w, h);
  roundRect(ctx, 60, 70, w - 120, h - 140, 18);
  ctx.fillStyle = "rgb(27 70 52)";
  ctx.fill();
  ctx.strokeStyle = "rgb(214 196 140)";
  ctx.lineWidth = 8;
  ctx.stroke();
  ctx.fillStyle = "rgb(249 246 232)";
  ctx.textAlign = "center";
  ctx.font = "700 40px Georgia, serif";
  ctx.fillText("THE WIZARD VANISHED", w / 2, 200);
  ctx.fillText("BEHIND THE CURTAIN", w / 2, 260);
  ctx.font = "800 64px Georgia, serif";
  ctx.fillText("ON THE RIGHT  →", w / 2, 360);
  ctx.font = "500 20px ui-monospace, Menlo, monospace";
  ctx.fillText("STAGE DOOR NOTICE · ACT IV", w / 2, 430);
  ctx.textAlign = "left";
}

function drawRevenueChart(ctx, w, h) {
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgb(220 216 206)";
  ctx.lineWidth = 2;
  ctx.strokeRect(14, 14, w - 28, h - 28);
  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = "700 28px Georgia, serif";
  ctx.fillText("ACME CLOUD — 2026 QUARTERLY REVENUE ($K)", 44, 68);
  const base = h - 100;
  const top = 120;
  const maxVal = 250;
  ctx.strokeStyle = "rgb(228 224 215)";
  ctx.lineWidth = 1;
  ctx.font = "500 16px ui-monospace, Menlo, monospace";
  for (let v = 0; v <= 250; v += 50) {
    const y = base - (v / maxVal) * (base - top);
    ctx.beginPath();
    ctx.moveTo(96, y);
    ctx.lineTo(w - 40, y);
    ctx.stroke();
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.fillText(`$${v}k`, 34, y + 5);
  }
  const bars = [
    ["Q1", 124, "rgb(63 53 232)"],
    ["Q2", 168, "rgb(49 108 220)"],
    ["Q3", 152, "rgb(21 108 50)"],
    ["Q4", 215, "rgb(138 90 0)"],
  ];
  const slot = (w - 160) / 4;
  bars.forEach(([q, val, color], i) => {
    const x = 126 + i * slot;
    const bw = slot * 0.55;
    const bh = (val / maxVal) * (base - top);
    ctx.fillStyle = color;
    ctx.fillRect(x, base - bh, bw, bh);
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "700 22px ui-monospace, Menlo, monospace";
    ctx.fillText(`$${val}k`, x + 4, base - bh - 12);
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.fillText(q, x + bw / 2 - 12, base + 32);
  });
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = "500 17px system-ui, sans-serif";
  ctx.fillText("Peak quarter: Q4 · Annual total $659k", 44, h - 34);
}

const PLATE_DRAWERS = {
  "station-board": drawStationBoard,
  "pump-gauge": drawPumpGauge,
  "panel-label": drawPanelLabel,
  "roof-hatch": drawRoofHatch,
  "wizard-sign": drawWizardSign,
  "revenue-chart": drawRevenueChart,
};

export const PLATE_WIDTH = 840;
export const PLATE_HEIGHT = 540;

export function renderPlate(id, { width = PLATE_WIDTH, height = PLATE_HEIGHT } = {}) {
  const draw = PLATE_DRAWERS[id];
  if (!draw) throw new Error(`Unknown procedural plate: ${id}`);
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d");
  ctx.save();
  draw(ctx, width, height);
  ctx.restore();
  return c;
}

// ── Image sources ──────────────────────────────────────────────────────────────────────────────

const imageCache = new Map();

/** Resolve a starter image id (procedural plate or ledgered media/assets file) to a drawable source. */
export async function loadImageSource(id) {
  if (imageCache.has(id)) return imageCache.get(id);
  const plate = PLATES.find((p) => p.id === id);
  if (plate) {
    const canvas = renderPlate(id);
    const item = {
      id,
      label: plate.label,
      source: canvas,
      width: canvas.width,
      height: canvas.height,
      attribution: "First-party procedural Canvas plate (web-ai-showcase, MIT, zero people, drawn live in your browser)",
      procedural: true,
    };
    imageCache.set(id, item);
    return item;
  }
  const asset = IMAGE_ASSETS.find((a) => a.id === id);
  if (!asset) throw new Error(`Unknown starter image: ${id}`);
  const url = new URL(`../../media/assets/${asset.file}`, import.meta.url).href;
  const img = new Image();
  img.decoding = "async";
  img.alt = asset.label;
  await new Promise((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error(`Failed to load starter image ${asset.file}`));
    img.src = url;
  });
  const item = {
    id,
    label: asset.label,
    source: img,
    width: img.naturalWidth || img.width,
    height: img.naturalHeight || img.height,
    attribution: asset.attribution,
    procedural: false,
  };
  imageCache.set(id, item);
  return item;
}

export async function loadUploadedImage(file) {
  const check = classifyUpload({ name: file?.name, type: file?.type, size: file?.size });
  if (!check.ok || check.kind !== "image") throw new Error(check.reason || `"${file?.name}" is not an image.`);
  const objectUrl = URL.createObjectURL(file);
  const img = new Image();
  img.decoding = "async";
  try {
    await new Promise((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error(`Could not decode "${file.name}" as an image.`));
      img.src = objectUrl;
    });
  } catch (err) {
    URL.revokeObjectURL(objectUrl);
    throw err;
  }
  return {
    id: `upload-${file.name}`,
    label: file.name,
    source: img,
    width: img.naturalWidth || img.width,
    height: img.naturalHeight || img.height,
    attribution: `Local file ${file.name} — never leaves this tab`,
    objectUrl,
    procedural: false,
  };
}

/** Rasterise a source to RGBA at a bounded long edge (optional occlusion box) for the worker. */
export function prepareImageRgba(source, { maxEdge = 840, occlude = null } = {}) {
  const sw = source.naturalWidth || source.width;
  const sh = source.naturalHeight || source.height;
  if (!(sw > 0 && sh > 0)) throw new Error("Image has no decodable pixels.");
  const dims = boundedDimensions(sw, sh, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  if (occlude) {
    const ox = Math.round(occlude.x * dims.width);
    const oy = Math.round(occlude.y * dims.height);
    const ow = Math.round(occlude.w * dims.width);
    const oh = Math.round(occlude.h * dims.height);
    ctx.fillStyle = "rgb(28 30 36)";
    ctx.fillRect(ox, oy, ow, oh);
    ctx.fillStyle = "rgb(245 243 238)";
    ctx.font = `700 ${Math.max(10, Math.round(dims.width / 40))}px ui-monospace, Menlo, monospace`;
    ctx.fillText(occlude.label || "OCCLUDED", ox + 10, oy + Math.max(18, Math.round(dims.height / 12)));
  }
  const data = ctx.getImageData(0, 0, dims.width, dims.height);
  return { rgba: data.data.buffer, width: dims.width, height: dims.height, canvas };
}

export function drawPreview(canvas, source, { maxDisplayW = 720 } = {}) {
  if (!canvas || !source) return;
  const sw = source.naturalWidth || source.width;
  const sh = source.naturalHeight || source.height;
  const scale = sw > maxDisplayW ? maxDisplayW / sw : 1;
  canvas.width = Math.max(16, Math.round(sw * scale));
  canvas.height = Math.max(16, Math.round(sh * scale));
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
}

// ── Audio sources ──────────────────────────────────────────────────────────────────────────────

const audioCache = new Map();

export async function loadAudioClip(id) {
  if (audioCache.has(id)) return audioCache.get(id);
  const clip = AUDIO_CLIPS.find((c) => c.id === id);
  if (!clip) throw new Error(`Unknown audio clip: ${id}`);
  const resp = await fetch(new URL(clip.path, import.meta.url));
  if (!resp.ok) throw new Error(`Failed to fetch ledgered clip ${clip.label} (HTTP ${resp.status}).`);
  const { pcm } = parseWavToMono16k(await resp.arrayBuffer());
  const item = { id, label: clip.label, pcm, durationSec: pcm.length / AUDIO_SAMPLE_RATE, attribution: clip.attribution, reference: clip.reference };
  audioCache.set(id, item);
  return item;
}

export async function decodeAudioBlob(blob, name = "audio") {
  const buf = await blob.arrayBuffer();
  try {
    return parseWavToMono16k(buf).pcm;
  } catch {
    const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!Ctx) throw new Error(`Could not decode "${name}" (no Web Audio decoder).`);
    const ctx = new Ctx();
    try {
      const decoded = await ctx.decodeAudioData(buf.slice(0));
      const mono = new Float32Array(decoded.length);
      for (let c = 0; c < decoded.numberOfChannels; c++) {
        const ch = decoded.getChannelData(c);
        for (let i = 0; i < ch.length; i++) mono[i] += ch[i] / decoded.numberOfChannels;
      }
      return resampleLinear(mono, decoded.sampleRate, AUDIO_SAMPLE_RATE);
    } catch {
      throw new Error(`Could not decode "${name}" as audio. Use WAV, MP3, OGG, WebM, FLAC or M4A.`);
    } finally {
      try {
        await ctx.close();
      } catch { /* ignore */ }
    }
  }
}

export async function loadUploadedAudio(file) {
  const check = classifyUpload({ name: file?.name, type: file?.type, size: file?.size });
  if (!check.ok || check.kind !== "audio") throw new Error(check.reason || `"${file?.name}" is not audio.`);
  let pcm = await decodeAudioBlob(file, file.name);
  if (pcm.length < AUDIO_SAMPLE_RATE * 0.3) throw new Error(`"${file.name}" is shorter than 0.3 s.`);
  const maxSamples = AUDIO_SAMPLE_RATE * 30;
  const clipped = pcm.length > maxSamples;
  if (clipped) pcm = pcm.slice(0, maxSamples);
  return {
    id: `upload-${file.name}`,
    label: file.name,
    pcm,
    durationSec: pcm.length / AUDIO_SAMPLE_RATE,
    attribution: `Local file ${file.name}${clipped ? " (first 30 s — Gemma 4 audio limit)" : ""} — never leaves this tab`,
  };
}

/**
 * User-initiated microphone recorder (never auto-starts). start() requests permission only when the
 * visitor clicks; recording stops at maxSeconds or stop(); onFinish receives 16 kHz mono PCM.
 */
export function createMicRecorder({ maxSeconds = MAX_MIC_SECONDS } = {}) {
  let stream = null;
  let recorder = null;
  let chunks = [];
  let timer = null;
  let tick = null;
  let startedAt = 0;
  let recording = false;
  let aborted = false;
  const stopTracks = () => {
    for (const t of stream?.getTracks?.() || []) {
      try {
        t.stop();
      } catch { /* ignore */ }
    }
    stream = null;
  };
  const clear = () => {
    if (timer) clearTimeout(timer);
    if (tick) clearInterval(tick);
    timer = null;
    tick = null;
  };
  return {
    get isRecording() {
      return recording;
    },
    async start({ onTick, onFinish, onError } = {}) {
      if (recording) return false;
      const md = globalThis.navigator?.mediaDevices;
      if (!md?.getUserMedia || !globalThis.MediaRecorder) {
        throw new Error("Microphone capture is not supported in this browser.");
      }
      aborted = false;
      stream = await md.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      chunks = [];
      recorder = new MediaRecorder(stream);
      recording = true;
      startedAt = performance.now();
      recorder.addEventListener("dataavailable", (ev) => {
        if (ev.data && ev.data.size) chunks.push(ev.data);
      });
      recorder.addEventListener("stop", async () => {
        clear();
        recording = false;
        const type = recorder?.mimeType || "audio/webm";
        recorder = null;
        stopTracks();
        if (aborted) return;
        try {
          const pcm = await decodeAudioBlob(new Blob(chunks, { type }), "microphone clip");
          if (pcm.length < AUDIO_SAMPLE_RATE * 0.3) throw new Error("Microphone captured less than 0.3 s of audio.");
          onFinish?.(pcm);
        } catch (err) {
          onError?.(err);
        }
      });
      recorder.start();
      tick = setInterval(() => onTick?.((performance.now() - startedAt) / 1000, maxSeconds), 150);
      timer = setTimeout(() => {
        if (recorder && recorder.state === "recording") recorder.stop();
      }, maxSeconds * 1000);
      return true;
    },
    stop() {
      clear();
      if (recorder && recorder.state === "recording") recorder.stop();
      else stopTracks();
    },
    abort() {
      aborted = true;
      clear();
      recording = false;
      try {
        if (recorder && recorder.state === "recording") recorder.stop();
      } catch { /* ignore */ }
      recorder = null;
      stopTracks();
    },
  };
}

export class AudioPlayer {
  constructor() {
    this._ctx = null;
    this._src = null;
  }
  get playing() {
    return Boolean(this._src);
  }
  stop() {
    if (this._src) {
      try {
        this._src.onended = null;
        this._src.stop();
      } catch { /* ignore */ }
      this._src = null;
    }
  }
  async play(pcm, sampleRate = AUDIO_SAMPLE_RATE, onEnded = null) {
    this.stop();
    if (!pcm?.length) return;
    const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!Ctx) throw new Error("Web Audio playback is unavailable.");
    if (!this._ctx || this._ctx.state === "closed") this._ctx = new Ctx();
    if (this._ctx.state === "suspended") await this._ctx.resume();
    const buf = this._ctx.createBuffer(1, pcm.length, sampleRate);
    buf.getChannelData(0).set(pcm);
    const src = this._ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this._ctx.destination);
    src.onended = () => {
      if (this._src === src) this._src = null;
      onEnded?.();
    };
    this._src = src;
    src.start();
  }
  dispose() {
    this.stop();
    try {
      this._ctx?.close();
    } catch { /* ignore */ }
    this._ctx = null;
  }
}

// ── Design-token Canvas renderers ──────────────────────────────────────────────────────────────

function palette() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (n, f) => cs.getPropertyValue(n).trim() || f;
  return {
    bg: pick("--bg-secondary", "rgb(242 239 232)"),
    border: pick("--border", "rgb(226 221 211)"),
    muted: pick("--muted", "rgb(87 83 78)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    good: pick("--good", "rgb(21 108 50)"),
    warn: pick("--warn", "rgb(138 90 0)"),
    bad: pick("--bad", "rgb(180 35 24)"),
  };
}

function sizeCanvas(canvas, cssHeight) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(200, Math.round(rect.width || canvas.width || 560));
  const h = Math.max(48, Math.round(cssHeight));
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/** Waveform with optional VAD probability curve and highlighted [startSec, endSec] window. */
export function drawWaveform(canvas, pcm, { height = 96, probs = null, window: win = null, emptyText = "No audio selected", tone = "accent" } = {}) {
  if (!canvas) return;
  const pal = palette();
  const { ctx, w, h } = sizeCanvas(canvas, height);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);
  if (!pcm || !pcm.length) {
    ctx.fillStyle = pal.muted;
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(emptyText, w / 2, h / 2 + 4);
    ctx.textAlign = "left";
    return;
  }
  const dur = pcm.length / AUDIO_SAMPLE_RATE;
  if (win && dur > 0) {
    const x0 = Math.max(0, Math.min(1, win.startSec / dur)) * w;
    const x1 = Math.max(0, Math.min(1, win.endSec / dur)) * w;
    ctx.save();
    ctx.globalAlpha = 0.16;
    ctx.fillStyle = pal.good;
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    ctx.restore();
    ctx.strokeStyle = pal.good;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x0, 0);
    ctx.lineTo(x0, h);
    ctx.moveTo(x1, 0);
    ctx.lineTo(x1, h);
    ctx.stroke();
  }
  const n = Math.max(48, Math.min(220, Math.floor(w / 3)));
  const bars = computeWaveformBars(pcm, n);
  const bw = w / n;
  ctx.fillStyle = pal[tone] || pal.accent;
  for (let i = 0; i < n; i++) {
    const a = Math.max(0.02, bars[i]) * h * 0.42;
    ctx.fillRect(i * bw + 0.5, h / 2 - a, Math.max(1, bw - 1), a * 2);
  }
  if (probs && probs.length) {
    ctx.strokeStyle = pal.warn;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < probs.length; i++) {
      const x = (i / Math.max(1, probs.length - 1)) * w;
      const y = h - 6 - Math.max(0, Math.min(1, probs[i])) * (h - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}

// ── DOM-only helpers ───────────────────────────────────────────────────────────────────────────

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "text") node.textContent = String(v);
    else if (k === "dataset") Object.assign(node.dataset, v);
    else if (k === "style") node.setAttribute("style", v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

/** Live text / <|image|> / <|audio|> token breakdown bar + legend. */
export function renderTokenBar(container, counts) {
  if (!container) return;
  const b = tokenBreakdown(counts);
  const bar = el("div", { className: "g4-tokbar", role: "img", "aria-label": `Prompt tokens: ${counts?.textTokens ?? 0} text, ${counts?.imageTokens ?? 0} image, ${counts?.audioTokens ?? 0} audio` });
  const segs = [
    ["text", b.textPct, counts?.textTokens ?? 0],
    ["image", b.imagePct, counts?.imageTokens ?? 0],
    ["audio", b.audioPct, counts?.audioTokens ?? 0],
  ];
  for (const [kind, pct] of segs) {
    if (pct <= 0) continue;
    const s = el("span", { className: `g4-tokseg is-${kind}` });
    s.style.inlineSize = `${pct}%`;
    bar.append(s);
  }
  const legend = el(
    "p",
    { className: "g4-toklegend" },
    el("span", { className: "g4-key is-text" }), `text ${segs[0][2]}`,
    el("span", { className: "g4-key is-image" }), `<|image|> ${segs[1][2]}`,
    el("span", { className: "g4-key is-audio" }), `<|audio|> ${segs[2][2]}`,
    ` · total ${b.total}`,
  );
  container.replaceChildren(bar, legend);
}

export function renderMetricBars(container, items) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const item of items || []) {
    const fill = el("div", { className: `g4-bar-fill${item.tone ? ` is-${item.tone}` : ""}` });
    fill.style.inlineSize = `${Math.round(clampNumber(item.ratio ?? 0, 0, 1) * 100)}%`;
    frag.append(
      el(
        "div",
        { className: "g4-bar-row" },
        el("div", { className: "g4-bar-head" }, el("span", { text: item.label }), el("strong", { text: item.valueText })),
        el("div", { className: "g4-bar-track" }, fill),
      ),
    );
  }
  container.replaceChildren(frag);
}

/** Safe Markdown subset (paragraphs, bullets, numbered lists, **bold**, `code`) → DOM nodes. */
export function renderMarkdown(container, text) {
  if (!container) return;
  const inline = (s) => {
    const out = [];
    const re = /(`[^`]+`|\*\*[^*]+\*\*)/g;
    let last = 0;
    for (const m of String(s).matchAll(re)) {
      if (m.index > last) out.push(document.createTextNode(s.slice(last, m.index)));
      out.push(m[0].startsWith("`") ? el("code", { text: m[0].slice(1, -1) }) : el("strong", { text: m[0].slice(2, -2) }));
      last = m.index + m[0].length;
    }
    if (last < s.length) out.push(document.createTextNode(s.slice(last)));
    return out;
  };
  const frag = document.createDocumentFragment();
  const lines = String(text ?? "").replace(/\r\n?/g, "\n").split("\n");
  let list = null;
  let listTag = "";
  for (const raw of lines) {
    const line = raw.trim();
    const ul = /^[-*•]\s+(.*)$/.exec(line);
    const ol = /^\d+[.)]\s+(.*)$/.exec(line);
    if (ul || ol) {
      const tag = ul ? "ul" : "ol";
      if (!list || listTag !== tag) {
        list = el(tag);
        listTag = tag;
        frag.append(list);
      }
      list.append(el("li", {}, inline((ul || ol)[1])));
      continue;
    }
    list = null;
    if (!line) continue;
    const head = /^#{1,4}\s+(.*)$/.exec(line);
    frag.append(head ? el("p", {}, el("strong", {}, inline(head[1]))) : el("p", {}, inline(line)));
  }
  if (!frag.childNodes.length) frag.append(el("p", { className: "muted", text: "(empty response)" }));
  container.replaceChildren(frag);
}

export function wireDropZone(zone, onFiles, isLocked = () => false) {
  if (!zone) return;
  const stop = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  zone.addEventListener("dragenter", (e) => {
    stop(e);
    if (!isLocked()) zone.classList.add("is-dragover");
  });
  zone.addEventListener("dragover", (e) => {
    stop(e);
    if (!isLocked()) zone.classList.add("is-dragover");
  });
  zone.addEventListener("dragleave", (e) => {
    stop(e);
    if (!zone.contains(e.relatedTarget)) zone.classList.remove("is-dragover");
  });
  zone.addEventListener("drop", (e) => {
    stop(e);
    zone.classList.remove("is-dragover");
    if (isLocked()) return;
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length) onFiles(files);
  });
}

const pendingUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingUrls.delete(url)) URL.revokeObjectURL(url);
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const u of pendingUrls) {
    try {
      URL.revokeObjectURL(u);
    } catch { /* ignore */ }
  }
  pendingUrls.clear();
}
