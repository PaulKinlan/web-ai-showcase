// Browser lifecycle-safe Web Worker clients, crisp Canvas 2D pixel/token/OKLab visualizers,
// multi-scale sprite-sheet renderer, drag-and-drop / paste wiring, and tracked Blob downloads
// for PixelSprite Canvas v2 + Stage 1 U-2-Netp.
//
// Zero DOM access at module top level so Node 22 unit tests can import PixelSpriteEngine and
// U2NetpStageClient cleanly. DOM-only node construction, zero raw hex paint literals, strict FIFO
// queues, err.isDisposed = true on dispose, err.isCancelled = true on cancel.

import {
  clamp,
  computeBatchSheetLayout,
  computeBoundedDimensions,
  computeU2NetLayout,
  decodeBase64Float32,
  DTYPE,
  MAX_UPLOAD_BYTES,
  rgbCss,
  SIZE_MB,
  U2NETP_DTYPE,
  U2NETP_INPUT_SIZE,
  U2NETP_SIZE_MB,
  validateImageDimensions,
} from "./pixelsprite-core.mjs";

export const PIXELSPRITE_WORKER_URL = new URL("./worker.js", import.meta.url);
export const U2NETP_WORKER_URL = new URL("../u-2-netp/worker.js", import.meta.url);
export const PRESETS_URL = new URL("./presets.json", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

function makeCancelledError(reason) {
  const err = new Error(reason || "Generation cancelled");
  err.code = "CANCELLED";
  err.isCancelled = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err &&
      (err.isDisposed === true ||
        err.code === "DISPOSED" ||
        err.isCancelled === true ||
        err.code === "CANCELLED" ||
        err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Shared Lifecycle-Safe FIFO Worker Client ────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name, resultTypes = ["result"] }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this._resultTypes = new Set(resultTypes);
    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.onProgress = null;
    this.onStream = null;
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
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });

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
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this.readyInfo = null;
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
    for (const lw of waiters) lw.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length > 0 && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer && job.transfer.length > 0) {
          this.worker.postMessage(job.payload, job.transfer);
        } else {
          this.worker.postMessage(job.payload);
        }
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

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") this.onProgress(msg.p || msg);
      return;
    }
    if (msg.type === "pixelProgress") {
      if (typeof this.onStream === "function") this.onStream(msg);
      return;
    }
    if (msg.type === "disposed") return;
    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (msg.type === "cancelled") {
      const err = makeCancelledError(`${this._name} run cancelled`);
      if (msg.id != null) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.reject(err));
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id != null) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (this._loading || this._loadWaiters.length > 0) {
        this._teardownWorker(err, { sendDispose: false });
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.reject(err));
      }
      return;
    }
    if (this._resultTypes.has(msg.type)) {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._settle(msg.id, (job) => job.resolve(msg));
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.resolve(msg));
      }
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._teardownWorker(err instanceof Error ? err : new Error(String(err)), {
            sendDispose: false,
          });
        }
      }
    });
  }

  _enqueue(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      if (!this.worker || !this.ready) {
        reject(new Error(`${this._name} is not initialised`));
        return;
      }
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── PixelSpriteEngine (./worker.js) ─────────────────────────────────────────

export class PixelSpriteEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: PIXELSPRITE_WORKER_URL,
      name: "PixelSprite Canvas v2",
      resultTypes: ["result"],
    });
    this.device = "wasm";
    this.dtype = DTYPE;
    this.sizeMB = SIZE_MB;
    this.storageSource = "OPFS";
    this.paletteRgb = null;
    this.meta = null;
  }

  async load(onProgress) {
    const info = await super.load(onProgress);
    if (info) {
      this.device = info.device || "wasm";
      this.dtype = info.dtype || DTYPE;
      this.sizeMB = info.sizeMB || SIZE_MB;
      this.storageSource = info.storageSource || "OPFS";
      if (info.paletteRgb) {
        this.paletteRgb =
          info.paletteRgb instanceof Uint8Array
            ? info.paletteRgb
            : new Uint8Array(info.paletteRgb);
      }
      if (info.meta) this.meta = info.meta;
    }
    return info;
  }

  generate({
    size = 16,
    seed = 7,
    textVector = null,
    noiseSigma = 0,
    noiseSeed = 101,
    mask = null,
    gShape = 1.0,
    gColour = 2.0,
    temperature = 1.0,
    topP = 1.0,
    fastSinglePass = false,
  } = {}) {
    const id = ++this._id;
    const transfer = [];
    let tv = null;
    if (textVector) {
      tv = new Float32Array(textVector);
      transfer.push(tv.buffer);
    }
    let maskCopy = null;
    if (mask) {
      maskCopy = new Uint8Array(mask);
      transfer.push(maskCopy.buffer);
    }
    return this._enqueue(
      {
        type: "generate",
        id,
        size,
        seed,
        textVector: tv,
        noiseSigma,
        noiseSeed,
        mask: maskCopy,
        gShape,
        gColour,
        temperature,
        topP,
        fastSinglePass,
      },
      transfer,
    );
  }

  cancel() {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "cancel" });
    } catch {
      // Ignore if closing.
    }
    const err = makeCancelledError("Generation cancelled");
    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);
  }
}

// ── U2NetpStageClient (reuses built ../u-2-netp/worker.js) ──────────────────

export class U2NetpStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: U2NETP_WORKER_URL,
      name: "U-2-Netp",
      resultTypes: ["result"],
    });
    this.device = "wasm";
    this.dtype = U2NETP_DTYPE;
    this.sizeMB = U2NETP_SIZE_MB;
  }

  async load(onProgress) {
    const info = await super.load(onProgress);
    if (info) {
      this.device = info.device || "wasm";
      this.dtype = info.dtype || U2NETP_DTYPE;
      this.sizeMB = info.sizeMB || U2NETP_SIZE_MB;
    }
    return info;
  }

  segment({ rgba, width = U2NETP_INPUT_SIZE, height = U2NETP_INPUT_SIZE, includeStages = false }) {
    const id = ++this._id;
    const pixels = new Uint8ClampedArray(rgba);
    return this._enqueue(
      {
        type: "segment",
        id,
        rgba: pixels,
        width,
        height,
        includeStages,
      },
      [pixels.buffer],
    );
  }
}

// ── Starter 384-d MiniLM Preset Vectors (Apache-2.0) ────────────────────────

export async function loadPresetVectors(url = PRESETS_URL) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} loading starter prompt vectors`);
  const data = await res.json();
  const items = Array.isArray(data.items) ? data.items : [];
  const list = [];
  const vectors = new Map();
  for (const it of items) {
    if (typeof it?.text === "string" && typeof it?.vector === "string") {
      list.push(it.text);
      vectors.set(it.text.toLowerCase(), decodeBase64Float32(it.vector));
    }
  }
  return { list, vectors, meta: data };
}

// ── Heat Ramp & Crisp Canvas 2D Renderers (Zero Raw Hex Literals) ───────────

function heatRampRgb(t) {
  const v = clamp(t, 0, 1);
  // Warm paper-friendly indigo -> teal -> amber -> crimson ramp
  if (v < 0.33) {
    const u = v / 0.33;
    return [Math.round(35 + 10 * u), Math.round(52 + 118 * u), Math.round(145 + 35 * u)];
  }
  if (v < 0.66) {
    const u = (v - 0.33) / 0.33;
    return [Math.round(45 + 195 * u), Math.round(170 + 18 * u), Math.round(180 - 135 * u)];
  }
  const u = (v - 0.66) / 0.34;
  return [Math.round(240 - 30 * u), Math.round(188 - 148 * u), Math.round(45 - 15 * u)];
}

export function drawCheckerBackdrop(ctx, width, height, cellPx = 12) {
  const step = Math.max(4, Math.round(cellPx));
  for (let y = 0; y < height; y += step) {
    for (let x = 0; x < width; x += step) {
      const even = (((x / step) | 0) + ((y / step) | 0)) % 2 === 0;
      ctx.fillStyle = even ? "rgb(242 239 232)" : "rgb(228 224 216)";
      ctx.fillRect(x, y, Math.min(step, width - x), Math.min(step, height - y));
    }
  }
}

export function renderPixelCanvas(
  canvas,
  rgba,
  size,
  {
    overlayMode = "sprite",
    pEmptyGrid = null,
    entropyGrid = null,
    edgeFlags = null,
    deltaGrid = null,
    mask = null,
    showGrid = false,
    selectedRow = -1,
    selectedCol = -1,
    canvasPx = 320,
  } = {},
) {
  const side = Math.max(size, Math.floor(canvasPx / size) * size);
  if (canvas.width !== side || canvas.height !== side) {
    canvas.width = side;
    canvas.height = side;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.imageSmoothingEnabled = false;
  const cell = side / size;
  drawCheckerBackdrop(ctx, side, side, Math.max(6, Math.round(cell / 2)));

  let maxEnt = 1;
  if (overlayMode === "entropy" && entropyGrid) {
    for (let i = 0; i < entropyGrid.length; i++) {
      if (entropyGrid[i] > maxEnt) maxEnt = entropyGrid[i];
    }
  }
  let maxDelta = 0.08;
  if (overlayMode === "oklab-delta" && deltaGrid) {
    for (let i = 0; i < deltaGrid.length; i++) {
      if (deltaGrid[i] > maxDelta) maxDelta = deltaGrid[i];
    }
  }

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = y * size + x;
      const off = p * 4;
      const px = Math.round(x * cell);
      const py = Math.round(y * cell);
      const pw = Math.ceil(cell);

      if (overlayMode === "sprite") {
        if (rgba && rgba[off + 3] >= 128) {
          ctx.fillStyle = `rgb(${rgba[off]} ${rgba[off + 1]} ${rgba[off + 2]})`;
          ctx.fillRect(px, py, pw, pw);
        } else if (mask && mask[p]) {
          ctx.fillStyle = "rgb(63 53 232 / 0.24)";
          ctx.fillRect(px, py, pw, pw);
        }
      } else if (overlayMode === "p-empty" && pEmptyGrid) {
        const rgb = heatRampRgb(1 - pEmptyGrid[p]);
        ctx.fillStyle = rgbCss(rgb);
        ctx.fillRect(px, py, pw, pw);
      } else if (overlayMode === "entropy" && entropyGrid) {
        const norm = clamp(entropyGrid[p] / Math.max(maxEnt, 1e-4), 0, 1);
        const rgb = heatRampRgb(norm);
        ctx.fillStyle = rgbCss(rgb);
        ctx.fillRect(px, py, pw, pw);
      } else if (overlayMode === "edge-flags" && edgeFlags) {
        const ef = edgeFlags[p];
        if (ef === 0) ctx.fillStyle = "rgb(26 127 75)";
        else if (ef === 1) ctx.fillStyle = "rgb(63 53 232)";
        else if (ef === 2) ctx.fillStyle = "rgb(185 180 172)";
        else ctx.fillStyle = "rgb(194 120 3)";
        ctx.fillRect(px, py, pw, pw);
      } else if (overlayMode === "oklab-delta" && deltaGrid) {
        const norm = clamp(deltaGrid[p] / Math.max(maxDelta, 1e-4), 0, 1);
        const rgb = heatRampRgb(norm);
        ctx.fillStyle = rgbCss(rgb);
        ctx.fillRect(px, py, pw, pw);
      } else if (rgba && rgba[off + 3] >= 128) {
        ctx.fillStyle = `rgb(${rgba[off]} ${rgba[off + 1]} ${rgba[off + 2]})`;
        ctx.fillRect(px, py, pw, pw);
      }
    }
  }

  if (showGrid && cell >= 6) {
    ctx.strokeStyle = "rgb(25 24 22 / 0.16)";
    ctx.lineWidth = 1;
    for (let i = 1; i < size; i++) {
      const pos = Math.round(i * cell) + 0.5;
      ctx.beginPath();
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, side);
      ctx.moveTo(0, pos);
      ctx.lineTo(side, pos);
      ctx.stroke();
    }
  }

  if (selectedRow >= 0 && selectedRow < size && selectedCol >= 0 && selectedCol < size) {
    const sx = Math.round(selectedCol * cell);
    const sy = Math.round(selectedRow * cell);
    ctx.strokeStyle = "rgb(255 255 255)";
    ctx.lineWidth = 3;
    ctx.strokeRect(sx + 1, sy + 1, Math.max(2, cell - 2), Math.max(2, cell - 2));
    ctx.strokeStyle = "rgb(63 53 232)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(sx + 1, sy + 1, Math.max(2, cell - 2), Math.max(2, cell - 2));
  }
}

export function renderSpriteToExactCanvas(canvas, rgba, size, scale = 1) {
  const out = size * Math.max(1, Math.round(scale));
  canvas.width = out;
  canvas.height = out;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, out, out);
  ctx.imageSmoothingEnabled = false;
  if (!rgba) return;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const off = (y * size + x) * 4;
      if (rgba[off + 3] < 128) continue;
      ctx.fillStyle = `rgb(${rgba[off]} ${rgba[off + 1]} ${rgba[off + 2]})`;
      ctx.fillRect(x * scale, y * scale, scale, scale);
    }
  }
}

export function renderMaskCanvas(canvas, mask, size, { canvasPx = 256, showEdgeFlags = true, showGrid = true } = {}) {
  const side = Math.max(size, Math.floor(canvasPx / size) * size);
  if (canvas.width !== side || canvas.height !== side) {
    canvas.width = side;
    canvas.height = side;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const cell = side / size;
  drawCheckerBackdrop(ctx, side, side, Math.max(6, Math.round(cell / 2)));
  if (mask) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const p = y * size + x;
        if (!mask[p]) continue;
        const inner =
          y > 0 &&
          mask[p - size] &&
          y < size - 1 &&
          mask[p + size] &&
          x > 0 &&
          mask[p - 1] &&
          x < size - 1 &&
          mask[p + 1];
        ctx.fillStyle = showEdgeFlags
          ? inner
            ? "rgb(26 127 75)"
            : "rgb(63 53 232)"
          : "rgb(25 24 22)";
        ctx.fillRect(Math.round(x * cell), Math.round(y * cell), Math.ceil(cell), Math.ceil(cell));
      }
    }
  }
  if (showGrid && cell >= 6) {
    ctx.strokeStyle = "rgb(25 24 22 / 0.16)";
    ctx.lineWidth = 1;
    for (let i = 1; i < size; i++) {
      const pos = Math.round(i * cell) + 0.5;
      ctx.beginPath();
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, side);
      ctx.moveTo(0, pos);
      ctx.lineTo(side, pos);
      ctx.stroke();
    }
  }
}

export function renderPhotoWithSaliency(canvas, source, saliency320, layout, threshold = 0.45) {
  const w = 320;
  const h = 320;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.fillStyle = "rgb(242 239 232)";
  ctx.fillRect(0, 0, w, h);
  if (!source) return;
  const lay = layout || computeU2NetLayout(source.naturalWidth || source.width, source.naturalHeight || source.height, 320);
  ctx.drawImage(source, 0, 0, lay.drawW, lay.drawH);

  if (saliency320 && saliency320.length >= w * h) {
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;
    for (let y = 0; y < lay.drawH; y++) {
      for (let x = 0; x < lay.drawW; x++) {
        const p = y * w + x;
        const off = p * 4;
        const s = saliency320[p];
        if (s < threshold) {
          // Desaturate and gently dim background so salient foreground pops cleanly
          const lum = 0.3 * d[off] + 0.59 * d[off + 1] + 0.11 * d[off + 2];
          d[off] = Math.round(lum * 0.45 + 12);
          d[off + 1] = Math.round(lum * 0.45 + 12);
          d[off + 2] = Math.round(lum * 0.45 + 18);
        } else {
          // Subtle indigo highlight on foreground boundary
          const edge =
            (x > 0 && saliency320[p - 1] < threshold) ||
            (x + 1 < lay.drawW && saliency320[p + 1] < threshold) ||
            (y > 0 && saliency320[p - w] < threshold) ||
            (y + 1 < lay.drawH && saliency320[p + w] < threshold);
          if (edge) {
            d[off] = 63;
            d[off + 1] = 53;
            d[off + 2] = 232;
          }
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }
}

/** Plot OKLab (a*, b*) chroma spread scatter + sweep convergence bar chart for Wild route. */
export function renderOklabSpreadChart(canvas, baselineSpread, activeSpread, sweepRows = []) {
  const w = 520;
  const h = 260;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.fillStyle = "rgb(249 248 244)";
  ctx.fillRect(0, 0, w, h);

  // Left half: OKLab (a*, b*) chromaticity plane
  const cx = 128;
  const cy = 136;
  const rad = 92;

  ctx.strokeStyle = "rgb(214 209 199)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, rad, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy, rad * 0.5, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx - rad, cy);
  ctx.lineTo(cx + rad, cy);
  ctx.moveTo(cx, cy - rad);
  ctx.lineTo(cx, cy + rad);
  ctx.stroke();

  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = "600 11px monospace";
  ctx.fillText("OKLab (a*, b*) Color Spread", 20, 22);
  ctx.font = "10px monospace";
  ctx.fillText("+a* (red)", cx + rad - 38, cy - 4);
  ctx.fillText("+b* (yel)", cx + 4, cy - rad + 10);

  const scale = rad / 0.34;
  const plotPts = (spread, radiusPx, outline) => {
    if (!spread?.points?.length) return;
    for (const pt of spread.points) {
      const px = clamp(cx + pt.lab[1] * scale, 16, 240);
      const py = clamp(cy - pt.lab[2] * scale, 34, h - 18);
      ctx.fillStyle = rgbCss(pt.rgb);
      ctx.beginPath();
      ctx.arc(px, py, radiusPx, 0, Math.PI * 2);
      ctx.fill();
      if (outline) {
        ctx.strokeStyle = outline;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }
    }
  };

  plotPts(baselineSpread, 3.2, "rgb(25 24 22 / 0.45)");
  plotPts(activeSpread, 4.4, "rgb(63 53 232)");

  // Right half: Sweep Convergence & OKLab Spread bars
  const bx = 266;
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = "600 11px monospace";
  ctx.fillText("Sweep Convergence (0–100%)", bx, 22);

  if (!sweepRows.length) {
    ctx.font = "11px monospace";
    ctx.fillText("Run sweep to chart stability.", bx, 64);
    return;
  }

  const maxBarW = 160;
  sweepRows.slice(0, 5).forEach((row, idx) => {
    const y = 44 + idx * 42;
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "600 10px monospace";
    ctx.fillText(String(row.shortLabel || row.label).slice(0, 24), bx, y);

    const score = clamp(Number(row.convergenceScore) || 0, 0, 1);
    const barW = Math.round(score * maxBarW);
    ctx.fillStyle = "rgb(232 228 220)";
    ctx.fillRect(bx, y + 6, maxBarW, 12);
    ctx.fillStyle = score >= 0.72 ? "rgb(26 127 75)" : score >= 0.45 ? "rgb(63 53 232)" : "rgb(194 120 3)";
    ctx.fillRect(bx, y + 6, barW, 12);

    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "10px monospace";
    ctx.fillText(
      `${(score * 100).toFixed(0)}% · ΔE ${Number(row.meanOklabDeltaE || 0).toFixed(3)}`,
      bx + maxBarW + 6,
      y + 16,
    );
  });
}

export function renderBatchSpriteSheetCanvas(canvas, items, { title = "PIXELSPRITE CANVAS V2 · SPRITE SHEET" } = {}) {
  const valid = (items || []).filter((it) => it && it.rgba && it.size);
  const spriteSize = valid[0]?.size || 16;
  const layout = computeBatchSheetLayout(Math.max(1, valid.length), spriteSize);
  canvas.width = layout.sheetW;
  canvas.height = layout.sheetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return layout;

  ctx.fillStyle = "rgb(249 248 244)";
  ctx.fillRect(0, 0, layout.sheetW, layout.sheetH);

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = "600 14px monospace";
  ctx.fillText(title, layout.pad, 26);
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = "11px monospace";
  ctx.fillText(
    `${spriteSize}×${spriteSize} PX · ${valid.length} SPRITE(S) · CC BY-NC 4.0 WEIGHTS`,
    layout.pad,
    43,
  );

  for (let r = 0; r < valid.length; r++) {
    const it = valid[r];
    const rowY = layout.headerH + r * (layout.rowH + layout.rowGap);
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "600 11px monospace";
    ctx.fillText(String(it.name || `Prop ${r + 1}`).slice(0, 14), layout.pad, rowY + 22);
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "10px monospace";
    ctx.fillText(`seed #${it.seed}`, layout.pad, rowY + 38);
  }

  for (const p of layout.placements) {
    const it = valid[p.itemIndex];
    if (!it) continue;
    const cell = Math.max(4, Math.min(8, Math.floor(p.w / 4)));
    for (let cy = 0; cy < p.h; cy += cell) {
      for (let cx = 0; cx < p.w; cx += cell) {
        const even = (((cx / cell) | 0) + ((cy / cell) | 0)) % 2 === 0;
        ctx.fillStyle = even ? "rgb(242 239 232)" : "rgb(230 226 218)";
        ctx.fillRect(p.x + cx, p.y + cy, Math.min(cell, p.w - cx), Math.min(cell, p.h - cy));
      }
    }
    const sz = it.size;
    const step = p.w / sz;
    for (let y = 0; y < sz; y++) {
      for (let x = 0; x < sz; x++) {
        const off = (y * sz + x) * 4;
        if (it.rgba[off + 3] < 128) continue;
        ctx.fillStyle = `rgb(${it.rgba[off]} ${it.rgba[off + 1]} ${it.rgba[off + 2]})`;
        ctx.fillRect(Math.floor(p.x + x * step), Math.floor(p.y + y * step), Math.ceil(step), Math.ceil(step));
      }
    }
    ctx.strokeStyle = "rgb(133 126 116)";
    ctx.strokeRect(p.x - 0.5, p.y - 0.5, p.w + 1, p.h + 1);
    if (p.itemIndex === 0) {
      ctx.fillStyle = "rgb(87 83 78)";
      ctx.font = "10px monospace";
      ctx.fillText(`${p.scale}x`, p.x, p.y + p.h + 13);
    }
  }

  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = "10px monospace";
  ctx.fillText("WEBAI.SHOW · PIXELSPRITE CANVAS V2 (WEIGHTS CC BY-NC 4.0)", layout.pad, layout.sheetH - 12);
  return layout;
}

export function eventToPixelCell(canvas, evt, size) {
  const rect = canvas.getBoundingClientRect();
  const x = clamp(Math.floor(((evt.clientX - rect.left) / Math.max(rect.width, 1)) * size), 0, size - 1);
  const y = clamp(Math.floor(((evt.clientY - rect.top) / Math.max(rect.height, 1)) * size), 0, size - 1);
  return { row: y, col: x };
}

// ── DOM-Only Visualization Helpers ──────────────────────────────────────────

export function renderMetricBars(container, rows) {
  const frag = document.createDocumentFragment();
  for (const r of rows || []) {
    const rowEl = document.createElement("div");
    rowEl.className = "ps-bar-row";

    const lbl = document.createElement("span");
    lbl.className = "ps-bar-label";
    lbl.textContent = String(r.label ?? "");

    const track = document.createElement("span");
    track.className = "ps-bar-track";
    const fill = document.createElement("span");
    fill.className = r.tone ? `ps-bar-fill tone-${r.tone}` : "ps-bar-fill";
    const pct = clamp((Number(r.ratio) || 0) * 100, 0, 100);
    fill.style.inlineSize = `${pct.toFixed(1)}%`;
    if (r.swatchRgb) {
      fill.style.backgroundColor = rgbCss(r.swatchRgb);
    }
    track.append(fill);

    const val = document.createElement("span");
    val.className = "ps-bar-val";
    val.textContent = String(r.displayValue ?? "");

    rowEl.append(lbl, track, val);
    frag.append(rowEl);
  }
  container.replaceChildren(frag);
}

export function renderPaletteSwatches(container, usageList, { onSelect = null, activeTokenId = null } = {}) {
  const frag = document.createDocumentFragment();
  for (const entry of usageList || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ps-swatch-btn";
    btn.setAttribute("aria-pressed", String(entry.tokenId === activeTokenId));
    btn.setAttribute(
      "aria-label",
      `Palette token #${entry.tokenId}: RGB(${entry.rgb.join(", ")}), ${entry.count} pixels (${entry.sharePct}%)`,
    );

    const chip = document.createElement("span");
    chip.className = "ps-swatch-color";
    chip.style.backgroundColor = rgbCss(entry.rgb);
    chip.setAttribute("aria-hidden", "true");

    const text = document.createElement("span");
    text.className = "ps-swatch-label";
    text.textContent = `#${entry.tokenId} · ${entry.count}px`;

    btn.append(chip, text);
    if (typeof onSelect === "function") {
      btn.addEventListener("click", () => onSelect(entry));
    }
    frag.append(btn);
  }
  container.replaceChildren(frag);
}

// ── File Upload, Preset Photo Loading, Drag/Drop, Paste & Tracked Downloads ─

export function loadPresetImage(src, fallbackSrc) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    let triedFallback = false;
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) reject(new Error(check.reason));
      else resolve(img);
    };
    img.onerror = () => {
      if (!triedFallback && fallbackSrc && fallbackSrc !== src) {
        triedFallback = true;
        img.src = fallbackSrc;
      } else {
        reject(new Error(`Could not load starter image (${src})`));
      }
    };
    img.src = src;
  });
}

export function loadUploadedImageFile(file) {
  return new Promise((resolve, reject) => {
    if (!file) {
      reject(new Error("No file selected."));
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      reject(new Error(`File "${file.name}" exceeds the 20 MB local upload limit.`));
      return;
    }
    if (file.type && !file.type.startsWith("image/")) {
      reject(new Error(`Unsupported file type "${file.type}" — choose a PNG, JPEG, or WebP image.`));
      return;
    }
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) {
        try {
          URL.revokeObjectURL(objectUrl);
        } catch {
          // Ignore.
        }
        reject(new Error(check.reason));
        return;
      }
      resolve({ img, objectUrl, name: file.name || "uploaded-image" });
    };
    img.onerror = () => {
      try {
        URL.revokeObjectURL(objectUrl);
      } catch {
        // Ignore.
      }
      reject(new Error(`"${file.name || "File"}" could not be decoded as a valid image.`));
    };
    img.src = objectUrl;
  });
}

export function prepareU2NetRgbaFromSource(source) {
  const srcW = source.naturalWidth || source.width || 1;
  const srcH = source.naturalHeight || source.height || 1;
  const bounded = computeBoundedDimensions(srcW, srcH, 1024);
  const layout = computeU2NetLayout(bounded.width, bounded.height, U2NETP_INPUT_SIZE);
  const canvas = document.createElement("canvas");
  canvas.width = U2NETP_INPUT_SIZE;
  canvas.height = U2NETP_INPUT_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(0 0 0)";
  ctx.fillRect(0, 0, U2NETP_INPUT_SIZE, U2NETP_INPUT_SIZE);
  ctx.drawImage(source, 0, 0, layout.drawW, layout.drawH);
  const rgba = ctx.getImageData(0, 0, U2NETP_INPUT_SIZE, U2NETP_INPUT_SIZE).data;
  return { rgba, layout, width: U2NETP_INPUT_SIZE, height: U2NETP_INPUT_SIZE };
}

export function wireDropZone({ dropZone, fileInput, onFiles, onReject, isLocked }) {
  if (!dropZone) return;
  let dragDepth = 0;

  dropZone.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      dragDepth += 1;
      dropZone.classList.add("is-dragover");
    }
  });
  dropZone.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  dropZone.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropZone.classList.remove("is-dragover");
  });
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropZone.classList.remove("is-dragover");
    if (isLocked?.()) {
      onReject?.("Wait for the current run to finish before dropping another image.", { locked: true });
      return;
    }
    const files = Array.from(e.dataTransfer?.files || []);
    if (!files.length) {
      onReject?.("No image file detected in drop.", { locked: false });
      return;
    }
    onFiles?.(files);
  });

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const files = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (!files.length) return;
      if (isLocked?.()) {
        onReject?.("Wait for the current run to finish before uploading another image.", { locked: true });
        return;
      }
      onFiles?.(files);
    });
  }
}

export function wirePasteImage({ onFiles, onReject, isLocked }) {
  globalThis.addEventListener("paste", (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imgItem = items.find((it) => it.kind === "file" && it.type.startsWith("image/"));
    if (!imgItem) return;
    e.preventDefault();
    if (isLocked?.()) {
      onReject?.("Wait for the current run to finish before pasting an image.", { locked: true });
      return;
    }
    const file = imgItem.getAsFile?.();
    if (file) onFiles?.([file]);
  });
}

export function canvasToBlob(canvas, type = "image/png") {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Canvas PNG encoding failed"));
    }, type);
  });
}

const pendingDownloadUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.has(url)) {
      pendingDownloadUrls.delete(url);
      try {
        URL.revokeObjectURL(url);
      } catch {
        // Ignore.
      }
    }
  }, 4000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore.
    }
  }
  pendingDownloadUrls.clear();
}
