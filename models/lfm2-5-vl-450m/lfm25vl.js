// Shared browser controller, procedural Canvas 2D scene renderers, token sparkline, and
// Kokoro-82M TTS worker bridge for LiquidAI LFM2.5-VL-450M (/models/lfm2-5-vl-450m/).

import {
  buildChatMessages,
  computeStreamingStats,
  PROCEDURAL_SCENES,
} from "./lfm25vl-core.mjs";

const WORKER_URL = new URL("./worker.js", import.meta.url);
const KOKORO_WORKER_URL = new URL("../kokoro-text-to-speech/worker.js", import.meta.url);

export class Lfm25VlEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtypeLabel = "embed:fp32 · vision:q8 · decoder:q4";
    this.sizeMB = 642.1;
    this.reason = null;
    this.doImageSplittingDefault = false;
    this.gpu = null;
    this.requestedBackend = null;
    this._loadingBackend = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._probeWaiters = [];
    this._active = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(WORKER_URL)
      : new Worker(WORKER_URL, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      try {
        worker.terminate();
      } catch { /* ignore */ }
      this.worker = null;
      this.ready = false;
      this.requestedBackend = null;
      this._loadingBackend = null;
      this._rejectAll(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "LFM2.5-VL-450M worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("LFM2.5-VL-450M worker sent an unreadable message"));
    });
    this.worker = worker;
    return worker;
  }

  _rejectAll(err) {
    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of loadWaiters) w.reject(err);

    const probeWaiters = this._probeWaiters;
    this._probeWaiters = [];
    for (const w of probeWaiters) w.reject(err);

    if (this._active) {
      const current = this._active;
      this._active = null;
      current.reject(err);
    }
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "probe-result": {
        this.gpu = msg.gpu || null;
        const waiters = this._probeWaiters;
        this._probeWaiters = [];
        for (const w of waiters) w.resolve(msg);
        break;
      }
      case "ready": {
        this.ready = true;
        this.device = msg.device || "wasm";
        this.dtypeLabel = msg.dtypeLabel || this.dtypeLabel;
        this.sizeMB = msg.sizeMB ?? this.sizeMB;
        this.reason = msg.reason || null;
        this.doImageSplittingDefault = Boolean(msg.doImageSplittingDefault);
        this.gpu = msg.gpu || this.gpu;
        this.requestedBackend = this._loadingBackend || this.requestedBackend || "auto";
        this._loadingBackend = null;
        const info = {
          device: this.device,
          dtypeLabel: this.dtypeLabel,
          sizeMB: this.sizeMB,
          reason: this.reason,
          doImageSplittingDefault: this.doImageSplittingDefault,
          gpu: this.gpu,
        };
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(info);
        break;
      }
      case "prompt":
        if (this._active && this._active.id === msg.id) {
          this._active.onPrompt?.(msg.template);
        }
        break;
      case "shape":
        if (this._active && this._active.id === msg.id) {
          this._active.onShape?.({
            promptTokens: msg.promptTokens,
            pixelShape: msg.pixelShape,
            spatialShapes: msg.spatialShapes,
            doImageSplitting: msg.doImageSplitting,
          });
        }
        break;
      case "token":
        if (this._active && this._active.id === msg.id) {
          this._active.onToken?.({
            chunk: msg.chunk,
            tokens: msg.tokens,
            t: msg.t,
            ttftMs: msg.ttftMs,
          });
        }
        break;
      case "done":
        if (this._active && this._active.id === msg.id) {
          const current = this._active;
          this._active = null;
          const stats = computeStreamingStats({
            tokenCount: msg.tokens,
            ttftMs: msg.ttftMs,
            totalMs: msg.ms,
            tokenTimestamps: msg.tokenTimestamps,
          });
          current.resolve({
            text: msg.text,
            ms: msg.ms,
            ttftMs: stats.ttftMs,
            tokens: stats.tokens,
            tokensPerSec: stats.tokensPerSec,
            decodeTokensPerSec: stats.decodeTokensPerSec,
            interTokenLatencies: stats.interTokenLatencies,
            medianItlMs: stats.medianItlMs,
            tokenTimestamps: msg.tokenTimestamps || [],
            promptTokens: msg.promptTokens,
            pixelShape: msg.pixelShape,
            cancelled: Boolean(msg.cancelled),
            device: msg.device || this.device,
            dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
          });
        }
        break;
      case "error": {
        const err = new Error(msg.message || "LFM2.5-VL-450M worker error");
        if (msg.id != null && this._active && this._active.id === msg.id) {
          const current = this._active;
          this._active = null;
          current.reject(err);
        } else {
          this._loadingBackend = null;
          this._rejectAll(err);
        }
        break;
      }
    }
  }

  probe() {
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._probeWaiters.push({ resolve, reject });
      worker.postMessage({ type: "probe" });
    });
  }

  load(onProgress, { backend = "auto" } = {}) {
    if (onProgress) this.onProgress = onProgress;
    const reqBackend = String(backend || "auto").toLowerCase();
    if (
      this.ready &&
      this.worker &&
      (this.requestedBackend === reqBackend || (reqBackend === "wasm" && this.device === "wasm"))
    ) {
      return Promise.resolve({
        device: this.device,
        dtypeLabel: this.dtypeLabel,
        sizeMB: this.sizeMB,
        reason: this.reason,
        doImageSplittingDefault: this.doImageSplittingDefault,
        gpu: this.gpu,
      });
    }
    const worker = this._ensureWorker();
    const shouldPost = this._loadWaiters.length === 0 || this._loadingBackend !== reqBackend;
    this._loadingBackend = reqBackend;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        worker.postMessage({ type: "load", backend: reqBackend });
      }
    });
  }

  generate({
    image,
    prompt,
    systemPrompt = "",
    history = [],
    messages = null,
    maxNewTokens = 128,
    temperature = 0,
    repetitionPenalty = 1.05,
    doImageSplitting = null,
    onToken,
    onPrompt,
    onShape,
  }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("LFM2.5-VL-450M is not initialised yet."));
    }
    if (this._active) {
      return Promise.reject(new Error("Another LFM2.5-VL-450M generation is already running."));
    }
    const chatMessages = Array.isArray(messages) && messages.length
      ? messages
      : buildChatMessages({ prompt, systemPrompt, history, includeImage: true });
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._active = { id, onToken, onPrompt, onShape, resolve, reject };
      this.worker.postMessage({
        type: "run",
        id,
        image,
        messages: chatMessages,
        maxNewTokens,
        temperature,
        repetitionPenalty,
        doImageSplitting,
      });
    });
  }

  cancel() {
    if (!this.worker || !this._active) return;
    try {
      this.worker.postMessage({ type: "cancel" });
    } catch { /* ignore */ }
  }

  /**
   * Immediately reject all in-flight promises and terminate the worker so UI controls
   * never deadlock if the visitor releases memory or clears cache mid-run.
   */
  dispose(reason = "LFM2.5-VL-450M engine disposed") {
    this.ready = false;
    this.requestedBackend = null;
    this._loadingBackend = null;
    this._rejectAll(new Error(reason));
    if (this.worker) {
      try {
        this.worker.postMessage({ type: "dispose" });
      } catch { /* worker already closed */ }
      try {
        this.worker.terminate();
      } catch { /* ignore */ }
      this.worker = null;
    }
  }
}

/**
 * Isolated Stage 2 bridge reusing models/kokoro-text-to-speech/worker.js (zero weight duplication)
 * with genuine dispose() that terminates the worker and rejects every pending Promise cleanly.
 */
export class KokoroTtsStage {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.voices = [];
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(KOKORO_WORKER_URL)
      : new Worker(KOKORO_WORKER_URL, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      try {
        worker.terminate();
      } catch { /* ignore */ }
      this.worker = null;
      this.ready = false;
      this._loading = false;
      this._rejectAll(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Kokoro TTS worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Kokoro TTS worker sent an unreadable message"));
    });
    this.worker = worker;
    return worker;
  }

  _rejectAll(err) {
    const loads = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of loads) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.voices = Array.isArray(msg.voices) ? msg.voices : [];
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve({ device: this.device, voices: this.voices });
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Kokoro TTS synthesis failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        p.reject(err);
      } else {
        this._loading = false;
        this._rejectAll(err);
      }
    }
  }

  load(onProgress, device) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, voices: this.voices });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load", device });
      }
    });
  }

  speak(text, voice = "af_heart", speed = 1.0) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Kokoro-82M TTS is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, text, voice, speed });
    });
  }

  dispose(reason = "Kokoro-82M TTS disposed") {
    this.ready = false;
    this._loading = false;
    this._rejectAll(new Error(reason));
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch { /* ignore */ }
      this.worker = null;
    }
  }
}

// ── Procedural Canvas 2D Scene Renderers (zero bundled raster files) ──────────────────────────

function drawRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function drawRoadSignScene(ctx, W, H, params) {
  const p = { ...PROCEDURAL_SCENES["road-sign"].defaults, ...params };
  // Crisp sky + road backdrop
  const sky = ctx.createLinearGradient(0, 0, 0, H * 0.72);
  sky.addColorStop(0, "#1d4e89");
  sky.addColorStop(1, "#79b4e2");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "#3a4048";
  ctx.fillRect(0, H * 0.78, W, H * 0.22);
  ctx.fillStyle = "#d9d9d9";
  ctx.fillRect(W * 0.19, H * 0.56, 16, H * 0.44);
  ctx.fillRect(W * 0.77, H * 0.56, 16, H * 0.44);

  // Main highway green sign
  const sx = 44;
  const sy = 44;
  const sw = W - 88;
  const sh = 248;
  ctx.fillStyle = "#006b3f";
  drawRoundedRect(ctx, sx, sy, sw, sh, 16);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 5;
  drawRoundedRect(ctx, sx + 8, sy + 8, sw - 16, sh - 16, 11);
  ctx.stroke();

  // Yellow exit tab top-right
  ctx.fillStyle = "#f4c430";
  drawRoundedRect(ctx, sx + sw - 168, sy - 26, 152, 42, 8);
  ctx.fill();
  ctx.strokeStyle = "#141414";
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.fillStyle = "#111111";
  ctx.font = "800 20px 'Avenir Next', 'Segoe UI', system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(String(p.exit || "EXIT 24B").slice(0, 14), sx + sw - 92, sy + 2);

  // Route badge
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 22px 'Avenir Next', 'Segoe UI', system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(String(p.route || "I-95 NORTH").slice(0, 20), sx + 28, sy + 52);

  // Destination text
  ctx.fillStyle = "#ffffff";
  ctx.font = "800 40px 'Avenir Next', 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(String(p.destination || "BOSTON HARBOR").slice(0, 20), sx + 28, sy + 126);

  // Distance line
  ctx.font = "700 30px 'Avenir Next', 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(String(p.distance || "14 MILES").slice(0, 18), sx + 28, sy + 184);

  // White right-arrow
  ctx.fillStyle = "#ffffff";
  ctx.font = "800 36px system-ui, sans-serif";
  ctx.fillText("↗", sx + 28, sy + 226);

  // Speed limit regulatory placard on lower-right
  const bx = sx + sw - 128;
  const by = sy + 112;
  ctx.fillStyle = "#ffffff";
  drawRoundedRect(ctx, bx, by, 102, 116, 8);
  ctx.fill();
  ctx.strokeStyle = "#111111";
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.fillStyle = "#111111";
  ctx.textAlign = "center";
  ctx.font = "700 13px 'Avenir Next', 'Segoe UI', system-ui, sans-serif";
  ctx.fillText("SPEED", bx + 51, by + 24);
  ctx.fillText("LIMIT", bx + 51, by + 40);
  ctx.font = "800 48px 'Avenir Next', 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(String(p.speedLimit || "55").slice(0, 3), bx + 51, by + 94);
  ctx.textAlign = "left";
}

function drawCafeReceiptScene(ctx, W, H, params) {
  const p = { ...PROCEDURAL_SCENES["cafe-receipt"].defaults, ...params };
  // Warm desk backdrop
  ctx.fillStyle = "#dfd7cb";
  ctx.fillRect(0, 0, W, H);

  const rx = 110;
  const ry = 22;
  const rw = W - 220;
  const rh = H - 44;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(rx, ry, rw, rh);
  ctx.strokeStyle = "#c8c2b8";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(rx, ry, rw, rh);

  ctx.fillStyle = "#161616";
  ctx.textAlign = "center";
  ctx.font = "800 24px ui-monospace, Menlo, monospace";
  ctx.fillText(String(p.shop || "HARBOR ROASTERS").slice(0, 22), rx + rw / 2, ry + 42);

  ctx.font = "500 14px ui-monospace, Menlo, monospace";
  ctx.fillStyle = "#444444";
  ctx.fillText(`DATE ${String(p.date || "2026-11-27").slice(0, 14)} · ORDER #048`, rx + rw / 2, ry + 68);

  ctx.strokeStyle = "#555555";
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(rx + 22, ry + 86);
  ctx.lineTo(rx + rw - 22, ry + 86);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#161616";
  ctx.font = "600 18px ui-monospace, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillText(String(p.item1 || "Oat Flat White").slice(0, 20), rx + 24, ry + 126);
  ctx.textAlign = "right";
  ctx.fillText(String(p.price1 || "$5.50").slice(0, 10), rx + rw - 24, ry + 126);

  ctx.textAlign = "left";
  ctx.fillText(String(p.item2 || "Almond Croissant").slice(0, 20), rx + 24, ry + 164);
  ctx.textAlign = "right";
  ctx.fillText(String(p.price2 || "$4.25").slice(0, 10), rx + rw - 24, ry + 164);

  ctx.strokeStyle = "#222222";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(rx + 22, ry + 194);
  ctx.lineTo(rx + rw - 22, ry + 194);
  ctx.stroke();

  ctx.font = "800 24px ui-monospace, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillText("TOTAL DUE", rx + 24, ry + 236);
  ctx.textAlign = "right";
  ctx.fillText(String(p.total || "$10.53").slice(0, 12), rx + rw - 24, ry + 236);

  // Decorative barcode
  ctx.fillStyle = "#1a1a1a";
  let bx = rx + 64;
  const widths = [3, 1, 4, 2, 1, 3, 2, 4, 1, 2, 3, 1, 4, 2, 3, 1, 2, 4, 1, 3, 2, 1, 4, 2];
  for (let i = 0; i < widths.length; i++) {
    if (i % 2 === 0) ctx.fillRect(bx, ry + 276, widths[i] * 2.4, 42);
    bx += widths[i] * 3.8;
  }
  ctx.textAlign = "center";
  ctx.font = "500 13px ui-monospace, Menlo, monospace";
  ctx.fillStyle = "#555555";
  ctx.fillText("THANK YOU · PAID LOCAL CARD", rx + rw / 2, ry + 338);
  ctx.textAlign = "left";
}

function drawBarChartScene(ctx, W, H, params) {
  const p = { ...PROCEDURAL_SCENES["bar-chart"].defaults, ...params };
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "#d4d0c8";
  ctx.lineWidth = 2;
  ctx.strokeRect(10, 10, W - 20, H - 20);

  ctx.fillStyle = "#161616";
  ctx.font = "700 24px Georgia, serif";
  ctx.fillText(String(p.title || "Edge AI Inference Speed (tok/s)").slice(0, 38), 36, 52);

  const items = [
    { label: String(p.label1 || "Q1"), val: Math.max(0, Number(p.val1) || 0), color: "#3f35e8" },
    { label: String(p.label2 || "Q2"), val: Math.max(0, Number(p.val2) || 0), color: "#0f766e" },
    { label: String(p.label3 || "Q3"), val: Math.max(0, Number(p.val3) || 0), color: "#b45309" },
    { label: String(p.label4 || "Q4"), val: Math.max(0, Number(p.val4) || 0), color: "#156c32" },
  ];
  const maxVal = Math.max(10, ...items.map((x) => x.val));
  const chartLeft = 64;
  const chartTop = 88;
  const chartW = W - 104;
  const chartH = 236;

  // Gridlines
  ctx.strokeStyle = "#e4e0d8";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#555555";
  ctx.font = "500 13px ui-monospace, Menlo, monospace";
  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const gy = chartTop + (chartH * i) / 4;
    const tick = Math.round(maxVal * (1 - i / 4));
    ctx.beginPath();
    ctx.moveTo(chartLeft, gy);
    ctx.lineTo(chartLeft + chartW, gy);
    ctx.stroke();
    ctx.fillText(String(tick), chartLeft - 10, gy + 4);
  }

  // Axes
  ctx.strokeStyle = "#222222";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(chartLeft, chartTop);
  ctx.lineTo(chartLeft, chartTop + chartH);
  ctx.lineTo(chartLeft + chartW, chartTop + chartH);
  ctx.stroke();

  const slotW = chartW / items.length;
  const barW = Math.min(78, slotW * 0.56);
  ctx.textAlign = "center";
  items.forEach((item, idx) => {
    const bh = Math.max(4, (item.val / maxVal) * (chartH - 18));
    const bx = chartLeft + idx * slotW + (slotW - barW) / 2;
    const by = chartTop + chartH - bh;
    ctx.fillStyle = item.color;
    drawRoundedRect(ctx, bx, by, barW, bh, 6);
    ctx.fill();

    ctx.fillStyle = "#161616";
    ctx.font = "700 18px ui-monospace, Menlo, monospace";
    ctx.fillText(String(item.val), bx + barW / 2, by - 8);

    ctx.font = "700 17px 'Avenir Next', 'Segoe UI', system-ui, sans-serif";
    ctx.fillText(item.label.slice(0, 8), bx + barW / 2, chartTop + chartH + 28);
  });
  ctx.textAlign = "left";
}

function drawUiAlertScene(ctx, W, H, params) {
  const p = { ...PROCEDURAL_SCENES["ui-alert"].defaults, ...params };
  ctx.fillStyle = "#f4f1ea";
  ctx.fillRect(0, 0, W, H);

  const cx = 48;
  const cy = 44;
  const cw = W - 96;
  const ch = H - 88;
  ctx.fillStyle = "#ffffff";
  drawRoundedRect(ctx, cx, cy, cw, ch, 18);
  ctx.fill();
  ctx.strokeStyle = "#d5cfc4";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Status badge
  ctx.fillStyle = "#e6f5ec";
  drawRoundedRect(ctx, cx + 28, cy + 28, 152, 36, 18);
  ctx.fill();
  ctx.strokeStyle = "#156c32";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = "#156c32";
  ctx.font = "700 16px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText(String(p.badge || "VERIFIED").slice(0, 14), cx + 104, cy + 52);

  // Heading
  ctx.textAlign = "left";
  ctx.fillStyle = "#191816";
  ctx.font = "700 28px Georgia, serif";
  ctx.fillText(String(p.title || "Local Cache Verification").slice(0, 28), cx + 28, cy + 114);

  // Metric card
  ctx.fillStyle = "#f8f6f1";
  drawRoundedRect(ctx, cx + 28, cy + 138, cw - 56, 86, 12);
  ctx.fill();
  ctx.strokeStyle = "#e2ddd3";
  ctx.stroke();
  ctx.fillStyle = "#57534e";
  ctx.font = "600 15px ui-monospace, Menlo, monospace";
  ctx.fillText(String(p.metricLabel || "Cached Weights").slice(0, 24), cx + 48, cy + 168);
  ctx.fillStyle = "#191816";
  ctx.font = "800 32px ui-monospace, Menlo, monospace";
  ctx.fillText(String(p.metricValue || "642.1 MB").slice(0, 18), cx + 48, cy + 208);

  // Primary button
  ctx.fillStyle = "#3f35e8";
  drawRoundedRect(ctx, cx + 28, cy + 244, 200, 48, 10);
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.textAlign = "center";
  ctx.font = "700 18px 'Avenir Next', 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(String(p.buttonText || "Run Offline").slice(0, 18), cx + 128, cy + 274);
  ctx.textAlign = "left";
}

export function renderProceduralScene(canvas, sceneId = "road-sign", params = {}, W = 600, H = 400) {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  if (sceneId === "cafe-receipt") {
    drawCafeReceiptScene(ctx, W, H, params);
  } else if (sceneId === "bar-chart") {
    drawBarChartScene(ctx, W, H, params);
  } else if (sceneId === "ui-alert") {
    drawUiAlertScene(ctx, W, H, params);
  } else {
    drawRoadSignScene(ctx, W, H, params);
  }
  return PROCEDURAL_SCENES[sceneId] || PROCEDURAL_SCENES["road-sign"];
}

/**
 * Render an image URL or File/Blob onto a Canvas 2D element, downscaling to maxSide while
 * preserving aspect ratio.
 */
export async function drawImageSourceToCanvas(canvas, source, maxSide = 768) {
  if (source instanceof Blob) {
    const bitmap = await createImageBitmap(source);
    try {
      const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
      const W = Math.max(1, Math.round(bitmap.width * scale));
      const H = Math.max(1, Math.round(bitmap.height * scale));
      canvas.width = W;
      canvas.height = H;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, W, H);
      ctx.drawImage(bitmap, 0, 0, W, H);
      return { width: W, height: H };
    } finally {
      bitmap.close?.();
    }
  }

  const img = new Image();
  img.decoding = "async";
  img.crossOrigin = "anonymous";
  await new Promise((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error(`Failed to load image: ${source}`));
    img.src = source;
  });
  const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
  const W = Math.max(1, Math.round((img.naturalWidth || 512) * scale));
  const H = Math.max(1, Math.round((img.naturalHeight || 384) * scale));
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(img, 0, 0, W, H);
  return { width: W, height: H };
}

/**
 * Draw a theme-aware inter-token arrival latency sparkline reading live design-system CSS tokens.
 */
export function drawTokenSparkline(canvas, tokenTimestamps = []) {
  if (!canvas) return;
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue("--bg-raised").trim() || "Canvas";
  const border = cs.getPropertyValue("--border").trim() || "GrayText";
  const accent = cs.getPropertyValue("--accent").trim() || "LinkText";
  const muted = cs.getPropertyValue("--muted").trim() || "GrayText";

  const dpr = Math.min(2, self.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 480;
  const cssH = canvas.clientHeight || 84;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, cssH - 18);
  ctx.lineTo(cssW, cssH - 18);
  ctx.stroke();

  const deltas = [];
  for (let i = 1; i < tokenTimestamps.length; i++) {
    deltas.push(Math.max(1, tokenTimestamps[i] - tokenTimestamps[i - 1]));
  }
  if (!deltas.length) {
    ctx.fillStyle = muted;
    ctx.font = "500 12px ui-monospace, Menlo, monospace";
    ctx.fillText("Token inter-arrival latency (ms) streams live during generation", 10, cssH / 2 + 4);
    return;
  }

  const maxDelta = Math.max(50, ...deltas);
  const padX = 8;
  const padTop = 10;
  const plotW = cssW - padX * 2;
  const plotH = cssH - padTop - 22;
  const barW = Math.max(2, plotW / Math.max(deltas.length, 1));

  ctx.fillStyle = accent;
  for (let i = 0; i < deltas.length; i++) {
    const h = Math.max(2, (deltas[i] / maxDelta) * plotH);
    const x = padX + i * barW;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(x, padTop + plotH - h, Math.max(1.5, barW - 1), h);
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = muted;
  ctx.font = "500 11px ui-monospace, Menlo, monospace";
  ctx.fillText(`tok 1..${tokenTimestamps.length} · peak ${Math.round(maxDelta)} ms/tok`, padX, cssH - 5);
}

/**
 * Draw a theme-aware mono PCM audio waveform onto Canvas 2D (used on Multi-model Kokoro stage).
 */
export function drawAudioWaveform(canvas, pcm, progress = 0) {
  if (!canvas) return;
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue("--bg-raised").trim() || "Canvas";
  const border = cs.getPropertyValue("--border").trim() || "GrayText";
  const accent = cs.getPropertyValue("--accent").trim() || "LinkText";
  const muted = cs.getPropertyValue("--muted").trim() || "GrayText";

  const dpr = Math.min(2, self.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 560;
  const cssH = canvas.clientHeight || 86;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, cssH / 2);
  ctx.lineTo(cssW, cssH / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;
  const bars = Math.min(180, Math.max(28, Math.floor(cssW / 3.5)));
  const step = pcm.length / bars;
  const peaks = new Float32Array(bars);
  let maxPeak = 0;
  for (let b = 0; b < bars; b++) {
    const i0 = Math.floor(b * step);
    const i1 = Math.min(pcm.length, Math.max(i0 + 1, Math.floor((b + 1) * step)));
    let p = 0;
    for (let i = i0; i < i1; i++) {
      const a = Math.abs(pcm[i]);
      if (a > p) p = a;
    }
    peaks[b] = p;
    if (p > maxPeak) maxPeak = p;
  }
  const norm = maxPeak > 1e-4 ? 1 / maxPeak : 1;
  const barW = cssW / bars;
  const cut = Math.floor(bars * Math.max(0, Math.min(1, progress)));
  for (let b = 0; b < bars; b++) {
    const bh = Math.max(2, peaks[b] * norm * (cssH - 14));
    ctx.fillStyle = b <= cut && progress > 0 ? accent : (progress > 0 ? muted : accent);
    ctx.globalAlpha = b <= cut && progress > 0 ? 0.95 : (progress > 0 ? 0.45 : 0.85);
    ctx.fillRect(b * barW + 0.75, (cssH - bh) / 2, Math.max(1.5, barW - 1.5), bh);
  }
  ctx.globalAlpha = 1;
}
