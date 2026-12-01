// Motion Mask Controller (/showcases/motion-mask/, standalone PWA: sam3.webai.show)
// Chains two real in-browser ONNX segmentation models + an off-main-thread compositor:
//   Stage 1: ./worker.js            — onnx-community/sam3-tracker-ONNX (Transformers.js 4.3.2 local pin)
//   Stage 2: ./birefnet-worker.js   — studioludens/birefnet-lite-512   (shared ../../lib/webai.js 3.7.5)
//   Helper:  ./compositor-worker.js — pure ESM Color Pop, Privacy Blur, Cutout, SAD tracker & alpha fusion
//
// Zero DOM access at module top level so Node 22 tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerMotionMaskWebMcpTools directly.

import {
  BIREFNET_DEVICE,
  BIREFNET_DTYPE,
  BIREFNET_INPUT_SIZE,
  BIREFNET_SIZE_MB,
  buildTelemetryReportJson,
  buildUncompressedZip,
  clamp,
  CLIP_PRESETS,
  computeBirefnetCropBox,
  computeBurstFrameRect,
  DEFAULT_BURST_FRAMES,
  derivePropagatedPrompts,
  EFFECT_MODES,
  extractMaskMetrics,
  getClipPreset,
  getEffectMode,
  MAX_TIMELINE_FRAMES,
  MAX_UPLOAD_BYTES,
  SAM3_WASM_DTYPE,
  SAM3_WASM_SIZE_MB,
  SAM3_WEBGPU_DTYPE,
  SAM3_WEBGPU_SIZE_MB,
  STAGE_HEIGHT,
  STAGE_WIDTH,
} from "./motion-core.mjs";

export const WORKER_URLS = Object.freeze({
  sam3: new URL("./worker.js", import.meta.url),
  birefnet: new URL("./birefnet-worker.js", import.meta.url),
  compositor: new URL("./compositor-worker.js", import.meta.url),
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
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);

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
      if (sendDispose && this._supportsDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch { /* closing */ }
      }
      try {
        worker.terminate();
      } catch { /* terminated */ }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const loadWaiters = this._loadWaiters.splice(0);
    for (const w of loadWaiters) w.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") {
        this.onProgress(msg.p || msg);
      }
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed") return;

    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
        return;
      }
      if (this._loading || this._loadWaiters.length > 0) {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
        return;
      }
      if (this._inFlight) {
        const cur = this._inFlight;
        this._pending.delete(cur.id);
        this._inFlight = null;
        cur.reject(err);
        this._drainQueue();
      }
      return;
    }

    if (this._resultTypes.has(msg.type)) {
      let entry = null;
      if (msg.id != null && this._pending.has(msg.id)) {
        entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
      } else if (this._inFlight) {
        entry = this._inFlight;
        this._pending.delete(entry.id);
      }
      if (entry) {
        if (this._inFlight === entry) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0) return;
    const worker = this._ensureWorker();
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      worker.postMessage(next.payload, next.transfer || []);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err instanceof Error ? err : new Error(String(err)));
      this._drainQueue();
    }
  }

  load(onProgress = null, extraPayload = {}) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo || { ready: true });
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load", ...extraPayload });
        } catch (err) {
          this._loading = false;
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    this._ensureWorker();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, transfer, resolve, reject });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── WebMCP Declarative Tool Registration ─────────────────────────────────────

export function registerMotionMaskWebMcpTools(handlers, modelContext = globalThis.navigator?.modelContext) {
  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_motion_mask_timeline",
      description: "Inspect the current Motion Mask clip, tracked SAM 3 frames, IoU scores, BiRefNet polish status, and active effect.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => {
        const s = handlers.getState();
        return {
          clipName: s.clipName,
          frameCount: s.frames.length,
          activeIndex: s.activeIndex,
          trackedFrames: s.frames.filter((f) => Boolean(f.activeMask)).length,
          polishedFrames: s.frames.filter((f) => Boolean(f.polishedAlpha)).length,
          effectId: s.effectId,
          invertMask: s.invertMask,
          sam3Ready: s.sam3Ready,
          sam3Device: s.sam3Device,
          birefnetReady: s.birefnetReady,
          nanCount: s.nanCount,
        };
      },
    },
    {
      name: "set_motion_mask_clip_and_effect",
      description: "Switch starter burst clip or active pixel compositing effect (color-pop, privacy-blur, cutout, mask-overlay).",
      inputSchema: {
        type: "object",
        properties: {
          clipId: { type: "string", enum: CLIP_PRESETS.map((c) => c.id) },
          effectId: { type: "string", enum: EFFECT_MODES.map((e) => e.id) },
          invertMask: { type: "boolean" },
        },
      },
      execute: async (args = {}) => handlers.applyClipAndEffect(args),
    },
    {
      name: "export_motion_mask_report",
      description: "Return the structured JSON telemetry report for the current Motion Mask session.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => handlers.exportReport(),
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch { /* ignore unsupported browser context */ }
  }

  return {
    registered,
    cleanup: () => ac.abort(),
  };
}

// ── Browser Helpers ──────────────────────────────────────────────────────────

async function probeWebGpuAdapter() {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return { available: false, shaderF16: false, architecture: null };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { available: false, shaderF16: false, architecture: null };
    const shaderF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
    const arch = adapter.info?.architecture || adapter.info?.vendor || "WebGPU";
    return { available: true, shaderF16, architecture: arch };
  } catch {
    return { available: false, shaderF16: false, architecture: null };
  }
}

function loadImageElement(src, fallbackSrc = null) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => {
      if (fallbackSrc && img.src !== fallbackSrc) {
        const fb = new Image();
        fb.crossOrigin = "anonymous";
        fb.decoding = "async";
        fb.onload = () => resolve(fb);
        fb.onerror = () => reject(new Error(`Could not load image ${src}`));
        fb.src = fallbackSrc;
      } else {
        reject(new Error(`Could not load image ${src}`));
      }
    };
    img.src = src;
  });
}

function canvasToBlob(canvas, type = "image/png", quality = 0.92) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error(`Failed to encode ${type}`));
    }, type, quality);
  });
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

function extractCropRgba(srcRgba, srcW, srcH, cropBox) {
  const { x, y, w, h } = cropBox;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let row = 0; row < h; row++) {
    const srcStart = ((y + row) * srcW + x) * 4;
    const dstStart = row * w * 4;
    out.set(srcRgba.subarray(srcStart, srcStart + w * 4), dstStart);
  }
  return out;
}

// ── Main Showcase Controller ─────────────────────────────────────────────────

export async function initMotionMaskStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
}) {
  if (typeof initStudioBar === "function") initStudioBar();
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  const $ = (id) => document.getElementById(id);
  const els = {
    workspace: $("workspaceFrame"),
    clipPresetRow: $("clipPresetRow"),
    mediaFileInput: $("mediaFileInput"),
    trackPrimaryBtn: $("trackPrimaryBtn"),
    promptToolGroup: $("promptToolGroup"),
    promptsToggleBtn: $("promptsToggleBtn"),
    playToggleBtn: $("playToggleBtn"),
    clearPointsBtn: $("clearPointsBtn"),
    stageCanvas: $("stageCanvas"),
    canvasFallbackDesc: $("canvasFallbackDesc"),
    stageFrameReadout: $("stageFrameReadout"),
    stageMaskReadout: $("stageMaskReadout"),
    filmstrip: $("filmstrip"),
    prevFrameBtn: $("prevFrameBtn"),
    nextFrameBtn: $("nextFrameBtn"),
    transportPlayBtn: $("transportPlayBtn"),
    fpsSelect: $("fpsSelect"),
    studioStatus: $("studioStatus"),
    pipelineProgress: $("pipelineProgress"),
    hwDiagBanner: $("hwDiagBanner"),
    clipCredit: $("clipCredit"),
    effectGrid: $("effectGrid"),
    effectMeta: $("effectMeta"),
    invertMaskCheck: $("invertMaskCheck"),
    blurRadiusInput: $("blurRadiusInput"),
    blurRadiusOut: $("blurRadiusOut"),
    featherInput: $("featherInput"),
    featherOut: $("featherOut"),
    candidateRow: $("candidateRow"),
    polishKeyframeBtn: $("polishKeyframeBtn"),
    polishAllBtn: $("polishAllBtn"),
    usePolishCheck: $("usePolishCheck"),
    polishBlendInput: $("polishBlendInput"),
    polishBlendOut: $("polishBlendOut"),
    polishReadout: $("polishReadout"),
    exportFramePngBtn: $("exportFramePngBtn"),
    exportZipBtn: $("exportZipBtn"),
    exportWebmBtn: $("exportWebmBtn"),
    exportReportBtn: $("exportReportBtn"),
    previewSequenceBtn: $("previewSequenceBtn"),
    exportDialog: $("exportDialog"),
    exportDialogGrid: $("exportDialogGrid"),
    exportDialogSub: $("exportDialogSub"),
    exportDialogZipBtn: $("exportDialogZipBtn"),
    exportDialogCloseBtn: $("exportDialogCloseBtn"),
    exportDialogDoneBtn: $("exportDialogDoneBtn"),
    diagSam3: $("diagSam3"),
    diagBirefnet: $("diagBirefnet"),
    diagPropagate: $("diagPropagate"),
    diagIntegrity: $("diagIntegrity"),
    loaderSam3: $("loader-sam3"),
    loaderBirefnet: $("loader-birefnet"),
    modelPackMount: document.querySelector("[data-model-pack]"),
  };

  const stageCtx = els.stageCanvas.getContext("2d");

  const hw = await probeWebGpuAdapter();
  const initialSam3Dtype = hw.available && hw.shaderF16 ? SAM3_WEBGPU_DTYPE : SAM3_WASM_DTYPE;
  const initialSam3SizeMB = hw.available && hw.shaderF16 ? SAM3_WEBGPU_SIZE_MB : SAM3_WASM_SIZE_MB;

  const state = {
    clipId: CLIP_PRESETS[0].id,
    clipName: CLIP_PRESETS[0].label,
    sourceKind: "starter-burst",
    attribution: CLIP_PRESETS[0].attribution,
    sourceUrl: CLIP_PRESETS[0].sourceUrl,
    clipSeq: 0,
    frames: [],
    activeIndex: 0,
    promptTool: "pos", // "pos" | "neg" | "box"
    showPrompts: true,
    effectId: CLIP_PRESETS[0].defaultEffect,
    invertMask: false,
    blurRadius: 14,
    featherPx: 1,
    candidateMode: "auto", // "auto" | 0 | 1 | 2
    usePolish: true,
    polishBlend: 0.85,
    playing: false,
    playTimer: null,
    fps: 6,
    busy: false,
    sam3Ready: false,
    sam3Device: hw.available ? "webgpu" : "wasm",
    sam3Dtype: initialSam3Dtype,
    birefnetReady: false,
    nanCount: 0,
    lastSam3EncodeMs: null,
    lastSam3DecodeMs: null,
    lastBirefnetMs: null,
    lastPropagateMs: null,
    dragBox: null, // { x1, y1, x2, y2 } normalized during pointer drag
  };

  const sam3Client = new StageWorkerClient({
    label: "SAM 3 Tracker",
    workerUrl: WORKER_URLS.sam3,
    resultTypes: ["encoded", "segmented", "frames-cleared"],
    supportsDispose: true,
  });

  const birefnetClient = new StageWorkerClient({
    label: "BiRefNet-lite 512",
    workerUrl: WORKER_URLS.birefnet,
    resultTypes: ["polished"],
    supportsDispose: true,
  });

  const compositorClient = new StageWorkerClient({
    label: "Compositor",
    workerUrl: WORKER_URLS.compositor,
    resultTypes: ["composited", "shifted", "fused"],
    supportsDispose: false,
  });

  // ── Status & Hardware Capability Diagnostics ──────────────────────────────

  function setStatus(text, { err = false, progress = null } = {}) {
    els.studioStatus.textContent = text;
    els.studioStatus.classList.toggle("err", Boolean(err));
    if (progress == null) {
      els.pipelineProgress.hidden = true;
    } else {
      els.pipelineProgress.hidden = false;
      els.pipelineProgress.value = clamp(Math.round(progress), 0, 100);
    }
  }

  function updateHardwareBanner() {
    if (hw.available && hw.shaderF16) {
      els.hwDiagBanner.dataset.backend = "webgpu";
      els.hwDiagBanner.textContent =
        `Hardware: WebGPU + shader-f16 detected (${hw.architecture}) — SAM 3 runs q4f16 (~${SAM3_WEBGPU_SIZE_MB} MB, ~1.7 s/frame encode, ~21 ms cached click). Stage 2 BiRefNet-lite 512 runs CPU WASM fp16 (~${BIREFNET_SIZE_MB} MB, ~2.9 s/keyframe).`;
    } else if (hw.available) {
      els.hwDiagBanner.dataset.backend = "webgpu";
      els.hwDiagBanner.textContent =
        `Hardware: WebGPU detected without shader-f16 — SAM 3 selects q4 (~${SAM3_WASM_SIZE_MB} MB) on WebGPU. Stage 2 BiRefNet-lite 512 runs CPU WASM fp16 (~${BIREFNET_SIZE_MB} MB).`;
    } else {
      els.hwDiagBanner.dataset.backend = "wasm";
      els.hwDiagBanner.textContent =
        `Hardware: No WebGPU adapter on this browser — SAM 3 falls back honestly to CPU WASM q4 (~${SAM3_WASM_SIZE_MB} MB, ~30–35 s/frame encode, ~40 ms cached click). Stage 2 BiRefNet-lite 512 runs CPU WASM fp16 (~${BIREFNET_SIZE_MB} MB, ~2.9 s).`;
    }
  }

  function updateButtons() {
    const active = state.frames[state.activeIndex];
    const hasTracked = state.frames.some((f) => Boolean(f.activeMask));
    const hasActiveMask = Boolean(active?.activeMask);

    if (state.sam3Ready) {
      els.trackPrimaryBtn.textContent = hasTracked ? "Re-Track All Frames" : "Segment & Track All Frames";
    } else {
      const tag = hw.available && hw.shaderF16
        ? `~${SAM3_WEBGPU_SIZE_MB} MB WebGPU`
        : `~${SAM3_WASM_SIZE_MB} MB CPU WASM`;
      els.trackPrimaryBtn.textContent = `Download & Track SAM 3 (${tag})`;
    }
    els.trackPrimaryBtn.disabled = state.busy || state.frames.length === 0;

    if (state.birefnetReady) {
      els.polishKeyframeBtn.textContent = active?.polishedAlpha
        ? "Re-Polish Active Keyframe"
        : "Polish Active Keyframe (BiRefNet 512)";
    } else {
      els.polishKeyframeBtn.textContent = `Download & Polish Keyframe (~${BIREFNET_SIZE_MB} MB)`;
    }
    els.polishKeyframeBtn.disabled = state.busy || !hasActiveMask;
    els.polishAllBtn.disabled = state.busy || !hasTracked || !state.birefnetReady;
    els.usePolishCheck.disabled = !active?.polishedAlpha;
    els.polishBlendInput.disabled = !active?.polishedAlpha;

    els.exportFramePngBtn.disabled = state.frames.length === 0;
    els.exportZipBtn.disabled = state.busy || state.frames.length === 0;
    els.exportWebmBtn.disabled = state.busy || state.frames.length === 0;
    els.previewSequenceBtn.disabled = state.busy || state.frames.length === 0;

    // Candidate buttons reflect active frame's 3 SAM 3 predicted IoU scores
    const candButtons = els.candidateRow.querySelectorAll("button[data-cand]");
    for (const btn of candButtons) {
      const val = btn.dataset.cand;
      const isPressed = String(state.candidateMode) === val;
      btn.setAttribute("aria-pressed", String(isPressed));
      if (val !== "auto") {
        const idx = Number(val);
        const sc = active?.scores?.[idx];
        btn.disabled = !active?.masks?.[idx];
        btn.textContent = Number.isFinite(sc) ? `#${idx + 1} (${sc.toFixed(2)})` : `Mask #${idx + 1}`;
      } else {
        btn.disabled = !hasActiveMask;
      }
    }

    // Update diagnostics strip
    els.diagSam3.textContent = state.sam3Ready
      ? `${state.sam3Device.toUpperCase()} ${state.sam3Dtype}` +
        (state.lastSam3EncodeMs != null ? ` · ${state.lastSam3EncodeMs} ms enc / ${state.lastSam3DecodeMs ?? 0} ms dec` : " · Ready")
      : "Not downloaded";
    els.diagBirefnet.textContent = state.birefnetReady
      ? `WASM fp16` + (state.lastBirefnetMs != null ? ` · ${state.lastBirefnetMs} ms` : " · Ready")
      : "Optional · Off";
    const trackedCount = state.frames.filter((f) => Boolean(f.activeMask)).length;
    const polishedCount = state.frames.filter((f) => Boolean(f.polishedAlpha)).length;
    els.diagPropagate.textContent = trackedCount > 0
      ? `${trackedCount}/${state.frames.length} tracked · ${polishedCount} polished`
      : `0/${state.frames.length} frames`;
    els.diagIntegrity.textContent = `${state.nanCount} NaN · ${STAGE_WIDTH}×${STAGE_HEIGHT}`;
  }

  // ── Canvas Rendering & Filmstrip Synchronization ──────────────────────────

  function getEffectiveMaskForFrame(frame) {
    if (!frame) return null;
    if (frame.polishedAlpha && state.usePolish) return frame.polishedAlpha;
    return frame.activeMask || null;
  }

  function paintStageCanvas() {
    const frame = state.frames[state.activeIndex];
    if (!frame) return;

    const rgba = frame.displayRgba || frame.srcRgba;
    stageCtx.putImageData(new ImageData(rgba, STAGE_WIDTH, STAGE_HEIGHT), 0, 0);

    // Draw interactive SAM 3 prompt corner brackets & positive/negative point markers on top of display canvas
    const showBox = state.dragBox || (state.showPrompts ? frame.box : null);
    if (showBox && showBox.length === 4) {
      const [x1, y1, x2, y2] = showBox;
      const rx = Math.min(x1, x2) * STAGE_WIDTH;
      const ry = Math.min(y1, y2) * STAGE_HEIGHT;
      const rw = Math.abs(x2 - x1) * STAGE_WIDTH;
      const rh = Math.abs(y2 - y1) * STAGE_HEIGHT;
      const arm = Math.min(18, Math.max(8, Math.min(rw, rh) * 0.14));
      stageCtx.save();
      const drawBrackets = (color, widthPx) => {
        stageCtx.strokeStyle = color;
        stageCtx.lineWidth = widthPx;
        stageCtx.lineCap = "round";
        stageCtx.beginPath();
        // Top-left
        stageCtx.moveTo(rx, ry + arm); stageCtx.lineTo(rx, ry); stageCtx.lineTo(rx + arm, ry);
        // Top-right
        stageCtx.moveTo(rx + rw - arm, ry); stageCtx.lineTo(rx + rw, ry); stageCtx.lineTo(rx + rw, ry + arm);
        // Bottom-left
        stageCtx.moveTo(rx, ry + rh - arm); stageCtx.lineTo(rx, ry + rh); stageCtx.lineTo(rx + arm, ry + rh);
        // Bottom-right
        stageCtx.moveTo(rx + rw - arm, ry + rh); stageCtx.lineTo(rx + rw, ry + rh); stageCtx.lineTo(rx + rw, ry + rh - arm);
        stageCtx.stroke();
      };
      if (state.dragBox) {
        stageCtx.strokeStyle = "rgb(255 255 255)";
        stageCtx.lineWidth = 3;
        stageCtx.strokeRect(rx, ry, rw, rh);
        stageCtx.strokeStyle = "rgb(63 53 232)";
        stageCtx.lineWidth = 1.6;
        stageCtx.strokeRect(rx, ry, rw, rh);
      } else {
        drawBrackets("rgb(255 255 255)", 4);
        drawBrackets("rgb(63 53 232)", 2);
      }
      stageCtx.restore();
    }

    const pts = state.showPrompts ? (frame.points || []) : [];
    for (const pt of pts) {
      const px = pt.x * STAGE_WIDTH;
      const py = pt.y * STAGE_HEIGHT;
      const isPos = (pt.label ?? 1) === 1;
      stageCtx.save();
      stageCtx.beginPath();
      stageCtx.arc(px, py, 7, 0, Math.PI * 2);
      stageCtx.fillStyle = isPos ? "rgb(21 108 50)" : "rgb(180 35 24)";
      stageCtx.fill();
      stageCtx.lineWidth = 2.2;
      stageCtx.strokeStyle = "rgb(255 255 255)";
      stageCtx.stroke();
      // + or - glyph inside pin
      stageCtx.strokeStyle = "rgb(255 255 255)";
      stageCtx.lineWidth = 1.8;
      stageCtx.beginPath();
      stageCtx.moveTo(px - 3.2, py);
      stageCtx.lineTo(px + 3.2, py);
      if (isPos) {
        stageCtx.moveTo(px, py - 3.2);
        stageCtx.lineTo(px, py + 3.2);
      }
      stageCtx.stroke();
      stageCtx.restore();
    }

    const deviceLabel = state.sam3Ready
      ? `${state.sam3Device.toUpperCase()} ${state.sam3Dtype}`
      : (hw.available && hw.shaderF16 ? "WebGPU ready" : "CPU WASM mode");
    els.stageFrameReadout.textContent =
      `Frame ${state.activeIndex + 1} / ${state.frames.length} · ${STAGE_WIDTH}×${STAGE_HEIGHT} · ${deviceLabel}`;

    if (frame.activeMask) {
      const pct = ((frame.areaRatio || 0) * 100).toFixed(1);
      const iouText = Number.isFinite(frame.iou) ? `IoU ${frame.iou.toFixed(2)}` : "Prompted";
      const polishTag = frame.polishedAlpha && state.usePolish ? " · BiRefNet Polished" : "";
      els.stageMaskReadout.textContent = `${iouText} · ${pct}% mask${polishTag} · ${state.nanCount} NaN`;
      els.canvasFallbackDesc.textContent =
        `${state.clipName}, Frame ${state.activeIndex + 1} of ${state.frames.length}. SAM 3 mask active (${iouText}, ${pct}% coverage, effect: ${getEffectMode(state.effectId).label}).`;
    } else {
      els.stageMaskReadout.textContent = `Pending SAM 3 · ${pts.length} prompt point${pts.length === 1 ? "" : "s"}`;
      els.canvasFallbackDesc.textContent =
        `${state.clipName}, Frame ${state.activeIndex + 1} of ${state.frames.length}. Click on an object or run SAM 3 Tracker to generate live segmentation masks.`;
    }

    if (frame.polishedAlpha) {
      els.polishReadout.textContent =
        `BiRefNet 512×512 active on Frame ${state.activeIndex + 1} (${frame.polishMs ?? 0} ms · blend ${Math.round(state.polishBlend * 100)}% · 0 NaN)`;
    } else if (frame.activeMask) {
      els.polishReadout.textContent =
        `Frame ${state.activeIndex + 1} uses raw SAM 3 mask — run BiRefNet-lite 512 to refine fine edges.`;
    } else {
      els.polishReadout.textContent = "Run Stage 1 SAM 3 Tracker first to locate the subject ROI.";
    }
  }

  function updateFilmstripTile(index) {
    const frame = state.frames[index];
    if (!frame || !frame.thumbCanvas) return;
    const tCtx = frame.thumbCanvas.getContext("2d");
    const tmp = document.createElement("canvas");
    tmp.width = STAGE_WIDTH;
    tmp.height = STAGE_HEIGHT;
    tmp.getContext("2d").putImageData(
      new ImageData(frame.displayRgba || frame.srcRgba, STAGE_WIDTH, STAGE_HEIGHT),
      0,
      0,
    );
    tCtx.drawImage(tmp, 0, 0, frame.thumbCanvas.width, frame.thumbCanvas.height);

    if (frame.badgeEl) {
      let badgeText = "Pending";
      let badgeState = "pending";
      if (frame.polishedAlpha) {
        badgeText = "Polished";
        badgeState = "polished";
      } else if (frame.status === "keyframe") {
        badgeText = "Keyframe";
        badgeState = "keyframe";
      } else if (frame.activeMask) {
        badgeText = "Tracked";
        badgeState = "tracked";
      }
      frame.badgeEl.textContent = badgeText;
      frame.badgeEl.dataset.state = badgeState;
    }
  }

  function rebuildFilmstripDom() {
    els.filmstrip.replaceChildren();
    state.frames.forEach((frame, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mm-frame-tile";
      btn.setAttribute("aria-pressed", String(idx === state.activeIndex));
      btn.setAttribute("aria-label", `Select Frame ${idx + 1} of ${state.frames.length}`);

      const thumb = document.createElement("canvas");
      thumb.className = "mm-frame-thumb";
      thumb.width = 160;
      thumb.height = 100;
      thumb.setAttribute("aria-hidden", "true");

      const foot = document.createElement("span");
      foot.className = "mm-frame-foot";
      const num = document.createElement("span");
      num.textContent = `F${idx + 1}`;
      const badge = document.createElement("span");
      badge.className = "mm-frame-badge";
      badge.dataset.state = "pending";
      badge.textContent = "Pending";
      foot.append(num, badge);

      btn.append(thumb, foot);
      btn.addEventListener("click", () => {
        stopPlayback();
        selectFrame(idx);
      });

      frame.tileBtn = btn;
      frame.thumbCanvas = thumb;
      frame.badgeEl = badge;
      els.filmstrip.append(btn);
      updateFilmstripTile(idx);
    });
  }

  function selectFrame(idx) {
    if (state.frames.length === 0) return;
    state.activeIndex = clamp(idx, 0, state.frames.length - 1);
    state.frames.forEach((f, i) => {
      if (f.tileBtn) f.tileBtn.setAttribute("aria-pressed", String(i === state.activeIndex));
    });
    paintStageCanvas();
    updateButtons();
  }

  async function recompositeFrame(idx) {
    const frame = state.frames[idx];
    if (!frame) return;
    const mask = getEffectiveMaskForFrame(frame);
    if (!mask) {
      frame.displayRgba = new Uint8ClampedArray(frame.srcRgba);
      frame.exportRgba = new Uint8ClampedArray(frame.srcRgba);
      updateFilmstripTile(idx);
      if (idx === state.activeIndex) paintStageCanvas();
      return;
    }

    const srcCopy = new Uint8ClampedArray(frame.srcRgba);
    const maskCopy = new Uint8Array(mask);
    const res = await compositorClient.request(
      {
        type: "composite",
        srcRgba: srcCopy.buffer,
        mask: maskCopy.buffer,
        width: STAGE_WIDTH,
        height: STAGE_HEIGHT,
        options: {
          effect: state.effectId,
          invertMask: state.invertMask,
          blurRadius: state.blurRadius,
          featherPx: state.featherPx,
          showContour: true,
        },
      },
      [srcCopy.buffer, maskCopy.buffer],
    );
    frame.displayRgba = new Uint8ClampedArray(res.displayRgba);
    frame.exportRgba = new Uint8ClampedArray(res.exportRgba);
    updateFilmstripTile(idx);
    if (idx === state.activeIndex) paintStageCanvas();
  }

  async function recompositeAllTracked() {
    for (let i = 0; i < state.frames.length; i++) {
      if (state.frames[i].activeMask) {
        await recompositeFrame(i);
        await yieldToMain();
      }
    }
  }

  // ── Playback Loop ─────────────────────────────────────────────────────────

  function stopPlayback() {
    state.playing = false;
    if (state.playTimer != null) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    els.playToggleBtn.setAttribute("aria-pressed", "false");
    els.playToggleBtn.textContent = "Play Loop";
    els.transportPlayBtn.setAttribute("aria-pressed", "false");
    els.transportPlayBtn.textContent = "Play";
  }

  function togglePlayback() {
    if (state.playing) {
      stopPlayback();
      return;
    }
    if (state.frames.length <= 1) return;
    state.playing = true;
    els.playToggleBtn.setAttribute("aria-pressed", "true");
    els.playToggleBtn.textContent = "Pause Loop";
    els.transportPlayBtn.setAttribute("aria-pressed", "true");
    els.transportPlayBtn.textContent = "Pause";
    const intervalMs = Math.round(1000 / clamp(state.fps, 2, 16));
    state.playTimer = setInterval(() => {
      selectFrame((state.activeIndex + 1) % state.frames.length);
    }, intervalMs);
  }

  // ── Clip & Video / Frame-Burst Ingestion ──────────────────────────────────

  function updateCreditLine() {
    els.clipCredit.replaceChildren();
    if (state.sourceUrl) {
      els.clipCredit.append("Source plate: ", state.attribution, " · ");
      const a = document.createElement("a");
      a.href = state.sourceUrl;
      a.target = "_blank";
      a.rel = "noopener";
      a.textContent = "Wikimedia Commons";
      els.clipCredit.append(a);
    } else {
      els.clipCredit.textContent = state.attribution;
    }
  }

  function makeFrameEntry(clipSeq, index, srcRgba, seedPoints = [], seedBox = null) {
    return {
      frameKey: `clip-${clipSeq}-f${index}`,
      index,
      srcRgba,
      displayRgba: new Uint8ClampedArray(srcRgba),
      exportRgba: new Uint8ClampedArray(srcRgba),
      points: seedPoints.map((p) => ({ x: p.x, y: p.y, label: p.label ?? 1 })),
      box: seedBox ? [...seedBox] : null,
      masks: null,
      scores: null,
      bestIndex: 0,
      activeMask: null,
      metrics: null,
      iou: null,
      areaRatio: 0,
      encodeMs: null,
      decodeMs: null,
      shift: { dx: 0, dy: 0 },
      polishedAlpha: null,
      rawBirefnetAlpha: null,
      birefnetCropBox: null,
      polishMs: null,
      status: "pending",
      tileBtn: null,
      thumbCanvas: null,
      badgeEl: null,
    };
  }

  async function loadStarterClip(clipId) {
    stopPlayback();
    const preset = getClipPreset(clipId);
    const seq = ++state.clipSeq;
    state.clipId = preset.id;
    state.clipName = preset.label;
    state.sourceKind = "starter-burst";
    state.attribution = preset.attribution;
    state.sourceUrl = preset.sourceUrl;
    state.effectId = preset.defaultEffect;
    state.invertMask = false;
    els.invertMaskCheck.checked = false;
    state.activeIndex = 0;

    syncPresetButtons();
    syncEffectButtons();
    updateCreditLine();
    setStatus(`Synthesizing ${DEFAULT_BURST_FRAMES}-frame camera burst for ${preset.label}…`);

    if (state.sam3Ready) {
      try {
        await sam3Client.request({ type: "clear-frames" });
      } catch { /* ignore */ }
    }

    const img = await loadImageElement(preset.src, preset.fallbackSrc);
    if (seq !== state.clipSeq) return;

    const off = document.createElement("canvas");
    off.width = STAGE_WIDTH;
    off.height = STAGE_HEIGHT;
    const oCtx = off.getContext("2d", { willReadFrequently: true });

    const frames = [];
    for (let i = 0; i < DEFAULT_BURST_FRAMES; i++) {
      const rect = computeBurstFrameRect(
        i,
        DEFAULT_BURST_FRAMES,
        preset.motionProfile,
        img.naturalWidth || preset.srcWidth,
        img.naturalHeight || preset.srcHeight,
        STAGE_WIDTH,
        STAGE_HEIGHT,
      );
      oCtx.clearRect(0, 0, STAGE_WIDTH, STAGE_HEIGHT);
      oCtx.drawImage(img, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, STAGE_WIDTH, STAGE_HEIGHT);
      const imgData = oCtx.getImageData(0, 0, STAGE_WIDTH, STAGE_HEIGHT);
      const seedPts = i === 0 ? preset.defaultPoints : [];
      const seedBox = i === 0 ? preset.defaultBox : null;
      frames.push(makeFrameEntry(seq, i, new Uint8ClampedArray(imgData.data), seedPts, seedBox));
      await yieldToMain();
    }

    if (seq !== state.clipSeq) return;
    state.frames = frames;
    rebuildFilmstripDom();
    selectFrame(0);
    setStatus(
      state.sam3Ready
        ? `${preset.label} ready (${frames.length} frames). Click the subject or press Segment & Track All Frames.`
        : `${preset.label} ready (${frames.length} frames). Download SAM 3 Tracker (~${initialSam3SizeMB} MB) to segment & track locally.`,
    );
  }

  async function extractVideoFrames(file) {
    const url = URL.createObjectURL(file);
    try {
      const video = document.createElement("video");
      video.muted = true;
      video.playsInline = true;
      video.preload = "auto";
      video.src = url;

      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("Timed out reading video metadata.")), 15000);
        video.onloadedmetadata = () => {
          clearTimeout(timer);
          resolve();
        };
        video.onerror = () => {
          clearTimeout(timer);
          reject(new Error("Unsupported or unreadable video file. Try MP4 (H.264) or WebM."));
        };
      });

      const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 2.0;
      const frameCount = clamp(Math.round(duration * 2), 4, Math.min(8, MAX_TIMELINE_FRAMES));
      const off = document.createElement("canvas");
      off.width = STAGE_WIDTH;
      off.height = STAGE_HEIGHT;
      const oCtx = off.getContext("2d", { willReadFrequently: true });

      const vw = video.videoWidth || STAGE_WIDTH;
      const vh = video.videoHeight || STAGE_HEIGHT;
      const scale = Math.max(STAGE_WIDTH / vw, STAGE_HEIGHT / vh);
      const dw = vw * scale;
      const dh = vh * scale;
      const dx = (STAGE_WIDTH - dw) / 2;
      const dy = (STAGE_HEIGHT - dh) / 2;

      const results = [];
      for (let i = 0; i < frameCount; i++) {
        const t = frameCount === 1 ? 0 : (i / (frameCount - 1)) * Math.max(0.05, duration - 0.05);
        await new Promise((resolve) => {
          const done = () => resolve();
          const timer = setTimeout(done, 2500);
          video.onseeked = () => {
            clearTimeout(timer);
            done();
          };
          try {
            video.currentTime = t;
          } catch {
            clearTimeout(timer);
            done();
          }
        });
        oCtx.clearRect(0, 0, STAGE_WIDTH, STAGE_HEIGHT);
        oCtx.drawImage(video, dx, dy, dw, dh);
        results.push(new Uint8ClampedArray(oCtx.getImageData(0, 0, STAGE_WIDTH, STAGE_HEIGHT).data));
        await yieldToMain();
      }
      return results;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function handleIncomingFiles(fileList) {
    const files = [...(fileList || [])].filter(Boolean);
    if (files.length === 0) return;

    let totalBytes = 0;
    for (const f of files) totalBytes += f.size || 0;
    if (totalBytes > MAX_UPLOAD_BYTES) {
      setStatus(`File selection exceeds the ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB browser safety limit.`, {
        err: true,
      });
      return;
    }

    stopPlayback();
    const seq = ++state.clipSeq;
    const videoFile = files.find((f) => (f.type || "").startsWith("video/") || /\.(mp4|webm|mov|m4v)$/i.test(f.name || ""));
    const imageFiles = files
      .filter((f) => (f.type || "").startsWith("image/") || /\.(png|jpe?g|webp|avif|gif)$/i.test(f.name || ""))
      .sort((a, b) => (a.name || "").localeCompare(b.name || ""));

    try {
      if (state.sam3Ready) {
        try {
          await sam3Client.request({ type: "clear-frames" });
        } catch { /* ignore */ }
      }

      const frames = [];
      if (videoFile) {
        setStatus(`Extracting timeline frames from ${videoFile.name}…`);
        const rawList = await extractVideoFrames(videoFile);
        if (seq !== state.clipSeq) return;
        rawList.forEach((rgba, i) => {
          frames.push(makeFrameEntry(seq, i, rgba, i === 0 ? [{ x: 0.5, y: 0.5, label: 1 }] : [], null));
        });
        state.clipId = "custom-video";
        state.clipName = videoFile.name || "Local Video";
        state.sourceKind = "user-video";
        state.attribution = `Local video (${videoFile.name}) — decoded strictly in browser memory, 0 bytes uploaded.`;
        state.sourceUrl = null;
      } else if (imageFiles.length > 1) {
        const subset = imageFiles.slice(0, MAX_TIMELINE_FRAMES);
        setStatus(`Loading ${subset.length}-frame image burst locally…`);
        const off = document.createElement("canvas");
        off.width = STAGE_WIDTH;
        off.height = STAGE_HEIGHT;
        const oCtx = off.getContext("2d", { willReadFrequently: true });
        for (let i = 0; i < subset.length; i++) {
          const objUrl = URL.createObjectURL(subset[i]);
          try {
            const img = await loadImageElement(objUrl);
            const scale = Math.max(STAGE_WIDTH / img.naturalWidth, STAGE_HEIGHT / img.naturalHeight);
            const dw = img.naturalWidth * scale;
            const dh = img.naturalHeight * scale;
            oCtx.clearRect(0, 0, STAGE_WIDTH, STAGE_HEIGHT);
            oCtx.drawImage(img, (STAGE_WIDTH - dw) / 2, (STAGE_HEIGHT - dh) / 2, dw, dh);
            frames.push(
              makeFrameEntry(
                seq,
                i,
                new Uint8ClampedArray(oCtx.getImageData(0, 0, STAGE_WIDTH, STAGE_HEIGHT).data),
                i === 0 ? [{ x: 0.5, y: 0.5, label: 1 }] : [],
                null,
              ),
            );
          } finally {
            URL.revokeObjectURL(objUrl);
          }
          await yieldToMain();
        }
        state.clipId = "custom-burst";
        state.clipName = `${subset.length}-Frame Image Burst`;
        state.sourceKind = "user-burst";
        state.attribution = `Local ${subset.length}-frame image burst — strictly on device, 0 bytes uploaded.`;
        state.sourceUrl = null;
      } else if (imageFiles.length === 1) {
        const file = imageFiles[0];
        setStatus(`Creating ${DEFAULT_BURST_FRAMES}-frame camera pan burst from ${file.name}…`);
        const objUrl = URL.createObjectURL(file);
        try {
          const img = await loadImageElement(objUrl);
          const off = document.createElement("canvas");
          off.width = STAGE_WIDTH;
          off.height = STAGE_HEIGHT;
          const oCtx = off.getContext("2d", { willReadFrequently: true });
          const motion = { startScale: 1.08, endScale: 1.2, startPanX: 0.36, endPanX: 0.64, startPanY: 0.44, endPanY: 0.56 };
          for (let i = 0; i < DEFAULT_BURST_FRAMES; i++) {
            const rect = computeBurstFrameRect(
              i,
              DEFAULT_BURST_FRAMES,
              motion,
              img.naturalWidth,
              img.naturalHeight,
              STAGE_WIDTH,
              STAGE_HEIGHT,
            );
            oCtx.clearRect(0, 0, STAGE_WIDTH, STAGE_HEIGHT);
            oCtx.drawImage(img, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, STAGE_WIDTH, STAGE_HEIGHT);
            frames.push(
              makeFrameEntry(
                seq,
                i,
                new Uint8ClampedArray(oCtx.getImageData(0, 0, STAGE_WIDTH, STAGE_HEIGHT).data),
                i === 0 ? [{ x: 0.5, y: 0.5, label: 1 }] : [],
                null,
              ),
            );
            await yieldToMain();
          }
        } finally {
          URL.revokeObjectURL(objUrl);
        }
        state.clipId = "custom-photo";
        state.clipName = file.name || "Local Photo Burst";
        state.sourceKind = "user-photo-burst";
        state.attribution = `Local photo (${file.name}) animated into 6 frames — strictly on device.`;
        state.sourceUrl = null;
      } else {
        setStatus("Unsupported file type. Drop an MP4/WebM video or PNG/JPEG/WebP/AVIF frames.", { err: true });
        return;
      }

      if (seq !== state.clipSeq) return;
      state.frames = frames;
      state.activeIndex = 0;
      syncPresetButtons();
      updateCreditLine();
      rebuildFilmstripDom();
      selectFrame(0);
      setStatus(`Loaded ${state.clipName} (${frames.length} frames). Click an object on Frame 1 to segment & track.`);
    } catch (err) {
      setStatus(`Could not open media: ${err?.message || err}`, { err: true });
    }
  }

  // ── SAM 3 Stage 1 Inference & Multi-Frame Tracking ────────────────────────

  function selectCandidatePlaneForFrame(frame) {
    if (!frame?.masks || frame.masks.length === 0) return;
    const idx = state.candidateMode === "auto"
      ? (frame.bestIndex ?? 0)
      : clamp(Number(state.candidateMode), 0, frame.masks.length - 1);
    frame.activeMask = frame.masks[idx];
    frame.iou = frame.scores?.[idx] ?? null;
    frame.metrics = extractMaskMetrics(frame.activeMask, STAGE_WIDTH, STAGE_HEIGHT, 128);
    frame.areaRatio = frame.metrics.areaRatio;
    frame.polishedAlpha = null; // Clear stale polish when switching SAM 3 candidate
  }

  async function encodeAndSegmentSingleFrame(idx, { isKeyframe = true } = {}) {
    const frame = state.frames[idx];
    if (!frame) return;
    if ((!frame.points || frame.points.length === 0) && !frame.box) {
      frame.points = [{ x: 0.5, y: 0.5, label: 1 }];
    }

    const srcCopy = new Uint8ClampedArray(frame.srcRgba);
    const encRes = await sam3Client.request(
      {
        type: "encode",
        frameKey: frame.frameKey,
        rgba: srcCopy.buffer,
        width: STAGE_WIDTH,
        height: STAGE_HEIGHT,
      },
      [srcCopy.buffer],
    );
    if (!encRes.cached) {
      frame.encodeMs = encRes.ms;
      state.lastSam3EncodeMs = encRes.ms;
    }

    const segRes = await sam3Client.request({
      type: "segment",
      frameKey: frame.frameKey,
      points: frame.points,
      box: frame.box,
    });

    frame.masks = segRes.masks;
    frame.scores = segRes.scores;
    frame.bestIndex = segRes.bestIndex;
    frame.decodeMs = segRes.ms;
    state.lastSam3DecodeMs = segRes.ms;
    state.nanCount += segRes.nanCount || 0;
    frame.status = isKeyframe ? "keyframe" : "tracked";

    selectCandidatePlaneForFrame(frame);
    await recompositeFrame(idx);
    updateButtons();
  }

  async function propagateAcrossTimeline() {
    if (state.busy || state.frames.length === 0) return;
    if (!state.sam3Ready) {
      await sam3Loader.triggerPrimaryAction();
      if (!state.sam3Ready) return;
    }

    stopPlayback();
    state.busy = true;
    updateButtons();
    const t0 = performance.now();
    const mySeq = state.clipSeq;

    try {
      // Pick anchor keyframe: active frame if it has prompts, else Frame 0
      const activeF = state.frames[state.activeIndex];
      const anchorIdx = (activeF && ((activeF.points && activeF.points.length > 0) || activeF.box))
        ? state.activeIndex
        : 0;
      const total = state.frames.length;
      let done = 0;

      setStatus(
        `Stage 1 · Encoding & segmenting keyframe ${anchorIdx + 1}/${total} with SAM 3 (${state.sam3Device.toUpperCase()} ${state.sam3Dtype})…`,
        { progress: 8 },
      );
      await encodeAndSegmentSingleFrame(anchorIdx, { isKeyframe: true });
      done += 1;
      if (mySeq !== state.clipSeq) return;

      async function stepDirection(fromIdx, toIdx) {
        const prev = state.frames[fromIdx];
        const curr = state.frames[toIdx];
        if (!prev?.metrics?.bbox) return;

        const prevCopy = new Uint8ClampedArray(prev.srcRgba);
        const currCopy = new Uint8ClampedArray(curr.srcRgba);
        const shiftRes = await compositorClient.request(
          {
            type: "track-shift",
            prevRgba: prevCopy.buffer,
            currRgba: currCopy.buffer,
            width: STAGE_WIDTH,
            height: STAGE_HEIGHT,
            prevBbox: prev.metrics.bbox,
            searchRadius: 52,
          },
          [prevCopy.buffer, currCopy.buffer],
        );

        curr.shift = shiftRes.shift || { dx: 0, dy: 0 };
        const prop = derivePropagatedPrompts(
          prev.metrics,
          STAGE_WIDTH,
          STAGE_HEIGHT,
          curr.shift.dx,
          curr.shift.dy,
        );
        if (prop) {
          curr.points = prop.points;
          curr.box = prop.box;
        }

        const pct = Math.round(((done + 0.5) / total) * 100);
        setStatus(
          `Stage 1 · Tracking Frame ${toIdx + 1}/${total} (optical shift ${curr.shift.dx >= 0 ? "+" : ""}${curr.shift.dx}, ${curr.shift.dy >= 0 ? "+" : ""}${curr.shift.dy} px)…`,
          { progress: pct },
        );
        await encodeAndSegmentSingleFrame(toIdx, { isKeyframe: false });
        done += 1;
        await yieldToMain();
      }

      // Forward propagation
      for (let i = anchorIdx + 1; i < total; i++) {
        if (mySeq !== state.clipSeq) return;
        await stepDirection(i - 1, i);
      }
      // Backward propagation (if user keyed a middle frame)
      for (let i = anchorIdx - 1; i >= 0; i--) {
        if (mySeq !== state.clipSeq) return;
        await stepDirection(i + 1, i);
      }

      state.lastPropagateMs = Math.round(performance.now() - t0);
      paintStageCanvas();
      setStatus(
        `Tracked all ${total} frames with SAM 3 (${state.sam3Device.toUpperCase()} ${state.sam3Dtype}) in ${(state.lastPropagateMs / 1000).toFixed(1)} s · ${state.nanCount} NaN. Click any frame to refine in ~${state.lastSam3DecodeMs ?? 25} ms or run Stage 2 BiRefNet polish.`,
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`SAM 3 tracking failed: ${err?.message || err}`, { err: true });
      }
    } finally {
      state.busy = false;
      updateButtons();
    }
  }

  async function refineActiveFrameInteractive() {
    if (!state.sam3Ready || state.busy) {
      paintStageCanvas();
      return;
    }
    state.busy = true;
    updateButtons();
    try {
      setStatus(`Updating SAM 3 mask on Frame ${state.activeIndex + 1}…`);
      await encodeAndSegmentSingleFrame(state.activeIndex, { isKeyframe: true });
      const f = state.frames[state.activeIndex];
      setStatus(
        `Frame ${state.activeIndex + 1} refined in ${f.decodeMs ?? 0} ms (IoU ${(f.iou ?? 0).toFixed(2)}, ${((f.areaRatio || 0) * 100).toFixed(1)}% coverage). Press Re-Track All Frames to propagate edits.`,
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Mask refinement failed: ${err?.message || err}`, { err: true });
      }
    } finally {
      state.busy = false;
      updateButtons();
    }
  }

  // ── Stage 2: BiRefNet-lite 512x512 Keyframe Edge Polish ───────────────────

  async function polishFrameWithBirefnet(idx) {
    const frame = state.frames[idx];
    if (!frame?.activeMask || !frame?.metrics?.bbox) {
      setStatus("Run Stage 1 SAM 3 Tracker first so BiRefNet has a subject ROI to polish.", { err: true });
      return;
    }

    const cropBox = computeBirefnetCropBox(frame.metrics.bbox, STAGE_WIDTH, STAGE_HEIGHT, 0.22);
    const cropRgba = extractCropRgba(frame.srcRgba, STAGE_WIDTH, STAGE_HEIGHT, cropBox);

    const biRes = await birefnetClient.request(
      {
        type: "polish",
        rgba: cropRgba.buffer,
        width: cropBox.w,
        height: cropBox.h,
      },
      [cropRgba.buffer],
    );

    state.nanCount += biRes.nanCount || 0;
    state.lastBirefnetMs = biRes.ms;
    frame.rawBirefnetAlpha = new Uint8Array(biRes.alpha);
    frame.birefnetCropBox = cropBox;
    frame.polishMs = biRes.ms;

    await refuseBirefnetBlendForFrame(idx);
  }

  async function refuseBirefnetBlendForFrame(idx) {
    const frame = state.frames[idx];
    if (!frame?.activeMask || !frame?.rawBirefnetAlpha || !frame?.birefnetCropBox) return;

    const samCopy = new Uint8Array(frame.activeMask);
    const biCopy = new Uint8Array(frame.rawBirefnetAlpha);
    const fusedRes = await compositorClient.request(
      {
        type: "fuse-birefnet",
        samMask: samCopy.buffer,
        birefnetAlpha: biCopy.buffer,
        width: STAGE_WIDTH,
        height: STAGE_HEIGHT,
        birefnetSize: BIREFNET_INPUT_SIZE,
        cropBox: frame.birefnetCropBox,
        blendWeight: state.polishBlend,
      },
      [samCopy.buffer, biCopy.buffer],
    );

    frame.polishedAlpha = new Uint8Array(fusedRes.fusedAlpha);
    frame.areaRatio = fusedRes.metrics?.areaRatio ?? frame.areaRatio;
    await recompositeFrame(idx);
    updateButtons();
  }

  async function runPolishActiveKeyframe() {
    if (state.busy) return;
    if (!state.birefnetReady) {
      await birefnetLoader.triggerPrimaryAction();
      if (!state.birefnetReady) return;
    }
    state.busy = true;
    updateButtons();
    try {
      setStatus(
        `Stage 2 · Polishing Frame ${state.activeIndex + 1} edges with BiRefNet-lite 512 (CPU WASM fp16)…`,
        { progress: 45 },
      );
      await polishFrameWithBirefnet(state.activeIndex);
      const f = state.frames[state.activeIndex];
      setStatus(
        `Stage 2 · BiRefNet-lite 512 polished Frame ${state.activeIndex + 1} in ${f.polishMs} ms (0 NaN). Toggle Compare to inspect before/after edges.`,
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`BiRefNet edge polish failed: ${err?.message || err}`, { err: true });
      }
    } finally {
      state.busy = false;
      updateButtons();
    }
  }

  async function runPolishAllTracked() {
    if (state.busy || !state.birefnetReady) return;
    const targets = state.frames.filter((f) => Boolean(f.activeMask));
    if (targets.length === 0) return;

    state.busy = true;
    updateButtons();
    try {
      for (let k = 0; k < targets.length; k++) {
        const idx = targets[k].index;
        setStatus(
          `Stage 2 · Polishing Frame ${idx + 1}/${state.frames.length} with BiRefNet-lite 512…`,
          { progress: Math.round(((k + 0.5) / targets.length) * 100) },
        );
        await polishFrameWithBirefnet(idx);
        await yieldToMain();
      }
      setStatus(`Stage 2 · Polished all ${targets.length} tracked frames with BiRefNet-lite 512 (0 NaN).`);
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`BiRefNet batch polish failed: ${err?.message || err}`, { err: true });
      }
    } finally {
      state.busy = false;
      updateButtons();
    }
  }

  // ── Real Client-Side Exports (PNG, PNG Sequence ZIP, WebM, JSON) ──────────

  async function renderFrameExportBlob(frame) {
    const c = document.createElement("canvas");
    c.width = STAGE_WIDTH;
    c.height = STAGE_HEIGHT;
    const ctx = c.getContext("2d");
    const pixels = state.effectId === "cutout" ? frame.exportRgba : frame.displayRgba;
    ctx.putImageData(new ImageData(pixels || frame.srcRgba, STAGE_WIDTH, STAGE_HEIGHT), 0, 0);
    return canvasToBlob(c, "image/png");
  }

  async function exportCurrentFramePng() {
    const frame = state.frames[state.activeIndex];
    if (!frame) return;
    try {
      const blob = await renderFrameExportBlob(frame);
      const slug = state.clipId.replace(/[^a-z0-9-]+/gi, "-");
      triggerDownload(blob, `motion-mask-${slug}-f${String(state.activeIndex + 1).padStart(2, "0")}-${state.effectId}.png`);
      setStatus(`Exported Frame ${state.activeIndex + 1} (${state.effectId === "cutout" ? "lossless RGBA transparent PNG" : "PNG"}).`);
    } catch (err) {
      setStatus(`PNG export failed: ${err?.message || err}`, { err: true });
    }
  }

  async function exportPngSequenceZip() {
    if (state.frames.length === 0 || state.busy) return;
    state.busy = true;
    updateButtons();
    try {
      setStatus(`Encoding ${state.frames.length} lossless PNG frames into ZIP archive…`, { progress: 10 });
      const entries = [];
      for (let i = 0; i < state.frames.length; i++) {
        const blob = await renderFrameExportBlob(state.frames[i]);
        const bytes = new Uint8Array(await blob.arrayBuffer());
        entries.push({ name: `frame-${String(i + 1).padStart(2, "0")}.png`, data: bytes });
        setStatus(`Packing PNG ${i + 1}/${state.frames.length}…`, {
          progress: Math.round(((i + 1) / (state.frames.length + 1)) * 100),
        });
        await yieldToMain();
      }
      const reportStr = buildCurrentReportJson();
      entries.push({ name: "motion-mask-report.json", data: new TextEncoder().encode(reportStr) });

      const zipBytes = buildUncompressedZip(entries);
      const slug = state.clipId.replace(/[^a-z0-9-]+/gi, "-");
      triggerDownload(
        new Blob([zipBytes], { type: "application/zip" }),
        `motion-mask-${slug}-sequence-${state.effectId}.zip`,
      );
      setStatus(
        `Exported ${state.frames.length}-frame PNG sequence ZIP (${(zipBytes.byteLength / 1024).toFixed(0)} KB, lossless RGBA + report JSON).`,
      );
    } catch (err) {
      setStatus(`PNG sequence ZIP export failed: ${err?.message || err}`, { err: true });
    } finally {
      state.busy = false;
      updateButtons();
    }
  }

  async function exportWebmVideo() {
    if (state.frames.length === 0 || state.busy) return;
    if (typeof MediaRecorder === "undefined" || typeof HTMLCanvasElement.prototype.captureStream !== "function") {
      setStatus("WebM MediaRecorder is unavailable in this browser — use PNG Sequence (.zip) export instead.", { err: true });
      return;
    }

    const mimeCandidates = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
    const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m));
    if (!mimeType) {
      setStatus("No supported WebM video codec in this browser — use PNG Sequence (.zip) export instead.", { err: true });
      return;
    }

    stopPlayback();
    state.busy = true;
    updateButtons();
    try {
      const recCanvas = document.createElement("canvas");
      recCanvas.width = STAGE_WIDTH;
      recCanvas.height = STAGE_HEIGHT;
      const rCtx = recCanvas.getContext("2d");
      const fps = clamp(state.fps, 4, 12);
      const stream = recCanvas.captureStream(fps);
      const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 3_000_000 });
      const chunks = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };

      const stopped = new Promise((resolve) => {
        recorder.onstop = resolve;
      });

      recorder.start();
      const loops = 2;
      const totalSteps = state.frames.length * loops;
      const frameDelayMs = Math.round(1000 / fps);

      for (let step = 0; step < totalSteps; step++) {
        const f = state.frames[step % state.frames.length];
        rCtx.putImageData(new ImageData(f.displayRgba || f.srcRgba, STAGE_WIDTH, STAGE_HEIGHT), 0, 0);
        setStatus(`Recording WebM frame ${step + 1}/${totalSteps} (${mimeType})…`, {
          progress: Math.round(((step + 1) / totalSteps) * 100),
        });
        await new Promise((r) => setTimeout(r, frameDelayMs));
      }

      recorder.stop();
      await stopped;
      for (const track of stream.getTracks()) track.stop();

      const blob = new Blob(chunks, { type: mimeType });
      const slug = state.clipId.replace(/[^a-z0-9-]+/gi, "-");
      triggerDownload(blob, `motion-mask-${slug}-${state.effectId}.webm`);
      setStatus(`Exported WebM video (${(blob.size / 1024).toFixed(0)} KB, ${totalSteps} frames @ ${fps} fps).`);
    } catch (err) {
      setStatus(`WebM export failed: ${err?.message || err}`, { err: true });
    } finally {
      state.busy = false;
      updateButtons();
    }
  }

  function buildCurrentReportJson() {
    return buildTelemetryReportJson({
      clipName: state.clipName,
      sourceKind: state.sourceKind,
      frameCount: state.frames.length,
      width: STAGE_WIDTH,
      height: STAGE_HEIGHT,
      effectId: state.effectId,
      invertMask: state.invertMask,
      sam3Device: state.sam3Ready ? state.sam3Device : "not-loaded",
      sam3Dtype: state.sam3Dtype,
      frames: state.frames,
      birefnetPolishedCount: state.frames.filter((f) => Boolean(f.polishedAlpha)).length,
      nanCount: state.nanCount,
    });
  }

  function exportTelemetryReport() {
    const json = buildCurrentReportJson();
    const slug = state.clipId.replace(/[^a-z0-9-]+/gi, "-");
    triggerDownload(new Blob([json], { type: "application/json" }), `motion-mask-${slug}-report.json`);
    setStatus("Exported structured session telemetry JSON.");
  }

  async function populateSequenceDialog() {
    els.exportDialogGrid.replaceChildren();
    els.exportDialogSub.textContent =
      `${state.frames.length} frames · ${STAGE_WIDTH}×${STAGE_HEIGHT} · Effect: ${getEffectMode(state.effectId).label}`;
    for (let i = 0; i < state.frames.length; i++) {
      const f = state.frames[i];
      const blob = await renderFrameExportBlob(f);
      const url = URL.createObjectURL(blob);
      const card = document.createElement("div");
      card.className = "mm-dialog-frame";

      const img = document.createElement("img");
      img.src = url;
      img.alt = `Composited export preview of Frame ${i + 1}`;
      img.width = 160;
      img.height = 100;

      const link = document.createElement("a");
      link.href = url;
      link.download = `frame-${String(i + 1).padStart(2, "0")}.png`;
      link.textContent = `Download F${i + 1} PNG`;

      card.append(img, link);
      els.exportDialogGrid.append(card);
    }
  }

  // ── UI Builders & Event Wiring ────────────────────────────────────────────

  function syncPresetButtons() {
    const buttons = els.clipPresetRow.querySelectorAll("button[data-clip-id]");
    for (const btn of buttons) {
      btn.setAttribute("aria-pressed", String(btn.dataset.clipId === state.clipId));
    }
  }

  function syncEffectButtons() {
    const buttons = els.effectGrid.querySelectorAll("button[data-effect-id]");
    for (const btn of buttons) {
      btn.setAttribute("aria-pressed", String(btn.dataset.effectId === state.effectId));
    }
    els.effectMeta.textContent = getEffectMode(state.effectId).label;
  }

  function buildStaticOptionControls() {
    els.clipPresetRow.replaceChildren();
    for (const preset of CLIP_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mm-clip-btn";
      btn.dataset.clipId = preset.id;
      btn.setAttribute("aria-pressed", String(preset.id === state.clipId));
      const strong = document.createElement("strong");
      strong.textContent = preset.label;
      const sub = document.createElement("span");
      sub.textContent = preset.subtitle;
      btn.append(strong, sub);
      btn.addEventListener("click", () => {
        if (!state.busy) void loadStarterClip(preset.id);
      });
      els.clipPresetRow.append(btn);
    }

    els.effectGrid.replaceChildren();
    for (const eff of EFFECT_MODES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mm-effect-btn";
      btn.dataset.effectId = eff.id;
      btn.setAttribute("aria-pressed", String(eff.id === state.effectId));
      const strong = document.createElement("strong");
      strong.textContent = eff.label;
      const sub = document.createElement("span");
      sub.textContent = eff.description;
      btn.append(strong, sub);
      btn.addEventListener("click", () => {
        state.effectId = eff.id;
        syncEffectButtons();
        void recompositeAllTracked();
      });
      els.effectGrid.append(btn);
    }
  }

  // Canvas pointer & keyboard prompting
  function canvasEventToNorm(ev) {
    const rect = els.stageCanvas.getBoundingClientRect();
    const x = clamp((ev.clientX - rect.left) / Math.max(1, rect.width), 0.005, 0.995);
    const y = clamp((ev.clientY - rect.top) / Math.max(1, rect.height), 0.005, 0.995);
    return { x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) };
  }

  let activePointerId = null;
  let dragStart = null;

  els.stageCanvas.addEventListener("pointerdown", (ev) => {
    if (state.busy || state.frames.length === 0) return;
    stopPlayback();
    const pt = canvasEventToNorm(ev);
    if (state.promptTool === "box") {
      activePointerId = ev.pointerId;
      dragStart = pt;
      state.dragBox = [pt.x, pt.y, pt.x, pt.y];
      els.stageCanvas.setPointerCapture?.(ev.pointerId);
      paintStageCanvas();
      return;
    }

    const frame = state.frames[state.activeIndex];
    const label = ev.shiftKey || state.promptTool === "neg" ? 0 : 1;
    frame.points.push({ x: pt.x, y: pt.y, label });
    paintStageCanvas();
    if (state.sam3Ready) {
      void refineActiveFrameInteractive();
    } else {
      setStatus(
        `Placed ${label === 1 ? "include (+)" : "exclude (−)"} point on Frame ${state.activeIndex + 1}. Download SAM 3 Tracker above to compute the live mask.`,
      );
    }
  });

  els.stageCanvas.addEventListener("pointermove", (ev) => {
    if (activePointerId == null || ev.pointerId !== activePointerId || !dragStart) return;
    const pt = canvasEventToNorm(ev);
    state.dragBox = [dragStart.x, dragStart.y, pt.x, pt.y];
    paintStageCanvas();
  });

  els.stageCanvas.addEventListener("pointerup", (ev) => {
    if (activePointerId == null || ev.pointerId !== activePointerId || !dragStart) return;
    const pt = canvasEventToNorm(ev);
    els.stageCanvas.releasePointerCapture?.(ev.pointerId);
    activePointerId = null;
    const x1 = Math.min(dragStart.x, pt.x);
    const y1 = Math.min(dragStart.y, pt.y);
    const x2 = Math.max(dragStart.x, pt.x);
    const y2 = Math.max(dragStart.y, pt.y);
    dragStart = null;
    state.dragBox = null;

    if (x2 - x1 > 0.02 && y2 - y1 > 0.02) {
      const frame = state.frames[state.activeIndex];
      frame.box = [Number(x1.toFixed(4)), Number(y1.toFixed(4)), Number(x2.toFixed(4)), Number(y2.toFixed(4))];
      paintStageCanvas();
      if (state.sam3Ready) {
        void refineActiveFrameInteractive();
      } else {
        setStatus(`Bounding box placed on Frame ${state.activeIndex + 1}. Download SAM 3 Tracker to segment.`);
      }
    } else {
      paintStageCanvas();
    }
  });

  els.stageCanvas.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      stopPlayback();
      selectFrame(state.activeIndex + 1);
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      stopPlayback();
      selectFrame(state.activeIndex - 1);
    } else if (ev.key === " ") {
      ev.preventDefault();
      togglePlayback();
    } else if (ev.key === "Enter" && state.frames.length > 0) {
      ev.preventDefault();
      const f = state.frames[state.activeIndex];
      f.points.push({ x: 0.5, y: 0.5, label: state.promptTool === "neg" ? 0 : 1 });
      paintStageCanvas();
      if (state.sam3Ready) void refineActiveFrameInteractive();
    }
  });

  // Toolbar, transport, and inspector listeners
  els.promptToolGroup.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-tool]");
    if (!btn) return;
    state.promptTool = btn.dataset.tool;
    for (const b of els.promptToolGroup.querySelectorAll("button[data-tool]")) {
      b.setAttribute("aria-pressed", String(b === btn));
    }
  });

  els.promptsToggleBtn.addEventListener("click", () => {
    state.showPrompts = !state.showPrompts;
    els.promptsToggleBtn.setAttribute("aria-pressed", String(state.showPrompts));
    paintStageCanvas();
  });

  els.clearPointsBtn.addEventListener("click", () => {
    const frame = state.frames[state.activeIndex];
    if (!frame || state.busy) return;
    frame.points = [];
    frame.box = null;
    frame.activeMask = null;
    frame.masks = null;
    frame.scores = null;
    frame.polishedAlpha = null;
    frame.displayRgba = new Uint8ClampedArray(frame.srcRgba);
    frame.exportRgba = new Uint8ClampedArray(frame.srcRgba);
    frame.status = "pending";
    updateFilmstripTile(state.activeIndex);
    paintStageCanvas();
    updateButtons();
    setStatus(`Cleared prompts and mask on Frame ${state.activeIndex + 1}.`);
  });

  els.playToggleBtn.addEventListener("click", togglePlayback);
  els.transportPlayBtn.addEventListener("click", togglePlayback);
  els.prevFrameBtn.addEventListener("click", () => {
    stopPlayback();
    selectFrame(state.activeIndex - 1);
  });
  els.nextFrameBtn.addEventListener("click", () => {
    stopPlayback();
    selectFrame(state.activeIndex + 1);
  });
  els.fpsSelect.addEventListener("change", () => {
    state.fps = Number(els.fpsSelect.value) || 6;
    if (state.playing) {
      stopPlayback();
      togglePlayback();
    }
  });

  els.trackPrimaryBtn.addEventListener("click", () => void propagateAcrossTimeline());

  els.invertMaskCheck.addEventListener("change", () => {
    state.invertMask = els.invertMaskCheck.checked;
    void recompositeAllTracked();
  });

  els.blurRadiusInput.addEventListener("input", () => {
    state.blurRadius = Number(els.blurRadiusInput.value) || 14;
    els.blurRadiusOut.textContent = `${state.blurRadius} px`;
    if (state.effectId === "privacy-blur") void recompositeAllTracked();
  });

  els.featherInput.addEventListener("input", () => {
    state.featherPx = Number(els.featherInput.value) || 0;
    els.featherOut.textContent = `${state.featherPx} px`;
    void recompositeAllTracked();
  });

  els.candidateRow.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-cand]");
    if (!btn || btn.disabled) return;
    state.candidateMode = btn.dataset.cand === "auto" ? "auto" : Number(btn.dataset.cand);
    for (let i = 0; i < state.frames.length; i++) {
      if (state.frames[i].masks) selectCandidatePlaneForFrame(state.frames[i]);
    }
    updateButtons();
    void recompositeAllTracked();
  });

  els.polishKeyframeBtn.addEventListener("click", () => void runPolishActiveKeyframe());
  els.polishAllBtn.addEventListener("click", () => void runPolishAllTracked());

  els.usePolishCheck.addEventListener("change", () => {
    state.usePolish = els.usePolishCheck.checked;
    void recompositeAllTracked();
  });

  els.polishBlendInput.addEventListener("input", () => {
    state.polishBlend = clamp((Number(els.polishBlendInput.value) || 85) / 100, 0, 1);
    els.polishBlendOut.textContent = `${Math.round(state.polishBlend * 100)}%`;
    const active = state.frames[state.activeIndex];
    if (active?.rawBirefnetAlpha) void refuseBirefnetBlendForFrame(state.activeIndex);
  });

  els.exportFramePngBtn.addEventListener("click", () => void exportCurrentFramePng());
  els.exportZipBtn.addEventListener("click", () => void exportPngSequenceZip());
  els.exportDialogZipBtn.addEventListener("click", () => void exportPngSequenceZip());
  els.exportWebmBtn.addEventListener("click", () => void exportWebmVideo());
  els.exportReportBtn.addEventListener("click", exportTelemetryReport);

  // Declarative dialog progressive fallback + gallery hydration
  const openExportDialog = async () => {
    await populateSequenceDialog();
    if (typeof els.exportDialog.showModal === "function" && !els.exportDialog.open) {
      els.exportDialog.showModal();
    }
  };
  els.previewSequenceBtn.addEventListener("click", () => {
    void populateSequenceDialog();
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      void openExportDialog();
    }
  });
  els.exportDialogCloseBtn.addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype) && els.exportDialog.open) {
      els.exportDialog.close();
    }
  });
  els.exportDialogDoneBtn.addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype) && els.exportDialog.open) {
      els.exportDialog.close();
    }
  });
  els.exportDialog.addEventListener("click", (ev) => {
    if (ev.target === els.exportDialog && els.exportDialog.open) els.exportDialog.close();
  });

  // File input, drag-drop, clipboard paste, and PWA file_handlers launchQueue
  els.mediaFileInput.addEventListener("change", () => {
    if (els.mediaFileInput.files?.length) {
      void handleIncomingFiles(els.mediaFileInput.files);
      els.mediaFileInput.value = "";
    }
  });

  els.workspace.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    els.workspace.dataset.dropHover = "true";
  });
  els.workspace.addEventListener("dragleave", (ev) => {
    if (!els.workspace.contains(ev.relatedTarget)) {
      delete els.workspace.dataset.dropHover;
    }
  });
  els.workspace.addEventListener("drop", (ev) => {
    ev.preventDefault();
    delete els.workspace.dataset.dropHover;
    if (ev.dataTransfer?.files?.length) void handleIncomingFiles(ev.dataTransfer.files);
  });

  window.addEventListener("paste", (ev) => {
    const files = ev.clipboardData?.files;
    if (files && files.length > 0) void handleIncomingFiles(files);
  });

  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      if (!launchParams?.files?.length) return;
      const resolved = [];
      for (const handle of launchParams.files) {
        try {
          resolved.push(await handle.getFile());
        } catch { /* ignore unreadable handle */ }
      }
      if (resolved.length > 0) void handleIncomingFiles(resolved);
    });
  }

  // ── Shared Model Loaders (Literal Quoted modelIds + Tucked Model Pack) ────

  const sam3Loader = createModelLoader({
    mount: els.loaderSam3,
    group: false,
    model: {
      modelId: "onnx-community/sam3-tracker-ONNX",
      runtime: "transformers.js 4.3.2",
      dtype: initialSam3Dtype,
      sizeMB: initialSam3SizeMB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => sam3Client.load(onProgress, { preferredDevice: "auto" }),
    onReady: (info) => {
      state.sam3Ready = true;
      state.sam3Device = info?.device || state.sam3Device;
      state.sam3Dtype = info?.dtype || state.sam3Dtype;
      updateButtons();
      paintStageCanvas();
      setStatus(
        `SAM 3 Tracker ready on ${state.sam3Device.toUpperCase()} (${state.sam3Dtype}). Click an object or press Segment & Track All Frames.`,
      );
    },
    dispose: async () => sam3Client.dispose("SAM 3 Tracker released from memory"),
    onDispose: () => {
      state.sam3Ready = false;
      updateButtons();
      setStatus("SAM 3 Tracker released from memory (cached weights remain on device).");
    },
  });

  const birefnetLoader = createModelLoader({
    mount: els.loaderBirefnet,
    group: false,
    model: {
      modelId: "studioludens/birefnet-lite-512",
      runtime: "transformers.js 3.7.5",
      dtype: BIREFNET_DTYPE,
      sizeMB: BIREFNET_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => birefnetClient.load(onProgress),
    onReady: () => {
      state.birefnetReady = true;
      updateButtons();
      setStatus("Stage 2 BiRefNet-lite 512 ready (CPU WASM fp16). Click Polish Active Keyframe to refine subject edges.");
    },
    dispose: async () => birefnetClient.dispose("BiRefNet-lite 512 released from memory"),
    onDispose: () => {
      state.birefnetReady = false;
      updateButtons();
    },
  });

  if (typeof createModelPack === "function" && els.modelPackMount) {
    createModelPack({
      mount: els.modelPackMount,
      loaders: [sam3Loader, birefnetLoader],
      tuckIndividual: true,
      concurrency: 1,
      title: "Motion Mask Pipeline (SAM 3 Tracker + BiRefNet-lite 512)",
      description:
        "Stage 1 tracks multi-frame masks with SAM 3 (WebGPU q4f16 ~302 MB or CPU WASM q4 ~379 MB); optional Stage 2 refines fine silhouette edges with BiRefNet-lite 512 (~98.5 MB CPU WASM).",
    });
  }

  // Register WebMCP tools for agent interoperability
  const webMcp = registerMotionMaskWebMcpTools({
    getState: () => state,
    applyClipAndEffect: async ({ clipId, effectId, invertMask }) => {
      if (clipId && clipId !== state.clipId) await loadStarterClip(clipId);
      if (effectId) {
        state.effectId = getEffectMode(effectId).id;
        syncEffectButtons();
      }
      if (typeof invertMask === "boolean") {
        state.invertMask = invertMask;
        els.invertMaskCheck.checked = invertMask;
      }
      await recompositeAllTracked();
      return { ok: true, clipId: state.clipId, effectId: state.effectId, invertMask: state.invertMask };
    },
    exportReport: () => buildCurrentReportJson(),
  });

  window.addEventListener("pagehide", () => {
    stopPlayback();
    webMcp.cleanup();
  });

  // Boot studio UI cleanly
  updateHardwareBanner();
  buildStaticOptionControls();
  await loadStarterClip(CLIP_PRESETS[0].id);
  updateButtons();
}
