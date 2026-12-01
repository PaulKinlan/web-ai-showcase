// Panorama & Stitch Studio Controller (/showcases/pano-stitch/, standalone PWA: stitch.webai.show)
// Chains two zero-egress CPU WebAssembly workers (~51.42 MB total):
//   Stage 1: ../../models/aliked-lightglue-matching/worker.js (bukuroo/ALIKED-LightGlue-ONNX, 51 MB fp32)
//   Stage 2: ../../models/iat-low-light-enhancement/worker.js (Pezhgorski/IAT-ONNX, 0.42 MB fp32)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, and registerPanoStitchWebMcpTools cleanly.

import {
  ALIKED_DTYPE,
  ALIKED_RUNTIME,
  ALIKED_SIZE_MB,
  applyHomography,
  buildHomographyExportJson,
  buildWarpedMeshOverlayData,
  chainPanoramaHomographies,
  clamp,
  compositePanoramaBuffers,
  computeAdaptiveIatBlend,
  computeShotLuminance,
  CORE_PACK_SIZE_MB,
  DEFAULT_SETTINGS,
  estimateHomographyRansac,
  EXPORT_MAX_SIDE,
  getPanoPreset,
  getSeamMode,
  IAT_DTYPE,
  IAT_RUNTIME,
  IAT_SIZE_MB,
  MAX_SHOTS,
  MAX_UPLOAD_BYTES,
  MIN_SHOTS,
  PANO_PRESETS,
  PREVIEW_MAX_SIDE,
  SEAM_MODES,
  selectShotsForIatLeveling,
} from "./pano-core.mjs";

const SVG_NS = "http://www.w3.org/2000/svg";

export const WORKER_URLS = Object.freeze({
  aliked: new URL("../../models/aliked-lightglue-matching/worker.js", import.meta.url),
  iat: new URL("../../models/iat-low-light-enhancement/worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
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

// ── Lifecycle-Safe FIFO Stage Worker Client ──────────────────────────────────

export class StageWorkerClient {
  constructor({ label, workerUrl, workerFactory = null }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;

    this.worker = null;
    this.ready = false;
    this.device = "wasm";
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
      this._teardown(worker, err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this.label} worker failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this._loading = false;
    if (worker) {
      try {
        worker.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);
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
      this.onProgress?.(msg.p || msg);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve({ device: this.device });
      return;
    }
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
    if (msg.type === "result") {
      const entry = msg.id != null ? this._pending.get(msg.id) : this._inFlight;
      if (entry) {
        this._pending.delete(entry.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0 || !this.worker) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.payload, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve({ device: this.device });
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._loading = false;
          this._loadWaiters.pop();
          reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    if (!this.worker) {
      return Promise.reject(makeDisposedError(`${this.label} worker is not loaded`));
    }
    const id = ++this._id;
    const fullPayload = { ...payload, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: fullPayload, transfer, resolve, reject });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason));
  }
}

// ── WebMCP Imperative Tool Registration (2-arg + AbortController) ────────────

export function registerPanoStitchWebMcpTools(handlers, contextOverride = null) {
  const ctx =
    contextOverride ??
    globalThis.document?.modelContext ??
    globalThis.navigator?.modelContext ??
    null;
  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const controller = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_pano_stitch_state",
      description:
        "Inspect current Panorama & Stitch Studio shots, ALIKED+LightGlue match counts, RANSAC inliers, reprojection RMS, seam mode, and IAT exposure leveling state.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.getSnapshot(),
    },
    {
      name: "configure_pano_stitch_workbench",
      description:
        "Switch panorama preset, seam blend mode (feather, wipe, diff, mesh), LightGlue confidence threshold, RANSAC threshold (px), or IAT exposure leveling toggle.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: PANO_PRESETS.map((p) => p.id),
          },
          seamMode: {
            type: "string",
            enum: SEAM_MODES.map((m) => m.id),
          },
          minConfidence: { type: "number", minimum: 0.05, maximum: 0.95 },
          ransacThreshPx: { type: "number", minimum: 0.5, maximum: 10.0 },
          iatExposureMatch: { type: "boolean" },
        },
      },
      execute: (input) => handlers.applySettings(input || {}),
    },
    {
      name: "export_pano_homography_json",
      description:
        "Return the computed 3x3 normalized projective homography matrices and pair RANSAC/IAT telemetry JSON for the stitched panorama.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.exportHomographyJson(),
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Ignore host implementations with narrower options support.
    }
  }

  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Canvas & Image Utilities (Browser Runtime) ───────────────────────────────

function decodeImageElement(url, fallbackUrl = null) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => {
      if (fallbackUrl && img.dataset.triedFallback !== "1") {
        img.dataset.triedFallback = "1";
        img.src = fallbackUrl;
        return;
      }
      reject(new Error(`Could not decode image: ${url}`));
    };
    img.src = url;
  });
}

function slicePresetShotCanvas(img, cfg) {
  const natW = img.naturalWidth || img.width;
  const natH = img.naturalHeight || img.height;
  const targetW = clamp(Math.round(natW * cfg.w), 320, 820);
  const targetH = clamp(Math.round(natH * cfg.h), 320, 820);
  const scaleX = targetW / (natW * cfg.w);
  const scaleY = targetH / (natH * cfg.h);
  const baseScale = Math.min(scaleX, scaleY);

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.save();
  if (cfg.exposure != null && Math.abs(cfg.exposure - 1) > 0.005) {
    ctx.filter = `brightness(${cfg.exposure})`;
  }
  ctx.translate(targetW / 2, targetH / 2);
  ctx.rotate(((cfg.rotDeg || 0) * Math.PI) / 180);
  const s = baseScale * (cfg.scale || 1);
  ctx.transform(s, 0, (cfg.skewX || 0) * baseScale, s, 0, 0);
  ctx.drawImage(img, -natW * cfg.cx, -natH * cfg.cy);
  ctx.restore();
  return canvas;
}

function resizeSourceToCanvas(source, maxSide = 900) {
  const sw = source.naturalWidth || source.width;
  const sh = source.naturalHeight || source.height;
  const scale = Math.min(1, maxSide / Math.max(sw, sh));
  const w = Math.max(32, Math.round(sw * scale));
  const h = Math.max(32, Math.round(sh * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, w, h);
  return canvas;
}

function extractShotBuffer(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const luma = computeShotLuminance(imgData.data, canvas.width, canvas.height);
  return {
    width: canvas.width,
    height: canvas.height,
    rgba: imgData.data,
    meanLuma: luma.meanLuma,
    rmsContrast: luma.rmsContrast,
  };
}

function blendOriginalWithIat(origCanvas, enhancedBmp, alpha) {
  const w = origCanvas.width;
  const h = origCanvas.height;
  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const ctx = out.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(origCanvas, 0, 0, w, h);
  ctx.save();
  ctx.globalAlpha = clamp(alpha, 0, 1);
  ctx.drawImage(enhancedBmp, 0, 0, w, h);
  ctx.restore();
  return out;
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

// ── Main Studio Initializer ──────────────────────────────────────────────────

export function initPanoStitch({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
}) {
  const $ = (id) => document.getElementById(id);

  initStudioBar?.();
  hydrateShowCode?.();

  const workspaceEl = $("workspaceFrame");
  const presetStripEl = $("presetStrip");
  const stitchPrimaryBtn = $("stitchPrimaryBtn");
  const openExportBtn = $("openExportBtn");

  const panoCanvas = $("panoCanvas");
  const panoCanvasFallback = $("panoCanvasFallback");
  const meshOverlaySvg = $("meshOverlaySvg");
  const stageMetaEl = $("stageMeta");
  const stageLegendNoteEl = $("stageLegendNote");

  const pairTabsEl = $("pairTabs");
  const corrMetaEl = $("corrMeta");
  const corrCanvas = $("corrCanvas");
  const corrCanvasFallback = $("corrCanvasFallback");
  const corrOverlaySvg = $("corrOverlaySvg");

  const studioStatusEl = $("studioStatus");
  const studioProgressEl = $("studioProgress");
  const creditLineEl = $("creditLine");

  const filmstripEl = $("shotFilmstrip");
  const filmstripMetaEl = $("filmstripMeta");
  const photoFileInput = $("photoFileInput");
  const resetPresetBtn = $("resetPresetBtn");

  const seamModeGridEl = $("seamModeGrid");
  const seamParamRowEl = $("seamParamRow");
  const seamParamLabelEl = $("seamParamLabel");
  const seamParamInput = $("seamParamInput");
  const seamParamOut = $("seamParamOut");
  const gainMatchBtn = $("gainMatchBtn");
  const cropInnerBtn = $("cropInnerBtn");

  const confInput = $("confInput");
  const confOut = $("confOut");
  const ransacInput = $("ransacInput");
  const ransacOut = $("ransacOut");
  const showKpBtn = $("showKpBtn");
  const showOutliersBtn = $("showOutliersBtn");

  const metricInliersEl = $("metricInliers");
  const metricRmsEl = $("metricRms");
  const metricOverlapDiffEl = $("metricOverlapDiff");
  const metricTransformEl = $("metricTransform");

  const iatToggleBtn = $("iatToggleBtn");
  const iatStatusNoteEl = $("iatStatusNote");

  const diagAlikedEl = $("diagAliked");
  const diagIatEl = $("diagIat");
  const diagInliersEl = $("diagInliers");
  const diagRmsEl = $("diagRms");
  const diagCanvasEl = $("diagCanvas");

  const exportDialog = $("exportDialog");
  const exportDialogPreview = $("exportDialogPreview");
  const exportDialogMeta = $("exportDialogMeta");
  const exportWebpQuality = $("exportWebpQuality");
  const exportJsonPre = $("exportJsonPre");
  const downloadPngBtn = $("downloadPngBtn");
  const downloadWebpBtn = $("downloadWebpBtn");
  const downloadJsonBtn = $("downloadJsonBtn");
  const copyJsonBtn = $("copyJsonBtn");

  // ── Reactive Studio State ──────────────────────────────────────────────────

  const alikedClient = new StageWorkerClient({
    label: "ALIKED + LightGlue",
    workerUrl: WORKER_URLS.aliked,
  });
  const iatClient = new StageWorkerClient({
    label: "IAT Exposure",
    workerUrl: WORKER_URLS.iat,
  });

  const state = {
    presetId: PANO_PRESETS[0].id,
    presetLabel: PANO_PRESETS[0].label,
    isCustomUpload: false,
    shots: [], // [{ id, label, origCanvas, activeCanvas, origBuf, activeBuf, iatApplied, iatDelta }]
    settings: { ...DEFAULT_SETTINGS },
    rawPairs: [], // ALIKED+LightGlue raw outputs per adjacent pair (score >= 0)
    pairFits: [], // RANSAC results per adjacent pair
    selectedPairIdx: 0,
    layout: null,
    composite: null,
    iatReport: { enabled: false, enhancedShots: [] },
    timingsMs: { alikedTotalMs: 0, iatTotalMs: 0, compositeMs: 0 },
    busy: false,
    pendingStitchAfterReady: false,
    pendingDownloadAfterCheck: false,
    epoch: 0,
    renderEpoch: 0,
    pack: null,
    alikedLoader: null,
    iatLoader: null,
  };

  function setStatus(message, tone = "") {
    studioStatusEl.textContent = message;
    studioStatusEl.classList.remove("ok", "err");
    if (tone === "ok") studioStatusEl.classList.add("ok");
    else if (tone === "err") studioStatusEl.classList.add("err");
  }

  function setProgress(pct) {
    if (pct == null || pct < 0) {
      studioProgressEl.hidden = true;
      studioProgressEl.value = 0;
    } else {
      studioProgressEl.hidden = false;
      studioProgressEl.value = clamp(Math.round(pct), 0, 100);
    }
  }

  function setToggleState(btn, pressed, onText = "ON", offText = "OFF") {
    btn.setAttribute("aria-pressed", pressed ? "true" : "false");
    const badge = btn.querySelector(".ps-toggle-state");
    if (badge) badge.textContent = pressed ? onText : offText;
  }

  function updatePrimaryButtonLabel() {
    if (state.busy) {
      stitchPrimaryBtn.disabled = true;
      return;
    }
    const hasEnough = state.shots.length >= MIN_SHOTS;
    stitchPrimaryBtn.disabled = !hasEnough;
    const alikedReady = alikedClient.ready;
    if (!alikedReady) {
      stitchPrimaryBtn.textContent = `Download & Stitch (~${CORE_PACK_SIZE_MB.toFixed(1)} MB)`;
    } else if (state.composite) {
      stitchPrimaryBtn.textContent = "Re-Stitch Panorama";
    } else {
      stitchPrimaryBtn.textContent = "Stitch Panorama";
    }
    openExportBtn.disabled = !state.composite || !state.layout?.ok;
  }

  // ── Render Shot Filmstrip ──────────────────────────────────────────────────

  function renderFilmstrip() {
    const refIdx = state.layout?.ok
      ? state.layout.refIdx
      : Math.floor((state.shots.length - 1) / 2);
    filmstripMetaEl.textContent = `${state.shots.length} shots · Ref #${refIdx + 1}`;
    const tiles = state.shots.map((shot, idx) => {
      const tile = document.createElement("div");
      tile.className = "ps-shot-tile";
      tile.dataset.ref = idx === refIdx ? "true" : "false";
      tile.dataset.iat = shot.iatApplied ? "true" : "false";

      const thumb = document.createElement("canvas");
      thumb.className = "ps-shot-canvas";
      thumb.width = 160;
      thumb.height = 120;
      thumb.setAttribute("aria-hidden", "true");
      const tctx = thumb.getContext("2d");
      tctx.drawImage(shot.activeCanvas, 0, 0, thumb.width, thumb.height);

      const meta = document.createElement("div");
      meta.className = "ps-shot-meta";
      const name = document.createElement("span");
      name.className = "ps-shot-name";
      name.textContent = `#${idx + 1} ${shot.label.replace(/^Shot \d+\s*·\s*/, "")}`;
      const badge = document.createElement("span");
      badge.className = "ps-shot-badge";
      if (shot.iatApplied) {
        badge.dataset.tone = "good";
        badge.textContent = `IAT ${shot.activeBuf.meanLuma.toFixed(2)}`;
      } else if (idx === refIdx) {
        badge.dataset.tone = "accent";
        badge.textContent = `Ref · L${shot.activeBuf.meanLuma.toFixed(2)}`;
      } else if (shot.activeBuf.meanLuma < 0.24) {
        badge.dataset.tone = "warn";
        badge.textContent = `Dark · L${shot.activeBuf.meanLuma.toFixed(2)}`;
      } else {
        badge.textContent = `L${shot.activeBuf.meanLuma.toFixed(2)}`;
      }
      meta.append(name, badge);
      tile.append(thumb, meta);

      if (state.isCustomUpload) {
        const actions = document.createElement("div");
        actions.className = "ps-shot-actions";
        const moveLeft = document.createElement("button");
        moveLeft.type = "button";
        moveLeft.className = "secondary";
        moveLeft.textContent = "←";
        moveLeft.disabled = idx === 0 || state.busy;
        moveLeft.setAttribute("aria-label", `Move Shot ${idx + 1} left`);
        moveLeft.addEventListener("click", () => moveShot(idx, idx - 1));

        const moveRight = document.createElement("button");
        moveRight.type = "button";
        moveRight.className = "secondary";
        moveRight.textContent = "→";
        moveRight.disabled = idx === state.shots.length - 1 || state.busy;
        moveRight.setAttribute("aria-label", `Move Shot ${idx + 1} right`);
        moveRight.addEventListener("click", () => moveShot(idx, idx + 1));

        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "secondary";
        removeBtn.textContent = "×";
        removeBtn.disabled = state.shots.length <= MIN_SHOTS || state.busy;
        removeBtn.setAttribute("aria-label", `Remove Shot ${idx + 1}`);
        removeBtn.addEventListener("click", () => removeShot(idx));

        actions.append(moveLeft, moveRight, removeBtn);
        tile.append(actions);
      }

      return tile;
    });
    filmstripEl.replaceChildren(...tiles);
  }

  function moveShot(fromIdx, toIdx) {
    if (state.busy || toIdx < 0 || toIdx >= state.shots.length) return;
    const [item] = state.shots.splice(fromIdx, 1);
    state.shots.splice(toIdx, 0, item);
    invalidateStitchResults();
    renderFilmstrip();
    renderUnstitchedPreview();
    if (alikedClient.ready) {
      void runNeuralStitchPipeline();
    }
  }

  function removeShot(idx) {
    if (state.busy || state.shots.length <= MIN_SHOTS) return;
    state.shots.splice(idx, 1);
    invalidateStitchResults();
    renderFilmstrip();
    renderUnstitchedPreview();
    if (alikedClient.ready) {
      void runNeuralStitchPipeline();
    }
  }

  function invalidateStitchResults() {
    state.rawPairs = [];
    state.pairFits = [];
    state.selectedPairIdx = 0;
    state.layout = null;
    state.composite = null;
    meshOverlaySvg.replaceChildren();
    corrOverlaySvg.replaceChildren();
    updatePrimaryButtonLabel();
    updateMetricsUI();
  }

  // ── Honest Pre-Stitch Preview (Before Neural Inference Runs) ───────────────

  function renderUnstitchedPreview() {
    if (state.shots.length === 0) return;
    const gap = 14;
    const targetH = 340;
    const widths = state.shots.map((s) =>
      Math.max(120, Math.round((s.activeBuf.width / s.activeBuf.height) * targetH)),
    );
    const totalW = widths.reduce((a, b) => a + b, 0) + gap * (state.shots.length + 1);
    const totalH = targetH + gap * 2 + 28;

    panoCanvas.width = totalW;
    panoCanvas.height = totalH;
    const ctx = panoCanvas.getContext("2d");
    ctx.fillStyle = "rgb(26 25 23)";
    ctx.fillRect(0, 0, totalW, totalH);

    let x = gap;
    state.shots.forEach((shot, i) => {
      const w = widths[i];
      ctx.drawImage(shot.activeCanvas, x, gap, w, targetH);
      ctx.strokeStyle = "rgb(140 180 255)";
      ctx.lineWidth = 2;
      ctx.strokeRect(x, gap, w, targetH);

      ctx.fillStyle = "rgb(249 248 244)";
      ctx.font = '600 14px "SF Mono", ui-monospace, monospace';
      ctx.fillText(
        `#${i + 1} ${shot.label.replace(/^Shot \d+\s*·\s*/, "")} (${shot.activeBuf.width}×${shot.activeBuf.height})`,
        x + 4,
        targetH + gap + 20,
      );
      x += w + gap;
    });

    meshOverlaySvg.replaceChildren();
    stageMetaEl.textContent = `${state.shots.length} unstitched shots ready · click ${
      alikedClient.ready ? "Stitch Panorama" : "Download & Stitch"
    }`;
    stageLegendNoteEl.textContent = "Previewing raw overlapping input shots (no synthetic stitch)";
    panoCanvasFallback.textContent = `Showing ${state.shots.length} overlapping unstitched shots from ${state.presetLabel}. Activate Stitch Panorama to run ALIKED keypoint extraction, LightGlue correspondence matching, and 8-DOF RANSAC homography warping locally in WebAssembly.`;

    renderPairTabs();
    renderCorrespondenceView();
  }

  // ── Pair Selector Tabs & Side-by-Side Correspondence SVG Overlay ───────────

  function renderPairTabs() {
    const pairCount = Math.max(0, state.shots.length - 1);
    if (state.selectedPairIdx >= pairCount) state.selectedPairIdx = 0;
    const buttons = [];
    for (let i = 0; i < pairCount; i++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ps-seg-btn";
      btn.setAttribute("aria-pressed", i === state.selectedPairIdx ? "true" : "false");
      const fit = state.pairFits[i];
      btn.textContent = fit?.ok
        ? `Shot ${i + 1} ↔ ${i + 2} (${fit.inlierCount})`
        : `Shot ${i + 1} ↔ ${i + 2}`;
      btn.addEventListener("click", () => {
        state.selectedPairIdx = i;
        renderPairTabs();
        renderCorrespondenceView();
        updateMetricsUI();
      });
      buttons.push(btn);
    }
    pairTabsEl.replaceChildren(...buttons);
  }

  function renderCorrespondenceView() {
    const idx = state.selectedPairIdx;
    const shotA = state.shots[idx];
    const shotB = state.shots[idx + 1];
    if (!shotA || !shotB) return;

    const gap = 16;
    const commonH = 360;
    const sA = commonH / shotA.activeBuf.height;
    const sB = commonH / shotB.activeBuf.height;
    const wA = Math.round(shotA.activeBuf.width * sA);
    const wB = Math.round(shotB.activeBuf.width * sB);
    const totalW = wA + gap + wB;

    corrCanvas.width = totalW;
    corrCanvas.height = commonH;
    const ctx = corrCanvas.getContext("2d");
    ctx.fillStyle = "rgb(26 25 23)";
    ctx.fillRect(0, 0, totalW, commonH);
    ctx.drawImage(shotA.activeCanvas, 0, 0, wA, commonH);
    ctx.drawImage(shotB.activeCanvas, wA + gap, 0, wB, commonH);

    corrOverlaySvg.setAttribute("viewBox", `0 0 ${totalW} ${commonH}`);
    const svgNodes = [];
    const raw = state.rawPairs[idx];
    const fit = state.pairFits[idx];

    if (raw && state.settings.showAllKeypoints) {
      const kpGroup = svgEl("g", { opacity: "0.45" });
      for (const kp of raw.keypointsA || []) {
        kpGroup.append(
          svgEl("circle", {
            cx: (kp[0] * sA).toFixed(1),
            cy: (kp[1] * sA).toFixed(1),
            r: "1.6",
            fill: "var(--accent)",
          }),
        );
      }
      for (const kp of raw.keypointsB || []) {
        kpGroup.append(
          svgEl("circle", {
            cx: (wA + gap + kp[0] * sB).toFixed(1),
            cy: (kp[1] * sB).toFixed(1),
            r: "1.6",
            fill: "var(--accent)",
          }),
        );
      }
      svgNodes.push(kpGroup);
    }

    if (fit) {
      if (state.settings.showOutliers && fit.outliers.length > 0) {
        const outGroup = svgEl("g", { opacity: "0.78" });
        const maxOut = fit.outliers.slice(0, 90);
        for (const m of maxOut) {
          const ax = m.a[0] * sA;
          const ay = m.a[1] * sA;
          const bx = wA + gap + m.b[0] * sB;
          const by = m.b[1] * sB;
          outGroup.append(
            svgEl("line", {
              x1: ax.toFixed(1),
              y1: ay.toFixed(1),
              x2: bx.toFixed(1),
              y2: by.toFixed(1),
              stroke: "var(--bad)",
              "stroke-width": "1.2",
            }),
          );
          outGroup.append(
            svgEl("rect", {
              x: (ax - 2.2).toFixed(1),
              y: (ay - 2.2).toFixed(1),
              width: "4.4",
              height: "4.4",
              fill: "var(--bad)",
            }),
          );
          outGroup.append(
            svgEl("rect", {
              x: (bx - 2.2).toFixed(1),
              y: (by - 2.2).toFixed(1),
              width: "4.4",
              height: "4.4",
              fill: "var(--bad)",
            }),
          );
        }
        svgNodes.push(outGroup);
      }

      if (fit.inliers.length > 0) {
        const inGroup = svgEl("g", { opacity: "0.86" });
        const sortedInliers = [...fit.inliers].sort((a, b) => b.score - a.score);
        const step = Math.max(1, Math.floor(sortedInliers.length / 130));
        for (let i = 0; i < sortedInliers.length; i += step) {
          const m = sortedInliers[i];
          const ax = m.a[0] * sA;
          const ay = m.a[1] * sA;
          const bx = wA + gap + m.b[0] * sB;
          const by = m.b[1] * sB;
          inGroup.append(
            svgEl("line", {
              x1: ax.toFixed(1),
              y1: ay.toFixed(1),
              x2: bx.toFixed(1),
              y2: by.toFixed(1),
              stroke: "var(--good)",
              "stroke-width": "1.4",
            }),
          );
          inGroup.append(
            svgEl("circle", {
              cx: ax.toFixed(1),
              cy: ay.toFixed(1),
              r: "2.4",
              fill: "var(--good)",
            }),
          );
          inGroup.append(
            svgEl("circle", {
              cx: bx.toFixed(1),
              cy: by.toFixed(1),
              r: "2.4",
              fill: "var(--good)",
            }),
          );
        }
        svgNodes.push(inGroup);
      }

      corrMetaEl.textContent = fit.ok
        ? `${fit.inlierCount} inliers · ${fit.outlierCount} outliers · RMS ${fit.rmsPx.toFixed(2)} px`
        : `${fit.filteredCount} matches · ${fit.reason}`;
      corrCanvasFallback.textContent = fit.ok
        ? `Side-by-side correspondence map for Shot ${idx + 1} and Shot ${idx + 2}: ${fit.inlierCount} RANSAC inlier threads and ${fit.outlierCount} outlier threads from ${fit.rawCount} raw LightGlue correspondences (RMS reprojection error ${fit.rmsPx.toFixed(2)} px).`
        : `Side-by-side pair Shot ${idx + 1} and Shot ${idx + 2}: ${fit.reason}`;
    } else {
      corrMetaEl.textContent = `Shot ${idx + 1} ↔ Shot ${idx + 2} · awaiting ALIKED+LightGlue`;
      corrCanvasFallback.textContent = `Side-by-side pair preview of Shot ${idx + 1} and Shot ${idx + 2} awaiting ALIKED keypoint extraction and LightGlue correspondence matching.`;
    }

    corrOverlaySvg.replaceChildren(...svgNodes);
  }

  // ── Panorama Stage Overlay Mesh & Wipe Rendering ───────────────────────────

  function renderStageOverlay() {
    const layout = state.layout;
    const comp = state.composite;
    if (!layout?.ok || !comp) {
      meshOverlaySvg.replaceChildren();
      return;
    }

    const crop = state.settings.cropInnerRect
      ? comp.innerCrop
      : { x: 0, y: 0, width: comp.width, height: comp.height };

    meshOverlaySvg.setAttribute("viewBox", `${crop.x} ${crop.y} ${crop.width} ${crop.height}`);
    const nodes = [];

    if (state.settings.seamMode === "wipe") {
      for (const linePos of comp.seamLines || []) {
        const isHoriz = layout.axis === "horizontal";
        nodes.push(
          svgEl("line", {
            x1: isHoriz ? linePos.toFixed(1) : "0",
            y1: isHoriz ? "0" : linePos.toFixed(1),
            x2: isHoriz ? linePos.toFixed(1) : String(comp.width),
            y2: isHoriz ? String(comp.height) : linePos.toFixed(1),
            stroke: "var(--accent)",
            "stroke-width": String(Math.max(2, comp.width / 320)),
          }),
        );
      }
    } else if (state.settings.seamMode === "mesh") {
      const shotSizes = state.shots.map((s) => ({ width: s.activeBuf.width, height: s.activeBuf.height }));
      const meshes = buildWarpedMeshOverlayData(shotSizes, layout, 4);
      const strokes = ["var(--accent)", "var(--good)", "var(--warn)", "var(--bad)"];
      const sw = Math.max(1.5, comp.width / 520);

      for (const m of meshes) {
        const color = strokes[m.shotIndex % strokes.length];
        for (const poly of m.lines) {
          const pts = poly.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
          nodes.push(
            svgEl("polyline", {
              points: pts,
              fill: "none",
              stroke: color,
              "stroke-width": (sw * 0.7).toFixed(2),
              opacity: "0.65",
            }),
          );
        }
        const quadPts = m.quad.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
        nodes.push(
          svgEl("polygon", {
            points: quadPts,
            fill: "none",
            stroke: color,
            "stroke-width": (sw * 1.9).toFixed(2),
          }),
        );
        const labelBg = svgEl("rect", {
          x: (m.center[0] - 46).toFixed(1),
          y: (m.center[1] - 13).toFixed(1),
          width: "92",
          height: "24",
          rx: "5",
          fill: "rgb(21 20 18 / 0.82)",
          stroke: color,
          "stroke-width": "1.5",
        });
        const labelTxt = svgEl("text", {
          x: m.center[0].toFixed(1),
          y: (m.center[1] + 4).toFixed(1),
          "text-anchor": "middle",
          fill: "rgb(249 248 244)",
          "font-size": "12",
          "font-family": "ui-monospace, monospace",
          "font-weight": "600",
        });
        labelTxt.textContent = m.isRef ? `Shot ${m.shotIndex + 1} (Ref)` : `Shot ${m.shotIndex + 1}`;
        nodes.push(labelBg, labelTxt);
      }

      // Draw projected RANSAC inlier anchor pins for the selected pair
      const fit = state.pairFits[state.selectedPairIdx];
      if (fit?.ok && fit.inliers.length > 0) {
        const HtoCanvas = layout.shotToCanvas[state.selectedPairIdx];
        const step = Math.max(1, Math.floor(fit.inliers.length / 70));
        for (let i = 0; i < fit.inliers.length; i += step) {
          const p = applyHomography(HtoCanvas, fit.inliers[i].a);
          nodes.push(
            svgEl("circle", {
              cx: p[0].toFixed(1),
              cy: p[1].toFixed(1),
              r: String(Math.max(2.6, comp.width / 340)),
              fill: "var(--good)",
              stroke: "rgb(21 20 18)",
              "stroke-width": "1",
            }),
          );
        }
      }
    }

    meshOverlaySvg.replaceChildren(...nodes);
  }

  function paintCompositeToStage() {
    const comp = state.composite;
    const layout = state.layout;
    if (!comp || !layout?.ok) return;

    const fullCanvas = document.createElement("canvas");
    fullCanvas.width = comp.width;
    fullCanvas.height = comp.height;
    fullCanvas.getContext("2d").putImageData(new ImageData(comp.rgba, comp.width, comp.height), 0, 0);

    const crop = state.settings.cropInnerRect
      ? comp.innerCrop
      : { x: 0, y: 0, width: comp.width, height: comp.height };

    panoCanvas.width = crop.width;
    panoCanvas.height = crop.height;
    const ctx = panoCanvas.getContext("2d");
    ctx.clearRect(0, 0, crop.width, crop.height);
    ctx.drawImage(fullCanvas, crop.x, crop.y, crop.width, crop.height, 0, 0, crop.width, crop.height);

    const modeInfo = getSeamMode(state.settings.seamMode);
    stageMetaEl.textContent = `${crop.width}×${crop.height} px · ${modeInfo.label} · ${layout.axis}`;
    stageLegendNoteEl.textContent =
      state.settings.seamMode === "diff"
        ? `Mean overlap ΔRGB: ${comp.stats.meanOverlapDiffRgb.toFixed(1)} (indigo = 0 error, amber/red = mismatch)`
        : state.settings.seamMode === "wipe"
        ? `Drag across panorama or use Wipe slider (${Math.round(state.settings.wipeRatio * 100)}%) to inspect seam`
        : state.settings.seamMode === "mesh"
        ? `Showing 4×4 projective warp grids & Shot ${state.selectedPairIdx + 1}↔${state.selectedPairIdx + 2} inlier anchors`
        : `${Math.round(comp.stats.overlapRatio * 100)}% overlap blended · ${state.timingsMs.compositeMs} ms`;

    panoCanvasFallback.textContent = `Stitched ${state.shots.length}-shot ${layout.axis} panorama (${crop.width} by ${crop.height} pixels) rendered in ${modeInfo.label} mode with ${comp.stats.meanOverlapDiffRgb.toFixed(1)} mean overlap RGB difference.`;
    renderStageOverlay();
  }

  // ── Metrics & Diagnostic Telemetry UI ──────────────────────────────────────

  function updateMetricsUI() {
    const fit = state.pairFits[state.selectedPairIdx];
    const totalInliers = state.pairFits.reduce((s, f) => s + (f?.inlierCount || 0), 0);
    const totalFiltered = state.pairFits.reduce((s, f) => s + (f?.filteredCount || 0), 0);

    if (fit?.ok) {
      metricInliersEl.textContent = `${fit.inlierCount} / ${fit.filteredCount}`;
      metricRmsEl.textContent = `${fit.rmsPx.toFixed(2)} px`;
      const d = fit.diagnostics;
      metricTransformEl.textContent = d ? `${d.rotationDeg >= 0 ? "+" : ""}${d.rotationDeg}° · ${d.scale.toFixed(2)}×` : "—";
    } else if (fit) {
      metricInliersEl.textContent = `0 / ${fit.filteredCount}`;
      metricRmsEl.textContent = "Unconverged";
      metricTransformEl.textContent = "—";
    } else {
      metricInliersEl.textContent = "Not run";
      metricRmsEl.textContent = "—";
      metricTransformEl.textContent = "—";
    }

    if (state.composite) {
      metricOverlapDiffEl.textContent = `Δ${state.composite.stats.meanOverlapDiffRgb.toFixed(1)} RGB`;
    } else {
      metricOverlapDiffEl.textContent = "—";
    }

    diagAlikedEl.textContent =
      state.timingsMs.alikedTotalMs > 0
        ? `${state.timingsMs.alikedTotalMs} ms (${state.rawPairs.length} pairs)`
        : alikedClient.ready
        ? "Ready (WASM)"
        : "Not loaded";

    if (state.iatReport.enabled && state.iatReport.enhancedShots.length > 0) {
      const first = state.iatReport.enhancedShots[0];
      diagIatEl.textContent = `${state.timingsMs.iatTotalMs} ms · L ${first.inLuma.toFixed(2)}→${first.outLuma.toFixed(2)}`;
    } else {
      diagIatEl.textContent = iatClient.ready ? "Standby (WASM)" : "Optional (0.42 MB)";
    }

    diagInliersEl.textContent = totalFiltered > 0 ? `${totalInliers} / ${totalFiltered}` : "—";
    const okFits = state.pairFits.filter((f) => f?.ok && Number.isFinite(f.rmsPx));
    diagRmsEl.textContent =
      okFits.length > 0
        ? `${(okFits.reduce((s, f) => s + f.rmsPx, 0) / okFits.length).toFixed(2)} px avg`
        : "—";
    diagCanvasEl.textContent = state.layout?.ok
      ? `${state.layout.outWidth}×${state.layout.outHeight} px`
      : "Unstitched";
  }

  function updateSeamParamControl() {
    const mode = state.settings.seamMode;
    if (mode === "wipe") {
      seamParamRowEl.hidden = false;
      seamParamLabelEl.textContent = "Seam Wipe Cut";
      seamParamInput.min = "5";
      seamParamInput.max = "95";
      seamParamInput.step = "1";
      seamParamInput.value = String(Math.round(state.settings.wipeRatio * 100));
      seamParamOut.textContent = `${Math.round(state.settings.wipeRatio * 100)}%`;
    } else if (mode === "feather") {
      seamParamRowEl.hidden = false;
      seamParamLabelEl.textContent = "Feather Width";
      seamParamInput.min = "10";
      seamParamInput.max = "100";
      seamParamInput.step = "5";
      seamParamInput.value = String(Math.round(state.settings.featherSoftness * 100));
      seamParamOut.textContent = `${Math.round(state.settings.featherSoftness * 100)}%`;
    } else {
      seamParamRowEl.hidden = true;
    }
  }

  // ── Real-Time Re-Solve & Re-Composite (Zero Re-Inference on Slider Tweaks) ─

  async function recomputeGeometryAndComposite({ reSolveRansac = true } = {}) {
    if (state.rawPairs.length !== state.shots.length - 1 || state.shots.length < MIN_SHOTS) {
      return;
    }
    const myPipelineEpoch = state.epoch;
    const myRenderEpoch = ++state.renderEpoch;

    if (reSolveRansac) {
      state.pairFits = state.rawPairs.map((raw, idx) =>
        estimateHomographyRansac(raw.pairs, {
          minConfidence: state.settings.minConfidence,
          ransacThreshPx: state.settings.ransacThreshPx,
          seed: 20260720 + idx * 97,
        }),
      );
      renderPairTabs();
      renderCorrespondenceView();
    }

    const shotSizes = state.shots.map((s) => ({
      width: s.activeBuf.width,
      height: s.activeBuf.height,
    }));
    const layout = chainPanoramaHomographies(shotSizes, state.pairFits, {
      maxOutSide: PREVIEW_MAX_SIDE,
    });
    state.layout = layout;
    renderFilmstrip();

    if (!layout.ok) {
      state.composite = null;
      renderUnstitchedPreview();
      updateMetricsUI();
      updatePrimaryButtonLabel();
      setStatus(`Alignment warning: ${layout.reason}`, "err");
      return;
    }

    const t0 = performance.now();
    const comp = await compositePanoramaBuffers(
      state.shots.map((s) => s.activeBuf),
      layout,
      {
        seamMode: state.settings.seamMode,
        featherSoftness: state.settings.featherSoftness,
        wipeRatio: state.settings.wipeRatio,
        gainCompensation: state.settings.gainCompensation,
        yieldFn: yieldToMain,
        yieldEveryRows: 48,
      },
    );
    if (myRenderEpoch !== state.renderEpoch || myPipelineEpoch !== state.epoch) return;

    state.composite = comp;
    state.timingsMs.compositeMs = Math.round(performance.now() - t0);
    paintCompositeToStage();
    updateMetricsUI();
    updatePrimaryButtonLabel();
  }

  // ── Full Neural Pipeline: Optional Stage 2 IAT -> Stage 1 ALIKED+LightGlue ─

  async function applyIatExposureStageIfEnabled(myEpoch) {
    if (!state.settings.iatExposureMatch) {
      for (const shot of state.shots) {
        shot.activeCanvas = shot.origCanvas;
        shot.activeBuf = shot.origBuf;
        shot.iatApplied = false;
        shot.iatDelta = null;
      }
      state.iatReport = { enabled: false, enhancedShots: [] };
      state.timingsMs.iatTotalMs = 0;
      iatStatusNoteEl.textContent =
        "Off — toggle on to recover dark or underexposed shots with IAT (0.42 MB CPU WASM) before matching.";
      renderFilmstrip();
      return;
    }

    if (!iatClient.ready) {
      setStatus("Loading Stage 2 IAT Exposure model (~0.42 MB CPU WASM)…");
      if (state.iatLoader) {
        await state.iatLoader.triggerPrimaryAction();
      } else {
        await iatClient.load();
      }
    }
    if (myEpoch !== state.epoch) return;

    const origLumas = state.shots.map((s) => s.origBuf.meanLuma);
    const { targetLuma, indices } = selectShotsForIatLeveling(origLumas);
    const enhancedLog = [];
    const tIatStart = performance.now();

    for (let i = 0; i < state.shots.length; i++) {
      const shot = state.shots[i];
      if (!indices.includes(i)) {
        shot.activeCanvas = shot.origCanvas;
        shot.activeBuf = shot.origBuf;
        shot.iatApplied = false;
        shot.iatDelta = null;
        continue;
      }
      setStatus(`Stage 2 IAT · recovering shadow exposure on Shot ${i + 1}…`);
      const bmp = await createImageBitmap(shot.origCanvas);
      const res = await iatClient.request({ type: "run", bitmap: bmp, opts: { maxSide: 512 } }, [bmp]);
      if (myEpoch !== state.epoch) {
        res.enhancedBmp?.close?.();
        res.gainBmp?.close?.();
        return;
      }
      const blendAlpha = computeAdaptiveIatBlend(res.inLuma, res.outLuma, targetLuma);
      const leveledCanvas = blendOriginalWithIat(shot.origCanvas, res.enhancedBmp, blendAlpha);
      res.enhancedBmp?.close?.();
      res.gainBmp?.close?.();

      const leveledBuf = extractShotBuffer(leveledCanvas);
      shot.activeCanvas = leveledCanvas;
      shot.activeBuf = leveledBuf;
      shot.iatApplied = true;
      shot.iatDelta = {
        shotIndex: i,
        inLuma: Number(res.inLuma.toFixed(4)),
        rawIatLuma: Number(res.outLuma.toFixed(4)),
        outLuma: leveledBuf.meanLuma,
        blendAlpha,
        ms: res.ms,
      };
      enhancedLog.push(shot.iatDelta);
    }

    state.timingsMs.iatTotalMs = Math.round(performance.now() - tIatStart);
    state.iatReport = { enabled: true, targetLuma, enhancedShots: enhancedLog };
    const summary = enhancedLog
      .map((e) => `Shot ${e.shotIndex + 1} (${e.inLuma.toFixed(2)}→${e.outLuma.toFixed(2)})`)
      .join(", ");
    iatStatusNoteEl.textContent = `IAT active (${state.timingsMs.iatTotalMs} ms): leveled ${summary}.`;
    renderFilmstrip();
  }

  async function runNeuralStitchPipeline() {
    if (state.shots.length < MIN_SHOTS) {
      setStatus("Add at least 2 overlapping photos to stitch a panorama.", "err");
      return;
    }
    if (!alikedClient.ready) {
      state.pendingStitchAfterReady = true;
      const snap = state.pack?.getSnapshot?.();
      if (snap?.state === "checking") {
        state.pendingDownloadAfterCheck = true;
        setStatus("Checking local browser cache before downloading models…");
        return;
      }
      if (snap?.state === "busy") {
        setStatus(snap.statusText || `Downloading on-device models (~${CORE_PACK_SIZE_MB.toFixed(1)} MB CPU WASM)…`);
        return;
      }
      setStatus(`Downloading on-device models (~${CORE_PACK_SIZE_MB.toFixed(1)} MB CPU WASM)…`);
      if (state.pack) {
        void state.pack.triggerPrimaryAction();
      } else if (state.alikedLoader) {
        void state.alikedLoader.triggerPrimaryAction();
      }
      return;
    }

    const myEpoch = ++state.epoch;
    state.busy = true;
    state.pendingStitchAfterReady = false;
    updatePrimaryButtonLabel();
    setProgress(5);

    try {
      await applyIatExposureStageIfEnabled(myEpoch);
      if (myEpoch !== state.epoch) return;

      const pairCount = state.shots.length - 1;
      const rawPairs = [];
      const tAliked0 = performance.now();

      for (let i = 0; i < pairCount; i++) {
        setStatus(
          `Stage 1 ALIKED + LightGlue · matching Shot ${i + 1} ↔ Shot ${i + 2} (${i + 1}/${pairCount})…`,
        );
        setProgress(15 + Math.round((i / pairCount) * 65));
        const bmpA = await createImageBitmap(state.shots[i].activeCanvas);
        const bmpB = await createImageBitmap(state.shots[i + 1].activeCanvas);
        const res = await alikedClient.request(
          { type: "run", bitmapA: bmpA, bitmapB: bmpB, opts: { minScore: 0 } },
          [bmpA, bmpB],
        );
        if (myEpoch !== state.epoch) return;
        rawPairs.push(res);
      }

      state.rawPairs = rawPairs;
      state.timingsMs.alikedTotalMs = Math.round(performance.now() - tAliked0);
      setProgress(86);
      setStatus("Solving 8-DOF RANSAC homographies & warping panorama…");
      await yieldToMain();
      if (myEpoch !== state.epoch) return;

      state.busy = false;
      await recomputeGeometryAndComposite({ reSolveRansac: true });
      if (myEpoch !== state.epoch) return;

      if (state.layout?.ok && state.composite) {
        const totalInliers = state.pairFits.reduce((s, f) => s + (f?.inlierCount || 0), 0);
        const avgRms =
          state.pairFits.reduce((s, f) => s + (f?.rmsPx || 0), 0) / Math.max(1, state.pairFits.length);
        setStatus(
          `Stitched ${state.shots.length}-shot panorama (${state.composite.width}×${state.composite.height} px) · ${totalInliers} RANSAC inliers · ${avgRms.toFixed(2)} px RMS in ${state.timingsMs.alikedTotalMs} ms.`,
          "ok",
        );
      }
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stitch failed: ${err?.message || err}`, "err");
      }
    } finally {
      if (myEpoch === state.epoch) {
        state.busy = false;
        setProgress(-1);
        updatePrimaryButtonLabel();
      }
    }
  }

  // ── Preset Loading & Custom Multi-Photo Ingestion ──────────────────────────

  async function loadPresetById(presetId, { autoStitchIfReady = false } = {}) {
    const preset = getPanoPreset(presetId);
    const myEpoch = ++state.epoch;
    state.presetId = preset.id;
    state.presetLabel = preset.label;
    state.isCustomUpload = false;

    for (const btn of presetStripEl.querySelectorAll(".ps-preset-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.presetId === preset.id ? "true" : "false");
    }

    setStatus(`Slicing ${preset.shots.length} overlapping frames from ${preset.label}…`);
    try {
      const img = await decodeImageElement(preset.src, preset.fallbackSrc);
      if (myEpoch !== state.epoch) return;

      state.shots = preset.shots.map((cfg, i) => {
        const origCanvas = slicePresetShotCanvas(img, cfg);
        const origBuf = extractShotBuffer(origCanvas);
        return {
          id: `${preset.id}-${i}`,
          label: cfg.label,
          origCanvas,
          activeCanvas: origCanvas,
          origBuf,
          activeBuf: origBuf,
          iatApplied: false,
          iatDelta: null,
        };
      });

      creditLineEl.textContent = `Source photo: ${preset.attribution} · ALIKED (BSD-3-Clause) + LightGlue (Apache-2.0) + IAT (Apache-2.0) · 100% on-device CPU WASM.`;
      invalidateStitchResults();
      renderFilmstrip();
      renderUnstitchedPreview();

      if (preset.recommendedIat && !state.settings.iatExposureMatch) {
        iatStatusNoteEl.textContent =
          "Tip: Shot 2 is severely underexposed — toggle IAT Exposure Leveling ON to recover shadow detail.";
      } else if (!state.settings.iatExposureMatch) {
        iatStatusNoteEl.textContent =
          "Off — toggle on to recover dark or underexposed shots with IAT (0.42 MB CPU WASM) before matching.";
      }

      if (autoStitchIfReady && alikedClient.ready) {
        await runNeuralStitchPipeline();
      } else {
        setStatus(
          alikedClient.ready
            ? `${preset.label} (${state.shots.length} shots) ready. Click Stitch Panorama.`
            : `${preset.label} (${state.shots.length} overlapping shots sliced client-side). Click Download & Stitch (~${CORE_PACK_SIZE_MB.toFixed(1)} MB) to run ALIKED + LightGlue locally.`,
        );
      }
    } catch (err) {
      setStatus(`Could not load preset: ${err?.message || err}`, "err");
    }
  }

  async function ingestUserFiles(fileList) {
    const valid = [...(fileList || [])].filter(
      (f) => f && (!f.type || f.type.startsWith("image/")) && f.size <= MAX_UPLOAD_BYTES,
    );
    if (valid.length === 0) {
      setStatus("Please choose 2 to 4 local image files (PNG, JPG, WebP, or AVIF under 25 MB).", "err");
      return;
    }

    const myEpoch = ++state.epoch;
    const loaded = [];
    for (let i = 0; i < Math.min(valid.length, MAX_SHOTS); i++) {
      const f = valid[i];
      const objUrl = URL.createObjectURL(f);
      try {
        const img = await decodeImageElement(objUrl);
        if (myEpoch !== state.epoch) return;
        const origCanvas = resizeSourceToCanvas(img, 960);
        const origBuf = extractShotBuffer(origCanvas);
        loaded.push({
          id: `upload-${Date.now()}-${i}`,
          label: f.name.replace(/\.[^.]+$/, "").slice(0, 26) || `Photo ${i + 1}`,
          origCanvas,
          activeCanvas: origCanvas,
          origBuf,
          activeBuf: origBuf,
          iatApplied: false,
          iatDelta: null,
        });
      } finally {
        URL.revokeObjectURL(objUrl);
      }
    }

    if (loaded.length === 1 && state.isCustomUpload && state.shots.length < MAX_SHOTS) {
      state.shots.push(loaded[0]);
    } else if (loaded.length === 1 && !state.isCustomUpload) {
      setStatus("Select or drop 2 to 4 overlapping photos together to stitch a custom panorama.", "err");
      return;
    } else {
      state.shots = loaded.slice(0, MAX_SHOTS);
      state.isCustomUpload = true;
      state.presetId = "custom-upload";
      state.presetLabel = `Custom Upload (${state.shots.length} photos)`;
      for (const btn of presetStripEl.querySelectorAll(".ps-preset-btn")) {
        btn.setAttribute("aria-pressed", "false");
      }
      creditLineEl.textContent =
        "Local user photos processed strictly in-browser (zero uploads) · ALIKED (BSD-3-Clause) + LightGlue (Apache-2.0) + IAT (Apache-2.0).";
    }

    invalidateStitchResults();
    renderFilmstrip();
    renderUnstitchedPreview();
    setStatus(
      `Loaded ${state.shots.length} local photo${state.shots.length > 1 ? "s" : ""}. ${
        alikedClient.ready ? "Stitching…" : "Click Download & Stitch to align and blend."
      }`,
    );
    if (alikedClient.ready && state.shots.length >= MIN_SHOTS) {
      void runNeuralStitchPipeline();
    }
  }

  // ── Full-Res Export Dialog (<dialog closedby="any">) ───────────────────────

  function refreshExportDialogPreview() {
    if (!state.composite || !state.layout?.ok) return;
    exportDialogPreview.width = panoCanvas.width;
    exportDialogPreview.height = panoCanvas.height;
    exportDialogPreview.getContext("2d").drawImage(panoCanvas, 0, 0);

    const jsonText = buildCurrentHomographyJson();
    exportJsonPre.textContent = jsonText;
    exportDialogMeta.textContent = `Preview ${panoCanvas.width}×${panoCanvas.height} px · Full-res export up to ${Math.min(EXPORT_MAX_SIDE, Math.max(state.layout.rawWidth, state.layout.rawHeight))} px long edge · ${state.shots.length} shots`;
  }

  function buildCurrentHomographyJson() {
    return buildHomographyExportJson({
      presetId: state.presetId,
      presetLabel: state.presetLabel,
      shotCount: state.shots.length,
      shotLabels: state.shots.map((s) => s.label),
      shotSizes: state.shots.map((s) => ({ width: s.activeBuf.width, height: s.activeBuf.height })),
      settings: state.settings,
      pairResults: state.pairFits,
      layout: state.layout,
      compositeStats: state.composite?.stats,
      iatReport: state.iatReport,
      timingsMs: state.timingsMs,
    });
  }

  async function renderFullResExportCanvas() {
    const shotSizes = state.shots.map((s) => ({
      width: s.activeBuf.width,
      height: s.activeBuf.height,
    }));
    const fullLayout = chainPanoramaHomographies(shotSizes, state.pairFits, {
      maxOutSide: EXPORT_MAX_SIDE,
    });
    if (!fullLayout.ok) {
      throw new Error(fullLayout.reason || "Could not build full-resolution layout");
    }
    const fullComp = await compositePanoramaBuffers(
      state.shots.map((s) => s.activeBuf),
      fullLayout,
      {
        seamMode: state.settings.seamMode === "mesh" ? "feather" : state.settings.seamMode,
        featherSoftness: state.settings.featherSoftness,
        wipeRatio: state.settings.wipeRatio,
        gainCompensation: state.settings.gainCompensation,
        yieldFn: yieldToMain,
        yieldEveryRows: 48,
      },
    );
    const rawCanvas = document.createElement("canvas");
    rawCanvas.width = fullComp.width;
    rawCanvas.height = fullComp.height;
    rawCanvas.getContext("2d").putImageData(new ImageData(fullComp.rgba, fullComp.width, fullComp.height), 0, 0);

    const crop = state.settings.cropInnerRect
      ? fullComp.innerCrop
      : { x: 0, y: 0, width: fullComp.width, height: fullComp.height };
    const outCanvas = document.createElement("canvas");
    outCanvas.width = crop.width;
    outCanvas.height = crop.height;
    outCanvas
      .getContext("2d")
      .drawImage(rawCanvas, crop.x, crop.y, crop.width, crop.height, 0, 0, crop.width, crop.height);
    return outCanvas;
  }

  async function exportPanoramaImage(mime, ext) {
    if (!state.composite || !state.layout?.ok) return;
    downloadPngBtn.disabled = true;
    downloadWebpBtn.disabled = true;
    try {
      setStatus(`Rendering full-resolution ${ext.toUpperCase()} panorama…`);
      await yieldToMain();
      const canvas = await renderFullResExportCanvas();
      const quality = mime === "image/webp" ? Number(exportWebpQuality.value) || 0.92 : undefined;
      const blob = await new Promise((resolve, reject) => {
        canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error(`Browser failed to encode ${ext}`))),
          mime,
          quality,
        );
      });
      const slug = (state.presetId || "panorama").replace(/[^a-z0-9-]+/gi, "-");
      triggerBlobDownload(blob, `pano-stitch-${slug}-${canvas.width}x${canvas.height}.${ext}`);
      setStatus(`Exported ${canvas.width}×${canvas.height} px ${ext.toUpperCase()} panorama.`, "ok");
    } catch (err) {
      setStatus(`Export failed: ${err?.message || err}`, "err");
    } finally {
      downloadPngBtn.disabled = false;
      downloadWebpBtn.disabled = false;
    }
  }

  // ── Build Preset Buttons, Seam Buttons & Wire Controls ─────────────────────

  presetStripEl.replaceChildren(
    ...PANO_PRESETS.map((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ps-preset-btn";
      btn.dataset.presetId = preset.id;
      btn.setAttribute("aria-pressed", preset.id === state.presetId ? "true" : "false");
      const title = document.createElement("span");
      title.className = "ps-preset-name";
      title.textContent = preset.label;
      const sub = document.createElement("span");
      sub.className = "ps-preset-sub";
      sub.textContent = preset.subtitle;
      btn.append(title, sub);
      btn.addEventListener("click", () => {
        if (!state.busy) void loadPresetById(preset.id, { autoStitchIfReady: true });
      });
      return btn;
    }),
  );

  seamModeGridEl.replaceChildren(
    ...SEAM_MODES.map((mode) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ps-seam-btn";
      btn.dataset.seamMode = mode.id;
      btn.setAttribute("aria-pressed", mode.id === state.settings.seamMode ? "true" : "false");
      const strong = document.createElement("strong");
      strong.textContent = mode.label;
      const desc = document.createElement("span");
      desc.textContent = mode.short;
      btn.append(strong, desc);
      btn.addEventListener("click", () => {
        state.settings.seamMode = mode.id;
        for (const el of seamModeGridEl.querySelectorAll(".ps-seam-btn")) {
          el.setAttribute("aria-pressed", el.dataset.seamMode === mode.id ? "true" : "false");
        }
        updateSeamParamControl();
        if (state.rawPairs.length > 0) {
          void recomputeGeometryAndComposite({ reSolveRansac: false });
        }
      });
      return btn;
    }),
  );

  updateSeamParamControl();

  stitchPrimaryBtn.addEventListener("click", () => {
    void runNeuralStitchPipeline();
  });

  seamParamInput.addEventListener("input", () => {
    const pct = Number(seamParamInput.value);
    seamParamOut.textContent = `${pct}%`;
    if (state.settings.seamMode === "wipe") {
      state.settings.wipeRatio = pct / 100;
    } else {
      state.settings.featherSoftness = pct / 100;
    }
    if (state.rawPairs.length > 0) {
      void recomputeGeometryAndComposite({ reSolveRansac: false });
    }
  });

  // Interactive pointer drag & keyboard scrub on panorama canvas in Hard Cut Wipe mode
  let draggingWipe = false;
  function updateWipeFromPointer(e) {
    if (state.settings.seamMode !== "wipe" || !state.layout?.ok) return;
    const rect = panoCanvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const ratio =
      state.layout.axis === "horizontal"
        ? clamp((e.clientX - rect.left) / rect.width, 0.05, 0.95)
        : clamp((e.clientY - rect.top) / rect.height, 0.05, 0.95);
    state.settings.wipeRatio = ratio;
    const pct = Math.round(ratio * 100);
    seamParamInput.value = String(pct);
    seamParamOut.textContent = `${pct}%`;
    void recomputeGeometryAndComposite({ reSolveRansac: false });
  }
  panoCanvas.addEventListener("pointerdown", (e) => {
    if (state.settings.seamMode !== "wipe" || !state.layout?.ok) return;
    draggingWipe = true;
    panoCanvas.setPointerCapture?.(e.pointerId);
    updateWipeFromPointer(e);
  });
  panoCanvas.addEventListener("pointermove", (e) => {
    if (!draggingWipe) return;
    updateWipeFromPointer(e);
  });
  panoCanvas.addEventListener("pointerup", () => {
    draggingWipe = false;
  });
  panoCanvas.addEventListener("pointercancel", () => {
    draggingWipe = false;
  });
  panoCanvas.addEventListener("keydown", (e) => {
    if (state.settings.seamMode !== "wipe" || !state.layout?.ok) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const delta = e.key === "ArrowLeft" ? -0.04 : 0.04;
      state.settings.wipeRatio = clamp(state.settings.wipeRatio + delta, 0.05, 0.95);
      const pct = Math.round(state.settings.wipeRatio * 100);
      seamParamInput.value = String(pct);
      seamParamOut.textContent = `${pct}%`;
      void recomputeGeometryAndComposite({ reSolveRansac: false });
    }
  });

  confInput.addEventListener("input", () => {
    const val = Number(confInput.value) / 100;
    state.settings.minConfidence = val;
    confOut.textContent = val.toFixed(2);
    if (state.rawPairs.length > 0) {
      void recomputeGeometryAndComposite({ reSolveRansac: true });
    }
  });

  ransacInput.addEventListener("input", () => {
    const val = Number(ransacInput.value) / 4;
    state.settings.ransacThreshPx = val;
    ransacOut.textContent = `${val.toFixed(2)} px`;
    if (state.rawPairs.length > 0) {
      void recomputeGeometryAndComposite({ reSolveRansac: true });
    }
  });

  gainMatchBtn.addEventListener("click", () => {
    state.settings.gainCompensation = !state.settings.gainCompensation;
    setToggleState(gainMatchBtn, state.settings.gainCompensation);
    if (state.rawPairs.length > 0) {
      void recomputeGeometryAndComposite({ reSolveRansac: false });
    }
  });

  cropInnerBtn.addEventListener("click", () => {
    state.settings.cropInnerRect = !state.settings.cropInnerRect;
    setToggleState(cropInnerBtn, state.settings.cropInnerRect);
    if (state.composite) {
      paintCompositeToStage();
    }
  });

  showKpBtn.addEventListener("click", () => {
    state.settings.showAllKeypoints = !state.settings.showAllKeypoints;
    setToggleState(showKpBtn, state.settings.showAllKeypoints);
    renderCorrespondenceView();
  });

  showOutliersBtn.addEventListener("click", () => {
    state.settings.showOutliers = !state.settings.showOutliers;
    setToggleState(showOutliersBtn, state.settings.showOutliers);
    renderCorrespondenceView();
  });

  iatToggleBtn.addEventListener("click", () => {
    if (state.busy) return;
    state.settings.iatExposureMatch = !state.settings.iatExposureMatch;
    setToggleState(iatToggleBtn, state.settings.iatExposureMatch);
    if (alikedClient.ready) {
      void runNeuralStitchPipeline();
    } else {
      iatStatusNoteEl.textContent = state.settings.iatExposureMatch
        ? "Enabled — Stage 2 IAT (0.42 MB) will recover dark shots automatically when you click Download & Stitch."
        : "Off — toggle on to recover dark or underexposed shots with IAT (0.42 MB CPU WASM) before matching.";
    }
  });

  photoFileInput.addEventListener("change", () => {
    if (photoFileInput.files?.length) {
      void ingestUserFiles(photoFileInput.files);
      photoFileInput.value = "";
    }
  });

  resetPresetBtn.addEventListener("click", () => {
    if (!state.busy) void loadPresetById(PANO_PRESETS[0].id, { autoStitchIfReady: true });
  });

  // Workspace drag-and-drop for 2-4 local photos
  for (const ev of ["dragenter", "dragover"]) {
    workspaceEl.addEventListener(ev, (e) => {
      e.preventDefault();
      workspaceEl.dataset.dropHover = "true";
    });
  }
  for (const ev of ["dragleave", "drop"]) {
    workspaceEl.addEventListener(ev, (e) => {
      e.preventDefault();
      workspaceEl.dataset.dropHover = "false";
    });
  }
  workspaceEl.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      void ingestUserFiles(e.dataTransfer.files);
    }
  });

  // PWA OS file_handlers launchQueue consumer
  if ("launchQueue" in window && typeof window.launchQueue?.setConsumer === "function") {
    window.launchQueue.setConsumer(async (launchParams) => {
      if (!launchParams?.files?.length) return;
      const files = [];
      for (const handle of launchParams.files.slice(0, MAX_SHOTS)) {
        try {
          files.push(await handle.getFile());
        } catch {
          // Ignore unreadable handle.
        }
      }
      if (files.length >= MIN_SHOTS) {
        void ingestUserFiles(files);
      }
    });
  }

  // Export Dialog wiring (commandfor/command + progressive backdrop fallback)
  openExportBtn.addEventListener("click", () => {
    refreshExportDialogPreview();
    if (!exportDialog.open && !("commandForElement" in HTMLButtonElement.prototype)) {
      exportDialog.showModal?.();
    }
  });
  exportDialog.addEventListener("click", (e) => {
    if (e.target === exportDialog) exportDialog.close();
  });
  downloadPngBtn.addEventListener("click", () => void exportPanoramaImage("image/png", "png"));
  downloadWebpBtn.addEventListener("click", () => void exportPanoramaImage("image/webp", "webp"));
  downloadJsonBtn.addEventListener("click", () => {
    const json = buildCurrentHomographyJson();
    const slug = (state.presetId || "panorama").replace(/[^a-z0-9-]+/gi, "-");
    triggerBlobDownload(new Blob([json], { type: "application/json" }), `pano-stitch-${slug}-homography.json`);
    setStatus("Downloaded 3×3 Homography & RANSAC Telemetry JSON.", "ok");
  });
  copyJsonBtn.addEventListener("click", async () => {
    const json = buildCurrentHomographyJson();
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
      setStatus("Clipboard API unavailable in this context — use Download JSON instead.", "err");
      return;
    }
    try {
      await navigator.clipboard.writeText(json);
      setStatus("Copied 3×3 Homography Matrix JSON to clipboard.", "ok");
    } catch {
      setStatus("Clipboard write blocked — use Download JSON instead.", "err");
    }
  });

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  const alikedLoader = createModelLoader({
    mount: $("loader-aliked"),
    group: false,
    model: {
      modelId: "bukuroo/ALIKED-LightGlue-ONNX",
      label: "ALIKED + LightGlue",
      runtime: ALIKED_RUNTIME,
      dtype: ALIKED_DTYPE,
      sizeMB: ALIKED_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await alikedClient.load(onProgress);
      return alikedClient;
    },
    onReady: () => {
      updatePrimaryButtonLabel();
      updateMetricsUI();
      if (state.pendingStitchAfterReady) {
        state.pendingStitchAfterReady = false;
        void runNeuralStitchPipeline();
      } else if (state.shots.length >= MIN_SHOTS && !state.composite && !state.busy) {
        stageMetaEl.textContent = `${state.shots.length} unstitched shots ready · click Stitch Panorama`;
        setStatus("ALIKED + LightGlue cached & ready — click Stitch Panorama.", "ok");
      }
    },
    dispose: async () => {
      await alikedClient.dispose("ALIKED + LightGlue released from memory");
    },
    onDispose: () => {
      updatePrimaryButtonLabel();
      updateMetricsUI();
    },
  });

  const iatLoader = createModelLoader({
    mount: $("loader-iat"),
    group: false,
    model: {
      modelId: "Pezhgorski/IAT-ONNX",
      label: "IAT Exposure",
      runtime: IAT_RUNTIME,
      dtype: IAT_DTYPE,
      sizeMB: IAT_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await iatClient.load(onProgress);
      return iatClient;
    },
    onReady: () => {
      updateMetricsUI();
    },
    dispose: async () => {
      await iatClient.dispose("IAT Exposure released from memory");
    },
    onDispose: () => {
      updateMetricsUI();
    },
  });

  const packMount = document.querySelector("[data-model-pack]");
  const pack = createModelPack({
    mount: packMount,
    loaders: [alikedLoader, iatLoader],
    tuckIndividual: true,
    title: "Panorama & Stitch Pack",
  });

  state.alikedLoader = alikedLoader;
  state.iatLoader = iatLoader;
  state.pack = pack;

  pack.subscribe((snap) => {
    updatePrimaryButtonLabel();
    updateMetricsUI();
    if (snap.state === "busy") {
      if (Number.isFinite(snap.progress?.percent) && snap.progress.percent > 0) {
        setProgress(snap.progress.percent);
      }
      if (state.pendingStitchAfterReady) {
        setStatus(snap.statusText || `Downloading Panorama & Stitch Pack (~${CORE_PACK_SIZE_MB.toFixed(1)} MB)…`);
      }
      return;
    }
    if (state.pendingDownloadAfterCheck && snap.state !== "checking") {
      state.pendingDownloadAfterCheck = false;
      if (alikedClient.ready) {
        if (state.pendingStitchAfterReady) {
          state.pendingStitchAfterReady = false;
          void runNeuralStitchPipeline();
        }
      } else if (snap.primaryAction) {
        setStatus(`Downloading on-device models (~${CORE_PACK_SIZE_MB.toFixed(1)} MB CPU WASM)…`);
        void pack.triggerPrimaryAction();
      }
      return;
    }
    if ((snap.state === "partial-error" || snap.state === "unsupported") && state.pendingStitchAfterReady) {
      state.pendingStitchAfterReady = false;
      setProgress(-1);
      setStatus(snap.statusText || "Model download failed. Check network or retry from Models.", "err");
    }
  });

  // ── WebMCP Registration ────────────────────────────────────────────────────

  const webMcp = registerPanoStitchWebMcpTools({
    getSnapshot: () => ({
      presetId: state.presetId,
      shotCount: state.shots.length,
      alikedReady: alikedClient.ready,
      iatReady: iatClient.ready,
      settings: { ...state.settings },
      stitched: Boolean(state.composite && state.layout?.ok),
      outputSizePx: state.layout?.ok ? [state.layout.outWidth, state.layout.outHeight] : null,
      pairs: state.pairFits.map((f, i) => ({
        pair: [i, i + 1],
        ok: Boolean(f?.ok),
        inliers: f?.inlierCount ?? 0,
        outliers: f?.outlierCount ?? 0,
        rmsPx: f?.rmsPx ?? null,
      })),
    }),
    applySettings: async (input) => {
      if (input.presetId && input.presetId !== state.presetId) {
        await loadPresetById(input.presetId, { autoStitchIfReady: false });
      }
      if (input.seamMode && SEAM_MODES.some((m) => m.id === input.seamMode)) {
        state.settings.seamMode = input.seamMode;
        for (const el of seamModeGridEl.querySelectorAll(".ps-seam-btn")) {
          el.setAttribute("aria-pressed", el.dataset.seamMode === input.seamMode ? "true" : "false");
        }
        updateSeamParamControl();
      }
      if (typeof input.minConfidence === "number") {
        state.settings.minConfidence = clamp(input.minConfidence, 0.05, 0.95);
        confInput.value = String(Math.round(state.settings.minConfidence * 100));
        confOut.textContent = state.settings.minConfidence.toFixed(2);
      }
      if (typeof input.ransacThreshPx === "number") {
        state.settings.ransacThreshPx = clamp(input.ransacThreshPx, 0.5, 10.0);
        ransacInput.value = String(Math.round(state.settings.ransacThreshPx * 4));
        ransacOut.textContent = `${state.settings.ransacThreshPx.toFixed(2)} px`;
      }
      if (typeof input.iatExposureMatch === "boolean") {
        state.settings.iatExposureMatch = input.iatExposureMatch;
        setToggleState(iatToggleBtn, input.iatExposureMatch);
      }
      if (state.rawPairs.length > 0) {
        await recomputeGeometryAndComposite({ reSolveRansac: true });
      }
      return { ok: true, settings: { ...state.settings } };
    },
    exportHomographyJson: () => ({ json: buildCurrentHomographyJson() }),
  });

  window.addEventListener("pagehide", () => {
    webMcp.cleanup();
  });

  // Boot default preset immediately so overlapping shots appear above the fold
  void loadPresetById(PANO_PRESETS[0].id, { autoStitchIfReady: false });

  return { state, pack, alikedLoader, iatLoader, webMcp };
}
