// Browser client & UI helpers for Xenova/glpn-nyu (Apache-2.0) and its multi-model Stage 1
// partner onnx-community/rtdetr_v2_r18vd-ONNX (Apache-2.0).
//
// Invariants:
//   - All inference + depth colorization + bokeh/anaglyph pixel synthesis run in dedicated module
//     Web Workers via ../../lib/worker-protocol.js (WorkerClient, Transferables, AbortSignal, dispose)
//   - Cooperative yieldToMain() (scheduler.yield with setTimeout(0) fallback)
//   - Zero raw hex strings (canvas plots read semantic tokens from public/styles.css)
//   - Zero innerHTML with dynamic data (DOM builders + textContent only)
//   - Optional user-initiated camera snapshot via ../../lib/capture-ux.js

import { WorkerClient, SupersededError } from "../../lib/worker-protocol.js";
import { createCapture, CAPTURE_CSS, injectOnce } from "../../lib/capture-ux.js";
import {
  clamp,
  computeGlpnGrid,
  DEFAULT_MAX_SIDE,
  getColormapLut,
  INDOOR_SCENES,
  MAX_DEPTH_M,
  validateImageDimensions,
  validateUploadMeta,
} from "./glpn-core.mjs";

const GLPN_WORKER_URL = new URL("./worker.js", import.meta.url);
const DETECTOR_WORKER_URL = new URL("./detector-worker.js", import.meta.url);

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

export function resolveMediaUrl(repoRelativePath, depthFromRoot = 2) {
  return `${"../".repeat(Math.max(0, depthFromRoot))}${String(repoRelativePath || "").replace(/^\/+/, "")}`;
}

export function isAbortOrSuperseded(err) {
  return Boolean(
    err instanceof SupersededError ||
      err?.name === "AbortError" ||
      err?.name === "SupersededError" ||
      err?.cancelledByDispose,
  );
}

// ── WorkerClient wrappers ────────────────────────────────────────────────────────────────────────

export class GlpnEngine {
  constructor() {
    this.client = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
  }

  _ensureClient() {
    if (!this.client || this.client.state === "terminated" || this.client.state === "error") {
      this.client = new WorkerClient({
        url: GLPN_WORKER_URL,
        name: "glpn-nyu",
        maxInFlight: 1,
        maxQueue: 8,
      });
    }
    return this.client;
  }

  async load(onProgress) {
    const client = this._ensureClient();
    await client.ready;
    const { result } = await client.request("load", {}, { onProgress });
    this.ready = true;
    this.device = result?.device || "wasm";
    this.dtype = result?.dtype || "q8";
    return result;
  }

  async estimate({
    rgba,
    width,
    height,
    palette = "turbo",
    minM = null,
    maxM = null,
    invertNearWarm = true,
    signal,
    onProgress,
  }) {
    validateImageDimensions(width, height);
    const client = this._ensureClient();
    await client.ready;
    const copy = new Uint8ClampedArray(rgba);
    const { result } = await client.request(
      "estimate",
      {
        rgbaBuffer: copy.buffer,
        width,
        height,
        palette,
        minM,
        maxM,
        invertNearWarm,
      },
      {
        transfer: [copy.buffer],
        channel: "estimate",
        signal,
        onProgress,
      },
    );
    const depthM = new Float32Array(result.depthBuffer);
    return {
      ...result,
      depthM,
    };
  }

  async recolor({ depthM, width, height, palette = "turbo", minM = 0.3, maxM = 6.0, invertNearWarm = true, signal }) {
    validateImageDimensions(width, height);
    const client = this._ensureClient();
    await client.ready;
    const copy = new Float32Array(depthM);
    const { result } = await client.request(
      "recolor",
      {
        depthBuffer: copy.buffer,
        width,
        height,
        palette,
        minM,
        maxM,
        invertNearWarm,
      },
      {
        transfer: [copy.buffer],
        channel: "recolor",
        signal,
      },
    );
    return result;
  }

  async synthesizeWild({
    srcRgba,
    depthM,
    width,
    height,
    mode = "bokeh",
    focusM = 2.0,
    aperture = 4.0,
    maxRadiusPx = 9,
    baselinePx = 12,
    anaglyphMode = "dubois",
    signal,
  }) {
    validateImageDimensions(width, height);
    const client = this._ensureClient();
    await client.ready;
    const srcCopy = new Uint8ClampedArray(srcRgba);
    const depthCopy = new Float32Array(depthM);
    const { result } = await client.request(
      "synthesizeWild",
      {
        srcRgbaBuffer: srcCopy.buffer,
        depthBuffer: depthCopy.buffer,
        width,
        height,
        mode,
        focusM,
        aperture,
        maxRadiusPx,
        baselinePx,
        anaglyphMode,
      },
      {
        transfer: [srcCopy.buffer, depthCopy.buffer],
        channel: "wild",
        signal,
      },
    );
    return result;
  }

  dispose() {
    this.ready = false;
    const c = this.client;
    this.client = null;
    if (c) {
      try {
        c.terminate();
      } catch { /* ignore */ }
    }
  }
}

export class RtDetrStageClient {
  constructor() {
    this.client = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
  }

  _ensureClient() {
    if (!this.client || this.client.state === "terminated" || this.client.state === "error") {
      this.client = new WorkerClient({
        url: DETECTOR_WORKER_URL,
        name: "rtdetr-v2-stage1",
        maxInFlight: 1,
        maxQueue: 6,
      });
    }
    return this.client;
  }

  async load(onProgress) {
    const client = this._ensureClient();
    await client.ready;
    const { result } = await client.request("load", {}, { onProgress });
    this.ready = true;
    this.device = result?.device || "wasm";
    this.dtype = result?.dtype || "q8";
    return result;
  }

  async detect({ rgba, width, height, signal, onProgress }) {
    validateImageDimensions(width, height);
    const client = this._ensureClient();
    await client.ready;
    const copy = new Uint8ClampedArray(rgba);
    const { result } = await client.request(
      "detect",
      { rgbaBuffer: copy.buffer, width, height },
      { transfer: [copy.buffer], channel: "detect", signal, onProgress },
    );
    return result;
  }

  dispose() {
    this.ready = false;
    const c = this.client;
    this.client = null;
    if (c) {
      try {
        c.terminate();
      } catch { /* ignore */ }
    }
  }
}

// ── Image loading, working grid prep, drag/drop/paste & optional camera capture ──────────────────

export function loadImageFromUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Could not decode image (${url}).`));
    img.src = url;
  });
}

export async function loadUploadedImageFile(file) {
  const meta = validateUploadMeta(file);
  const objUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageFromUrl(objUrl);
    validateImageDimensions(img.naturalWidth, img.naturalHeight);
    return { img, name: meta.name };
  } finally {
    URL.revokeObjectURL(objUrl);
  }
}

export function prepareWorkingImage(imgOrBitmap, maxSide = DEFAULT_MAX_SIDE) {
  const origW = imgOrBitmap.naturalWidth ?? imgOrBitmap.width;
  const origH = imgOrBitmap.naturalHeight ?? imgOrBitmap.height;
  const { width, height } = computeGlpnGrid(origW, origH, maxSide);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(imgOrBitmap, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  return { rgba, width, height, origW, origH, canvas };
}

export async function loadSceneBundle(scene, depthFromRoot = 2, maxSide = DEFAULT_MAX_SIDE) {
  const url = resolveMediaUrl(scene.file, depthFromRoot);
  const img = await loadImageFromUrl(url);
  return prepareWorkingImage(img, maxSide);
}

export function buildSceneStrip(container, { scenes = INDOOR_SCENES, activeId, depthFromRoot = 2, onPick } = {}) {
  container.replaceChildren();
  for (const sc of scenes) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-btn";
    btn.dataset.sceneId = sc.id;
    btn.setAttribute("aria-pressed", String(sc.id === activeId));

    const img = document.createElement("img");
    img.src = resolveMediaUrl(sc.file, depthFromRoot);
    img.alt = sc.alt;
    img.width = 160;
    img.height = 120;
    img.loading = "eager";

    const lbl = document.createElement("span");
    lbl.className = "sample-lbl";
    lbl.textContent = sc.label;

    btn.append(img, lbl);
    btn.addEventListener("click", () => onPick?.(sc));
    container.append(btn);
  }
}

export function markActiveScene(container, activeId) {
  for (const btn of container.querySelectorAll(".sample-btn")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.sceneId === activeId));
  }
}

export function wireImageDropAndPaste({ dropZone, fileInput, onFile, onError }) {
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const f = fileInput.files?.[0];
      fileInput.value = "";
      if (f) onFile?.(f);
    });
  }
  if (dropZone) {
    for (const ev of ["dragenter", "dragover"]) {
      dropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZone.classList.add("is-dragover");
      });
    }
    for (const ev of ["dragleave", "drop"]) {
      dropZone.addEventListener(ev, () => dropZone.classList.remove("is-dragover"));
    }
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      const f = e.dataTransfer?.files?.[0];
      if (!f) return;
      onFile?.(f);
    });
  }
  document.addEventListener("paste", (e) => {
    if (e.defaultPrevented) return;
    const t = e.target;
    if ((t?.tagName === "INPUT" && t.type !== "file") || t?.tagName === "TEXTAREA" || t?.isContentEditable) return;
    const item = Array.from(e.clipboardData?.items || []).find((i) => i.type.startsWith("image/"));
    const f = item?.getAsFile();
    if (f) {
      e.preventDefault();
      try {
        onFile?.(f);
      } catch (err) {
        onError?.(err);
      }
    }
  });
}

export function mountOptionalCameraCapture({ mount, depthFromRoot = 2, onBitmap, onFallbackScene }) {
  if (!mount) return null;
  injectOnce("capture-ux-css", CAPTURE_CSS);
  const fallbackUrl = resolveMediaUrl(INDOOR_SCENES[0].file, depthFromRoot);
  return createCapture({
    mount,
    kind: "photo",
    facing: "environment",
    rationale: "Optional rear-camera snapshot for live room depth measurement — frames stay 100% on your device.",
    fallback: { label: "Use bedroom sample", url: fallbackUrl },
    onResult: async (res) => {
      try {
        if (res.source === "fallback") {
          onFallbackScene?.(INDOOR_SCENES[0]);
        } else if (res.imageBitmap) {
          await onBitmap?.(res.imageBitmap, "camera-snapshot");
        } else if (res.blob) {
          const bmp = await createImageBitmap(res.blob);
          try {
            await onBitmap?.(bmp, "camera-snapshot");
          } finally {
            bmp.close?.();
          }
        }
      } finally {
        res.cleanup?.();
      }
    },
  });
}

// ── Canvas drawing, theme token reader & coordinate mapping ──────────────────────────────────────

export function getThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fb) => cs.getPropertyValue(name).trim() || fb;
  return {
    bg: get("--bg", "Canvas"),
    bgSecondary: get("--bg-secondary", "Canvas"),
    bgRaised: get("--bg-raised", "Canvas"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    border: get("--border", "GrayText"),
    accent: get("--accent", "Highlight"),
    accentInk: get("--accent-ink", "HighlightText"),
    good: get("--good", "green"),
    warn: get("--warn", "orange"),
    bad: get("--bad", "red"),
    fontMono: get("--font-mono", "monospace"),
    fontBody: get("--font-body", "sans-serif"),
  };
}

export function mapPointerToCanvasPixel(ev, canvas) {
  const rect = canvas.getBoundingClientRect();
  const innerW = canvas.clientWidth || rect.width || 1;
  const innerH = canvas.clientHeight || rect.height || 1;
  const relX = ev.clientX - rect.left - (canvas.clientLeft || 0);
  const relY = ev.clientY - rect.top - (canvas.clientTop || 0);
  return {
    x: clamp(Math.floor((relX / innerW) * canvas.width), 0, Math.max(0, canvas.width - 1)),
    y: clamp(Math.floor((relY / innerH) * canvas.height), 0, Math.max(0, canvas.height - 1)),
  };
}

export function drawRgbaToCanvas(canvas, rgba, width, height) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
}

export function drawWorkerFrameToCanvas(canvas, frame) {
  const { width, height, bitmap, rgbaBuffer } = frame;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (bitmap) {
    ctx.drawImage(bitmap, 0, 0, width, height);
    try {
      bitmap.close?.();
    } catch { /* ignore */ }
  } else if (rgbaBuffer) {
    ctx.putImageData(new ImageData(new Uint8ClampedArray(rgbaBuffer), width, height), 0, 0);
  }
}

export function renderColorLegend(canvas, palette = "turbo", invertNearWarm = true) {
  const w = canvas.width || 240;
  const h = canvas.height || 14;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const lut = getColormapLut(palette);
  const img = ctx.createImageData(w, h);
  const px = img.data;
  for (let x = 0; x < w; x++) {
    const norm = x / Math.max(1, w - 1);
    const t = invertNearWarm ? 1 - norm : norm;
    const idx = Math.round(t * 255) * 3;
    const r = lut[idx];
    const g = lut[idx + 1];
    const b = lut[idx + 2];
    for (let y = 0; y < h; y++) {
      const o = (y * w + x) * 4;
      px[o] = r;
      px[o + 1] = g;
      px[o + 2] = b;
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Render the 32-bin metric depth histogram (0-10 m) using semantic design-system tokens.
 */
export function renderMetricHistogram(canvas, stats, { highlightM = null, clipMin = null, clipMax = null } = {}) {
  const w = 520;
  const h = 160;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const T = getThemeTokens();

  ctx.fillStyle = T.bg;
  ctx.fillRect(0, 0, w, h);

  const hist = stats?.histogram || [];
  const bins = hist.length || 32;
  const maxBin = Math.max(1, ...hist);
  const padL = 34;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const minM = stats?.histMinM ?? 0;
  const maxM = stats?.histMaxM ?? MAX_DEPTH_M;
  const span = Math.max(1e-3, maxM - minM);

  // Axis & band boundaries at 2m and 5m
  ctx.strokeStyle = T.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(w - padR, padT + plotH);
  ctx.stroke();

  const xForM = (m) => padL + clamp((m - minM) / span, 0, 1) * plotW;

  // Clip range highlight
  if (Number.isFinite(clipMin) && Number.isFinite(clipMax) && clipMax > clipMin) {
    ctx.save();
    ctx.globalAlpha = 0.08;
    ctx.fillStyle = T.accent;
    ctx.fillRect(xForM(clipMin), padT, xForM(clipMax) - xForM(clipMin), plotH);
    ctx.restore();
  }

  // Bars colored by Near (<2m), Mid (2-5m), Far (>=5m)
  const barW = plotW / bins;
  for (let i = 0; i < bins; i++) {
    const centerM = minM + ((i + 0.5) / bins) * span;
    const bh = (hist[i] / maxBin) * plotH;
    ctx.fillStyle = centerM < 2.0 ? T.bad : centerM < 5.0 ? T.warn : T.good;
    ctx.fillRect(padL + i * barW + 1, padT + plotH - bh, Math.max(1, barW - 2), bh);
  }

  // Guide ticks 0m, 2m, 5m, 8m, 10m
  ctx.fillStyle = T.muted;
  ctx.font = `11px ${T.fontMono}`;
  ctx.textAlign = "center";
  for (const m of [0, 2, 5, 8, 10]) {
    const x = xForM(m);
    if (m === 2 || m === 5) {
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = T.muted;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.restore();
    }
    ctx.fillText(`${m}m`, x, h - 8);
  }

  // Probed point marker
  if (Number.isFinite(highlightM)) {
    const hx = xForM(highlightM);
    ctx.strokeStyle = T.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(hx, padT);
    ctx.lineTo(hx, padT + plotH);
    ctx.stroke();
    ctx.fillStyle = T.accent;
    ctx.textAlign = hx > w - 70 ? "right" : "left";
    ctx.fillText(`Probe ${highlightM.toFixed(2)} m`, hx + (hx > w - 70 ? -4 : 4), padT + 11);
  }
}

/**
 * Draw horizontal scanline metric depth profile (u -> Z_m) for Practical route.
 */
export function renderScanlineGraph(canvas, profile) {
  const w = 520;
  const h = 190;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const T = getThemeTokens();

  ctx.fillStyle = T.bg;
  ctx.fillRect(0, 0, w, h);

  const cols = profile?.columns || [];
  if (!cols.length) return;

  const padL = 38;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const yMax = Math.max(4, Math.min(MAX_DEPTH_M, Math.ceil((profile.maxDepthM + 0.5) * 2) / 2));

  const xOf = (u) => padL + (u / Math.max(1, cols.length - 1)) * plotW;
  const yOf = (z) => padT + plotH - clamp(z / yMax, 0, 1) * plotH;

  // Grid lines
  ctx.strokeStyle = T.border;
  ctx.fillStyle = T.muted;
  ctx.font = `11px ${T.fontMono}`;
  ctx.textAlign = "right";
  const ticks = [0, yMax * 0.25, yMax * 0.5, yMax * 0.75, yMax];
  for (const t of ticks) {
    const y = yOf(t);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${t.toFixed(1)}m`, padL - 5, y + 4);
  }

  // Highlight open clearance spans
  for (const sp of profile.spans || []) {
    ctx.save();
    ctx.globalAlpha = 0.16;
    ctx.fillStyle = T.good;
    ctx.fillRect(xOf(sp.startU), padT, Math.max(2, xOf(sp.endU) - xOf(sp.startU)), plotH);
    ctx.restore();
  }

  // Clearance threshold line
  const ty = yOf(profile.clearanceThresholdM);
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = T.good;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(padL, ty);
  ctx.lineTo(w - padR, ty);
  ctx.stroke();
  ctx.restore();

  // Depth curve
  ctx.strokeStyle = T.accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < cols.length; i++) {
    const x = xOf(i);
    const y = yOf(cols[i].zM);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Labels
  ctx.fillStyle = T.muted;
  ctx.textAlign = "left";
  ctx.fillText("Left edge", padL, h - 8);
  ctx.textAlign = "right";
  ctx.fillText("Right edge", w - padR, h - 8);
  ctx.fillStyle = T.good;
  ctx.fillText(`Clearance ≥ ${profile.clearanceThresholdM.toFixed(1)} m`, w - padR, Math.max(padT + 11, ty - 4));
}

/**
 * Render top-down 2D floorplan projection (X_m, Z_m) for Practical route.
 */
export function renderFloorplanCanvas(canvas, profile) {
  const w = 520;
  const h = 260;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const T = getThemeTokens();

  ctx.fillStyle = T.bg;
  ctx.fillRect(0, 0, w, h);

  const cols = profile?.columns || [];
  if (!cols.length) return;

  const maxRangeM = Math.max(3.5, Math.min(MAX_DEPTH_M, Math.ceil(profile.maxDepthM + 0.5)));
  const originX = w * 0.5;
  const originY = h - 24;
  const scaleY = (h - 46) / maxRangeM;
  const scaleX = scaleY;

  const toCanvas = (xM, zM) => ({
    cx: originX + xM * scaleX,
    cy: originY - zM * scaleY,
  });

  // Concentric meter range arcs
  ctx.strokeStyle = T.border;
  ctx.fillStyle = T.muted;
  ctx.font = `11px ${T.fontMono}`;
  ctx.textAlign = "left";
  for (let r = 1; r <= Math.floor(maxRangeM); r += r >= 4 ? 2 : 1) {
    const radPx = r * scaleY;
    ctx.beginPath();
    ctx.arc(originX, originY, radPx, Math.PI, 0, false);
    ctx.stroke();
    ctx.fillText(`${r}m`, originX + 4, originY - radPx + 12);
  }

  // Clearance arc
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = T.good;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(originX, originY, profile.clearanceThresholdM * scaleY, Math.PI, 0, false);
  ctx.stroke();
  ctx.restore();

  // Camera frustum boundary lines
  const halfFov = ((profile.hfovDeg || 58) * 0.5 * Math.PI) / 180;
  const fxEdge = Math.tan(halfFov) * maxRangeM;
  ctx.strokeStyle = T.border;
  ctx.beginPath();
  ctx.moveTo(originX, originY);
  const leftEnd = toCanvas(-fxEdge, maxRangeM);
  const rightEnd = toCanvas(fxEdge, maxRangeM);
  ctx.lineTo(leftEnd.cx, leftEnd.cy);
  ctx.moveTo(originX, originY);
  ctx.lineTo(rightEnd.cx, rightEnd.cy);
  ctx.stroke();

  // Floorplan obstacle polyline (color-coded passable vs obstacle)
  ctx.lineWidth = 2.5;
  for (let i = 1; i < cols.length; i++) {
    const p0 = toCanvas(cols[i - 1].xM, cols[i - 1].zM);
    const p1 = toCanvas(cols[i].xM, cols[i].zM);
    ctx.strokeStyle = cols[i].passable ? T.good : T.bad;
    ctx.beginPath();
    ctx.moveTo(p0.cx, p0.cy);
    ctx.lineTo(p1.cx, p1.cy);
    ctx.stroke();
  }

  // Camera origin marker
  ctx.fillStyle = T.accent;
  ctx.beginPath();
  ctx.arc(originX, originY, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = T.color;
  ctx.textAlign = "center";
  ctx.fillText("Camera (0 m)", originX, h - 6);
}

/**
 * Draw top-down 2D object distance radar (Multi-model route) with dynamic range zoom and
 * collision-free vertical label placement.
 */
export function renderObjectRadarCanvas(canvas, items) {
  const w = 480;
  const h = 280;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const T = getThemeTokens();

  ctx.fillStyle = T.bg;
  ctx.fillRect(0, 0, w, h);

  const furthest = items.reduce((m, it) => Math.max(m, it.medianM), 1.5);
  const range = Math.max(2.0, Math.min(MAX_DEPTH_M, Math.ceil((furthest + 0.5) * 2) / 2));
  const originX = w * 0.5;
  const originY = h - 26;
  const scale = (h - 52) / range;

  // Range rings
  ctx.strokeStyle = T.border;
  ctx.fillStyle = T.muted;
  ctx.font = `11px ${T.fontMono}`;
  ctx.textAlign = "left";
  const ringStep = range <= 3 ? 0.5 : range <= 6 ? 1 : 2;
  for (let r = ringStep; r <= range + 1e-4; r += ringStep) {
    const rp = r * scale;
    ctx.beginPath();
    ctx.arc(originX, originY, rp, Math.PI, 0, false);
    ctx.stroke();
    ctx.fillText(`${Number.isInteger(r) ? r : r.toFixed(1)}m`, originX + 5, originY - rp + 12);
  }

  // Plot detected objects with collision-avoided label rows
  const maxLabeled = Math.min(items.length, 8);
  const placedLeft = [];
  const placedRight = [];
  const pickLabelY = (wantY, list) => {
    let y = clamp(wantY, 16, originY - 14);
    for (let attempt = 0; attempt < 16; attempt++) {
      if (list.every((py) => Math.abs(py - y) >= 14)) break;
      y = clamp(y - 14, 16, originY - 14);
      if (list.every((py) => Math.abs(py - y) >= 14)) break;
      y = clamp(wantY + (attempt + 1) * 14, 16, originY - 14);
    }
    list.push(y);
    return y;
  };

  items.forEach((it, idx) => {
    const cx = clamp(originX + it.lateralXM * scale, 22, w - 22);
    const cy = clamp(originY - it.medianM * scale, 18, originY - 12);
    const col = it.medianM < 2.0 ? T.bad : it.medianM < 5.0 ? T.warn : T.good;

    ctx.strokeStyle = col;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(originX, originY);
    ctx.lineTo(cx, cy);
    ctx.stroke();

    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
    ctx.fill();

    if (idx < maxLabeled) {
      const goRight = cx < w * 0.52;
      const ly = pickLabelY(cy + 4, goRight ? placedRight : placedLeft);
      const lx = goRight ? Math.min(w - 120, Math.max(cx + 12, originX + 18)) : Math.max(120, Math.min(cx - 12, originX - 18));
      if (Math.abs(ly - cy) > 6) {
        ctx.save();
        ctx.globalAlpha = 0.55;
        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(lx, ly - 3);
        ctx.stroke();
        ctx.restore();
      }
      ctx.fillStyle = T.color;
      ctx.font = `600 11px ${T.fontMono}`;
      ctx.textAlign = goRight ? "left" : "right";
      ctx.fillText(`#${idx + 1} ${it.label} (${it.medianM.toFixed(2)}m)`, lx + (goRight ? 3 : -3), ly);
    }
  });

  // Camera marker
  ctx.fillStyle = T.accent;
  ctx.beginPath();
  ctx.arc(originX, originY, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = T.color;
  ctx.textAlign = "center";
  ctx.fillText("Camera (0.0 m)", originX, h - 7);
}

/**
 * Paint source image with Stage-1 RT-DETRv2 bounding boxes labeled with Stage-2 GLPN meter distances.
 */
export function drawDetectionsWithDepth(canvas, srcRgba, width, height, items) {
  drawRgbaToCanvas(canvas, srcRgba, width, height);
  const ctx = canvas.getContext("2d");
  const T = getThemeTokens();
  ctx.lineWidth = 2;
  ctx.font = `600 12px ${T.fontMono}`;

  items.forEach((it, idx) => {
    const col = it.medianM < 2.0 ? T.bad : it.medianM < 5.0 ? T.warn : T.good;
    const { xmin, ymin, xmax, ymax } = it.box;
    const bw = Math.max(2, xmax - xmin);
    const bh = Math.max(2, ymax - ymin);
    ctx.strokeStyle = col;
    ctx.strokeRect(xmin, ymin, bw, bh);

    const tag = `#${idx + 1} ${it.label} · ${it.medianM.toFixed(2)} m`;
    const tw = ctx.measureText(tag).width + 10;
    const tx = clamp(xmin, 0, Math.max(0, width - tw));
    const ty = ymin > 20 ? ymin - 20 : Math.min(height - 20, ymin + 2);
    ctx.fillStyle = T.bgRaised;
    ctx.fillRect(tx, ty, tw, 18);
    ctx.strokeStyle = col;
    ctx.lineWidth = 1;
    ctx.strokeRect(tx, ty, tw, 18);
    ctx.fillStyle = T.color;
    ctx.fillText(tag, tx + 5, ty + 13);
    ctx.lineWidth = 2;
  });
}

// ── Accessible table & file exports ──────────────────────────────────────────────────────────────

export function renderAccessibleTable(container, { caption, headers, rows, emptyText = "No rows." }) {
  container.replaceChildren();
  if (!rows || rows.length === 0) {
    const p = document.createElement("p");
    p.className = "muted glpn-empty";
    p.textContent = emptyText;
    container.append(p);
    return;
  }
  const wrap = document.createElement("div");
  wrap.className = "glpn-table-wrap";
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", caption);

  const table = document.createElement("table");
  table.className = "glpn-table";
  const cap = document.createElement("caption");
  cap.textContent = caption;
  table.append(cap);

  const thead = document.createElement("thead");
  const htr = document.createElement("tr");
  for (const h of headers) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = h;
    htr.append(th);
  }
  thead.append(htr);
  table.append(thead);

  const tbody = document.createElement("tbody");
  for (const row of rows) {
    const tr = document.createElement("tr");
    row.forEach((cell, idx) => {
      const el = document.createElement(idx === 0 ? "th" : "td");
      if (idx === 0) el.scope = "row";
      if (cell && typeof cell === "object" && "text" in cell) {
        el.textContent = String(cell.text);
        if (cell.className) el.className = cell.className;
      } else {
        el.textContent = String(cell ?? "");
      }
      tr.append(el);
    });
    tbody.append(tr);
  }
  table.append(tbody);
  wrap.append(table);
  container.append(wrap);
}

const pendingBlobUrls = new Set();

export function exportTextFile(text, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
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
  return blob.size;
}

export function exportCanvasPng(canvas, filename) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Could not encode PNG export."));
        return;
      }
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
      resolve(blob.size);
    }, "image/png");
  });
}

export function revokePendingDownloads() {
  for (const u of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(u);
    } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
}
