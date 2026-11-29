// Interactive AI Vision Lens — client controller, procedural sample scenes,
// isolated per-lens worker management, tactile lens aperture, and live telemetry.
//
// Zero bundled raster images: all three default scenes are rendered deterministically
// onto an HTML <canvas> at runtime, and visitors can upload any local photo to inspect
// privately in their browser.

import { createModelLoader } from "../../lib/model-loader.js";

// ── Lens & Model Registry ────────────────────────────────────────────────────

export const LENSES = {
  depth: {
    id: "depth",
    label: "Depth X-Ray",
    shortLabel: "Depth",
    modelId: "onnx-community/depth-anything-v2-small",
    modelName: "Depth Anything v2 Small",
    task: "depth-estimation",
    dtype: "q8",
    sizeMB: 28,
    defaultScene: "cityscape",
    summary: "Monocular depth estimation (0.00 far → 1.00 near) with perceptual heatmap & depth-plane focus.",
  },
  objects: {
    id: "objects",
    label: "Object Radar",
    shortLabel: "Objects",
    modelId: "Xenova/yolos-tiny",
    modelName: "YOLOS-Tiny",
    task: "object-detection",
    dtype: "q8",
    sizeMB: 30,
    defaultScene: "desk",
    summary: "ViT-Tiny 80-class COCO detector revealing boxes, labels, and aperture intersections.",
  },
  table: {
    id: "table",
    label: "Table Structure X-Ray",
    shortLabel: "Table Grid",
    modelId: "Xenova/table-transformer-structure-recognition-v1.1-all",
    modelName: "Table Transformer Structure v1.1-all",
    task: "object-detection",
    dtype: "q8",
    sizeMB: 30.3,
    defaultScene: "financials",
    summary: "PubTables-1M + FinTabNet.c structure parser decomposing rows, columns, headers, and cells.",
  },
};

export function summarizeLensPack(statesByLens = {}, specs = LENSES) {
  const ids = Object.keys(specs);
  const total = ids.length;
  let readyCount = 0;
  let busyCount = 0;
  let checkingCount = 0;
  let unsupportedCount = 0;
  let downloadMB = 0;
  const needsDownload = [];
  const needsInit = [];
  const failedLenses = [];
  const actionableIds = [];

  for (const id of ids) {
    const entry = statesByLens[id] || { state: "checking", error: "" };
    const st = typeof entry === "string" ? entry : (entry.state || "checking");
    const errText = typeof entry === "object" && entry ? String(entry.error || "") : "";
    const spec = specs[id];
    const size = Number.isFinite(spec?.sizeMB) ? spec.sizeMB : 0;

    if (st === "ready") {
      readyCount += 1;
    } else if (st === "downloading" || st === "initialising") {
      busyCount += 1;
    } else if (st === "checking") {
      checkingCount += 1;
    } else if (st === "unsupported") {
      unsupportedCount += 1;
    } else if (st === "released") {
      needsInit.push(id);
      actionableIds.push(id);
    } else if (st === "error") {
      failedLenses.push({ id, label: spec?.label || id, error: errText });
      actionableIds.push(id);
    } else {
      // download-required, partial, check-timeout, or unknown uncached state
      needsDownload.push(id);
      downloadMB += size;
      actionableIds.push(id);
    }
  }

  const roundedMB = Math.round(downloadMB);
  const plural = (n) => (n === 1 ? "lens" : "lenses");
  const allTotalLabel = `${total} ${plural(total)}`;

  let phase = "checking";
  let label = `Checking ${allTotalLabel}…`;
  let disabled = true;

  if (readyCount === total && total > 0) {
    phase = "ready";
    label = `✓ All ${allTotalLabel} ready`;
    disabled = true;
  } else if (busyCount > 0) {
    phase = "busy";
    label = `Loading lenses… (${readyCount} of ${total} ready)`;
    disabled = true;
  } else if (checkingCount > 0 && actionableIds.length === 0) {
    phase = "checking";
    label = `Checking ${allTotalLabel}…`;
    disabled = true;
  } else if (actionableIds.length > 0) {
    const remaining = actionableIds.length;
    disabled = false;
    if (failedLenses.length > 0 && needsDownload.length === 0 && needsInit.length === 0) {
      phase = "error";
      label = `Retry ${failedLenses.length} failed ${plural(failedLenses.length)}`;
    } else if (needsDownload.length === total) {
      phase = "actionable";
      label = `Download all ${allTotalLabel} (~${roundedMB} MB)`;
    } else if (needsDownload.length > 0 && needsInit.length === 0 && failedLenses.length === 0) {
      phase = "actionable";
      label = `Download remaining ${remaining} ${plural(remaining)} (~${roundedMB} MB)`;
    } else if (needsDownload.length === 0 && failedLenses.length === 0 && needsInit.length > 0) {
      phase = "actionable";
      label = remaining === total
        ? `Load all ${allTotalLabel} into memory (0 B)`
        : `Load remaining ${remaining} ${plural(remaining)} into memory (0 B)`;
    } else {
      phase = failedLenses.length > 0 ? "error" : "actionable";
      label = roundedMB > 0
        ? `Prepare remaining ${remaining} ${plural(remaining)} (~${roundedMB} MB)`
        : `Prepare remaining ${remaining} ${plural(remaining)}`;
    }
  } else if (unsupportedCount > 0) {
    phase = "unsupported";
    label = `${readyCount} of ${total} ${plural(total)} ready (${unsupportedCount} unsupported)`;
    disabled = true;
  }

  return {
    total,
    readyCount,
    busyCount,
    checkingCount,
    unsupportedCount,
    downloadMB: roundedMB,
    actionableIds,
    failedLenses,
    phase,
    label,
    disabled,
  };
}

export function orderLensesForBatch(actionableIds, activeLens) {
  const unique = [...new Set(actionableIds)];
  if (!activeLens || !unique.includes(activeLens)) return unique;
  return [activeLens, ...unique.filter((id) => id !== activeLens)];
}

export function isSettledAfterAction(st) {
  return (
    st === "ready" ||
    st === "error" ||
    st === "unsupported" ||
    st === "download-required" ||
    st === "partial" ||
    st === "check-timeout" ||
    st === "released"
  );
}

export function createLensTransitionWaiter({
  addWaiter,
  removeWaiter,
  readState,
  predicate,
  requireTransition = false,
  initialState = readState(),
  timeoutMs = 300_000,
  label = "Lens",
}) {
  if (!requireTransition) {
    const current = readState();
    if (predicate(current)) {
      return { promise: Promise.resolve(current), cancel: () => {} };
    }
  }

  let done = false;
  let leftInitial = !requireTransition;
  let timer = null;
  let onChange = null;

  const cleanup = () => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (onChange) {
      removeWaiter(onChange);
      onChange = null;
    }
  };

  let resolvePromise;
  let rejectPromise;
  const promise = new Promise((resolve, reject) => {
    resolvePromise = resolve;
    rejectPromise = reject;
  });

  onChange = (nextState) => {
    if (done) return;
    if (!leftInitial) {
      if (nextState === initialState) return;
      leftInitial = true;
    }
    if (!predicate(nextState)) return;
    done = true;
    cleanup();
    resolvePromise(nextState);
  };

  addWaiter(onChange);
  timer = setTimeout(() => {
    if (done) return;
    done = true;
    cleanup();
    rejectPromise(new Error(`${label} did not finish within ${Math.round(timeoutMs / 1000)}s`));
  }, timeoutMs);

  return {
    promise,
    cancel: () => {
      if (done) return;
      done = true;
      cleanup();
    },
  };
}

export function formatLensPackProgressText(
  statesByLens = {},
  specs = LENSES,
  { batchActive = false, batchTargets = null } = {},
) {
  const summary = summarizeLensPack(statesByLens, specs);
  const targetSet = batchTargets ? new Set(batchTargets) : null;
  const parts = Object.keys(specs).map((id) => {
    const entry = statesByLens[id];
    const st = typeof entry === "string" ? entry : (entry?.state || "checking");
    const short = specs[id]?.shortLabel || id;
    if (st === "ready") return `${short}: ready`;
    if (st === "downloading") return `${short}: downloading`;
    if (st === "initialising") return `${short}: initialising`;
    if (st === "error") return `${short}: failed`;
    if (batchActive && (!targetSet || targetSet.has(id))) return `${short}: queued`;
    if (st === "released") return `${short}: cached`;
    if (st === "unsupported") return `${short}: unsupported`;
    return `${short}: not downloaded`;
  });
  return `Preparing vision lenses (${summary.readyCount} of ${summary.total} ready) — ${parts.join(" · ")}`;
}

export async function runBoundedQueue(items, worker, concurrency = 2) {
  const list = [...items];
  const results = new Array(list.length);
  const limit = Math.max(1, Math.min(Number(concurrency) || 1, list.length || 1));
  let cursor = 0;

  async function next() {
    while (cursor < list.length) {
      const idx = cursor++;
      const item = list[idx];
      try {
        const value = await worker(item, idx);
        results[idx] = { item, status: "fulfilled", value };
      } catch (reason) {
        results[idx] = { item, status: "rejected", reason };
      }
    }
  }

  const runners = [];
  for (let i = 0; i < Math.min(limit, list.length); i++) {
    runners.push(next());
  }
  await Promise.all(runners);
  return results;
}

const STRUCT_COLORS = {
  "table": { stroke: "#334155", fill: "rgba(51, 65, 85, 0.08)", short: "Table" },
  "table column": { stroke: "#0f766e", fill: "rgba(15, 118, 110, 0.14)", short: "Column" },
  "table row": { stroke: "#1d4ed8", fill: "rgba(29, 78, 216, 0.13)", short: "Row" },
  "table column header": { stroke: "#be185d", fill: "rgba(190, 24, 93, 0.22)", short: "Col Header" },
  "table projected row header": { stroke: "#7e22ce", fill: "rgba(126, 34, 206, 0.20)", short: "Section Header" },
  "table spanning cell": { stroke: "#b45309", fill: "rgba(180, 83, 9, 0.24)", short: "Spanning Cell" },
};

const OBJECT_PALETTE = [
  "#2563eb",
  "#d97706",
  "#059669",
  "#dc2626",
  "#7c3aed",
  "#0891b2",
  "#db2777",
  "#65a30d",
];

// Fallback colormap stops if OffscreenCanvas is unavailable.
const COLORMAP_STOPS = {
  turbo: [
    [48, 18, 59], [65, 69, 171], [57, 118, 209], [32, 163, 181],
    [48, 196, 120], [140, 208, 52], [216, 182, 29], [238, 116, 32], [165, 20, 24],
  ],
  viridis: [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
  magma: [[0, 0, 4], [81, 18, 124], [183, 55, 121], [252, 137, 97], [252, 253, 191]],
};

function sampleColorMap(name, t) {
  const stops = COLORMAP_STOPS[name] || COLORMAP_STOPS.turbo;
  const clamped = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const idx = Math.floor(clamped);
  const frac = clamped - idx;
  const a = stops[idx];
  const b = stops[Math.min(stops.length - 1, idx + 1)];
  return [
    (a[0] + (b[0] - a[0]) * frac) | 0,
    (a[1] + (b[1] - a[1]) * frac) | 0,
    (a[2] + (b[2] - a[2]) * frac) | 0,
  ];
}

function escapeHTML(str) {
  return String(str).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// ── Isolated Per-Lens Worker Client ──────────────────────────────────────────

class LensWorkerClient {
  constructor(lensId) {
    this.lensId = lensId;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = LENSES[lensId].dtype;
    this.loadMs = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return;
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      this._rejectAll(new Error(e.message || "Worker failed to start"));
    });
  }

  _rejectAll(err) {
    for (const w of this._loadWaiters) w.reject(err);
    this._loadWaiters = [];
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || this.dtype;
      this.loadMs = msg.loadMs ?? this.loadMs;
      for (const w of this._loadWaiters) w.resolve(this);
      this._loadWaiters = [];
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        if (msg.depth) msg.depth = new Uint8Array(msg.depth);
        p.resolve(msg);
      }
    } else if (msg.type === "colorized") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg.bitmap);
      }
    } else if (msg.type === "disposed") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Worker inference error");
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).reject(err);
        this._pending.delete(msg.id);
      } else {
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load", lens: this.lensId });
    });
  }

  run(imageURL, extra = {}) {
    this._ensureWorker();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", lens: this.lensId, id, image: imageURL, ...extra });
    });
  }

  recolor(depth, width, height, map) {
    this._ensureWorker();
    const id = ++this._id;
    const copy = depth.slice();
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage(
        { type: "colorize", lens: "depth", id, gray: copy.buffer, width, height, map },
        [copy.buffer],
      );
    });
  }

  async dispose() {
    this.ready = false;
    if (!this.worker) return;
    const w = this.worker;
    this.worker = null;
    try {
      const id = ++this._id;
      await Promise.race([
        new Promise((resolve, reject) => {
          this._pending.set(id, { resolve, reject });
          w.postMessage({ type: "dispose", lens: this.lensId, id });
        }),
        new Promise((r) => setTimeout(r, 800)),
      ]);
    } catch {
      /* best effort before terminate */
    } finally {
      this._rejectAll(new Error("Model released from memory"));
      w.terminate();
    }
  }
}

// ── Procedural Sample Scene Renderers (Zero Bundled Rasters) ─────────────────

function drawCityscapeScene(canvas) {
  const W = 960;
  const H = 600;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  // 1. Atmospheric twilight sky gradient (far plane)
  const sky = ctx.createLinearGradient(0, 0, 0, H * 0.62);
  sky.addColorStop(0, "#1c2b59");
  sky.addColorStop(0.42, "#4b5a93");
  sky.addColorStop(0.78, "#d4846a");
  sky.addColorStop(1, "#f6c992");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, W, H);

  // Soft low sun glow
  const sun = ctx.createRadialGradient(W * 0.52, H * 0.44, 12, W * 0.52, H * 0.44, 220);
  sun.addColorStop(0, "rgba(255, 244, 210, 0.92)");
  sun.addColorStop(0.35, "rgba(251, 189, 122, 0.42)");
  sun.addColorStop(1, "rgba(251, 189, 122, 0)");
  ctx.fillStyle = sun;
  ctx.fillRect(0, 0, W, H * 0.65);

  // 2. Distant hazy mountain ridge
  ctx.fillStyle = "#6c7399";
  ctx.beginPath();
  ctx.moveTo(0, 315);
  ctx.lineTo(130, 250);
  ctx.lineTo(270, 285);
  ctx.lineTo(420, 225);
  ctx.lineTo(590, 270);
  ctx.lineTo(740, 218);
  ctx.lineTo(960, 275);
  ctx.lineTo(960, 360);
  ctx.lineTo(0, 360);
  ctx.closePath();
  ctx.fill();

  // 3. Far city skyline silhouettes (atmospheric perspective)
  const farBuildings = [
    [290, 235, 36, 125], [332, 200, 44, 160], [384, 252, 32, 108],
    [422, 188, 38, 172], [468, 226, 46, 134], [522, 195, 42, 165],
    [572, 240, 34, 120], [612, 212, 50, 148], [670, 248, 38, 112],
  ];
  ctx.fillStyle = "#565d82";
  for (const [x, y, w, h] of farBuildings) {
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "rgba(255, 230, 178, 0.35)";
    for (let wy = y + 10; wy < y + h - 18; wy += 12) {
      for (let wx = x + 6; wx < x + w - 8; wx += 9) {
        ctx.fillRect(wx, wy, 4, 6);
      }
    }
    ctx.fillStyle = "#565d82";
  }

  // 4. Midground river + arched viaduct bridge
  const water = ctx.createLinearGradient(0, 345, 0, 435);
  water.addColorStop(0, "#d89c79");
  water.addColorStop(0.5, "#6b799c");
  water.addColorStop(1, "#394462");
  ctx.fillStyle = water;
  ctx.fillRect(0, 345, W, 110);

  // Arched bridge across midground
  ctx.fillStyle = "#414764";
  ctx.fillRect(190, 305, 580, 24);
  for (let bx = 220; bx <= 700; bx += 96) {
    ctx.fillRect(bx, 325, 22, 50);
    ctx.beginPath();
    ctx.arc(bx + 59, 342, 38, Math.PI, 0, false);
    ctx.lineWidth = 10;
    ctx.strokeStyle = "#414764";
    ctx.stroke();
  }

  // 5. Perspective cobblestone boulevard (strong depth cues!)
  const road = ctx.createLinearGradient(0, 365, 0, H);
  road.addColorStop(0, "#756a6c");
  road.addColorStop(0.45, "#4c464a");
  road.addColorStop(1, "#2a272a");
  ctx.fillStyle = road;
  ctx.beginPath();
  ctx.moveTo(430, 365);
  ctx.lineTo(545, 365);
  ctx.lineTo(960, H);
  ctx.lineTo(0, H);
  ctx.closePath();
  ctx.fill();

  // Converging road markings & stone seams
  ctx.strokeStyle = "rgba(246, 212, 160, 0.34)";
  ctx.lineWidth = 2;
  const vx = 488;
  const vy = 358;
  for (const bx of [110, 290, 488, 690, 865]) {
    ctx.beginPath();
    ctx.moveTo(vx, vy);
    ctx.lineTo(bx, H);
    ctx.stroke();
  }
  for (let i = 1; i <= 10; i++) {
    const t = (i / 10) ** 1.9;
    const ry = 365 + t * (H - 365);
    ctx.strokeStyle = `rgba(255, 236, 200, ${0.08 + t * 0.14})`;
    ctx.beginPath();
    ctx.moveTo(0, ry);
    ctx.lineTo(W, ry);
    ctx.stroke();
  }

  // 6. Mid-near flanking terraced buildings (left & right perspective facades)
  // Left facade
  const leftWall = ctx.createLinearGradient(0, 120, 320, 420);
  leftWall.addColorStop(0, "#2c2b3b");
  leftWall.addColorStop(1, "#4a4355");
  ctx.fillStyle = leftWall;
  ctx.beginPath();
  ctx.moveTo(0, 68);
  ctx.lineTo(315, 228);
  ctx.lineTo(315, 425);
  ctx.lineTo(0, 560);
  ctx.closePath();
  ctx.fill();

  // Warm illuminated windows receding in perspective (left)
  for (let col = 0; col < 5; col++) {
    const t = col / 5;
    const x1 = 22 + t * 265;
    const w = 36 * (1 - t * 0.55);
    for (let row = 0; row < 3; row++) {
      const topY = 128 + t * 125 + row * (95 * (1 - t * 0.45));
      const h = 58 * (1 - t * 0.5);
      ctx.fillStyle = (col + row) % 2 === 0 ? "#f7cf7c" : "#3a354a";
      ctx.fillRect(x1, topY, w, h);
      ctx.strokeStyle = "#221f2e";
      ctx.lineWidth = 2;
      ctx.strokeRect(x1, topY, w, h);
    }
  }

  // Right facade
  const rightWall = ctx.createLinearGradient(W, 100, 660, 420);
  rightWall.addColorStop(0, "#242433");
  rightWall.addColorStop(1, "#453e52");
  ctx.fillStyle = rightWall;
  ctx.beginPath();
  ctx.moveTo(W, 56);
  ctx.lineTo(660, 224);
  ctx.lineTo(660, 425);
  ctx.lineTo(W, 565);
  ctx.closePath();
  ctx.fill();

  for (let col = 0; col < 5; col++) {
    const t = col / 5;
    const x1 = W - 62 - t * 255;
    const w = 38 * (1 - t * 0.55);
    for (let row = 0; row < 3; row++) {
      const topY = 122 + t * 124 + row * (96 * (1 - t * 0.45));
      const h = 58 * (1 - t * 0.5);
      ctx.fillStyle = (col + row) % 2 === 1 ? "#f6c978" : "#343046";
      ctx.fillRect(x1, topY, w, h);
      ctx.strokeStyle = "#1b1a28";
      ctx.lineWidth = 2;
      ctx.strokeRect(x1, topY, w, h);
    }
  }

  // 7. Immediate foreground objects (nearest depth plane)
  // Foreground vintage streetlamp on left
  ctx.fillStyle = "#15161f";
  ctx.fillRect(148, 128, 14, 472);
  ctx.fillRect(136, 515, 38, 85);
  ctx.beginPath();
  ctx.moveTo(155, 134);
  ctx.quadraticCurveTo(195, 95, 224, 132);
  ctx.lineWidth = 8;
  ctx.strokeStyle = "#15161f";
  ctx.stroke();

  // Glowing lantern globe
  const glow = ctx.createRadialGradient(224, 152, 6, 224, 152, 68);
  glow.addColorStop(0, "rgba(255, 247, 200, 1)");
  glow.addColorStop(0.35, "rgba(255, 210, 120, 0.55)");
  glow.addColorStop(1, "rgba(255, 210, 120, 0)");
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(224, 152, 68, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#fff8dc";
  ctx.beginPath();
  ctx.arc(224, 152, 16, 0, Math.PI * 2);
  ctx.fill();

  // Foreground café planter + tall potted cypress on right
  ctx.fillStyle = "#6c3927";
  ctx.beginPath();
  ctx.moveTo(758, 468);
  ctx.lineTo(856, 468);
  ctx.lineTo(840, 594);
  ctx.lineTo(774, 594);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "#8a4a33";
  ctx.fillRect(748, 452, 118, 22);

  // Layered dark evergreen foliage
  const foliageGrad = ctx.createLinearGradient(760, 210, 850, 460);
  foliageGrad.addColorStop(0, "#2c5a3f");
  foliageGrad.addColorStop(0.6, "#1b3e2b");
  foliageGrad.addColorStop(1, "#10281b");
  ctx.fillStyle = foliageGrad;
  ctx.beginPath();
  ctx.moveTo(808, 196);
  ctx.bezierCurveTo(855, 275, 868, 395, 842, 454);
  ctx.lineTo(772, 454);
  ctx.bezierCurveTo(748, 395, 762, 275, 808, 196);
  ctx.closePath();
  ctx.fill();

  // Foreground pedestrian silhouette walking away in midground-near for scale
  ctx.fillStyle = "#191923";
  ctx.beginPath();
  ctx.arc(442, 434, 13, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.roundRect(426, 449, 32, 62, 10);
  ctx.fill();
  ctx.fillRect(431, 506, 9, 44);
  ctx.fillRect(444, 506, 9, 44);
}

function drawDeskScene(canvas) {
  const W = 960;
  const H = 600;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  // Warm sunlit studio wall background
  const wall = ctx.createLinearGradient(0, 0, 0, 390);
  wall.addColorStop(0, "#e9e3d5");
  wall.addColorStop(1, "#d8cfbe");
  ctx.fillStyle = wall;
  ctx.fillRect(0, 0, W, 390);

  // Subtle sunlit window cast on wall
  ctx.fillStyle = "rgba(255, 251, 236, 0.45)";
  ctx.beginPath();
  ctx.moveTo(40, 0);
  ctx.lineTo(310, 0);
  ctx.lineTo(240, 390);
  ctx.lineTo(0, 390);
  ctx.closePath();
  ctx.fill();

  // Baseboard trim
  ctx.fillStyle = "#f2ede2";
  ctx.fillRect(0, 366, W, 24);
  ctx.fillStyle = "#bfb6a4";
  ctx.fillRect(0, 364, W, 3);

  // Wooden desk surface with warm oak gradient
  const desk = ctx.createLinearGradient(0, 386, 0, H);
  desk.addColorStop(0, "#b88959");
  desk.addColorStop(0.18, "#a67749");
  desk.addColorStop(1, "#7d5531");
  ctx.fillStyle = desk;
  ctx.fillRect(0, 386, W, H - 386);
  ctx.fillStyle = "#cfa06f";
  ctx.fillRect(0, 384, W, 6);

  // Subtle wood grain lines
  ctx.strokeStyle = "rgba(65, 38, 15, 0.14)";
  ctx.lineWidth = 2;
  for (let gy = 408; gy < H; gy += 22) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.bezierCurveTo(300, gy - 4, 640, gy + 5, W, gy - 2);
    ctx.stroke();
  }

  // ── 1. Analog Wall Clock (upper right) ─────────────────────────────────────
  const cx = 775;
  const cy = 148;
  const cr = 74;
  // Drop shadow
  ctx.fillStyle = "rgba(40, 32, 22, 0.2)";
  ctx.beginPath();
  ctx.arc(cx + 6, cy + 9, cr + 6, 0, Math.PI * 2);
  ctx.fill();
  // Dark metal rim
  ctx.fillStyle = "#26282e";
  ctx.beginPath();
  ctx.arc(cx, cy, cr + 7, 0, Math.PI * 2);
  ctx.fill();
  // Crisp white clock face
  ctx.fillStyle = "#fcfbf7";
  ctx.beginPath();
  ctx.arc(cx, cy, cr, 0, Math.PI * 2);
  ctx.fill();
  // Hour ticks & numbers
  ctx.fillStyle = "#1f2329";
  ctx.font = "600 13px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let h = 1; h <= 12; h++) {
    const a = (h / 12) * Math.PI * 2 - Math.PI / 2;
    const x1 = cx + Math.cos(a) * (cr - 6);
    const y1 = cy + Math.sin(a) * (cr - 6);
    const x2 = cx + Math.cos(a) * (cr - (h % 3 === 0 ? 15 : 10));
    const y2 = cy + Math.sin(a) * (cr - (h % 3 === 0 ? 15 : 10));
    ctx.strokeStyle = "#1f2329";
    ctx.lineWidth = h % 3 === 0 ? 3 : 1.8;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    if (h % 3 === 0) {
      ctx.fillText(String(h), cx + Math.cos(a) * (cr - 26), cy + Math.sin(a) * (cr - 26));
    }
  }
  // Clock hands (10:10 classic pose)
  ctx.strokeStyle = "#181a1f";
  ctx.lineCap = "round";
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx - 30, cy - 22);
  ctx.stroke();
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + 42, cy - 28);
  ctx.stroke();
  ctx.strokeStyle = "#c93b2b";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(cx - 10, cy + 12);
  ctx.lineTo(cx + 34, cy + 36);
  ctx.stroke();
  ctx.fillStyle = "#c93b2b";
  ctx.beginPath();
  ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
  ctx.fill();

  // ── 2. Potted Plant (left side of desk) ────────────────────────────────────
  // Soft shadow on desk
  ctx.fillStyle = "rgba(45, 28, 12, 0.28)";
  ctx.beginPath();
  ctx.ellipse(152, 466, 62, 16, 0, 0, Math.PI * 2);
  ctx.fill();

  // Leaves behind pot rim
  const drawLeaf = (ox, oy, angle, len, wid, color) => {
    ctx.save();
    ctx.translate(ox, oy);
    ctx.rotate(angle);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.quadraticCurveTo(len * 0.48, -wid, len, 0);
    ctx.quadraticCurveTo(len * 0.48, wid, 0, 0);
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(4, 0);
    ctx.lineTo(len * 0.82, 0);
    ctx.stroke();
    ctx.restore();
  };
  drawLeaf(148, 354, -2.25, 108, 28, "#255d38");
  drawLeaf(154, 352, -1.75, 132, 30, "#2f7447");
  drawLeaf(158, 354, -1.22, 118, 28, "#26643c");
  drawLeaf(144, 358, -2.65, 92, 24, "#3b8653");
  drawLeaf(162, 358, -0.78, 96, 25, "#367f4d");
  drawLeaf(152, 356, -1.52, 104, 24, "#45995e");

  // Terracotta pot
  const potGrad = ctx.createLinearGradient(102, 360, 202, 466);
  potGrad.addColorStop(0, "#d46c44");
  potGrad.addColorStop(0.65, "#b35330");
  potGrad.addColorStop(1, "#8c3d22");
  ctx.fillStyle = potGrad;
  ctx.beginPath();
  ctx.moveTo(104, 362);
  ctx.lineTo(200, 362);
  ctx.lineTo(186, 464);
  ctx.lineTo(118, 464);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "#c8623b";
  ctx.beginPath();
  ctx.roundRect(96, 348, 112, 20, 5);
  ctx.fill();

  // ── 3. Open Laptop (center hero object) ────────────────────────────────────
  // Cast shadow on desk
  ctx.fillStyle = "rgba(38, 24, 10, 0.34)";
  ctx.beginPath();
  ctx.roundRect(248, 456, 422, 64, 14);
  ctx.fill();

  // Laptop screen lid (dark aluminum + crisp bezel)
  ctx.fillStyle = "#22262e";
  ctx.beginPath();
  ctx.roundRect(284, 212, 350, 224, 12);
  ctx.fill();
  ctx.strokeStyle = "#8a929e";
  ctx.lineWidth = 3;
  ctx.stroke();

  // Illuminated laptop display
  const scr = ctx.createLinearGradient(298, 226, 620, 420);
  scr.addColorStop(0, "#101828");
  scr.addColorStop(1, "#1e293b");
  ctx.fillStyle = scr;
  ctx.fillRect(298, 226, 322, 194);

  // Subtle realistic editor UI on laptop screen
  ctx.fillStyle = "#273449";
  ctx.fillRect(298, 226, 322, 22);
  for (let i = 0; i < 3; i++) {
    ctx.fillStyle = ["#ef4444", "#f59e0b", "#22c55e"][i];
    ctx.beginPath();
    ctx.arc(312 + i * 12, 237, 4, 0, Math.PI * 2);
    ctx.fill();
  }
  const codeLines = [
    [60, "#818cf8"], [145, "#e2e8f0"], [110, "#38bdf8"], [190, "#94a3b8"],
    [82, "#34d399"], [168, "#e2e8f0"], [126, "#fbbf24"], [152, "#94a3b8"],
  ];
  codeLines.forEach(([len, color], i) => {
    ctx.fillStyle = color;
    ctx.fillRect(318 + (i % 3 === 1 ? 16 : 0), 262 + i * 18, len, 7);
  });
  // Mini chart card on right half of laptop screen
  ctx.fillStyle = "#182334";
  ctx.fillRect(500, 260, 104, 140);
  const bars = [44, 68, 52, 88, 76, 98];
  bars.forEach((bh, i) => {
    ctx.fillStyle = i === 5 ? "#38bdf8" : "#6366f1";
    ctx.fillRect(510 + i * 14, 384 - bh, 9, bh);
  });

  // Laptop base / keyboard deck (perspective trapezoid)
  const deckGrad = ctx.createLinearGradient(252, 434, 666, 510);
  deckGrad.addColorStop(0, "#d7dce3");
  deckGrad.addColorStop(1, "#aeb6c2");
  ctx.fillStyle = deckGrad;
  ctx.beginPath();
  ctx.moveTo(286, 436);
  ctx.lineTo(632, 436);
  ctx.lineTo(668, 504);
  ctx.lineTo(250, 504);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "#858e9c";
  ctx.fillRect(250, 504, 418, 9);

  // Dark keyboard key grid
  ctx.fillStyle = "#2b303a";
  for (let row = 0; row < 4; row++) {
    const y = 444 + row * 9;
    const inset = (3 - row) * 6;
    const xStart = 282 + inset;
    const xEnd = 636 - inset;
    const cols = 13;
    const kw = (xEnd - xStart - (cols - 1) * 3) / cols;
    for (let c = 0; c < cols; c++) {
      ctx.fillRect(xStart + c * (kw + 3), y, kw, 6);
    }
  }
  // Trackpad
  ctx.strokeStyle = "#7c8594";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(418, 482, 82, 18);

  // ── 4. Ceramic Coffee Mug (right foreground) ───────────────────────────────
  ctx.fillStyle = "rgba(38, 22, 10, 0.30)";
  ctx.beginPath();
  ctx.ellipse(756, 496, 52, 15, 0, 0, Math.PI * 2);
  ctx.fill();

  // Handle
  ctx.strokeStyle = "#f2efe8";
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.arc(792, 454, 20, -Math.PI * 0.45, Math.PI * 0.45);
  ctx.stroke();

  // Mug body
  const mugGrad = ctx.createLinearGradient(716, 418, 792, 492);
  mugGrad.addColorStop(0, "#ffffff");
  mugGrad.addColorStop(0.65, "#ece7dc");
  mugGrad.addColorStop(1, "#c8c0b1");
  ctx.fillStyle = mugGrad;
  ctx.beginPath();
  ctx.roundRect(716, 418, 76, 78, [6, 6, 14, 14]);
  ctx.fill();

  // Coffee rim
  ctx.fillStyle = "#e3ddd2";
  ctx.beginPath();
  ctx.ellipse(754, 420, 38, 10, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#3f2414";
  ctx.beginPath();
  ctx.ellipse(754, 421, 31, 7, 0, 0, Math.PI * 2);
  ctx.fill();

  // ── 5. Glass Water Bottle (far right midground) ────────────────────────────
  ctx.fillStyle = "rgba(40, 25, 12, 0.22)";
  ctx.beginPath();
  ctx.ellipse(868, 456, 30, 10, 0, 0, Math.PI * 2);
  ctx.fill();

  const btlGrad = ctx.createLinearGradient(844, 304, 892, 454);
  btlGrad.addColorStop(0, "#cde8f6");
  btlGrad.addColorStop(0.5, "#6aa8cf");
  btlGrad.addColorStop(1, "#396e94");
  ctx.fillStyle = btlGrad;
  ctx.beginPath();
  ctx.roundRect(844, 336, 48, 120, 12);
  ctx.fill();
  ctx.fillRect(856, 306, 24, 34);
  ctx.fillStyle = "#1f2937";
  ctx.beginPath();
  ctx.roundRect(854, 294, 28, 16, 3);
  ctx.fill();
  // Specular highlight
  ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
  ctx.fillRect(852, 348, 7, 94);

  // ── 6. Stack of Hardcover Books (lower left foreground) ────────────────────
  ctx.fillStyle = "rgba(38, 22, 10, 0.28)";
  ctx.fillRect(42, 536, 178, 16);
  // Bottom book (navy)
  ctx.fillStyle = "#243b6b";
  ctx.fillRect(48, 506, 166, 32);
  ctx.fillStyle = "#f4efe2";
  ctx.fillRect(54, 511, 152, 22);
  // Top book (forest green)
  ctx.fillStyle = "#2b5941";
  ctx.fillRect(62, 478, 146, 28);
  ctx.fillStyle = "#f6f2e7";
  ctx.fillRect(68, 483, 132, 18);
  ctx.fillStyle = "#d9b44a";
  ctx.fillRect(72, 488, 22, 8);
}

function drawFinancialTableScene(canvas) {
  const W = 960;
  const H = 600;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  // Crisp paper background
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  // Title block
  ctx.fillStyle = "#111827";
  ctx.font = "700 22px Georgia, serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("Quarterly Segment Performance — FY 2026", 44, 54);

  ctx.fillStyle = "#4b5563";
  ctx.font = "400 13px system-ui, -apple-system, sans-serif";
  ctx.fillText("Consolidated unaudited revenue and margin breakdown ($ in millions, except percentages)", 44, 76);

  // Table geometry
  const x0 = 44;
  const x1 = W - 44;
  const colX = [x0, 326, 434, 542, 650, 766, x1];
  const colAlign = ["left", "right", "right", "right", "right", "right"];
  const headers = ["Business Segment", "Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026", "FY Total"];

  let y = 102;
  const headerH = 44;
  const rowH = 41;

  // Header background band
  ctx.fillStyle = "#f1f5f9";
  ctx.fillRect(x0, y, x1 - x0, headerH);
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x0, y);
  ctx.lineTo(x1, y);
  ctx.moveTo(x0, y + headerH);
  ctx.lineTo(x1, y + headerH);
  ctx.stroke();

  ctx.fillStyle = "#0f172a";
  ctx.font = "700 14px system-ui, -apple-system, sans-serif";
  headers.forEach((text, i) => {
    ctx.textAlign = colAlign[i];
    const tx = colAlign[i] === "left" ? colX[i] + 12 : colX[i + 1] - 12;
    ctx.fillText(text, tx, y + 27);
  });

  y += headerH;

  const rows = [
    { section: "Cloud & Edge AI" },
    { cells: ["On-Device Inference SDK", "48.2", "56.4", "63.9", "74.5", "243.0"] },
    { cells: ["Managed WebGPU Clusters", "82.6", "91.0", "98.4", "112.8", "384.8"] },
    { cells: ["Model Registry & Caching", "29.4", "31.8", "35.2", "39.1", "135.5"] },
    { section: "Platform & Developer Services" },
    { cells: ["Enterprise Support & SLAs", "41.0", "43.5", "46.8", "50.2", "181.5"] },
    { cells: ["Observability & Telemetry", "22.8", "25.1", "28.4", "32.6", "108.9"] },
    { cells: ["Custom Quantization Lab", "14.5", "16.2", "18.9", "21.4", "71.0"] },
    { cells: ["Operating Margin (%)", "28.4%", "29.8%", "31.2%", "33.1%", "30.8%"] },
    { total: true, cells: ["Total Consolidated Revenue", "238.5", "264.0", "291.6", "330.6", "1,124.7"] },
  ];

  rows.forEach((row, idx) => {
    if (row.section) {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(x0, y, x1 - x0, rowH);
      ctx.fillStyle = "#1e3a8a";
      ctx.font = "700 13.5px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(row.section, x0 + 12, y + 26);
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, y + rowH);
      ctx.lineTo(x1, y + rowH);
      ctx.stroke();
      y += rowH;
      return;
    }

    if (row.total) {
      ctx.fillStyle = "#eef2ff";
      ctx.fillRect(x0, y, x1 - x0, rowH + 4);
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x1, y);
      ctx.moveTo(x0, y + rowH + 4);
      ctx.lineTo(x1, y + rowH + 4);
      ctx.stroke();
    } else if (idx % 2 === 1) {
      ctx.fillStyle = "#fcfcfd";
      ctx.fillRect(x0, y, x1 - x0, rowH);
    }

    ctx.fillStyle = row.total ? "#0f172a" : "#1f2937";
    ctx.font = row.total
      ? "700 14px system-ui, -apple-system, sans-serif"
      : "400 14px system-ui, -apple-system, sans-serif";

    row.cells.forEach((cell, i) => {
      ctx.textAlign = colAlign[i];
      const tx = colAlign[i] === "left" ? colX[i] + 12 : colX[i + 1] - 12;
      ctx.fillText(cell, tx, y + (row.total ? 28 : 26));
    });

    if (!row.total) {
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, y + rowH);
      ctx.lineTo(x1, y + rowH);
      ctx.stroke();
    }
    y += row.total ? rowH + 4 : rowH;
  });

  // Footnote
  ctx.fillStyle = "#64748b";
  ctx.font = "400 12px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("Note: Figures procedurally generated for local on-device Table Transformer Structure v1.1-all testing.", x0, y + 26);
}

const SCENES = {
  cityscape: { id: "cityscape", label: "Architectural Cityscape", draw: drawCityscapeScene },
  desk: { id: "desk", label: "Desk Workspace", draw: drawDeskScene },
  financials: { id: "financials", label: "Financial Report Table", draw: drawFinancialTableScene },
};

// ── Table Grid Geometry Helper ───────────────────────────────────────────────

function computeTableGrid(parts, threshold) {
  const visible = parts.filter((p) => p.score >= threshold);
  const rows = visible
    .filter((p) => p.label === "table row")
    .sort((a, b) => a.box.ymin - b.box.ymin);
  const cols = visible
    .filter((p) => p.label === "table column")
    .sort((a, b) => a.box.xmin - b.box.xmin);
  const headers = visible.filter((p) => p.label === "table column header");
  const projHeaders = visible.filter((p) => p.label === "table projected row header");
  const spans = visible.filter((p) => p.label === "table spanning cell");

  const cells = [];
  for (let r = 0; r < rows.length; r++) {
    const rb = rows[r].box;
    const isHeaderRow = headers.some(
      (h) => Math.min(rb.ymax, h.box.ymax) - Math.max(rb.ymin, h.box.ymin) > (rb.ymax - rb.ymin) * 0.4,
    );
    const isProjected = projHeaders.some(
      (h) => Math.min(rb.ymax, h.box.ymax) - Math.max(rb.ymin, h.box.ymin) > (rb.ymax - rb.ymin) * 0.4,
    );
    for (let c = 0; c < cols.length; c++) {
      const cb = cols[c].box;
      cells.push({
        r: r + 1,
        c: c + 1,
        isHeaderRow,
        isProjected,
        box: { xmin: cb.xmin, ymin: rb.ymin, xmax: cb.xmax, ymax: rb.ymax },
      });
    }
  }
  return { visible, rows, cols, headers, projHeaders, spans, cells };
}

// ── Geometry Intersection Helpers ────────────────────────────────────────────

function boxIntersectsLens(box, lx, ly, lr, shape) {
  if (shape === "rounded") {
    const x0 = lx - lr;
    const y0 = ly - lr * 0.72;
    const x1 = lx + lr;
    const y1 = ly + lr * 0.72;
    return !(box.xmax < x0 || box.xmin > x1 || box.ymax < y0 || box.ymin > y1);
  }
  const cx = Math.max(box.xmin, Math.min(lx, box.xmax));
  const cy = Math.max(box.ymin, Math.min(ly, box.ymax));
  const dx = cx - lx;
  const dy = cy - ly;
  return dx * dx + dy * dy <= lr * lr;
}

// ── Main Application Controller ──────────────────────────────────────────────

export function initAILensApp() {
  const els = {
    lensTabs: [...document.querySelectorAll("[data-lens-tab]")],
    lensBadges: {
      depth: document.querySelector('[data-lens-badge="depth"]'),
      objects: document.querySelector('[data-lens-badge="objects"]'),
      table: document.querySelector('[data-lens-badge="table"]'),
    },
    downloadAllBtn: document.getElementById("downloadAllLensesBtn"),
    lensPackStatus: document.getElementById("lensPackStatus"),
    loaderMounts: {
      depth: document.getElementById("loader-depth"),
      objects: document.getElementById("loader-objects"),
      table: document.getElementById("loader-table"),
    },
    sceneBtns: [...document.querySelectorAll("[data-scene]")],
    uploadBtn: document.getElementById("uploadBtn"),
    fileInput: document.getElementById("fileInput"),
    sceneLabel: document.getElementById("sceneLabel"),
    status: document.getElementById("stageStatus"),
    stage: document.getElementById("lensStage"),
    sceneCanvas: document.getElementById("sceneCanvas"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    lensHandle: document.getElementById("lensHandle"),
    lensHud: document.getElementById("lensHud"),
    radiusInput: document.getElementById("lensRadius"),
    radiusOut: document.getElementById("lensRadiusOut"),
    shapeCircleBtn: document.getElementById("shapeCircle"),
    shapeRoundedBtn: document.getElementById("shapeRounded"),
    freezeBtn: document.getElementById("freezeBtn"),
    fullRevealBtn: document.getElementById("fullRevealBtn"),
    rerunBtn: document.getElementById("rerunBtn"),
    // Lens-specific controls
    depthControls: document.getElementById("depthControls"),
    colormapSelect: document.getElementById("colormapSelect"),
    focusPlaneToggle: document.getElementById("focusPlaneToggle"),
    threshControls: document.getElementById("threshControls"),
    threshInput: document.getElementById("threshInput"),
    threshOut: document.getElementById("threshOut"),
    // Telemetry & Inspector
    rModel: document.getElementById("rModel"),
    rBackend: document.getElementById("rBackend"),
    rLoadMs: document.getElementById("rLoadMs"),
    rInferMs: document.getElementById("rInferMs"),
    rCoords: document.getElementById("rCoords"),
    inspectorTitle: document.getElementById("inspectorTitle"),
    inspectorBody: document.getElementById("inspectorBody"),
    // Code panel
    showCodeDetails: document.getElementById("showCodeDetails"),
    codeTabs: [...document.querySelectorAll("[data-code-file]")],
    codePre: document.getElementById("codePre"),
    copyCodeBtn: document.getElementById("copyCodeBtn"),
    copyStatus: document.getElementById("copyStatus"),
  };

  const state = {
    activeLens: "depth",
    activeScene: "cityscape",
    customSceneSeq: 0,
    customSceneName: "",
    userPinnedScene: false,
    sceneDataURL: "",
    sceneWidth: 960,
    sceneHeight: 600,
    // Lens aperture state (normalized 0..1 coordinates + radius in CSS px relative to stage)
    lensNormX: 0.5,
    lensNormY: 0.52,
    lensRadius: 135,
    lensShape: "circle", // "circle" | "rounded"
    frozen: false,
    fullReveal: false,
    // Lens-specific options
    colormap: "turbo",
    focusPlane: true,
    thresholds: { objects: 0.35, table: 0.50 },
    // Per-lens clients, loaders, and cached results
    clients: {
      depth: new LensWorkerClient("depth"),
      objects: new LensWorkerClient("objects"),
      table: new LensWorkerClient("table"),
    },
    loaders: {},
    loaderObservers: {},
    lensStates: {
      depth: { state: "checking", error: "" },
      objects: { state: "checking", error: "" },
      table: { state: "checking", error: "" },
    },
    stateWaiters: {
      depth: new Set(),
      objects: new Set(),
      table: new Set(),
    },
    batchActive: false,
    batchTargets: new Set(),
    results: new Map(), // key = `${sceneKey}::${lensId}`
    depthCanvases: new Map(), // key = `${sceneKey}::${colormap}` -> HTMLCanvasElement
    runningLens: null,
  };

  function currentSceneKey() {
    return state.activeScene === "custom" ? `custom-${state.customSceneSeq}` : state.activeScene;
  }

  function currentResult() {
    return state.results.get(`${currentSceneKey()}::${state.activeLens}`) || null;
  }

  function setStatus(text, kind = "") {
    els.status.textContent = text;
    els.status.classList.toggle("err", kind === "err");
    els.status.classList.toggle("ok", kind === "ok");
  }

  // ── Scene Drawing & Upload ─────────────────────────────────────────────────

  function renderProceduralScene(sceneId) {
    const spec = SCENES[sceneId] || SCENES.cityscape;
    spec.draw(els.sceneCanvas);
    state.sceneWidth = els.sceneCanvas.width;
    state.sceneHeight = els.sceneCanvas.height;
    els.overlayCanvas.width = state.sceneWidth;
    els.overlayCanvas.height = state.sceneHeight;
    els.stage.style.aspectRatio = `${state.sceneWidth} / ${state.sceneHeight}`;
    state.sceneDataURL = els.sceneCanvas.toDataURL("image/png");
    els.sceneLabel.textContent = `${spec.label} · ${state.sceneWidth}×${state.sceneHeight}`;
    syncSceneButtons();
  }

  async function loadUploadedFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Please select a valid image file (PNG, JPEG, WebP, etc.).", "err");
      return;
    }
    try {
      const url = URL.createObjectURL(file);
      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = () => reject(new Error("Could not decode the selected image."));
        img.src = url;
      });
      const maxW = 960;
      const maxH = 720;
      const scale = Math.min(1, maxW / img.naturalWidth, maxH / img.naturalHeight);
      const w = Math.max(64, Math.round(img.naturalWidth * scale));
      const h = Math.max(64, Math.round(img.naturalHeight * scale));
      els.sceneCanvas.width = w;
      els.sceneCanvas.height = h;
      els.sceneCanvas.getContext("2d").drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);

      state.activeScene = "custom";
      state.customSceneSeq += 1;
      state.customSceneName = file.name;
      state.userPinnedScene = true;
      state.sceneWidth = w;
      state.sceneHeight = h;
      els.overlayCanvas.width = w;
      els.overlayCanvas.height = h;
      els.stage.style.aspectRatio = `${w} / ${h}`;
      state.sceneDataURL = els.sceneCanvas.toDataURL("image/jpeg", 0.92);
      els.sceneLabel.textContent = `Uploaded photo: ${file.name} (${w}×${h}, local only)`;
      syncSceneButtons();
      clearOverlay();
      await maybeRunActiveLens();
    } catch (err) {
      setStatus(`Image load error: ${err?.message || err}`, "err");
    }
  }

  function syncSceneButtons() {
    for (const btn of els.sceneBtns) {
      const active = btn.dataset.scene === state.activeScene;
      btn.setAttribute("aria-pressed", String(active));
      btn.classList.toggle("active", active);
    }
  }

  // ── Shared createModelLoader Mounting & Multi-Lens Quick-Start ────────────

  function readLoaderState(lensId) {
    const loader = state.loaders[lensId];
    if (typeof loader?.getSnapshot === "function") {
      const snap = loader.getSnapshot();
      if (snap?.state) return snap.state;
    }
    const mount = els.loaderMounts[lensId];
    return mount?.querySelector(".model-loader")?.dataset.state || state.lensStates[lensId]?.state || "checking";
  }

  function updateLensState(lensId, nextState, errorText) {
    const prev = state.lensStates[lensId] || { state: "checking", error: "" };
    let nextError = prev.error;
    if (typeof errorText === "string") {
      nextError = errorText;
    } else if (nextState === "error") {
      const mountErr = els.loaderMounts[lensId]?.querySelector(".status.err")?.textContent?.trim();
      if (mountErr) nextError = mountErr;
    } else if (
      nextState === "ready" ||
      nextState === "downloading" ||
      nextState === "initialising" ||
      nextState === "download-required" ||
      nextState === "released"
    ) {
      nextError = "";
    }
    state.lensStates[lensId] = { state: nextState, error: nextError };
    for (const waiter of [...state.stateWaiters[lensId]]) {
      waiter(nextState);
    }
    syncLensPackUI();
  }

  function waitForLensState(lensId, predicate, options = {}) {
    const opts = typeof options === "number" ? { timeoutMs: options } : options;
    return createLensTransitionWaiter({
      addWaiter: (fn) => state.stateWaiters[lensId].add(fn),
      removeWaiter: (fn) => state.stateWaiters[lensId].delete(fn),
      readState: () => readLoaderState(lensId),
      predicate,
      requireTransition: Boolean(opts.requireTransition),
      initialState: opts.initialState ?? readLoaderState(lensId),
      timeoutMs: opts.timeoutMs ?? 300_000,
      label: LENSES[lensId].label,
    });
  }

  function syncLensPackUI() {
    const summary = summarizeLensPack(state.lensStates, LENSES);

    // Update compact per-tab readiness badges using textContent only.
    for (const id of Object.keys(LENSES)) {
      const badge = els.lensBadges[id];
      if (!badge) continue;
      const st = state.lensStates[id]?.state || "checking";
      if (st === "ready") {
        badge.textContent = "Ready";
        badge.dataset.state = "ready";
        badge.hidden = false;
      } else if (st === "downloading" || st === "initialising") {
        badge.textContent = st === "downloading" ? "Downloading…" : "Loading…";
        badge.dataset.state = "busy";
        badge.hidden = false;
      } else if (st === "error") {
        badge.textContent = "Error";
        badge.dataset.state = "error";
        badge.hidden = false;
      } else if (st === "released") {
        badge.textContent = "Cached";
        badge.dataset.state = "cached";
        badge.hidden = false;
      } else {
        badge.textContent = "";
        badge.dataset.state = "";
        badge.hidden = true;
      }
    }

    if (els.downloadAllBtn) {
      els.downloadAllBtn.textContent = summary.label;
      els.downloadAllBtn.disabled = state.batchActive || summary.disabled;
      els.downloadAllBtn.dataset.packPhase = state.batchActive ? "busy" : summary.phase;
    }

    if (els.lensPackStatus) {
      els.lensPackStatus.classList.remove("err", "ok");
      if (summary.failedLenses.length > 0) {
        const details = summary.failedLenses
          .map((f) => `${f.label}${f.error ? ` (${f.error})` : ""}`)
          .join("; ");
        els.lensPackStatus.textContent = `Lens load failed: ${details}. Click Retry or open that lens tab for details.`;
        els.lensPackStatus.classList.add("err");
        els.lensPackStatus.hidden = false;
      } else if (state.batchActive || summary.phase === "busy") {
        els.lensPackStatus.textContent = formatLensPackProgressText(state.lensStates, LENSES, {
          batchActive: state.batchActive,
          batchTargets: state.batchTargets,
        });
        els.lensPackStatus.hidden = false;
      } else if (summary.phase === "ready") {
        els.lensPackStatus.textContent = "All 3 vision lenses are ready — switch tabs above to inspect instantaneously.";
        els.lensPackStatus.classList.add("ok");
        els.lensPackStatus.hidden = false;
      } else {
        els.lensPackStatus.textContent = "";
        els.lensPackStatus.hidden = true;
      }
    }
  }

  function findPrimaryLoaderButton(mount, loaderState) {
    const buttons = [...(mount?.querySelectorAll(".loader-actions button") || [])];
    if (!buttons.length) return null;
    if (loaderState === "check-timeout") {
      return buttons.find((b) => /^Continue/i.test(b.textContent || "")) || buttons[0];
    }
    return buttons[0];
  }

  async function triggerSingleLensLoader(lensId) {
    ensureLoaderMounted(lensId);
    const mount = els.loaderMounts[lensId];
    const loader = state.loaders[lensId];
    const initial = readLoaderState(lensId);
    if (initial === "ready" || initial === "unsupported") return initial;

    if (initial === "checking") {
      await waitForLensState(lensId, (st) => st !== "checking", { timeoutMs: 8000 }).promise;
    }
    const afterCheck = readLoaderState(lensId);
    if (afterCheck === "ready" || afterCheck === "unsupported") return afterCheck;

    if (afterCheck === "downloading" || afterCheck === "initialising") {
      return waitForLensState(
        lensId,
        (st) => st !== "downloading" && st !== "initialising",
        { timeoutMs: 300_000 },
      ).promise;
    }

    const waiter = waitForLensState(lensId, isSettledAfterAction, {
      requireTransition: true,
      initialState: afterCheck,
      timeoutMs: 300_000,
    });
    try {
      if (typeof loader?.triggerPrimaryAction === "function") {
        await Promise.resolve().then(() => loader.triggerPrimaryAction());
      } else {
        const btn = findPrimaryLoaderButton(mount, afterCheck);
        if (!btn) {
          throw new Error(`No download/load action available for ${LENSES[lensId].label}`);
        }
        btn.click();
      }
    } catch (err) {
      waiter.cancel();
      throw err;
    }
    return waiter.promise;
  }

  async function downloadAllRemainingLenses() {
    if (state.batchActive) return;
    for (const id of Object.keys(LENSES)) ensureLoaderMounted(id);
    const summary = summarizeLensPack(state.lensStates, LENSES);
    if (summary.actionableIds.length === 0) return;

    const ordered = orderLensesForBatch(summary.actionableIds, state.activeLens);
    state.batchActive = true;
    state.batchTargets = new Set(ordered);
    syncLensPackUI();

    try {
      const outcomes = await runBoundedQueue(
        ordered,
        async (lensId) => triggerSingleLensLoader(lensId),
        2,
      );
      for (const outcome of outcomes) {
        if (outcome.status === "rejected") {
          updateLensState(outcome.item, "error", String(outcome.reason?.message || outcome.reason));
        }
      }
    } finally {
      state.batchActive = false;
      state.batchTargets.clear();
      syncLensPackUI();
    }
  }

  function ensureLoaderMounted(lensId) {
    if (state.loaders[lensId]) return;
    const spec = LENSES[lensId];
    const client = state.clients[lensId];
    const mount = els.loaderMounts[lensId];

    const loader = createModelLoader({
      mount,
      group: false,
      model: {
        modelId: spec.modelId,
        runtime: "transformers.js",
        dtype: spec.dtype,
        sizeMB: spec.sizeMB,
        requiresWebGPU: false,
      },
      load: async (onProgress) => {
        await client.load(onProgress);
        return client;
      },
      onReady: async () => {
        updateLensState(lensId, "ready", "");
        if (state.activeLens === lensId) {
          els.rerunBtn.disabled = false;
          await maybeRunActiveLens();
        }
      },
      onError: (err) => {
        const message = String(err?.message || err || "Initialisation failed");
        updateLensState(lensId, "error", message);
        if (state.activeLens === lensId) {
          setStatus(`Failed to initialise ${spec.modelName}: ${message}`, "err");
        }
      },
      dispose: async () => {
        await client.dispose();
      },
      onDispose: () => {
        // Clear cached results for this lens so the user sees an honest unloaded state.
        for (const key of [...state.results.keys()]) {
          if (key.endsWith(`::${lensId}`)) state.results.delete(key);
        }
        updateLensState(lensId, "released", "");
        if (state.activeLens === lensId) {
          els.rerunBtn.disabled = true;
          clearOverlay();
          setStatus(`${spec.modelName} released from memory. Reload from cache anytime.`);
          updateTelemetryAndInspector();
        }
      },
    });
    state.loaders[lensId] = loader;

    if (typeof loader?.subscribe === "function") {
      loader.subscribe((snap) => {
        if (snap?.state) updateLensState(lensId, snap.state, snap.error || undefined);
      });
    }
    if (typeof MutationObserver !== "undefined" && mount) {
      const obs = new MutationObserver(() => {
        const domState = mount.querySelector(".model-loader")?.dataset.state;
        if (domState && domState !== state.lensStates[lensId]?.state) {
          updateLensState(lensId, domState);
        }
      });
      obs.observe(mount, { subtree: true, attributes: true, attributeFilter: ["data-state"], childList: true });
      state.loaderObservers[lensId] = obs;
    }
    const initialDomState = mount?.querySelector(".model-loader")?.dataset.state;
    if (initialDomState) updateLensState(lensId, initialDomState);
  }

  // ── Real Local Inference Runner ────────────────────────────────────────────

  async function maybeRunActiveLens(force = false) {
    const lensId = state.activeLens;
    const spec = LENSES[lensId];
    const client = state.clients[lensId];

    els.rerunBtn.disabled = !client.ready;

    const cacheKey = `${currentSceneKey()}::${lensId}`;
    if (!force && state.results.has(cacheKey)) {
      paintCurrentOverlay();
      updateTelemetryAndInspector();
      const cached = state.results.get(cacheKey);
      setStatus(`${spec.label} ready (${cached.ms} ms on ${cached.device.toUpperCase()} · ${cached.dtype}). Drag or use arrow keys to inspect.`, "ok");
      return;
    }

    if (!client.ready) {
      clearOverlay();
      setStatus(`Download or initialise ${spec.modelName} (~${spec.sizeMB} MB) in Engine & Local Models below to activate ${spec.label}.`);
      updateTelemetryAndInspector();
      return;
    }

    const seqLens = lensId;
    const seqScene = currentSceneKey();
    state.runningLens = seqLens;
    els.rerunBtn.disabled = true;
    setStatus(`Running ${spec.modelName} locally in Web Worker…`);

    try {
      const extra = seqLens === "depth" ? { map: state.colormap } : {};
      const result = await client.run(state.sceneDataURL, extra);

      if (seqLens === "depth") {
        // Store colorized canvas offscreen so redraws during scrubbing are pure drawImage()
        const c = document.createElement("canvas");
        c.width = result.width;
        c.height = result.height;
        if (result.bitmap) {
          c.getContext("2d").drawImage(result.bitmap, 0, 0);
          result.bitmap.close?.();
          result.bitmap = null;
        } else {
          const ctx = c.getContext("2d");
          const img = ctx.createImageData(result.width, result.height);
          for (let i = 0; i < result.depth.length; i++) {
            const [r, g, b] = sampleColorMap(state.colormap, result.depth[i] / 255);
            const o = i * 4;
            img.data[o] = r;
            img.data[o + 1] = g;
            img.data[o + 2] = b;
            img.data[o + 3] = 255;
          }
          ctx.putImageData(img, 0, 0);
        }
        state.depthCanvases.set(`${seqScene}::${state.colormap}`, c);
      }

      state.results.set(`${seqScene}::${seqLens}`, result);

      if (state.activeLens === seqLens && currentSceneKey() === seqScene) {
        paintCurrentOverlay();
        updateTelemetryAndInspector();
        setStatus(
          `${spec.label} complete in ${result.ms} ms (${result.device.toUpperCase()} · ${result.dtype}). Move the lens to inspect live AI readouts.`,
          "ok",
        );
      }
    } catch (err) {
      if (state.activeLens === seqLens) {
        setStatus(`${spec.label} inference failed: ${err?.message || err}`, "err");
      }
    } finally {
      state.runningLens = null;
      els.rerunBtn.disabled = !state.clients[state.activeLens].ready;
    }
  }

  // ── Overlay Rendering (Depth / Object Radar / Table Grid) ──────────────────

  function clearOverlay() {
    const ctx = els.overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, els.overlayCanvas.width, els.overlayCanvas.height);
  }

  function paintCurrentOverlay() {
    const res = currentResult();
    const ctx = els.overlayCanvas.getContext("2d");
    const W = els.overlayCanvas.width;
    const H = els.overlayCanvas.height;
    ctx.clearRect(0, 0, W, H);
    if (!res) return;

    const lx = state.lensNormX * W;
    const ly = state.lensNormY * H;

    if (state.activeLens === "depth") {
      const mapCanvas = state.depthCanvases.get(`${currentSceneKey()}::${state.colormap}`);
      if (mapCanvas) {
        ctx.drawImage(mapCanvas, 0, 0, W, H);
      }
      // Subtle depth-plane iso-contour highlight matching the center pixel depth
      if (state.focusPlane && res.depth) {
        const dx = Math.max(0, Math.min(res.width - 1, Math.round(state.lensNormX * (res.width - 1))));
        const dy = Math.max(0, Math.min(res.height - 1, Math.round(state.lensNormY * (res.height - 1))));
        const centerVal = res.depth[dy * res.width + dx];
        const band = 14; // ±5.5% depth band
        // Draw sparse focus-band contour overlay on a small grid for instant 60fps feedback
        const stepX = Math.max(2, Math.round(res.width / 120));
        const stepY = Math.max(2, Math.round(res.height / 75));
        const scaleX = W / res.width;
        const scaleY = H / res.height;
        ctx.fillStyle = "rgba(255, 255, 255, 0.34)";
        for (let py = 0; py < res.height; py += stepY) {
          const rowOff = py * res.width;
          for (let px = 0; px < res.width; px += stepX) {
            if (Math.abs(res.depth[rowOff + px] - centerVal) <= band) {
              ctx.fillRect(px * scaleX, py * scaleY, stepX * scaleX, stepY * scaleY);
            }
          }
        }
      }
      return;
    }

    if (state.activeLens === "objects") {
      // Slightly dimmed backdrop inside the radar aperture so boxes & labels pop crisply
      ctx.drawImage(els.sceneCanvas, 0, 0, W, H);
      ctx.fillStyle = "rgba(15, 23, 42, 0.24)";
      ctx.fillRect(0, 0, W, H);

      const threshold = state.thresholds.objects;
      const visible = res.items.filter((d) => d.score >= threshold);
      const radiusImg = (state.lensRadius / Math.max(1, els.stage.clientWidth)) * W;

      visible.forEach((d, i) => {
        const color = OBJECT_PALETTE[i % OBJECT_PALETTE.length];
        const { xmin, ymin, xmax, ymax } = d.box;
        const bw = xmax - xmin;
        const bh = ymax - ymin;
        const inLens = state.fullReveal || boxIntersectsLens(d.box, lx, ly, radiusImg, state.lensShape);

        ctx.save();
        ctx.fillStyle = inLens ? `${color}30` : `${color}18`;
        ctx.fillRect(xmin, ymin, bw, bh);
        ctx.strokeStyle = color;
        ctx.lineWidth = inLens ? 3.5 : 2;
        ctx.strokeRect(xmin, ymin, bw, bh);

        // Label badge
        const text = `${d.label} ${(d.score * 100).toFixed(0)}%`;
        ctx.font = "600 14px system-ui, -apple-system, sans-serif";
        const tw = ctx.measureText(text).width + 14;
        const th = 22;
        const tagY = ymin > th + 4 ? ymin - th - 2 : ymin + 2;
        const tagX = Math.max(2, Math.min(W - tw - 2, xmin));
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.roundRect(tagX, tagY, tw, th, 4);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(text, tagX + 7, tagY + th / 2);
        ctx.restore();
      });
      return;
    }

    if (state.activeLens === "table") {
      ctx.drawImage(els.sceneCanvas, 0, 0, W, H);
      ctx.fillStyle = "rgba(255, 255, 255, 0.14)";
      ctx.fillRect(0, 0, W, H);

      const grid = computeTableGrid(res.items, state.thresholds.table);

      // Draw columns, rows, headers, spanning cells
      for (const p of grid.visible) {
        const meta = STRUCT_COLORS[p.label] || { stroke: "#334155", fill: "rgba(51,65,85,0.1)" };
        const { xmin, ymin, xmax, ymax } = p.box;
        ctx.fillStyle = meta.fill;
        ctx.fillRect(xmin, ymin, xmax - xmin, ymax - ymin);
        ctx.strokeStyle = meta.stroke;
        ctx.lineWidth = p.label === "table" ? 2.5 : 1.75;
        ctx.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin);
      }

      // Highlight the exact cell under the lens center
      const activeCell = grid.cells.find(
        (cell) =>
          lx >= cell.box.xmin && lx <= cell.box.xmax &&
          ly >= cell.box.ymin && ly <= cell.box.ymax,
      );
      if (activeCell) {
        const b = activeCell.box;
        ctx.fillStyle = "rgba(63, 53, 232, 0.24)";
        ctx.fillRect(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin);
        ctx.strokeStyle = "#3f35e8";
        ctx.lineWidth = 3;
        ctx.strokeRect(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin);

        const tag = `R${activeCell.r}·C${activeCell.c}`;
        ctx.font = "700 13px ui-monospace, Menlo, monospace";
        const tw = ctx.measureText(tag).width + 12;
        ctx.fillStyle = "#3f35e8";
        ctx.beginPath();
        ctx.roundRect(b.xmin + 3, Math.max(2, b.ymin - 22), tw, 20, 4);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(tag, b.xmin + 9, Math.max(12, b.ymin - 12));
      }
    }
  }

  // ── Lens Positioning, Masking & Live Aperture Inspector ────────────────────

  function updateLensVisuals() {
    const rect = els.stage.getBoundingClientRect();
    const stageW = Math.max(1, rect.width);
    const stageH = Math.max(1, rect.height);
    const pxX = state.lensNormX * stageW;
    const pxY = state.lensNormY * stageH;
    // Clamp radius gracefully on narrow mobile screens so the lens never overflows
    const effRadius = Math.min(state.lensRadius, Math.max(48, stageW * 0.42));

    els.stage.style.setProperty("--lens-x", `${pxX.toFixed(1)}px`);
    els.stage.style.setProperty("--lens-y", `${pxY.toFixed(1)}px`);
    els.stage.style.setProperty("--lens-r", `${effRadius.toFixed(1)}px`);
    els.stage.dataset.shape = state.lensShape;
    els.stage.dataset.reveal = state.fullReveal ? "full" : "lens";
    els.stage.dataset.frozen = state.frozen ? "true" : "false";

    // Keep the lens handle positioned & sized cleanly inside stage bounds
    const handleW = effRadius * 2;
    const handleH = state.lensShape === "rounded" ? effRadius * 1.44 : effRadius * 2;
    els.lensHandle.style.width = `${handleW.toFixed(1)}px`;
    els.lensHandle.style.height = `${handleH.toFixed(1)}px`;
    els.lensHandle.style.left = `${pxX.toFixed(1)}px`;
    els.lensHandle.style.top = `${pxY.toFixed(1)}px`;
    els.lensHandle.setAttribute(
      "aria-valuetext",
      `${Math.round(state.lensNormX * 100)}% horizontal, ${Math.round(state.lensNormY * 100)}% vertical`,
    );

    // Flip HUD pill above the lens if near the bottom edge
    els.lensHud.dataset.place = state.lensNormY > 0.72 ? "top" : "bottom";

    if (state.activeLens === "depth" || state.activeLens === "table" || state.activeLens === "objects") {
      if (currentResult()) paintCurrentOverlay();
    }
    updateTelemetryAndInspector();
  }

  function updateTelemetryAndInspector() {
    const spec = LENSES[state.activeLens];
    const client = state.clients[state.activeLens];
    const res = currentResult();
    const imgX = Math.round(state.lensNormX * state.sceneWidth);
    const imgY = Math.round(state.lensNormY * state.sceneHeight);

    els.rModel.textContent = spec.modelName;
    els.rBackend.textContent = res ? `${res.device.toUpperCase()} (${res.dtype})` : `${client.device.toUpperCase()} (${spec.dtype})`;
    els.rLoadMs.textContent = client.loadMs != null ? `${client.loadMs} ms` : "–";
    els.rInferMs.textContent = res ? `${res.ms} ms` : "–";
    els.rCoords.textContent = `(${imgX}, ${imgY}) · r=${state.lensRadius}px`;

    if (!res) {
      els.lensHud.textContent = `${spec.shortLabel} · awaiting model`;
      els.inspectorTitle.textContent = `Inside the Lens — ${spec.label}`;
      const p = document.createElement("p");
      p.className = "muted";
      p.style.margin = "0";
      p.style.fontFamily = "var(--font-mono)";
      p.style.fontSize = "0.82rem";
      p.textContent = `Load ${spec.modelName} in Engine & Local Models below to run local analysis on this scene.`;
      els.inspectorBody.replaceChildren(p);
      return;
    }

    const radiusImg = (state.lensRadius / Math.max(1, els.stage.clientWidth)) * state.sceneWidth;

    if (state.activeLens === "depth") {
      const dx = Math.max(0, Math.min(res.width - 1, Math.round(state.lensNormX * (res.width - 1))));
      const dy = Math.max(0, Math.min(res.height - 1, Math.round(state.lensNormY * (res.height - 1))));
      const centerVal = res.depth[dy * res.width + dx] / 255;
      const plane = centerVal >= 0.66 ? "Near / Foreground" : centerVal >= 0.34 ? "Midground" : "Far / Background";

      // Sample aperture mean/min/max over a fast stride inside the lens
      const lrW = (radiusImg / state.sceneWidth) * res.width;
      const lrH = (radiusImg / state.sceneHeight) * res.height;
      const xMin = Math.max(0, Math.floor(dx - lrW));
      const xMax = Math.min(res.width - 1, Math.ceil(dx + lrW));
      const yMin = Math.max(0, Math.floor(dy - lrH));
      const yMax = Math.min(res.height - 1, Math.ceil(dy + lrH));
      let mn = 255;
      let mx = 0;
      let sum = 0;
      let cnt = 0;
      for (let py = yMin; py <= yMax; py += 3) {
        const off = py * res.width;
        for (let px = xMin; px <= xMax; px += 3) {
          const v = res.depth[off + px];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
          sum += v;
          cnt++;
        }
      }
      const mean = cnt ? sum / (cnt * 255) : centerVal;
      const minN = cnt ? mn / 255 : centerVal;
      const maxN = cnt ? mx / 255 : centerVal;
      const rawSpan = res.rawMin != null && res.rawMax != null
        ? `${res.rawMin.toFixed(2)} → ${res.rawMax.toFixed(2)}`
        : "n/a";
      const dims = res.rawDims ? res.rawDims.join("×") : `${res.width}×${res.height}`;

      els.lensHud.textContent = `Depth ${centerVal.toFixed(2)} · ${plane}`;
      els.inspectorTitle.textContent = `Inside the Lens — Depth X-Ray (${dims} tensor)`;
      els.inspectorBody.innerHTML = `
        <div class="inspector-metrics">
          <div class="metric-box"><span class="muted">Center depth</span><strong>${centerVal.toFixed(2)}</strong><small>${plane}</small></div>
          <div class="metric-box"><span class="muted">Lens mean</span><strong>${mean.toFixed(2)}</strong><small>min ${minN.toFixed(2)} · max ${maxN.toFixed(2)}</small></div>
          <div class="metric-box"><span class="muted">Raw tensor range</span><strong>${rawSpan}</strong><small>predicted_depth (${dims})</small></div>
        </div>
        <div class="depth-meter" aria-label="Center pixel relative depth ${Math.round(centerVal * 100)} percent">
          <span class="muted">0.00 Far</span>
          <div class="depth-meter-track"><div class="depth-meter-pin" style="left:${(centerVal * 100).toFixed(1)}%"></div></div>
          <span class="muted">1.00 Near</span>
        </div>
      `;
      return;
    }

    if (state.activeLens === "objects") {
      const thresh = state.thresholds.objects;
      const visible = res.items.filter((d) => d.score >= thresh);
      const inLens = visible.filter((d) =>
        state.fullReveal || boxIntersectsLens(d.box, imgX, imgY, radiusImg, state.lensShape),
      );
      const top = inLens[0];
      els.lensHud.textContent = top
        ? `${inLens.length} in lens · ${top.label} ${(top.score * 100).toFixed(0)}%`
        : `${inLens.length} in lens (${visible.length} total)`;

      els.inspectorTitle.textContent = `Inside the Lens — Object Radar (${inLens.length} in aperture · ${visible.length} above ${(thresh * 100).toFixed(0)}%)`;
      if (!visible.length) {
        els.inspectorBody.innerHTML = `<p class="muted" style="margin:0;font-family:var(--font-mono);font-size:0.82rem">
          0 detections above ${(thresh * 100).toFixed(0)}% confidence (${res.items.length} above 5% floor). Lower the confidence threshold slider or upload a photo.
        </p>`;
      } else {
        const rowsHtml = visible.slice(0, 12).map((d) => {
          const hit = inLens.includes(d);
          const w = Math.round(d.box.xmax - d.box.xmin);
          const h = Math.round(d.box.ymax - d.box.ymin);
          return `<tr class="${hit ? "hit-row" : ""}">
            <td>${hit ? '<span class="tag tag-run">In lens</span>' : '<span class="tag">Frame</span>'}</td>
            <td><strong>${escapeHTML(d.label)}</strong></td>
            <td>${(d.score * 100).toFixed(1)}%</td>
            <td>${Math.round(d.box.xmin)}, ${Math.round(d.box.ymin)} (${w}×${h})</td>
          </tr>`;
        }).join("");
        els.inspectorBody.innerHTML = `
          <div class="table-scroll">
            <table>
              <thead><tr><th>Aperture</th><th>Class</th><th>Confidence</th><th>Box (x, y · w×h)</th></tr></thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        `;
      }
      return;
    }

    if (state.activeLens === "table") {
      const thresh = state.thresholds.table;
      const grid = computeTableGrid(res.items, thresh);
      const activeCell = grid.cells.find(
        (cell) =>
          imgX >= cell.box.xmin && imgX <= cell.box.xmax &&
          imgY >= cell.box.ymin && imgY <= cell.box.ymax,
      );

      if (activeCell) {
        const role = activeCell.isHeaderRow
          ? "Column Header"
          : activeCell.isProjected
          ? "Section Header"
          : "Data Cell";
        els.lensHud.textContent = `Row ${activeCell.r} · Col ${activeCell.c} (${role})`;
      } else {
        els.lensHud.textContent = `${grid.rows.length} rows × ${grid.cols.length} cols detected`;
      }

      els.inspectorTitle.textContent = `Inside the Lens — Table Structure X-Ray (${grid.rows.length} rows × ${grid.cols.length} columns)`;
      const cellDesc = activeCell
        ? `Row ${activeCell.r}, Col ${activeCell.c} · ${
            activeCell.isHeaderRow ? "Column header" : activeCell.isProjected ? "Projected section header" : "Body cell"
          } (${Math.round(activeCell.box.xmax - activeCell.box.xmin)}×${Math.round(activeCell.box.ymax - activeCell.box.ymin)} px)`
        : "Move the lens over a table cell to inspect its row × column intersection.";

      els.inspectorBody.innerHTML = `
        <div class="inspector-metrics">
          <div class="metric-box"><span class="muted">Reconstructed grid</span><strong>${grid.rows.length} × ${grid.cols.length}</strong><small>${grid.cells.length} cell intersections</small></div>
          <div class="metric-box"><span class="muted">Header bands</span><strong>${grid.headers.length} col · ${grid.projHeaders.length} section</strong><small>${grid.spans.length} spanning cell(s)</small></div>
          <div class="metric-box"><span class="muted">Under lens center</span><strong>${activeCell ? `R${activeCell.r} · C${activeCell.c}` : "Outside grid"}</strong><small>${escapeHTML(cellDesc)}</small></div>
        </div>
      `;
    }
  }

  // ── Lens Mode Switching ────────────────────────────────────────────────────

  function syncLensControlsUI() {
    const isDepth = state.activeLens === "depth";
    els.depthControls.hidden = !isDepth;
    els.threshControls.hidden = isDepth;
    if (!isDepth) {
      const val = state.thresholds[state.activeLens];
      els.threshInput.min = state.activeLens === "table" ? "0.25" : "0.05";
      els.threshInput.value = String(val);
      els.threshOut.textContent = `${Math.round(val * 100)}%`;
    }

    for (const tab of els.lensTabs) {
      const active = tab.dataset.lensTab === state.activeLens;
      tab.setAttribute("aria-pressed", String(active));
      tab.classList.toggle("active", active);
    }
    for (const [id, mount] of Object.entries(els.loaderMounts)) {
      mount.hidden = id !== state.activeLens;
    }
  }

  async function selectLens(lensId) {
    if (!LENSES[lensId]) return;
    state.activeLens = lensId;

    // Auto-select the lens's natural companion scene unless the user explicitly pinned/uploaded one.
    if (!state.userPinnedScene && state.activeScene !== LENSES[lensId].defaultScene) {
      state.activeScene = LENSES[lensId].defaultScene;
      renderProceduralScene(state.activeScene);
    }

    syncLensControlsUI();
    ensureLoaderMounted(lensId);
    clearOverlay();
    await maybeRunActiveLens();
    updateLensVisuals();
  }

  // ── Pointer & Keyboard Lens Interactions ───────────────────────────────────

  function moveLensFromClientPoint(clientX, clientY) {
    if (state.frozen) return;
    const rect = els.stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    state.lensNormX = Math.max(0.04, Math.min(0.96, (clientX - rect.left) / rect.width));
    state.lensNormY = Math.max(0.04, Math.min(0.96, (clientY - rect.top) / rect.height));
    updateLensVisuals();
  }

  let dragging = false;
  els.stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    if (state.frozen) {
      setStatus("Lens is frozen — click Unfreeze Lens to move it again.");
      return;
    }
    dragging = true;
    els.stage.setPointerCapture?.(e.pointerId);
    moveLensFromClientPoint(e.clientX, e.clientY);
  });

  els.stage.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    moveLensFromClientPoint(e.clientX, e.clientY);
  });

  const endDrag = (e) => {
    if (!dragging) return;
    dragging = false;
    try {
      els.stage.releasePointerCapture?.(e.pointerId);
    } catch { /* ignore */ }
  };
  els.stage.addEventListener("pointerup", endDrag);
  els.stage.addEventListener("pointercancel", endDrag);

  // Drag-and-drop image upload directly onto stage
  els.stage.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.stage.dataset.dropHover = "true";
  });
  els.stage.addEventListener("dragleave", () => {
    delete els.stage.dataset.dropHover;
  });
  els.stage.addEventListener("drop", (e) => {
    e.preventDefault();
    delete els.stage.dataset.dropHover;
    const file = e.dataTransfer?.files?.[0];
    if (file) void loadUploadedFile(file);
  });

  // Keyboard navigation on the lens aperture handle
  els.lensHandle.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 0.08 : 0.03;
    let handled = true;
    if (e.key === "ArrowLeft") {
      state.lensNormX = Math.max(0.04, state.lensNormX - step);
    } else if (e.key === "ArrowRight") {
      state.lensNormX = Math.min(0.96, state.lensNormX + step);
    } else if (e.key === "ArrowUp") {
      state.lensNormY = Math.max(0.04, state.lensNormY - step);
    } else if (e.key === "ArrowDown") {
      state.lensNormY = Math.min(0.96, state.lensNormY + step);
    } else if (e.key === "Home") {
      state.lensNormX = 0.5;
      state.lensNormY = 0.5;
    } else if (e.key === "+" || e.key === "=") {
      state.lensRadius = Math.min(260, state.lensRadius + 15);
      els.radiusInput.value = String(state.lensRadius);
      els.radiusOut.textContent = `${state.lensRadius} px`;
    } else if (e.key === "-" || e.key === "_") {
      state.lensRadius = Math.max(60, state.lensRadius - 15);
      els.radiusInput.value = String(state.lensRadius);
      els.radiusOut.textContent = `${state.lensRadius} px`;
    } else if (e.key === " " || e.key === "Enter") {
      toggleFullReveal();
    } else {
      handled = false;
    }
    if (handled) {
      e.preventDefault();
      updateLensVisuals();
    }
  });

  // ── Controls Wiring ────────────────────────────────────────────────────────

  for (const tab of els.lensTabs) {
    tab.addEventListener("click", () => void selectLens(tab.dataset.lensTab));
  }
  els.downloadAllBtn?.addEventListener("click", () => void downloadAllRemainingLenses());

  for (const btn of els.sceneBtns) {
    btn.addEventListener("click", async () => {
      state.activeScene = btn.dataset.scene;
      state.userPinnedScene = true;
      renderProceduralScene(state.activeScene);
      clearOverlay();
      await maybeRunActiveLens();
      updateLensVisuals();
    });
  }

  els.uploadBtn.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files?.[0];
    if (file) void loadUploadedFile(file);
    els.fileInput.value = "";
  });

  els.radiusInput.addEventListener("input", () => {
    state.lensRadius = Number(els.radiusInput.value);
    els.radiusOut.textContent = `${state.lensRadius} px`;
    updateLensVisuals();
  });

  function setShape(shape) {
    state.lensShape = shape;
    els.shapeCircleBtn.setAttribute("aria-pressed", String(shape === "circle"));
    els.shapeRoundedBtn.setAttribute("aria-pressed", String(shape === "rounded"));
    els.shapeCircleBtn.classList.toggle("active", shape === "circle");
    els.shapeRoundedBtn.classList.toggle("active", shape === "rounded");
    updateLensVisuals();
  }
  els.shapeCircleBtn.addEventListener("click", () => setShape("circle"));
  els.shapeRoundedBtn.addEventListener("click", () => setShape("rounded"));

  els.freezeBtn.addEventListener("click", () => {
    state.frozen = !state.frozen;
    els.freezeBtn.setAttribute("aria-pressed", String(state.frozen));
    els.freezeBtn.classList.toggle("active", state.frozen);
    els.freezeBtn.textContent = state.frozen ? "Unfreeze Lens" : "Freeze Lens";
    updateLensVisuals();
  });

  function toggleFullReveal() {
    state.fullReveal = !state.fullReveal;
    els.fullRevealBtn.setAttribute("aria-pressed", String(state.fullReveal));
    els.fullRevealBtn.classList.toggle("active", state.fullReveal);
    els.fullRevealBtn.textContent = state.fullReveal ? "Back to Lens Aperture" : "Full-Frame Reveal";
    updateLensVisuals();
  }
  els.fullRevealBtn.addEventListener("click", toggleFullReveal);

  els.rerunBtn.addEventListener("click", () => void maybeRunActiveLens(true));

  els.colormapSelect.addEventListener("change", async () => {
    state.colormap = els.colormapSelect.value;
    const res = currentResult();
    if (state.activeLens !== "depth" || !res) return;
    const key = `${currentSceneKey()}::${state.colormap}`;
    if (!state.depthCanvases.has(key)) {
      const bitmap = await state.clients.depth.recolor(res.depth, res.width, res.height, state.colormap);
      const c = document.createElement("canvas");
      c.width = res.width;
      c.height = res.height;
      if (bitmap) {
        c.getContext("2d").drawImage(bitmap, 0, 0);
        bitmap.close?.();
      } else {
        const ctx = c.getContext("2d");
        const img = ctx.createImageData(res.width, res.height);
        for (let i = 0; i < res.depth.length; i++) {
          const [r, g, b] = sampleColorMap(state.colormap, res.depth[i] / 255);
          const o = i * 4;
          img.data[o] = r;
          img.data[o + 1] = g;
          img.data[o + 2] = b;
          img.data[o + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
      }
      state.depthCanvases.set(key, c);
    }
    paintCurrentOverlay();
  });

  els.focusPlaneToggle.addEventListener("click", () => {
    state.focusPlane = !state.focusPlane;
    els.focusPlaneToggle.setAttribute("aria-pressed", String(state.focusPlane));
    els.focusPlaneToggle.classList.toggle("active", state.focusPlane);
    els.focusPlaneToggle.textContent = state.focusPlane ? "Depth-Plane Ring: On" : "Depth-Plane Ring: Off";
    if (state.activeLens === "depth" && currentResult()) paintCurrentOverlay();
  });

  els.threshInput.addEventListener("input", () => {
    const val = Number(els.threshInput.value);
    state.thresholds[state.activeLens] = val;
    els.threshOut.textContent = `${Math.round(val * 100)}%`;
    if (currentResult()) {
      paintCurrentOverlay();
      updateTelemetryAndInspector();
    }
  });

  // ── Standalone Zero-CLS `</> Show the code` Panel ──────────────────────────

  const codeCache = new Map();
  let activeCodeFile = "./worker.js";

  async function renderCodeFile(file) {
    activeCodeFile = file;
    for (const tab of els.codeTabs) {
      const active = tab.dataset.codeFile === file;
      tab.setAttribute("aria-pressed", String(active));
      tab.classList.toggle("active", active);
    }
    if (!codeCache.has(file)) {
      els.codePre.textContent = `Loading ${file}…`;
      try {
        const resp = await fetch(new URL(file, import.meta.url));
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        codeCache.set(file, await resp.text());
      } catch (err) {
        els.codePre.textContent = `Could not load ${file}: ${err?.message || err}`;
        return;
      }
    }
    els.codePre.textContent = codeCache.get(file);
  }

  els.showCodeDetails.addEventListener("toggle", () => {
    if (els.showCodeDetails.open) {
      void renderCodeFile(activeCodeFile);
    }
  });

  for (const tab of els.codeTabs) {
    tab.addEventListener("click", () => void renderCodeFile(tab.dataset.codeFile));
  }

  els.copyCodeBtn.addEventListener("click", async () => {
    const text = codeCache.get(activeCodeFile) || els.codePre.textContent || "";
    try {
      await navigator.clipboard.writeText(text);
      els.copyStatus.textContent = `Copied ${activeCodeFile.replace("./", "")} (${text.length.toLocaleString()} chars)`;
      setTimeout(() => {
        els.copyStatus.textContent = "";
      }, 2400);
    } catch {
      els.copyStatus.textContent = "Clipboard access unavailable in this context.";
    }
  });

  // Keep lens coordinates sharp when viewport resizes
  const ro = new ResizeObserver(() => updateLensVisuals());
  ro.observe(els.stage);

  // ── Boot ───────────────────────────────────────────────────────────────────

  renderProceduralScene(state.activeScene);
  syncLensControlsUI();
  ensureLoaderMounted("depth");
  ensureLoaderMounted("objects");
  ensureLoaderMounted("table");
  syncLensPackUI();
  updateLensVisuals();
}
