// YOLOS-Small Web Worker — off-main-thread pure ViT-Small encoder object detection.
//
// Upstream: hustvl/yolos-small (Apache-2.0) — ViT-Small (384d, 6 heads, 12 layers, 30.7M params) + 100 [DET] tokens.
// ONNX:     Xenova/yolos-small → onnx/model_quantized.onnx (56.96 MB, q8)
// Runtime:  shared Transformers.js 3.7.5 via ../../lib/webai.js (built-in YolosForObjectDetection)
// Backend:  CPU WASM q8 — runs in every browser, no WebGPU required.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  computeVitPatchTelemetry,
  DEFAULT_LONG_EDGE,
  DEFAULT_SHORT_EDGE,
  DETECTION_FLOOR,
  validateImageDimensions,
} from "./yolos-core.mjs";

let mod = null;
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strict FIFO serialization of every ONNX Runtime operation (load, detect, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function cancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function post(msg, transfer) {
  if (transfer) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - (lastProgressAt.get(key) || 0) >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function ensureLoaded() {
  if (pipe) return pipe;
  if (loadingPromise) return loadingPromise;
  const myLoad = ++loadEpoch;
  const myDispose = disposeEpoch;
  const stale = () => myLoad !== loadEpoch || myDispose !== disposeEpoch;
  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (stale()) throw cancelError("YOLOS-Small load cancelled by dispose");
    mod.env.allowLocalModels = false;
    const loaded = await mod.pipeline("object-detection", "Xenova/yolos-small", {
      dtype: "q8",
      device: "wasm",
      progress_callback: postProgress,
    });
    if (stale()) {
      try { await loaded?.dispose?.(); } catch { /* ignore */ }
      throw cancelError("YOLOS-Small load cancelled by dispose");
    }
    pipe = loaded;
    return loaded;
  })();
  loadingPromise = task;
  try {
    return await task;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function toRawImage({ rgb, width, height, image }) {
  const { RawImage } = mod;
  if (rgb) {
    const check = validateImageDimensions(width, height);
    if (!check.ok) throw new Error(check.error);
    const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb);
    if (pixels.length !== check.width * check.height * 3) {
      throw new Error(`Invalid RGB buffer length (${pixels.length} ≠ ${check.width * check.height * 3}).`);
    }
    return new RawImage(pixels, check.width, check.height, 3);
  }
  if (typeof image === "string" && image) {
    const decoded = await RawImage.read(image);
    const check = validateImageDimensions(decoded?.width, decoded?.height);
    if (!check.ok) throw new Error(check.error);
    return decoded.channels === 3 ? decoded : decoded.rgb();
  }
  throw new Error("detect requires an RGB pixel buffer or an image URL.");
}

async function detect(data) {
  const myDispose = disposeEpoch;
  await ensureLoaded();
  const myLoad = loadEpoch;
  if (myDispose !== disposeEpoch || !pipe) throw cancelError("YOLOS-Small detect cancelled by dispose");
  const floor = Math.max(0.05, Math.min(0.95, Number(data.threshold) || DETECTION_FLOOR));
  const reqEdge = Number(data.shortEdge);
  const shortEdge = Number.isFinite(reqEdge) && reqEdge >= 160 && reqEdge <= 1024 ? Math.round(reqEdge) : DEFAULT_SHORT_EDGE;
  const longEdge = Math.round((shortEdge * DEFAULT_LONG_EDGE) / DEFAULT_SHORT_EDGE);
  const input = await toRawImage(data);
  const patchStats = computeVitPatchTelemetry(input.width, input.height, shortEdge, longEdge);

  const ip = pipe.processor?.image_processor || pipe.processor?.feature_extractor || null;
  const prevSize = ip?.size ? { ...ip.size } : null;
  if (ip) ip.size = { shortest_edge: shortEdge, longest_edge: longEdge };

  let output;
  let ms = 0;
  try {
    post({ type: "step", id: data.id, stage: "running", shortEdge, patchCount: patchStats.patchCount, totalTokens: patchStats.totalTokens });
    const t0 = performance.now();
    output = await pipe(input, { threshold: floor, percentage: false });
    ms = Math.round(performance.now() - t0);
  } finally {
    if (ip && prevSize) ip.size = prevSize;
  }

  if (myDispose !== disposeEpoch || myLoad !== loadEpoch) {
    throw cancelError("YOLOS-Small detect cancelled by dispose");
  }
  let nanCount = 0;
  const detections = [];
  for (const d of Array.isArray(output) ? output : []) {
    const vals = [d?.score, d?.box?.xmin, d?.box?.ymin, d?.box?.xmax, d?.box?.ymax].map(Number);
    if (vals.some((v) => !Number.isFinite(v))) {
      nanCount += 1;
      continue;
    }
    detections.push({
      label: String(d.label ?? "unknown"),
      score: vals[0],
      box: { xmin: vals[1], ymin: vals[2], xmax: vals[3], ymax: vals[4] },
    });
  }
  post({
    type: "result",
    id: data.id,
    detections,
    nanCount,
    ms,
    floor,
    shortEdge,
    patchStats,
    width: input.width,
    height: input.height,
    device: "wasm",
    dtype: "q8",
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const reqDispose = disposeEpoch;
  try {
    if (data.type === "load") {
      await enqueueOp(async () => {
        if (reqDispose !== disposeEpoch) throw cancelError("YOLOS-Small load cancelled by dispose");
        await ensureLoaded();
        if (reqDispose !== disposeEpoch) throw cancelError("YOLOS-Small load cancelled by dispose");
      });
      if (reqDispose !== disposeEpoch) return;
      post({ type: "ready", device: "wasm", dtype: "q8", loadId: data.loadId ?? null });
    } else if (data.type === "detect") {
      await enqueueOp(async () => {
        if (reqDispose !== disposeEpoch) throw cancelError("YOLOS-Small detect cancelled by dispose");
        await detect(data);
      });
    } else if (data.type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      loadingPromise = null;
      await enqueueOp(async () => {
        const old = pipe;
        pipe = null;
        try { await old?.dispose?.(); } catch { /* ignore */ }
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id ?? null, loadId: data.loadId ?? null, message: String(err?.message || err) });
  }
});
