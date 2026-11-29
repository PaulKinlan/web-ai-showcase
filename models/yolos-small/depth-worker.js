// Depth Anything v2 Small Web Worker — Stage 2 monocular relative depth for multi-model/.
//
// Upstream: depth-anything/Depth-Anything-V2-Small (Apache-2.0)
// ONNX:     onnx-community/depth-anything-v2-small → onnx/model_quantized.onnx (27.26 MB, q8)
// Runtime:  shared Transformers.js 3.7.5 via ../../lib/webai.js
// Backend:  CPU WASM q8 — runs in every browser, independent lifecycle from Stage 1 YOLOS-Small.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { validateImageDimensions } from "./yolos-core.mjs";

let mod = null;
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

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
  if (transfer?.length) self.postMessage(msg, transfer);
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

// Perceptual 5-stop inferno-inspired ramp (0 = far/dark indigo, 255 = near/warm amber-ivory).
const RAMP = [
  [18, 12, 54],
  [92, 24, 110],
  [186, 54, 85],
  [247, 132, 34],
  [252, 244, 166],
];

function sampleDepthColor(t) {
  const u = Math.max(0, Math.min(1, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(u));
  const f = u - i;
  const a = RAMP[i];
  const b = RAMP[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

function colorizeToBitmap(gray, w, h) {
  if (typeof OffscreenCanvas === "undefined") return null;
  const off = new OffscreenCanvas(w, h);
  const ctx = off.getContext("2d");
  if (!ctx) return null;
  const img = ctx.createImageData(w, h);
  const px = img.data;
  for (let i = 0; i < gray.length; i++) {
    const [r, g, b] = sampleDepthColor(gray[i] / 255);
    const o = i * 4;
    px[o] = r;
    px[o + 1] = g;
    px[o + 2] = b;
    px[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return off.transferToImageBitmap();
}

async function ensureLoaded() {
  if (pipe) return pipe;
  if (loadingPromise) return loadingPromise;
  const myLoad = ++loadEpoch;
  const myDispose = disposeEpoch;
  const stale = () => myLoad !== loadEpoch || myDispose !== disposeEpoch;
  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (stale()) throw cancelError("Depth Anything v2 load cancelled by dispose");
    mod.env.allowLocalModels = false;
    const loaded = await mod.pipeline("depth-estimation", "onnx-community/depth-anything-v2-small", {
      dtype: "q8",
      device: "wasm",
      progress_callback: postProgress,
    });
    if (stale()) {
      try { await loaded?.dispose?.(); } catch { /* ignore */ }
      throw cancelError("Depth Anything v2 load cancelled by dispose");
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

async function estimate(data) {
  const myDispose = disposeEpoch;
  await ensureLoaded();
  const myLoad = loadEpoch;
  if (myDispose !== disposeEpoch || !pipe) throw cancelError("Depth Anything v2 estimate cancelled by dispose");
  const check = validateImageDimensions(data.width, data.height);
  if (!check.ok || !data.rgb) throw new Error(check.error || "No RGB buffer provided for depth.");
  const pixels = data.rgb instanceof Uint8ClampedArray ? data.rgb : new Uint8ClampedArray(data.rgb);
  if (pixels.length !== check.width * check.height * 3) {
    throw new Error(`Invalid RGB buffer length (${pixels.length} ≠ ${check.width * check.height * 3}).`);
  }
  const input = new mod.RawImage(pixels, check.width, check.height, 3);
  const t0 = performance.now();
  const out = await pipe(input);
  const ms = Math.round(performance.now() - t0);
  if (myDispose !== disposeEpoch || myLoad !== loadEpoch) {
    throw cancelError("Depth Anything v2 estimate cancelled by dispose");
  }

  const depthImg = out?.depth;
  const w = Number(depthImg?.width) || check.width;
  const h = Number(depthImg?.height) || check.height;
  const ch = depthImg?.channels ?? Math.max(1, Math.floor((depthImg?.data?.length || w * h) / (w * h)));
  const gray = new Uint8Array(w * h);
  if (ch === 1 && depthImg?.data) {
    gray.set(depthImg.data.subarray(0, w * h));
  } else if (depthImg?.data) {
    for (let i = 0; i < w * h; i++) gray[i] = depthImg.data[i * ch];
  }

  let nanCount = 0;
  let rawMin = Infinity;
  let rawMax = -Infinity;
  const pd = out?.predicted_depth;
  if (pd?.data) {
    for (let i = 0; i < pd.data.length; i++) {
      const v = pd.data[i];
      if (!Number.isFinite(v)) {
        nanCount += 1;
        continue;
      }
      if (v < rawMin) rawMin = v;
      if (v > rawMax) rawMax = v;
    }
  }
  if (!Number.isFinite(rawMin)) rawMin = 0;
  if (!Number.isFinite(rawMax)) rawMax = 0;

  const bitmap = colorizeToBitmap(gray, w, h);
  const depthBuf = gray.buffer.slice(0);
  const transfer = bitmap ? [depthBuf, bitmap] : [depthBuf];
  post({
    type: "result",
    id: data.id,
    width: w,
    height: h,
    depth: depthBuf,
    bitmap,
    rawMin,
    rawMax,
    nanCount,
    ms,
    device: "wasm",
    dtype: "q8",
  }, transfer);
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const reqDispose = disposeEpoch;
  try {
    if (data.type === "load") {
      await enqueueOp(async () => {
        if (reqDispose !== disposeEpoch) throw cancelError("Depth Anything v2 load cancelled by dispose");
        await ensureLoaded();
        if (reqDispose !== disposeEpoch) throw cancelError("Depth Anything v2 load cancelled by dispose");
      });
      if (reqDispose !== disposeEpoch) return;
      post({ type: "ready", device: "wasm", dtype: "q8", loadId: data.loadId ?? null });
    } else if (data.type === "estimate") {
      await enqueueOp(async () => {
        if (reqDispose !== disposeEpoch) throw cancelError("Depth Anything v2 estimate cancelled by dispose");
        await estimate(data);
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
