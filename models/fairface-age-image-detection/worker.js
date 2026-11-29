// FairFace Age Classifier (ViT) Web Worker — off-main-thread 87.34 MB q8 apparent-age classification.
//
// Upstream: dima806/fairface_age_image_detection (Apache-2.0)
// ONNX:     onnx-community/fairface_age_image_detection-ONNX (onnx/model_quantized.onnx)
// Arch:     ViTForImageClassification (ViT-Base/16, 224×224) → 9 FairFace age brackets
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js (3.7.5 — zero local override)
// Backend:  CPU WASM q8. { top_k: null } returns ALL 9 bracket probabilities (no truncation).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { DEVICE, DTYPE, flattenRgbaToWhiteRgb, Q8_SIZE_MB, validateImageDimensions } from "./age-core.mjs";

let mod = null;
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, classify, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function post(msg) {
  self.postMessage(msg);
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function releaseCurrentPipe() {
  const old = pipe;
  pipe = null;
  try {
    await old?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  disposeEpoch += 1;
  loadEpoch += 1;
  loadingPromise = null;
  await releaseCurrentPipe();
}

async function ensureLoaded({ emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("FairFace load cancelled by dispose");
  }
  const info = { device: DEVICE, dtype: DTYPE, sizeMB: Q8_SIZE_MB };

  // Coalesce concurrent load requests before any await.
  if (loadingPromise) {
    await loadingPromise;
    if (emitReady && pipe && reqDisposeEpoch === disposeEpoch) post({ type: "ready", ...info, loadId });
    return info;
  }
  if (pipe) {
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  // Assign epochs and loadingPromise synchronously BEFORE any await.
  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) throw makeCancelError("FairFace load cancelled by dispose or newer load");

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline("image-classification", "onnx-community/fairface_age_image_detection-ONNX", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("FairFace load cancelled by dispose or newer load");
    }
    pipe = loaded;
    return info;
  })();

  loadingPromise = task;
  try {
    const result = await task;
    if (emitReady && !isStale()) post({ type: "ready", ...result, loadId });
    return result;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function classifyImage({ id, rgba = null, width = 0, height = 0 }, reqDisposeEpoch = disposeEpoch) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("FairFace classify cancelled by dispose");
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("FairFace classify cancelled by dispose or reload");
  }

  // 0×0 guard + alpha white-flatten happen HERE, off the main thread.
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  if (!rgba || rgba.length !== check.width * check.height * 4) {
    throw new Error(`Invalid RGBA buffer length (${rgba?.length ?? 0} !== ${check.width * check.height * 4}).`);
  }
  const t0 = performance.now();
  const rgb = flattenRgbaToWhiteRgb(rgba, check.width, check.height);
  const input = new mod.RawImage(rgb, check.width, check.height, 3);
  const prepMs = performance.now() - t0;

  const t1 = performance.now();
  const output = await pipe(input, { top_k: null });
  const inferMs = performance.now() - t1;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("FairFace classify cancelled by dispose or reload");
  }

  const list = Array.isArray(output?.[0]) ? output[0] : Array.isArray(output) ? output : [];
  let nanCount = 0;
  const scores = [];
  for (const item of list) {
    const score = Number(item?.score);
    const label = String(item?.label ?? "").trim();
    if (!Number.isFinite(score)) {
      nanCount += 1;
      continue;
    }
    if (!label) continue;
    scores.push({ label, score });
  }

  post({
    type: "result",
    id,
    scores,
    nanCount,
    ms: Math.round(inferMs),
    prepMs: Math.round(prepMs * 10) / 10,
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: Q8_SIZE_MB,
    width: check.width,
    height: check.height,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, loadId: data.loadId ?? null, reqDisposeEpoch }));
    } else if (type === "classify") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => classifyImage(data, reqDisposeEpoch));
    } else if (type === "dispose") {
      // Immediately invalidate any in-flight or queued load/classify before enqueuing genuine disposal.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: data.id ?? null,
      loadId: data.loadId ?? null,
      message: String(err?.message || err),
    });
  }
});
