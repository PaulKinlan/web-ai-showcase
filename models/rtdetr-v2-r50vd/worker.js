// RT-DETRv2 R50vd Web Worker — off-main-thread, NMS-free 80-class COCO object detection.
//
// Upstream: PekingU/rtdetr_v2_r50vd (Apache-2.0) — ResNet-50-vd backbone [3,4,6,3] + hybrid
//           encoder + selective multi-scale discrete sampling decoder (6 layers, 3 levels, 4 points).
// ONNX:     onnx-community/rtdetr_v2_r50vd-ONNX → onnx/model_quantized.onnx (44,326,915 B, ~44.33 MB q8)
// Runtime:  shared Transformers.js 3.7.5 via ../../lib/webai.js (RtDetrV2ForObjectDetection)
// Backend:  CPU WASM q8 — runs in every browser, no WebGPU required.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { DETECTION_FLOOR, validateImageDimensions } from "./rtdetr-v2-r50-core.mjs";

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

async function releasePipeline(instance) {
  if (!instance) return;
  try {
    await instance.dispose?.();
  } catch { /* ignore */ }
  try {
    await instance.model?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded() {
  if (pipe) return pipe;
  if (loadingPromise) return loadingPromise;
  const myLoad = ++loadEpoch;
  const myDispose = disposeEpoch;
  const stale = () => myLoad !== loadEpoch || myDispose !== disposeEpoch;
  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (stale()) throw cancelError("RT-DETRv2 R50vd load cancelled by dispose");
    mod.env.allowLocalModels = false;
    const loaded = await mod.pipeline(
      "object-detection",
      "onnx-community/rtdetr_v2_r50vd-ONNX",
      {
        dtype: "q8",
        device: "wasm",
        progress_callback: postProgress,
      },
    );
    if (stale()) {
      await releasePipeline(loaded);
      throw cancelError("RT-DETRv2 R50vd load cancelled by dispose");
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
      throw new Error(
        `Invalid RGB buffer length (${pixels.length} ≠ ${check.width * check.height * 3}).`,
      );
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
  if (myDispose !== disposeEpoch || !pipe) {
    throw cancelError("RT-DETRv2 R50vd detect cancelled by dispose");
  }
  const floor = Math.max(0.05, Math.min(0.95, Number(data.threshold) || DETECTION_FLOOR));
  const input = await toRawImage(data);
  const t0 = performance.now();
  const output = await pipe(input, { threshold: floor, percentage: false });
  const ms = Math.round(performance.now() - t0);
  if (myDispose !== disposeEpoch || myLoad !== loadEpoch) {
    throw cancelError("RT-DETRv2 R50vd detect cancelled by dispose");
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
        if (reqDispose !== disposeEpoch) {
          throw cancelError("RT-DETRv2 R50vd load cancelled by dispose");
        }
        await ensureLoaded();
        if (reqDispose !== disposeEpoch) {
          throw cancelError("RT-DETRv2 R50vd load cancelled by dispose");
        }
      });
      if (reqDispose !== disposeEpoch) return;
      post({ type: "ready", device: "wasm", dtype: "q8", loadId: data.loadId ?? null });
    } else if (data.type === "detect") {
      await enqueueOp(async () => {
        if (reqDispose !== disposeEpoch) {
          throw cancelError("RT-DETRv2 R50vd detect cancelled by dispose");
        }
        await detect(data);
      });
    } else if (data.type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      loadingPromise = null;
      await enqueueOp(async () => {
        const old = pipe;
        pipe = null;
        await releasePipeline(old);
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
