// SegFormer-B1 (ADE20K) Web Worker — off-main-thread, 150-class dense semantic segmentation.
//
// Upstream: nvidia/segformer-b1-finetuned-ade-512-512 (NVIDIA Source Code License)
// ONNX:     Xenova/segformer-b1-finetuned-ade-512-512 -> onnx/model_quantized.onnx (14.49 MB, q8)
// Runtime:  shared Transformers.js 3.7.5 via ../../lib/webai.js (SegformerForSemanticSegmentation)
// Backend:  CPU WASM q8 — runs on every browser without WebGPU.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  bilinearUpsampleByteGrid,
  buildClassOverlayRgba,
  NUM_CLASSES,
  summarizeSegmentationClasses,
  validateImageDimensions,
} from "./segformer-b1-core.mjs";

let mod = null;
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strict FIFO serialization of every ONNX Runtime operation (load, segment, dispose).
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

async function disposePipelineInstance(instance) {
  if (!instance) return;
  try {
    await instance.dispose?.();
  } catch { /* ignore */ }
  try {
    await instance.model?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw cancelError("SegFormer-B1 load cancelled before start");
  }
  if (pipe) return pipe;
  if (loadingPromise) return loadingPromise;
  const myLoad = ++loadEpoch;
  const myDispose = disposeEpoch;
  const stale = () => myLoad !== loadEpoch || myDispose !== disposeEpoch;
  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (stale()) throw cancelError("SegFormer-B1 load cancelled by dispose");
    mod.env.allowLocalModels = false;
    const loaded = await mod.pipeline(
      "image-segmentation",
      "Xenova/segformer-b1-finetuned-ade-512-512",
      {
        dtype: "q8",
        device: "wasm",
        progress_callback: postProgress,
      },
    );
    if (stale()) {
      await disposePipelineInstance(loaded);
      throw cancelError("SegFormer-B1 load cancelled by dispose");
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
        `Invalid RGB buffer length (${pixels.length} !== ${check.width * check.height * 3}).`,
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
  throw new Error("segment requires an RGB pixel buffer or an image URL.");
}

/**
 * Compute exact per-cell winning softmax probability (0..255 Uint8Array) from a [1, C, gh, gw]
 * logits tensor, while counting any non-finite logits.
 */
function extractSoftmaxConfidenceGrid(logits) {
  const dims = logits?.dims || [];
  const numC = Number(dims[1]) || NUM_CLASSES;
  const gh = Number(dims[2]) || 128;
  const gw = Number(dims[3]) || 128;
  const data = logits.data;
  const stride = gh * gw;
  const gridConf = new Uint8Array(stride);
  let nanCount = 0;

  for (let p = 0; p < stride; p++) {
    let maxVal = -Infinity;
    let finite = true;
    for (let c = 0; c < numC; c++) {
      const v = data[c * stride + p];
      if (!Number.isFinite(v)) {
        nanCount += 1;
        finite = false;
      } else if (v > maxVal) {
        maxVal = v;
      }
    }
    if (!finite && maxVal === -Infinity) {
      gridConf[p] = 0;
      continue;
    }
    let expSum = 0;
    for (let c = 0; c < numC; c++) {
      const v = data[c * stride + p];
      if (Number.isFinite(v)) expSum += Math.exp(v - maxVal);
    }
    const prob = expSum > 0 ? 1 / expSum : 0;
    gridConf[p] = Math.max(0, Math.min(255, Math.round(prob * 255)));
  }

  return { gridConf, gw, gh, dims: [...dims], nanCount };
}

function buildOverlayBitmap(overlay, w, h) {
  if (typeof OffscreenCanvas === "undefined") return { overlayBitmap: null, compositeMs: 0 };
  try {
    const t = performance.now();
    const oc = new OffscreenCanvas(w, h);
    oc.getContext("2d").putImageData(new ImageData(overlay, w, h), 0, 0);
    const overlayBitmap = oc.transferToImageBitmap();
    return { overlayBitmap, compositeMs: +(performance.now() - t).toFixed(2) };
  } catch {
    return { overlayBitmap: null, compositeMs: 0 };
  }
}

async function runSegment(data, reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw cancelError("SegFormer-B1 inference cancelled before start");
  }
  const myDispose = disposeEpoch;
  await ensureLoaded(reqDisposeEpoch);
  const myLoad = loadEpoch;
  if (myDispose !== disposeEpoch || !pipe) {
    throw cancelError("SegFormer-B1 inference cancelled by dispose");
  }

  const input = await toRawImage(data);
  const w = input.width;
  const h = input.height;
  const t0 = performance.now();
  let inputs = null;
  let modelOut = null;
  let gridInfo = null;
  let processed = null;

  try {
    inputs = await pipe.processor([input]);
    modelOut = await pipe.model(inputs);
    if (myDispose !== disposeEpoch || myLoad !== loadEpoch) {
      throw cancelError("SegFormer-B1 inference cancelled by dispose");
    }
    const logits = modelOut?.logits;
    if (!logits?.data || !Array.isArray(logits.dims) || logits.dims.length !== 4) {
      throw new Error("SegFormer-B1 returned unexpected logits shape.");
    }
    gridInfo = extractSoftmaxConfidenceGrid(logits);
    processed = pipe.processor.image_processor.post_process_semantic_segmentation(
      modelOut,
      [[h, w]],
    );
  } finally {
    try {
      inputs?.pixel_values?.dispose?.();
    } catch { /* ignore */ }
    try {
      modelOut?.logits?.dispose?.();
    } catch { /* ignore */ }
  }

  const ms = Math.round(performance.now() - t0);
  if (myDispose !== disposeEpoch || myLoad !== loadEpoch) {
    try {
      processed?.[0]?.segmentation?.dispose?.();
    } catch { /* ignore */ }
    throw cancelError("SegFormer-B1 inference cancelled by dispose");
  }

  const segTensor = processed?.[0]?.segmentation;
  if (!segTensor?.data) {
    throw new Error("SegFormer-B1 post-processing returned no segmentation tensor.");
  }

  const n = w * h;
  const segData = segTensor.data;
  const labelMap = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const v = segData[i];
    labelMap[i] = v >= 0 && v < NUM_CLASSES ? v : 255;
  }
  try {
    segTensor.dispose?.();
  } catch { /* ignore */ }

  const confMap = bilinearUpsampleByteGrid(gridInfo.gridConf, gridInfo.gw, gridInfo.gh, w, h);
  const summary = summarizeSegmentationClasses(labelMap, confMap, w, h, { confThreshold: 0 });
  const overlay = buildClassOverlayRgba(labelMap, confMap, w, h, { confThreshold: 0 });
  const { overlayBitmap, compositeMs } = buildOverlayBitmap(overlay, w, h);

  const transfer = [overlay.buffer, labelMap.buffer, confMap.buffer];
  if (overlayBitmap) transfer.push(overlayBitmap);

  post(
    {
      type: "result",
      id: data.id,
      width: w,
      height: h,
      overlay: overlay.buffer,
      labelMap: labelMap.buffer,
      confMap: confMap.buffer,
      overlayBitmap,
      classes: summary.classes,
      classCount: summary.classCount,
      meanConf: summary.meanConf,
      logitsShape: gridInfo.dims,
      nanCount: gridInfo.nanCount,
      ms,
      compositeMs,
      device: "wasm",
      dtype: "q8",
    },
    transfer,
  );
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  try {
    if (data.type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded(reqDisposeEpoch));
      if (reqDisposeEpoch !== disposeEpoch) return;
      post({ type: "ready", device: "wasm", dtype: "q8", loadId: data.loadId ?? null });
    } else if (data.type === "segment") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => runSegment(data, reqDisposeEpoch));
    } else if (data.type === "dispose") {
      // Single synchronous epoch bump invalidates any queued or in-flight load/segment immediately.
      disposeEpoch += 1;
      loadEpoch += 1;
      loadingPromise = null;
      await enqueueOp(async () => {
        const old = pipe;
        pipe = null;
        await disposePipelineInstance(old);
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
