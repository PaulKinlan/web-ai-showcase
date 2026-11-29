// SegFormer-B2 (ADE20K) Web Worker — off-main-thread, 150-class dense semantic segmentation.
//
// Upstream: nvidia/segformer-b2-finetuned-ade-512-512 (NVIDIA Source Code License)
// ONNX:     Xenova/segformer-b2-finetuned-ade-512-512 -> onnx/model_quantized.onnx (28.94 MB, q8)
// Runtime:  shared Transformers.js 3.7.5 via ../../lib/webai.js (SegformerForSemanticSegmentation)
// Backend:  CPU WASM q8 — runs on every browser without WebGPU.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ade20kIdForLabel,
  categoryForLabel,
  colorForAdeClass,
  normalizeLabel,
  validateImageDimensions,
} from "./segformer-b2-core.mjs";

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
    throw cancelError("SegFormer-B2 load cancelled before start");
  }
  if (pipe) return pipe;
  if (loadingPromise) return loadingPromise;
  const myLoad = ++loadEpoch;
  const myDispose = disposeEpoch;
  const stale = () => myLoad !== loadEpoch || myDispose !== disposeEpoch;
  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (stale()) throw cancelError("SegFormer-B2 load cancelled by dispose");
    mod.env.allowLocalModels = false;
    const loaded = await mod.pipeline(
      "image-segmentation",
      "Xenova/segformer-b2-finetuned-ade-512-512",
      {
        dtype: "q8",
        device: "wasm",
        progress_callback: postProgress,
      },
    );
    if (stale()) {
      await disposePipelineInstance(loaded);
      throw cancelError("SegFormer-B2 load cancelled by dispose");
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

function maskToAlpha(mask) {
  const w = mask.width;
  const h = mask.height;
  const ch = mask.channels ?? ((mask.data.length / (w * h)) | 0);
  if (ch === 1) {
    return mask.data instanceof Uint8Array ? mask.data : Uint8Array.from(mask.data);
  }
  const a = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) a[i] = mask.data[i * ch];
  return a;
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
    throw cancelError("SegFormer-B2 inference cancelled before start");
  }
  const myDispose = disposeEpoch;
  await ensureLoaded(reqDisposeEpoch);
  const myLoad = loadEpoch;
  if (myDispose !== disposeEpoch || !pipe) {
    throw cancelError("SegFormer-B2 inference cancelled by dispose");
  }
  const input = await toRawImage(data);
  const t0 = performance.now();
  const output = await pipe(input);
  const ms = Math.round(performance.now() - t0);
  if (myDispose !== disposeEpoch || myLoad !== loadEpoch) {
    throw cancelError("SegFormer-B2 inference cancelled by dispose");
  }
  if (!Array.isArray(output) || output.length === 0) {
    throw new Error("SegFormer-B2 returned no segmentation masks.");
  }

  const w = output[0].mask.width;
  const h = output[0].mask.height;
  const n = w * h;
  const overlay = new Uint8ClampedArray(n * 4);
  const labelIds = new Uint8Array(n);
  labelIds.fill(255);
  const bestVal = new Uint8Array(n);
  const classCounts = new Map();
  let nanCount = 0;

  for (let ci = 0; ci < output.length; ci++) {
    const seg = output[ci];
    if (!seg?.mask?.data) {
      nanCount += 1;
      continue;
    }
    const label = normalizeLabel(seg.label);
    const classId = ade20kIdForLabel(label);
    const colorKey = classId >= 0 ? classId : 150 + ci;
    const [r, g, b] = colorForAdeClass(colorKey);
    const alpha = maskToAlpha(seg.mask);
    for (let i = 0; i < n; i++) {
      const v = alpha[i];
      if (!Number.isFinite(v)) {
        nanCount += 1;
        continue;
      }
      if (v > bestVal[i]) {
        bestVal[i] = v;
        labelIds[i] = classId >= 0 ? classId : 254;
        const o = i * 4;
        overlay[o] = r;
        overlay[o + 1] = g;
        overlay[o + 2] = b;
        overlay[o + 3] = 255;
      }
    }
    classCounts.set(label, {
      id: classId,
      label,
      category: categoryForLabel(label),
      r,
      g,
      b,
      pixels: 0,
    });
  }

  const pixelById = new Int32Array(256);
  for (let i = 0; i < n; i++) {
    pixelById[labelIds[i]] += 1;
  }

  const classes = [];
  for (const entry of classCounts.values()) {
    const pixels = entry.id >= 0 ? pixelById[entry.id] : 0;
    if (pixels <= 0) continue;
    classes.push({
      ...entry,
      pixels,
      coverage: pixels / n,
    });
  }
  classes.sort((a, b) => b.pixels - a.pixels || a.label.localeCompare(b.label));

  const { overlayBitmap, compositeMs } = buildOverlayBitmap(overlay, w, h);
  const transfer = [overlay.buffer, labelIds.buffer];
  if (overlayBitmap) transfer.push(overlayBitmap);

  post(
    {
      type: "result",
      id: data.id,
      width: w,
      height: h,
      overlay: overlay.buffer,
      labelIds: labelIds.buffer,
      overlayBitmap,
      classes,
      classCount: classes.length,
      nanCount,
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
