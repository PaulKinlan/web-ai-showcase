// Wardrobe & Outfit Stylist Stage 1 Dedicated Web Worker — SegFormer-B0 Clothes (MIT)
//
// Model:   Xenova/segformer_b0_clothes (upstream mattmdjaga/segformer_b0_clothes, MIT, 4.38 MB q8)
// Runtime: Shared Transformers.js 3.7.5 pin imported from ../../lib/webai.js
// Backend: CPU WebAssembly (device: "wasm", dtype: "q8", logSeverityLevel: 3)
//
// Produces a compact per-pixel 18-class Uint8Array label map (0..17), an off-main-thread
// zone-colored ImageBitmap overlay, and per-class coverage + NaN integrity metrics.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  CLOTHES_CLASSES,
  CLASS_INDEX_TO_ZONE,
  LOCKED_CLASS_INDICES,
} from "./wardrobe-core.mjs";

const INDEX_OF = new Map(CLOTHES_CLASSES.map((label, idx) => [label, idx]));

let pipe = null;
let RawImageCtor = null;
let loadPromise = null;
let loadEpoch = 0;
let opQueue = Promise.resolve();

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function post(msg, transfer = undefined) {
  if (transfer && transfer.length > 0) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
}

const lastProgressAt = new Map();
function emitProgress(p) {
  if (!p) return;
  if (p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function releaseCurrent() {
  const oldPipe = pipe;
  pipe = null;
  try {
    await oldPipe?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (pipe && RawImageCtor) {
    if (emitReady) {
      post({ type: "ready", device: "wasm", dtype: "q8", modelId: "Xenova/segformer_b0_clothes" });
    }
    return pipe;
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && pipe) {
      post({ type: "ready", device: "wasm", dtype: "q8", modelId: "Xenova/segformer_b0_clothes" });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("SegFormer load cancelled by dispose");
    }
    const { pipeline, RawImage, env } = mod;
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logSeverityLevel = 3;
    }

    const loadedPipe = await pipeline("image-segmentation", "Xenova/segformer_b0_clothes", {
      device: "wasm",
      dtype: "q8",
      progress_callback: (p) => {
        if (myEpoch === loadEpoch) emitProgress(p);
      },
    });

    if (myEpoch !== loadEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("SegFormer load cancelled by dispose");
    }

    pipe = loadedPipe;
    RawImageCtor = RawImage;
    const initMs = Math.round(performance.now() - t0);
    if (emitReady) {
      post({
        type: "ready",
        device: "wasm",
        dtype: "q8",
        initMs,
        modelId: "Xenova/segformer_b0_clothes",
      });
    }
    return pipe;
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

function maskToSingleChannel(mask) {
  const w = mask.width;
  const h = mask.height;
  const total = w * h;
  const ch = mask.channels ?? Math.max(1, Math.round(mask.data.length / total));
  if (ch === 1 && mask.data instanceof Uint8Array) {
    return mask.data;
  }
  const out = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    out[i] = mask.data[i * ch];
  }
  return out;
}

function buildOverlayBitmap(overlayRgba, w, h) {
  if (typeof OffscreenCanvas === "undefined") return null;
  try {
    const oc = new OffscreenCanvas(w, h);
    oc.getContext("2d").putImageData(new ImageData(overlayRgba, w, h), 0, 0);
    return oc.transferToImageBitmap();
  } catch {
    return null;
  }
}

async function runSegmentation({ id, rgbaBuffer, width, height }) {
  const myEpoch = loadEpoch;
  const activePipe = await ensureLoaded({ emitReady: false });
  if (myEpoch !== loadEpoch) {
    throw makeCancelError("SegFormer inference cancelled by dispose");
  }

  const t0 = performance.now();
  const rgba = new Uint8ClampedArray(rgbaBuffer);
  const rawImage = new RawImageCtor(rgba, width, height, 4);
  const segments = await activePipe(rawImage);

  if (myEpoch !== loadEpoch) {
    throw makeCancelError("SegFormer inference cancelled by dispose");
  }
  if (!Array.isArray(segments) || segments.length === 0) {
    throw new Error("SegFormer-B0 Clothes returned no segmentation masks.");
  }

  const outW = segments[0].mask.width;
  const outH = segments[0].mask.height;
  const total = outW * outH;
  const classMap = new Uint8Array(total);
  const bestScore = new Uint8Array(total);
  const overlayRgba = new Uint8ClampedArray(total * 4);
  let nanCount = 0;

  for (const seg of segments) {
    const clsIdx = INDEX_OF.has(seg.label) ? INDEX_OF.get(seg.label) : 0;
    const alpha = maskToSingleChannel(seg.mask);
    const isLocked = LOCKED_CLASS_INDICES.has(clsIdx);
    const zone = CLASS_INDEX_TO_ZONE.get(clsIdx) || null;
    const rgb = zone ? zone.maskRgb : [132, 126, 118];

    for (let i = 0; i < total; i++) {
      const v = alpha[i];
      if (!Number.isFinite(v)) {
        nanCount += 1;
        continue;
      }
      if (v > bestScore[i]) {
        bestScore[i] = v;
        classMap[i] = clsIdx;
        const o = i * 4;
        if (clsIdx === 0) {
          overlayRgba[o + 3] = 0;
        } else if (isLocked) {
          // Subtle neutral hatch-tint for locked skin/hair/face in Mask Preview mode
          overlayRgba[o] = 128;
          overlayRgba[o + 1] = 122;
          overlayRgba[o + 2] = 116;
          overlayRgba[o + 3] = 95;
        } else {
          overlayRgba[o] = rgb[0];
          overlayRgba[o + 1] = rgb[1];
          overlayRgba[o + 2] = rgb[2];
          overlayRgba[o + 3] = 210;
        }
      }
    }
  }

  const overlayBitmap = buildOverlayBitmap(overlayRgba, outW, outH);
  const elapsedMs = Math.round(performance.now() - t0);
  const transfer = [classMap.buffer];
  if (overlayBitmap) transfer.push(overlayBitmap);

  post(
    {
      type: "segmented",
      id,
      width: outW,
      height: outH,
      classMapBuffer: classMap.buffer,
      overlayBitmap,
      detectedLabels: segments.map((s) => s.label),
      nanCount,
      elapsedMs,
      device: "wasm",
      dtype: "q8",
    },
    transfer,
  );
}

self.addEventListener("message", (ev) => {
  const data = ev.data || {};
  const { type, id } = data;

  if (type === "dispose") {
    loadEpoch += 1;
    enqueueOp(async () => {
      await releaseCurrent();
      post({ type: "disposed", id });
    });
    return;
  }

  enqueueOp(async () => {
    try {
      if (type === "load") {
        await ensureLoaded({ emitReady: true });
      } else if (type === "segment") {
        await runSegmentation(data);
      }
    } catch (err) {
      if (err?.cancelledByEpoch || err?.isDisposed) return;
      post({
        type: "error",
        id,
        message: String(err?.message ?? err),
      });
    }
  });
});
