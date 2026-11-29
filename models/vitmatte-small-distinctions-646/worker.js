// ViTMatte-Small (Distinctions-646) Web Worker — off-main-thread 4-channel RGB+trimap image matting.
//
// Upstream: hustvl/vitmatte-small-distinctions-646 (Apache-2.0)
// ONNX:     Xenova/vitmatte-small-distinctions-646 (27.50 MB decimal q8 WASM)
// Runtime:  Shared @huggingface/transformers@3.7.5 pin via ../../lib/webai.js
// Classes:  AutoProcessor (VitMatteImageProcessor) + VitMatteForImageMatting

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  analyzeAlphaMatte,
  analyzeTrimap,
  DEVICE,
  DTYPE,
  SIZE_DIVISIBILITY,
} from "./vitmatte-core.mjs";

let model = null;
let processor = null;
let RawImageCtor = null;
let loadPromise = null;
let loadEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime WASM operations (load, matte, dispose).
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

function post(msg, transfer = undefined) {
  if (transfer && transfer.length) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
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

async function releaseCurrentModel() {
  const oldModel = model;
  model = null;
  processor = null;
  try {
    await oldModel?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (model && processor) {
    if (emitReady) {
      post({ type: "ready", device: DEVICE, dtype: DTYPE, divisibility: SIZE_DIVISIBILITY });
    }
    return { model, processor };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && model && processor) {
      post({ type: "ready", device: DEVICE, dtype: DTYPE, divisibility: SIZE_DIVISIBILITY });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("ViTMatte load cancelled by dispose");
    }

    const { AutoProcessor, VitMatteForImageMatting, RawImage, env } = mod;
    env.allowLocalModels = false;
    RawImageCtor = RawImage;

    // Literal quoted repo IDs at call site for static model-currency & adoption scanners.
    const loadedProcessor = await AutoProcessor.from_pretrained(
      "Xenova/vitmatte-small-distinctions-646",
      {
        progress_callback: postProgress,
      },
    );

    if (myEpoch !== loadEpoch) {
      throw makeCancelError("ViTMatte load cancelled by dispose");
    }

    const loadedModel = await VitMatteForImageMatting.from_pretrained(
      "Xenova/vitmatte-small-distinctions-646",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("ViTMatte load cancelled by dispose");
    }

    processor = loadedProcessor;
    model = loadedModel;
    const loadMs = Math.round(performance.now() - t0);
    return { model, processor, loadMs };
  })();

  loadPromise = task;
  try {
    const loaded = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({
        type: "ready",
        device: DEVICE,
        dtype: DTYPE,
        divisibility: SIZE_DIVISIBILITY,
        loadMs: loaded.loadMs ?? 0,
      });
    }
    return loaded;
  } finally {
    if (loadPromise === task) {
      loadPromise = null;
    }
  }
}

function buildCutoutBitmap(rgba, width, height) {
  try {
    if (typeof OffscreenCanvas === "undefined" || typeof ImageData === "undefined") return null;
    const oc = new OffscreenCanvas(width, height);
    oc.getContext("2d").putImageData(new ImageData(rgba, width, height), 0, 0);
    return oc.transferToImageBitmap();
  } catch {
    return null;
  }
}

async function runMatting({ id, width, height, rgb, trimap }) {
  const loaded = await ensureLoaded({ emitReady: false });
  const activeModel = loaded.model;
  const activeProcessor = loaded.processor;
  const myEpoch = loadEpoch;

  if (!RawImageCtor) {
    throw new Error("RawImage constructor unavailable in ViTMatte worker.");
  }

  const expectedPixels = width * height;
  if (!(rgb instanceof Uint8Array) || rgb.length !== expectedPixels * 3) {
    throw new Error(
      `Invalid RGB buffer length: expected ${expectedPixels * 3}, got ${rgb?.length}`,
    );
  }
  if (!(trimap instanceof Uint8Array) || trimap.length !== expectedPixels) {
    throw new Error(
      `Invalid trimap buffer length: expected ${expectedPixels}, got ${trimap?.length}`,
    );
  }

  const t0 = performance.now();
  const image = new RawImageCtor(rgb, width, height, 3);
  const trimapImg = new RawImageCtor(trimap, width, height, 1);

  const inputs = await activeProcessor(image, trimapImg);
  if (myEpoch !== loadEpoch) {
    try {
      inputs?.pixel_values?.dispose?.();
    } catch { /* ignore */ }
    throw makeCancelError("ViTMatte inference cancelled by dispose");
  }

  const inputDims = Array.from(inputs?.pixel_values?.dims || []);
  const output = await activeModel(inputs);

  try {
    inputs?.pixel_values?.dispose?.();
  } catch { /* ignore */ }

  if (myEpoch !== loadEpoch) {
    try {
      output?.alphas?.dispose?.();
    } catch { /* ignore */ }
    throw makeCancelError("ViTMatte inference cancelled by dispose");
  }

  const alphasTensor = output?.alphas;
  if (!alphasTensor || !alphasTensor.data || !Array.isArray(alphasTensor.dims)) {
    throw new Error("VitMatteForImageMatting returned an empty or malformed alphas tensor.");
  }

  const outDims = Array.from(alphasTensor.dims);
  const padH = outDims[outDims.length - 2] || height;
  const padW = outDims[outDims.length - 1] || width;
  const rawAlphas = alphasTensor.data;

  // VitMatteImageProcessor pads right & bottom (center: false), so top-left [0..height, 0..width]
  // aligns pixel-for-pixel with the input image.
  const alpha = new Uint8Array(expectedPixels);
  const rgba = new Uint8ClampedArray(expectedPixels * 4);
  let nanCount = 0;

  for (let y = 0; y < height; y++) {
    const srcRow = y * padW;
    const dstRow = y * width;
    for (let x = 0; x < width; x++) {
      const val = rawAlphas[srcRow + x];
      let clamped = 0;
      if (Number.isFinite(val)) {
        clamped = val < 0 ? 0 : val > 1 ? 1 : val;
      } else {
        nanCount += 1;
      }
      const a8 = Math.round(clamped * 255);
      const idx = dstRow + x;
      alpha[idx] = a8;
      const rOff = idx * 3;
      const qOff = idx * 4;
      rgba[qOff] = rgb[rOff];
      rgba[qOff + 1] = rgb[rOff + 1];
      rgba[qOff + 2] = rgb[rOff + 2];
      rgba[qOff + 3] = a8;
    }
  }

  try {
    alphasTensor.dispose?.();
  } catch { /* ignore */ }

  const trimapStats = analyzeTrimap(trimap);
  const metrics = analyzeAlphaMatte(alpha, width, height, trimap);
  const cutout = buildCutoutBitmap(rgba, width, height);
  const inferMs = Math.round(performance.now() - t0);

  const transfer = [alpha.buffer, rgba.buffer];
  if (cutout) transfer.push(cutout);

  post(
    {
      type: "result",
      id,
      width,
      height,
      inputDims,
      outputDims: outDims,
      padWidth: padW,
      padHeight: padH,
      nanCount,
      alpha,
      rgba,
      cutout,
      metrics,
      trimapStats,
      inferMs,
      device: DEVICE,
      dtype: DTYPE,
    },
    transfer,
  );
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "matte") {
      await enqueueOp(() =>
        runMatting({
          id: data.id,
          width: data.width,
          height: data.height,
          rgb: data.rgb,
          trimap: data.trimap,
        })
      );
    } else if (type === "dispose") {
      // Increment epoch synchronously before queuing disposal so any in-flight load/run aborts cleanly.
      loadEpoch += 1;
      loadPromise = null;
      await enqueueOp(async () => {
        await releaseCurrentModel();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: data.id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
