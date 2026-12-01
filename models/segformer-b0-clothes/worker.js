// Dedicated FIFO Web Worker for Xenova/segformer_b0_clothes (upstream mattmdjaga/segformer_b0_clothes, MIT).
//
// Runtime: Shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM EP, dtype: "q8", 4.38 MB ONNX).
// Computes true per-pixel softmax probabilities from raw [1, 18, H/4, W/4] SegFormer logits via
// bilinear upsampling to the working canvas dimensions, supports dynamic spatial-resolution scaling
// (256 / 384 / 512 px), transfers compact classMap + confMap + OffscreenCanvas overlayBitmap
// zero-copy, and releases ONNX sessions cleanly via model.dispose().

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  buildMaskOverlayRgba,
  CLOTHES_CLASSES,
  MODEL_REVISION,
} from "./segformer-core.mjs";

let processor = null;
let model = null;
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
  if (finished || now - prev >= 100) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function releaseCurrent() {
  const oldModel = model;
  model = null;
  processor = null;
  try {
    await oldModel?.dispose?.();
  } catch { /* ignore dispose errors */ }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (model && processor && RawImageCtor) {
    if (emitReady) {
      post({
        type: "ready",
        device: "wasm",
        dtype: "q8",
        modelId: "Xenova/segformer_b0_clothes",
      });
    }
    return { model, processor };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && model) {
      post({
        type: "ready",
        device: "wasm",
        dtype: "q8",
        modelId: "Xenova/segformer_b0_clothes",
      });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("SegFormer-B0 load cancelled by dispose");
    }
    const {
      AutoImageProcessor,
      AutoModelForSemanticSegmentation,
      RawImage,
      env,
    } = mod;
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logSeverityLevel = 3;
    }

    const loadedProcessor = await AutoImageProcessor.from_pretrained(
      "Xenova/segformer_b0_clothes",
      {
        revision: MODEL_REVISION,
        progress_callback: (p) => {
          if (myEpoch === loadEpoch) emitProgress(p);
        },
      },
    );

    if (myEpoch !== loadEpoch) {
      throw makeCancelError("SegFormer-B0 load cancelled by dispose");
    }

    const loadedModel = await AutoModelForSemanticSegmentation.from_pretrained(
      "Xenova/segformer_b0_clothes",
      {
        device: "wasm",
        dtype: "q8",
        revision: MODEL_REVISION,
        progress_callback: (p) => {
          if (myEpoch === loadEpoch) emitProgress(p);
        },
      },
    );

    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("SegFormer-B0 load cancelled by dispose");
    }

    processor = loadedProcessor;
    model = loadedModel;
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
    return { model, processor };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

function buildOverlayBitmap(overlayRgba, width, height) {
  if (typeof OffscreenCanvas === "undefined") return null;
  try {
    const oc = new OffscreenCanvas(width, height);
    oc.getContext("2d").putImageData(new ImageData(overlayRgba, width, height), 0, 0);
    return oc.transferToImageBitmap();
  } catch {
    return null;
  }
}

function upsampleLogitsAndSoftmax(logitsData, numClasses, logH, logW, outW, outH) {
  const hw = logH * logW;
  const total = outW * outH;
  const classMap = new Uint8Array(total);
  const confMap = new Uint8Array(total);

  let nanCount = 0;
  for (let i = 0; i < logitsData.length; i++) {
    if (!Number.isFinite(logitsData[i])) nanCount += 1;
  }

  // Precompute bilinear source coordinates (align_corners = false)
  const x0Arr = new Int32Array(outW);
  const x1Arr = new Int32Array(outW);
  const wxArr = new Float32Array(outW);
  const scaleX = logW / outW;
  for (let x = 0; x < outW; x++) {
    const srcX = (x + 0.5) * scaleX - 0.5;
    const x0 = Math.max(0, Math.min(logW - 1, Math.floor(srcX)));
    const x1 = Math.max(0, Math.min(logW - 1, x0 + 1));
    x0Arr[x] = x0;
    x1Arr[x] = x1;
    wxArr[x] = Math.max(0, Math.min(1, srcX - x0));
  }

  const classBuf = new Float32Array(numClasses);
  const scaleY = logH / outH;

  for (let y = 0; y < outH; y++) {
    const srcY = (y + 0.5) * scaleY - 0.5;
    const y0 = Math.max(0, Math.min(logH - 1, Math.floor(srcY)));
    const y1 = Math.max(0, Math.min(logH - 1, y0 + 1));
    const wy = Math.max(0, Math.min(1, srcY - y0));
    const wy0 = 1 - wy;
    const row0 = y0 * logW;
    const row1 = y1 * logW;
    const outRow = y * outW;

    for (let x = 0; x < outW; x++) {
      const x0 = x0Arr[x];
      const x1 = x1Arr[x];
      const wx = wxArr[x];
      const wx0 = 1 - wx;
      const w00 = wy0 * wx0;
      const w01 = wy0 * wx;
      const w10 = wy * wx0;
      const w11 = wy * wx;

      const idx00 = row0 + x0;
      const idx01 = row0 + x1;
      const idx10 = row1 + x0;
      const idx11 = row1 + x1;

      let bestCls = 0;
      let maxLogit = -Infinity;

      for (let c = 0; c < numClasses; c++) {
        const base = c * hw;
        const val =
          logitsData[base + idx00] * w00 +
          logitsData[base + idx01] * w01 +
          logitsData[base + idx10] * w10 +
          logitsData[base + idx11] * w11;
        classBuf[c] = val;
        if (val > maxLogit) {
          maxLogit = val;
          bestCls = c;
        }
      }

      let expSum = 0;
      for (let c = 0; c < numClasses; c++) {
        expSum += Math.exp(classBuf[c] - maxLogit);
      }
      const maxProb = expSum > 0 ? 1 / expSum : 0;
      const pIdx = outRow + x;
      classMap[pIdx] = bestCls;
      confMap[pIdx] = Math.max(0, Math.min(255, Math.round(maxProb * 255)));
    }
  }

  return { classMap, confMap, nanCount };
}

async function runSegmentation({ id, rgbaBuffer, width, height, inputSize = 512 }) {
  const myEpoch = loadEpoch;
  const loaded = await ensureLoaded({ emitReady: false });
  if (myEpoch !== loadEpoch) {
    throw makeCancelError("SegFormer-B0 inference cancelled by dispose");
  }

  const clampedSize = inputSize === 256 || inputSize === 384 ? inputSize : 512;
  loaded.processor.size = { width: clampedSize, height: clampedSize };

  const t0 = performance.now();
  const rgba = new Uint8ClampedArray(rgbaBuffer);
  const rawImage = new RawImageCtor(rgba, width, height, 4);
  const inputs = await loaded.processor(rawImage);

  if (myEpoch !== loadEpoch) {
    throw makeCancelError("SegFormer-B0 inference cancelled by dispose");
  }

  let output = null;
  let logitsData = null;
  let logitsDims = null;
  let pixelDims = inputs.pixel_values?.dims ? [...inputs.pixel_values.dims] : [1, 3, clampedSize, clampedSize];

  try {
    output = await loaded.model(inputs);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("SegFormer-B0 inference cancelled by dispose");
    }
    const logits = output?.logits;
    if (!logits || !logits.data || !logits.dims || logits.dims.length !== 4) {
      throw new Error("SegFormer-B0 returned an unexpected logits tensor shape.");
    }
    logitsDims = [...logits.dims];
    logitsData = new Float32Array(logits.data);
  } finally {
    try {
      inputs?.pixel_values?.dispose?.();
    } catch { /* ignore */ }
    try {
      output?.logits?.dispose?.();
    } catch { /* ignore */ }
  }

  const [, numClasses, logH, logW] = logitsDims;
  if (numClasses !== CLOTHES_CLASSES.length) {
    throw new Error(`Expected ${CLOTHES_CLASSES.length} classes, received ${numClasses}.`);
  }

  const { classMap, confMap, nanCount } = upsampleLogitsAndSoftmax(
    logitsData,
    numClasses,
    logH,
    logW,
    width,
    height,
  );

  const overlayRgba = buildMaskOverlayRgba(classMap, confMap, width, height, {
    mode: "18-class",
    threshold: 0,
    opacity: 0.65,
  });
  const overlayBitmap = buildOverlayBitmap(overlayRgba, width, height);
  const elapsedMs = Math.round(performance.now() - t0);

  const transfer = [classMap.buffer, confMap.buffer];
  if (overlayBitmap) transfer.push(overlayBitmap);

  post(
    {
      type: "segmented",
      id,
      width,
      height,
      inputSize: clampedSize,
      pixelDims,
      logitsDims,
      classMapBuffer: classMap.buffer,
      confMapBuffer: confMap.buffer,
      overlayBitmap,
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
