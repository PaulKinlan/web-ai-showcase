// ORMBG Background Removal Web Worker — off-main-thread 1024x1024 IS-Net salient object matting.
//
// Upstream: schirrmacher/ormbg (Apache-2.0 — commercial-safe alternative to CC-BY-NC RMBG-1.4)
// ONNX:     onnx-community/ormbg-ONNX (q8: 44.32 MB, fp16: 88.12 MB, fp32: 176.12 MB)
// Runtime:  Shared @huggingface/transformers@3.7.5 pin via ../../lib/webai.js
// Backend:  CPU WASM q8 (onnx/model_quantized.onnx, 44.32 MB) — live-verified fast (~4.9s) and clean.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { analyzeAlphaMatte, DEVICE, DTYPE, INPUT_SIZE } from "./ormbg-core.mjs";

let pipe = null;
let RawImageCtor = null;
let loadPromise = null;
let loadEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime WASM operations (load, segment, dispose).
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

async function releaseCurrentPipe() {
  const old = pipe;
  pipe = null;
  try {
    await old?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (pipe) {
    if (emitReady) post({ type: "ready", device: DEVICE, dtype: DTYPE, inputSize: INPUT_SIZE });
    return pipe;
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && pipe) {
      post({ type: "ready", device: DEVICE, dtype: DTYPE, inputSize: INPUT_SIZE });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("ORMBG load cancelled by dispose");
    }
    const { pipeline, env, RawImage } = mod;
    env.allowLocalModels = false;
    RawImageCtor = RawImage;

    // Literal quoted model repo ID & dtype required at call site for static currency tracking.
    const loaded = await pipeline("background-removal", "onnx-community/ormbg-ONNX", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (myEpoch !== loadEpoch) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("ORMBG load cancelled by dispose");
    }

    pipe = loaded;
    return loaded;
  })();

  loadPromise = task;
  try {
    const loaded = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({ type: "ready", device: DEVICE, dtype: DTYPE, inputSize: INPUT_SIZE });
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

// Run one 1024x1024 IS-Net background-removal pass off-main-thread and return owned RGBA + alpha
// buffers, an OffscreenCanvas ImageBitmap cutout, and pre-computed matte histogram metrics.
async function segmentImage({ id, image }) {
  const remover = await ensureLoaded({ emitReady: false });
  const myEpoch = loadEpoch;
  const t0 = performance.now();
  const rawOut = await remover(image);
  if (myEpoch !== loadEpoch) {
    throw makeCancelError("ORMBG inference cancelled by dispose");
  }

  const rgbaImg = Array.isArray(rawOut) ? rawOut[0] : rawOut;
  if (!rgbaImg || !rgbaImg.width || !rgbaImg.height || !rgbaImg.data) {
    throw new Error("ORMBG pipeline returned an invalid or empty image output.");
  }

  const width = rgbaImg.width;
  const height = rgbaImg.height;
  const total = width * height;
  const channels = rgbaImg.channels ?? Math.round(rgbaImg.data.length / total);

  let rgba;
  let alpha;

  if (channels === 4) {
    // Own copy so transferring the buffer never detaches runtime-internal typed arrays.
    rgba = new Uint8ClampedArray(rgbaImg.data.subarray(0, total * 4));
    alpha = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      alpha[i] = rgba[i * 4 + 3];
    }
  } else if (channels === 1 && RawImageCtor) {
    const srcImg = await RawImageCtor.read(image);
    const srcCh = srcImg.channels ?? Math.round(srcImg.data.length / total);
    alpha = new Uint8Array(rgbaImg.data.subarray(0, total));
    rgba = new Uint8ClampedArray(total * 4);
    for (let i = 0; i < total; i++) {
      const o = i * 4;
      const s = i * srcCh;
      rgba[o] = srcImg.data[s];
      rgba[o + 1] = srcCh >= 2 ? srcImg.data[s + 1] : srcImg.data[s];
      rgba[o + 2] = srcCh >= 3 ? srcImg.data[s + 2] : srcImg.data[s];
      rgba[o + 3] = alpha[i];
    }
  } else {
    throw new Error(`Unexpected ORMBG output channel count: ${channels}`);
  }

  const metrics = analyzeAlphaMatte(alpha, width, height);
  const cutout = buildCutoutBitmap(rgba, width, height);
  const ms = Math.round(performance.now() - t0);

  const transfer = [rgba.buffer, alpha.buffer];
  if (cutout) transfer.push(cutout);

  post(
    {
      type: "result",
      id,
      width,
      height,
      rgba,
      alpha,
      cutout,
      metrics,
      ms,
      device: DEVICE,
      dtype: DTYPE,
      inputSize: INPUT_SIZE,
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
    } else if (type === "segment") {
      await enqueueOp(() =>
        segmentImage({
          id: data.id,
          image: data.image,
        }),
      );
    } else if (type === "dispose") {
      // Increment loadEpoch synchronously before enqueuing cleanup so any in-flight load/run
      // cancels immediately and never publishes stale results or errors.
      loadEpoch += 1;
      loadPromise = null;
      await enqueueOp(async () => {
        await releaseCurrentPipe();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    // Suppress error posts for intentional epoch cancellations (dispose or superseding reload).
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: data.id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
