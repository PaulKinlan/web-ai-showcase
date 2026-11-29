// MediaPipe Selfie Segmentation Web Worker — off-main-thread 256x256 MobileNetV3-Small
// continuous alpha matte inference via shared Transformers.js 3.7.5 (CPU WASM).
//
// Upstream & ONNX repo: onnx-community/mediapipe_selfie_segmentation (Apache-2.0)
// Files:                onnx/model_quantized.onnx (q8: 224,004 B = 0.22 MB)
//                       onnx/model_fp16.onnx (fp16: 251,097 B = 0.25 MB)
//                       onnx/model.onnx (fp32: 462,352 B = 0.46 MB)
// Runtime:              Shared ../../lib/webai.js (Transformers.js 3.7.5 — NO local pin override)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  analyzeAlphaField,
  DEFAULT_THRESHOLD,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  INPUT_SIZE,
  sizeMBForDtype,
  validateImageDimensions,
} from "./selfie-core.mjs";

let mod = null;
let segModel = null;
let segProcessor = null;
let loadedDtype = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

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

function post(msg, transfer = []) {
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
  const oldModel = segModel;
  const oldProc = segProcessor;
  segModel = null;
  segProcessor = null;
  loadedDtype = null;
  try {
    await oldModel?.dispose?.();
  } catch { /* ignore */ }
  try {
    await oldProc?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  loadingPromise = null;
  await releaseCurrentModel();
}

function normalizeDtype(dtype) {
  if (dtype === "fp32" || dtype === "fp16") return dtype;
  return DTYPE;
}

async function ensureLoaded(
  { dtype = DTYPE, emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Selfie Segmentation load cancelled by dispose");
  }
  const targetDtype = normalizeDtype(dtype);
  const info = {
    device: DEVICE,
    dtype: targetDtype,
    sizeMB: sizeMBForDtype(targetDtype),
    inputSize: INPUT_SIZE,
  };

  if (loadingPromise) {
    await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Selfie Segmentation load cancelled by dispose");
    }
    if (segModel && segProcessor && loadedDtype === targetDtype) {
      if (emitReady) post({ type: "ready", ...info, loadId });
      return info;
    }
  }

  if (segModel && segProcessor && loadedDtype === targetDtype) {
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  // Switching precision (e.g. q8 <-> fp32 in basics/): cleanly release prior ORT session first.
  if (segModel && loadedDtype !== targetDtype) {
    await releaseCurrentModel();
    if (reqDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Selfie Segmentation load cancelled by dispose");
    }
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) {
      throw makeCancelError("Selfie Segmentation load cancelled by dispose or newer load");
    }

    const { AutoModel, AutoProcessor, env } = mod;
    env.allowLocalModels = false;

    const [loadedModel, loadedProc] = await Promise.all([
      AutoModel.from_pretrained("onnx-community/mediapipe_selfie_segmentation", {
        device: "wasm",
        dtype: targetDtype,
        progress_callback: postProgress,
      }),
      AutoProcessor.from_pretrained("onnx-community/mediapipe_selfie_segmentation", {
        progress_callback: postProgress,
      }),
    ]);

    if (isStale()) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Selfie Segmentation load cancelled by dispose or newer load");
    }

    segModel = loadedModel;
    segProcessor = loadedProc;
    loadedDtype = targetDtype;
    return info;
  })();

  loadingPromise = task;
  try {
    const result = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...result, loadId });
    }
    return result;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function segmentImage(
  {
    id,
    rgba = null,
    width = 0,
    height = 0,
    dtype = DTYPE,
    threshold = DEFAULT_THRESHOLD,
  },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Selfie Segmentation inference cancelled by dispose");
  }

  const targetDtype = normalizeDtype(dtype);
  if (!segModel || !segProcessor || loadedDtype !== targetDtype) {
    await ensureLoaded({
      dtype: targetDtype,
      emitReady: false,
      reqDisposeEpoch: myDisposeEpoch,
    });
  }

  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !segModel || !segProcessor) {
    throw makeCancelError("Selfie Segmentation inference cancelled by dispose or reload");
  }

  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  if (!rgba || rgba.length !== check.width * check.height * 4) {
    throw new Error(
      `Invalid RGBA buffer length (${rgba?.length ?? 0} !== ${check.width * check.height * 4}).`,
    );
  }

  const tPrep0 = performance.now();
  const rgb = flattenRgbaToWhiteRgb(rgba, check.width, check.height);
  const rawImg = new mod.RawImage(rgb, check.width, check.height, 3);

  let inputs = null;
  let output = null;
  let prepMs = 0;
  let inferMs = 0;
  let alphasCopy = null;
  let maskW = INPUT_SIZE;
  let maskH = INPUT_SIZE;

  try {
    inputs = await segProcessor(rawImg);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Selfie Segmentation inference cancelled by dispose or reload");
    }
    prepMs = Math.round((performance.now() - tPrep0) * 10) / 10;

    const tInf0 = performance.now();
    output = await segModel(inputs);
    inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Selfie Segmentation inference cancelled by dispose or reload");
    }

    const alphaTensor = output?.alphas || output?.[Object.keys(output || {})[0]];
    if (!alphaTensor?.data) {
      throw new Error("Model output did not contain an 'alphas' segmentation tensor.");
    }
    const dims = Array.isArray(alphaTensor.dims)
      ? alphaTensor.dims
      : [1, 1, INPUT_SIZE, INPUT_SIZE];
    maskH = Number(dims[dims.length - 2]) || INPUT_SIZE;
    maskW = Number(dims[dims.length - 1]) || INPUT_SIZE;
    const expectedLen = maskW * maskH;
    // Own copy so transferring the ArrayBuffer never detaches ORT-internal buffers.
    alphasCopy = new Float32Array(expectedLen);
    const src = alphaTensor.data;
    const copyLen = Math.min(expectedLen, src.length);
    for (let i = 0; i < copyLen; i++) {
      alphasCopy[i] = src[i];
    }
  } finally {
    if (inputs) {
      for (const tensor of Object.values(inputs)) {
        try {
          tensor?.dispose?.();
        } catch { /* ignore */ }
      }
    }
    if (output) {
      for (const tensor of Object.values(output)) {
        try {
          tensor?.dispose?.();
        } catch { /* ignore */ }
      }
    }
  }

  const metrics = analyzeAlphaField(alphasCopy, { threshold });
  const totalMs = Math.round((prepMs + inferMs) * 10) / 10;

  post(
    {
      type: "result",
      id,
      alphas: alphasCopy,
      maskWidth: maskW,
      maskHeight: maskH,
      origWidth: check.width,
      origHeight: check.height,
      metrics,
      nanCount: metrics.nanCount,
      prepMs,
      inferMs,
      ms: Math.round(totalMs),
      device: DEVICE,
      dtype: targetDtype,
      sizeMB: sizeMBForDtype(targetDtype),
      tensorShape: [1, 1, maskH, maskW],
    },
    [alphasCopy.buffer],
  );
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    } else if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({
          dtype: data.dtype ?? DTYPE,
          emitReady: true,
          loadId: data.loadId ?? null,
          reqDisposeEpoch,
        })
      );
    } else if (type === "segment") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => segmentImage(data, reqDisposeEpoch));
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
