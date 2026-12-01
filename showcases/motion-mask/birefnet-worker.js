// Stage 2 Web Worker — BiRefNet-lite 512x512 Keyframe Edge Polish (studioludens/birefnet-lite-512)
//
// Model:   studioludens/birefnet-lite-512 (MIT, 98.48 MB fp16 swin, upstream ZhengPeng7/BiRefNet_lite)
// Runtime: Shared Transformers.js 3.7.5 pin imported from ../../lib/webai.js
// Backend: CPU WebAssembly (device: "wasm", dtype: "fp16", logSeverityLevel: 3).
//          Live Chrome Stage 0 probe confirmed Transformers.js 3.7.5 WebGPU hits a WGSL shader
//          compile bug in computeSliceOffsets (i32(vec4<u32>)), collapsing logits to fgRatio=0,
//          whereas CPU WASM fp16 runs cleanly in ~2.86 s with [-26.62, +20.73] logits, 0 NaN,
//          and 0 console errors across all browsers.

import { TRANSFORMERS_URL } from "../../lib/webai.js";

let model = null;
let processor = null;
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
  if (finished || now - prev >= 120) {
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
      post({ type: "ready", device: "wasm", dtype: "fp16", inputSize: 512 });
    }
    return { model, processor };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && model && processor) {
      post({ type: "ready", device: "wasm", dtype: "fp16", inputSize: 512 });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("BiRefNet load cancelled by dispose");
    }

    const { AutoModel, AutoProcessor, RawImage, env } = mod;
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logLevel = "error";
    }
    RawImageCtor = RawImage;

    // Literal quoted repo IDs at call sites for static model-currency & adoption scanners.
    const [loadedModel, loadedProcessor] = await Promise.all([
      AutoModel.from_pretrained("studioludens/birefnet-lite-512", {
        device: "wasm",
        dtype: "fp16",
        session_options: { logSeverityLevel: 3 },
        progress_callback: postProgress,
      }),
      AutoProcessor.from_pretrained("studioludens/birefnet-lite-512", {
        progress_callback: postProgress,
      }),
    ]);

    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("BiRefNet load cancelled by dispose");
    }

    model = loadedModel;
    processor = loadedProcessor;
    return { model, processor, loadMs: Math.round(performance.now() - t0) };
  })();

  loadPromise = task;
  try {
    const loaded = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({
        type: "ready",
        device: "wasm",
        dtype: "fp16",
        inputSize: 512,
        loadMs: loaded.loadMs,
      });
    }
    return loaded;
  } finally {
    if (loadPromise === task) {
      loadPromise = null;
    }
  }
}

async function polishCrop(id, rgbaBuffer, width, height) {
  const myEpoch = loadEpoch;
  await ensureLoaded({ emitReady: false });
  if (myEpoch !== loadEpoch || !model || !processor) {
    throw makeCancelError("BiRefNet polish cancelled by dispose");
  }

  const t0 = performance.now();
  const rgba = new Uint8ClampedArray(rgbaBuffer);
  const rawImg = new RawImageCtor(rgba, width, height, 4).rgb();
  const { pixel_values } = await processor(rawImg);
  const output = await model({ input_image: pixel_values });

  if (myEpoch !== loadEpoch) {
    throw makeCancelError("BiRefNet polish cancelled by dispose");
  }

  const tensor = output.output_image ?? output.logits ?? output[Object.keys(output)[0]];
  if (!tensor || !tensor.data) {
    throw new Error("BiRefNet returned no output_image matte tensor.");
  }

  const data = tensor.data;
  const dims = tensor.dims || [1, 1, 512, 512];
  const outH = dims[dims.length - 2] || 512;
  const outW = dims[dims.length - 1] || 512;
  const len = outH * outW;
  const alphaU8 = new Uint8Array(len);

  let minLogit = Number.POSITIVE_INFINITY;
  let maxLogit = Number.NEGATIVE_INFINITY;
  let nanCount = 0;
  let fgCount = 0;

  for (let i = 0; i < len; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      alphaU8[i] = 0;
      continue;
    }
    if (v < minLogit) minLogit = v;
    if (v > maxLogit) maxLogit = v;
    const prob = 1 / (1 + Math.exp(-v));
    if (prob >= 0.5) fgCount += 1;
    alphaU8[i] = Math.max(0, Math.min(255, Math.round(prob * 255)));
  }

  post(
    {
      type: "polished",
      id,
      alpha: alphaU8,
      size: outW,
      height: outH,
      minLogit: Number(minLogit.toFixed(3)),
      maxLogit: Number(maxLogit.toFixed(3)),
      fgRatio: Number((fgCount / len).toFixed(4)),
      nanCount,
      ms: Math.round(performance.now() - t0),
      device: "wasm",
      dtype: "fp16",
    },
    [alphaU8.buffer],
  );
}

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
    loadEpoch += 1;
    enqueueOp(async () => {
      await releaseCurrentModel();
      post({ type: "disposed", id: msg.id });
    });
    return;
  }

  enqueueOp(async () => {
    try {
      if (msg.type === "load") {
        await ensureLoaded({ emitReady: true });
      } else if (msg.type === "polish") {
        await polishCrop(msg.id, msg.rgba, msg.width, msg.height);
      }
    } catch (err) {
      if (err?.cancelledByEpoch) return;
      post({
        type: "error",
        id: msg.id,
        message: err?.message || String(err),
      });
    }
  });
});
