// Stage 1 Web Worker — RF-DETR Nano Object Detector (onnx-community/rfdetr_nano-ONNX)
//
// Model:   onnx-community/rfdetr_nano-ONNX (Apache-2.0, model_type: rf_detr, 384x384 input)
// Runtime: Local Transformers.js 4.3.2 override — rf_detr (RTDetrImageProcessor + RfDetr model class)
//          is absent from the shared 3.7.5 pin in ../../lib/webai.js.
// Stage 0 live Chrome verification (2026-12-01):
//   - WebGPU q4   (25.04 MB): PASS (~56-161 ms, 0 NaN, real FP32 activations; bicycle 0.965)
//   - CPU WASM int8 (28.83 MB): PASS (~770-840 ms, 0 NaN; bicycle 0.995, stop sign 0.987)
//   - WebGPU q4f16 / fp16: AVOIDED — ORT WebGPU FP16 execution collapses rf_detr logits to an
//     input-invariant constant [-9.227, -2.266] (0 detections on every image). Therefore WebGPU
//     selects dtype: "q4" (FP32 activations) while CPU WASM selects dtype: "int8".

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let detector = null;
let RawImageCtor = null;
let activeDevice = "wasm";
let activeDtype = "int8";
let loadPromise = null;
let loadEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations.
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
  if (finished || now - prev >= 100) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function detectDeviceAndDtype(preferredDevice) {
  if (preferredDevice === "wasm") {
    return { device: "wasm", dtype: "int8", hasWebGPU: false };
  }
  try {
    if (typeof navigator !== "undefined" && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        // Use q4 (FP32 activations, 25.0 MB) on WebGPU to avoid ORT WebGPU FP16 constant-logit collapse.
        return { device: "webgpu", dtype: "q4", hasWebGPU: true };
      }
    }
  } catch {
    // Fall back cleanly to CPU WASM int8.
  }
  return { device: "wasm", dtype: "int8", hasWebGPU: false };
}

async function createRfDetrPipeline(pipelineFn, device, dtype) {
  // Literal quoted repo ID at call site for static model-currency & adoption scanners.
  return await pipelineFn("object-detection", "onnx-community/rfdetr_nano-ONNX", {
    device,
    dtype,
    session_options: { logSeverityLevel: 3 },
    progress_callback: postProgress,
  });
}

async function releaseCurrentModel() {
  const old = detector;
  detector = null;
  try {
    await old?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ preferredDevice = "auto", emitReady = true } = {}) {
  if (detector) {
    if (emitReady) {
      post({ type: "ready", device: activeDevice, dtype: activeDtype });
    }
    return { detector, device: activeDevice, dtype: activeDtype };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && detector) {
      post({ type: "ready", device: activeDevice, dtype: activeDtype });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const pref = await detectDeviceAndDtype(preferredDevice);
    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("RF-DETR Nano load cancelled by dispose");
    }

    const { pipeline, RawImage, env } = mod;
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logLevel = "error";
    }
    RawImageCtor = RawImage;

    let pipe = null;
    let usedDevice = pref.device;
    let usedDtype = pref.dtype;
    let fallbackReason = null;

    try {
      pipe = await createRfDetrPipeline(pipeline, usedDevice, usedDtype);
    } catch (err) {
      if (usedDevice === "webgpu") {
        fallbackReason = String(err?.message ?? err);
        usedDevice = "wasm";
        usedDtype = "int8";
        pipe = await createRfDetrPipeline(pipeline, "wasm", "int8");
      } else {
        throw err;
      }
    }

    if (myEpoch !== loadEpoch) {
      try {
        await pipe?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("RF-DETR Nano load cancelled by dispose");
    }

    detector = pipe;
    activeDevice = usedDevice;
    activeDtype = usedDtype;
    const loadMs = Math.round(performance.now() - t0);
    return { detector, device: usedDevice, dtype: usedDtype, loadMs, fallbackReason };
  })();

  loadPromise = task;
  try {
    const loaded = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({
        type: "ready",
        device: loaded.device,
        dtype: loaded.dtype,
        loadMs: loaded.loadMs,
        fallbackReason: loaded.fallbackReason,
      });
    }
    return loaded;
  } catch (err) {
    if (myEpoch === loadEpoch) {
      loadPromise = null;
      detector = null;
    }
    throw err;
  }
}

async function runDetect(payload) {
  const { id, rgba, width, height, threshold = 0.28, preferredDevice = "auto" } = payload;
  const myEpoch = loadEpoch;
  await ensureLoaded({ preferredDevice, emitReady: false });
  if (myEpoch !== loadEpoch || !detector) {
    throw makeCancelError("RF-DETR Nano detection cancelled by dispose");
  }

  const t0 = performance.now();
  const clamped = rgba instanceof Uint8ClampedArray ? rgba : new Uint8ClampedArray(rgba);
  const rawImage = new RawImageCtor(clamped, width, height, 4);
  const rawOutputs = await detector(rawImage, { threshold });
  const inferMs = Math.round(performance.now() - t0);

  let nanCount = 0;
  const detections = [];
  for (const d of rawOutputs || []) {
    const score = Number(d?.score);
    const box = d?.box || {};
    const xmin = Number(box.xmin);
    const ymin = Number(box.ymin);
    const xmax = Number(box.xmax);
    const ymax = Number(box.ymax);
    if (
      !Number.isFinite(score) ||
      !Number.isFinite(xmin) ||
      !Number.isFinite(ymin) ||
      !Number.isFinite(xmax) ||
      !Number.isFinite(ymax)
    ) {
      nanCount++;
      continue;
    }
    detections.push({
      label: String(d.label || "object"),
      score: Math.round(score * 10000) / 10000,
      box: {
        xmin: Math.round(xmin),
        ymin: Math.round(ymin),
        xmax: Math.round(xmax),
        ymax: Math.round(ymax),
      },
    });
  }

  post({
    type: "result",
    id,
    detections,
    inferMs,
    nanCount,
    device: activeDevice,
    dtype: activeDtype,
  });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "dispose") {
      loadEpoch += 1;
      loadPromise = null;
      await enqueueOp(async () => {
        await releaseCurrentModel();
        post({ type: "disposed" });
      });
      return;
    }
    if (type === "load") {
      await enqueueOp(async () => {
        await ensureLoaded({ preferredDevice: e.data?.preferredDevice || "auto", emitReady: true });
      });
    } else if (type === "detect") {
      await enqueueOp(async () => {
        await runDetect(e.data);
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
