// D-FINE Nano COCO Web Worker — off-main-thread 4.48 MB 80-class COCO object detection.
//
// Upstream: ustc-community/dfine-nano-coco (Apache-2.0)
// ONNX:     onnx-community/dfine_n_coco-ONNX
// Arch:     DFineForObjectDetection (d_fine, HGNetv2-B0, 300 queries, 640x640 RTDetrImageProcessor)
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js (3.7.5 — zero local override)
// Backend:  CPU WASM q8 (4.48 MB, ~196 ms) default; optional fp16 (7.87 MB) / fp32 (15.26 MB).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { DETECTION_FLOOR, DEVICE, DTYPE, getDtypeOption, INPUT_SIZE } from "./dfine-nano-core.mjs";

let mod = null;
let pipe = null;
let activeDtype = null;
let loadingPromise = null;
let loadingDtype = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of every ONNX Runtime operation (load, detect, dispose).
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

function post(msg) {
  self.postMessage(msg);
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
  activeDtype = null;
  try {
    await old?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  loadingPromise = null;
  loadingDtype = null;
  await releaseCurrentPipe();
}

async function ensureLoaded(
  requestedDtype = DTYPE,
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("D-FINE Nano COCO load cancelled by dispose");
  }
  const dtypeOpt = getDtypeOption(requestedDtype);
  const targetDtype = dtypeOpt.id;

  // Coalesce identical concurrent load requests before any await.
  if (loadingPromise && loadingDtype === targetDtype) {
    const info = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("D-FINE Nano COCO load cancelled by dispose");
    }
    if (emitReady && pipe && activeDtype === targetDtype) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }

  // Fast reuse when the exact requested dtype is already resident.
  if (pipe && activeDtype === targetDtype) {
    const info = {
      device: DEVICE,
      dtype: targetDtype,
      sizeMB: dtypeOpt.sizeMB,
    };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  loadingDtype = targetDtype;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (pipe) {
      await releaseCurrentPipe();
    }
    if (isStale()) {
      throw makeCancelError("D-FINE Nano COCO load cancelled by dispose or newer load");
    }

    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (isStale()) {
      throw makeCancelError("D-FINE Nano COCO load cancelled by dispose or newer load");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline("object-detection", "onnx-community/dfine_n_coco-ONNX", {
      device: "wasm",
      dtype: targetDtype,
      progress_callback: postProgress,
    });

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("D-FINE Nano COCO load cancelled by dispose or newer load");
    }

    pipe = loaded;
    activeDtype = targetDtype;
    return {
      device: DEVICE,
      dtype: targetDtype,
      sizeMB: dtypeOpt.sizeMB,
    };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
      loadingDtype = null;
    }
  }
}

async function detectImage(
  {
    id,
    rgb = null,
    width = 0,
    height = 0,
    image = null,
    threshold = DETECTION_FLOOR,
    dtype = null,
    inputSize = INPUT_SIZE,
  },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("D-FINE Nano COCO detect cancelled by dispose");
  }
  const targetDtype = dtype || activeDtype || DTYPE;
  if (!pipe || activeDtype !== targetDtype) {
    await ensureLoaded(targetDtype, { emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("D-FINE Nano COCO detect cancelled by dispose or reload");
  }

  const floor = Number.isFinite(Number(threshold))
    ? Math.max(0.05, Math.min(0.95, Number(threshold)))
    : DETECTION_FLOOR;

  const { RawImage } = mod;
  let input;
  if (rgb && width > 0 && height > 0) {
    const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb);
    if (pixels.length !== width * height * 3) {
      throw new Error(`Invalid RGB buffer length (${pixels.length} !== ${width * height * 3}).`);
    }
    input = new RawImage(pixels, width, height, 3);
  } else if (image) {
    input = await RawImage.read(image);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("D-FINE Nano COCO detect cancelled by dispose or reload");
    }
  } else {
    throw new Error("detectImage requires a white-flattened RGB buffer or valid image URL.");
  }

  const reqSize = Number(inputSize);
  const targetSize = Number.isFinite(reqSize) && reqSize >= 160 && reqSize <= 1024
    ? Math.round(reqSize)
    : INPUT_SIZE;
  const ip = pipe.processor?.image_processor || pipe.processor?.feature_extractor || null;
  const prevSize = ip?.size ? { ...ip.size } : null;
  if (ip && targetSize !== INPUT_SIZE) {
    ip.size = { height: targetSize, width: targetSize };
  }

  let output;
  let ms = 0;
  try {
    const t0 = performance.now();
    output = await pipe(input, { threshold: floor, percentage: false });
    ms = Math.round(performance.now() - t0);
  } finally {
    if (ip && prevSize) {
      ip.size = prevSize;
    }
  }

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("D-FINE Nano COCO detect cancelled by dispose or reload");
  }

  let nanCount = 0;
  const detections = [];
  for (const d of Array.isArray(output) ? output : []) {
    const score = Number(d?.score);
    const xmin = Number(d?.box?.xmin);
    const ymin = Number(d?.box?.ymin);
    const xmax = Number(d?.box?.xmax);
    const ymax = Number(d?.box?.ymax);
    if (![score, xmin, ymin, xmax, ymax].every(Number.isFinite)) {
      nanCount += 1;
      continue;
    }
    const label = String(d?.label ?? "").trim();
    if (!label || label.toLowerCase() === "none") continue;
    detections.push({
      label,
      score,
      box: { xmin, ymin, xmax, ymax },
    });
  }

  const opt = getDtypeOption(activeDtype || DTYPE);
  post({
    type: "result",
    id,
    detections,
    nanCount,
    ms,
    device: DEVICE,
    dtype: opt.id,
    sizeMB: opt.sizeMB,
    floor,
    inputSize: targetSize,
    width: width || input?.width || 0,
    height: height || input?.height || 0,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDispose = disposeEpoch;
      const reqDtype = getDtypeOption(data.dtype || DTYPE).id;
      if (loadingPromise && loadingDtype !== reqDtype) {
        loadEpoch += 1;
      }
      await enqueueOp(() =>
        ensureLoaded(reqDtype, {
          emitReady: true,
          loadId: data.loadId ?? null,
          reqDisposeEpoch: reqDispose,
        })
      );
    } else if (type === "detect") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => detectImage(data, reqDispose));
    } else if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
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
