// D-FINE Small Obj365 Web Worker — off-main-thread 11.33 MB 365-class Objects365 object detection.
//
// Upstream: ustc-community/dfine-small-obj365 (Apache-2.0)
// ONNX:     onnx-community/dfine_s_obj365-ONNX
// Arch:     DFineForObjectDetection (300 queries, 640x640 RTDetrImageProcessor, 365 Objects365 classes)
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js (3.7.5 — zero local override)
// Backend:  CPU WASM q8 (11.33 MB, ~610 ms) default; optional fp16 (21.34 MB) / fp32 (42.12 MB).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  getDtypeOption,
} from "./dfine365-core.mjs";

let mod = null;
let pipe = null;
let activeDtype = null;
let loadingPromise = null;
let loadingDtype = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, detect, dispose).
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
  disposeEpoch += 1;
  loadEpoch += 1;
  loadingPromise = null;
  loadingDtype = null;
  await releaseCurrentPipe();
}

async function ensureLoaded(
  requestedDtype = DTYPE,
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("D-FINE Small Obj365 load cancelled by dispose");
  }
  const dtypeOpt = getDtypeOption(requestedDtype);
  const targetDtype = dtypeOpt.id;

  // Coalesce identical concurrent load requests before any await.
  if (loadingPromise && loadingDtype === targetDtype) {
    const info = await loadingPromise;
    if (emitReady && pipe && activeDtype === targetDtype && reqDisposeEpoch === disposeEpoch) {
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

  // Assign epochs and loadingPromise synchronously BEFORE any await.
  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  loadingDtype = targetDtype;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (pipe) {
      await releaseCurrentPipe();
    }
    if (isStale()) {
      throw makeCancelError("D-FINE Small Obj365 load cancelled by dispose or newer load");
    }

    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (isStale()) {
      throw makeCancelError("D-FINE Small Obj365 load cancelled by dispose or newer load");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline("object-detection", "onnx-community/dfine_s_obj365-ONNX", {
      device: "wasm",
      dtype: targetDtype,
      progress_callback: postProgress,
    });

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("D-FINE Small Obj365 load cancelled by dispose or newer load");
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
  },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("D-FINE Small Obj365 detect cancelled by dispose");
  }
  const targetDtype = dtype || activeDtype || DTYPE;
  if (!pipe || activeDtype !== targetDtype) {
    await ensureLoaded(targetDtype, { emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("D-FINE Small Obj365 detect cancelled by dispose or reload");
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
    input = image;
  } else {
    throw new Error("detectImage requires a white-flattened RGB buffer or valid image URL.");
  }

  const t0 = performance.now();
  const output = await pipe(input, { threshold: floor, percentage: false });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("D-FINE Small Obj365 detect cancelled by dispose or reload");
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

  const ms = Math.round(performance.now() - t0);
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
    width: width || input?.width || 0,
    height: height || input?.height || 0,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      const reqDtype = getDtypeOption(data.dtype || DTYPE).id;
      if (loadingPromise && loadingDtype !== reqDtype) {
        loadEpoch += 1;
      }
      await enqueueOp(() =>
        ensureLoaded(reqDtype, {
          emitReady: true,
          loadId: data.loadId ?? null,
          reqDisposeEpoch,
        }),
      );
    } else if (type === "detect") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => detectImage(data, reqDisposeEpoch));
    } else if (type === "dispose") {
      // Immediately invalidate any in-flight or queued load/detect before enqueuing genuine disposal.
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
