// Swin-Base Web Worker — off-main-thread 97.32 MB q8 ImageNet-1k classification.
//
// Upstream: microsoft/swin-base-patch4-window7-224 (Apache-2.0)
// ONNX:     Xenova/swin-base-patch4-window7-224 (onnx/model_quantized.onnx, 97,248,189 B;
//           97,318,614 B = 97.32 MB total q8 WASM with config.json + preprocessor_config.json)
// Arch:     SwinForImageClassification (4×4 patch partition, 7×7 shifted windows,
//           depths [2, 2, 18, 2], embed_dim 128, hidden_size 1024, ~88M params)
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js (3.7.5, zero local version pin overrides)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  clamp,
  DEFAULT_TOP_K,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  getDtypeOption,
  NUM_CLASSES,
  validateImageDimensions,
} from "./swin-base-core.mjs";

let mod = null;
let pipe = null;
let activeDtype = null;
let loadingPromise = null;
let loadingDtype = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, classify, dispose).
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
  try {
    await old?.model?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  loadingPromise = null;
  loadingDtype = null;
  await releaseCurrentPipe();
}

async function ensureLoaded(
  requestedDtype = DTYPE,
  { emitReady = true, loadId = null, reqDispose = disposeEpoch } = {},
) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Swin-Base load cancelled by dispose");
  }
  const opt = getDtypeOption(requestedDtype);
  const targetDtype = opt.id;
  const info = { device: DEVICE, dtype: targetDtype, sizeMB: opt.sizeMB };

  if (loadingPromise && loadingDtype === targetDtype) {
    const resInfo = await loadingPromise;
    if (emitReady && pipe && activeDtype === targetDtype && reqDispose === disposeEpoch) {
      post({ type: "ready", ...resInfo, loadId });
    }
    return resInfo;
  }

  if (pipe && activeDtype === targetDtype) {
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;
  loadingDtype = targetDtype;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (pipe) {
      await releaseCurrentPipe();
    }
    if (isStale()) {
      throw makeCancelError("Swin-Base load cancelled by dispose or newer load");
    }

    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) {
      throw makeCancelError("Swin-Base load cancelled by dispose or newer load");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline("image-classification", "Xenova/swin-base-patch4-window7-224", {
      device: "wasm",
      dtype: targetDtype,
      progress_callback: postProgress,
    });

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      try {
        await loaded?.model?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Swin-Base load cancelled by dispose or newer load");
    }

    pipe = loaded;
    activeDtype = targetDtype;
    return info;
  })();

  loadingPromise = task;
  try {
    const result = await task;
    if (emitReady && !isStale()) post({ type: "ready", ...result, loadId });
    return result;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
      loadingDtype = null;
    }
  }
}

async function classifyImage(
  {
    id,
    rgba = null,
    width = 0,
    height = 0,
    topK = DEFAULT_TOP_K,
    allScores = false,
    dtype = null,
  },
  reqDispose = disposeEpoch,
) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Swin-Base classify cancelled by dispose");
  }
  const targetDtype = getDtypeOption(dtype || activeDtype || DTYPE).id;
  if (!pipe || activeDtype !== targetDtype) {
    await ensureLoaded(targetDtype, { emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Swin-Base classify cancelled by dispose or reload");
  }

  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  if (!rgba || rgba.length !== check.width * check.height * 4) {
    throw new Error(
      `Invalid RGBA buffer length (${rgba?.length ?? 0} !== ${check.width * check.height * 4}).`,
    );
  }

  const t0 = performance.now();
  const rgb = flattenRgbaToWhiteRgb(rgba, check.width, check.height);
  const input = new mod.RawImage(rgb, check.width, check.height, 3);
  const prepMs = performance.now() - t0;

  const requestedTopK = allScores ? null : Math.round(clamp(topK ?? DEFAULT_TOP_K, 1, NUM_CLASSES));

  const t1 = performance.now();
  const output = await pipe(input, { top_k: requestedTopK });
  const inferMs = performance.now() - t1;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Swin-Base classify cancelled by dispose or reload");
  }

  const list = Array.isArray(output?.[0]) ? output[0] : Array.isArray(output) ? output : [];
  let nanCount = 0;
  const scores = [];
  for (const item of list) {
    const score = Number(item?.score);
    const label = String(item?.label ?? "").trim();
    if (!Number.isFinite(score)) {
      nanCount += 1;
      continue;
    }
    if (!label) continue;
    scores.push({ label, score });
  }

  const opt = getDtypeOption(activeDtype || targetDtype);
  post({
    type: "result",
    id,
    scores,
    nanCount,
    ms: Math.round(inferMs),
    prepMs: Math.round(prepMs * 10) / 10,
    device: DEVICE,
    dtype: opt.id,
    sizeMB: opt.sizeMB,
    width: check.width,
    height: check.height,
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
        ensureLoaded(reqDtype, { emitReady: true, loadId: data.loadId ?? null, reqDispose })
      );
    } else if (type === "classify") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => classifyImage(data, reqDispose));
    } else if (type === "dispose") {
      // Single synchronous disposeEpoch increment inside type === "dispose" only.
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
