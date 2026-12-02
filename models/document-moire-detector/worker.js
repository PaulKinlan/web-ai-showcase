// Document Moiré Detector ViT Web Worker — off-main-thread 22.44 MB q8 anti-spoofing classifier.
//
// Upstream: Jwalit/document-moire-detector (Apache-2.0, DeiT-small patch16-224)
// ONNX:     onnx-community/document-moire-detector-ONNX (onnx/model_quantized.onnx, 22,444,734 B)
// Arch:     ViTForImageClassification (16×16 patches, 14×14=196 tokens, 12 layers, 6 heads, dim 384)
// Runtime:  Local pin @huggingface/transformers@4.3.0 in this worker ONLY (shared 3.7.5 WASM fails
//           with ConvInteger(10) on /vit/embeddings/patch_embeddings/projection/Conv_quant).
// Backend:  CPU WASM q8 default; optional fp32 / fp16 / q4 variants available via dtype option.

import {
  clamp,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  getDtypeOption,
  NUM_CLASSES,
  validateImageDimensions,
} from "./moire-core.mjs";

const TRANSFORMERS_LOCAL_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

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
    throw makeCancelError("Document Moire Detector load cancelled by dispose");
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
      throw makeCancelError("Document Moire Detector load cancelled by dispose or newer load");
    }

    if (!mod) mod = await import(TRANSFORMERS_LOCAL_URL);
    if (isStale()) {
      throw makeCancelError("Document Moire Detector load cancelled by dispose or newer load");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline(
      "image-classification",
      "onnx-community/document-moire-detector-ONNX",
      {
        device: "wasm",
        dtype: targetDtype,
        progress_callback: postProgress,
      },
    );

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Document Moire Detector load cancelled by dispose or newer load");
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
    topK = NUM_CLASSES,
    dtype = null,
  },
  reqDispose = disposeEpoch,
) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Document Moire Detector classify cancelled by dispose");
  }
  const targetDtype = getDtypeOption(dtype || activeDtype || DTYPE).id;
  if (!pipe || activeDtype !== targetDtype) {
    await ensureLoaded(targetDtype, { emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Document Moire Detector classify cancelled by dispose or reload");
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

  const requestedTopK = Math.round(clamp(topK ?? NUM_CLASSES, 1, NUM_CLASSES));

  const t1 = performance.now();
  const output = await pipe(input, { top_k: requestedTopK });
  const inferMs = performance.now() - t1;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Document Moire Detector classify cancelled by dispose or reload");
  }

  const list = Array.isArray(output?.[0]) ? output[0] : Array.isArray(output) ? output : [];
  let nanCount = 0;
  const scores = [];
  for (const item of list) {
    const score = Number(item?.score);
    const label = String(item?.label ?? "").trim().toLowerCase();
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

import "../../lib/cos-worker-bridge.mjs";
