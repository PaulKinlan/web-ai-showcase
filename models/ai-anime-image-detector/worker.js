// AI Anime Image Detector ViT Web Worker — off-main-thread 88.94 MB q8 synthetic-vs-human
// illustration classifier (512×512 ViT-B/32, id2label {"0": "real", "1": "ai"}).
//
// Upstream: legekka/AI-Anime-Image-Detector-ViT (Apache-2.0)
// ONNX:     onnx-community/AI-Anime-Image-Detector-ViT-ONNX (onnx/model_quantized.onnx, 88,943,600 B)
// Arch:     ViTForImageClassification (12-layer ViT, 512×512 input, 32×32 patches -> 16×16 = 256 tokens + [CLS])
// Runtime:  @huggingface/transformers@4.3.0 local worker escape hatch (Transformers.js 3.7.5 WASM EP
//           fails session creation on ConvInteger(10) '/vit/embeddings/patch_embeddings/projection/Conv_quant';
//           4.3.0 ORT-Web executes q8 cleanly).
// Backend:  CPU WASM q8 (88.94 MB).

import {
  countNonFiniteValues,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  Q8_SIZE_MB,
  softmaxScores,
  validateImageDimensions,
} from "./anime-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let mod = null;
let pipe = null;
let activeDtype = null;
let loadingPromise = null;
let loadingDtype = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, classify, dispose).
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
    throw makeCancelError("AI Anime Image Detector load cancelled by dispose");
  }
  const targetDtype = String(requestedDtype || DTYPE).toLowerCase() === "q8" ? "q8" : DTYPE;
  const info = { device: DEVICE, dtype: targetDtype, sizeMB: Q8_SIZE_MB };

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
      throw makeCancelError("AI Anime Image Detector load cancelled by dispose or newer load");
    }

    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) {
      throw makeCancelError("AI Anime Image Detector load cancelled by dispose or newer load");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline(
      "image-classification",
      "onnx-community/AI-Anime-Image-Detector-ViT-ONNX",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("AI Anime Image Detector load cancelled by dispose or newer load");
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
  },
  reqDispose = disposeEpoch,
) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("AI Anime Image Detector classify cancelled by dispose");
  }
  if (!pipe) {
    await ensureLoaded(DTYPE, { emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("AI Anime Image Detector classify cancelled by dispose or reload");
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

  const t1 = performance.now();
  let scores = null;
  let logits = null;
  let nanCount = 0;

  if (pipe.processor && pipe.model) {
    const inputs = await pipe.processor(input);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("AI Anime Image Detector classify cancelled by dispose or reload");
    }
    const rawOut = await pipe.model(inputs);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("AI Anime Image Detector classify cancelled by dispose or reload");
    }
    const rawLogits = rawOut?.logits?.data ? Array.from(rawOut.logits.data, Number) : null;
    if (rawLogits && rawLogits.length >= 2) {
      nanCount += countNonFiniteValues(rawLogits);
      logits = rawLogits.slice(0, 2);
      const probs = softmaxScores(logits);
      if (probs.length === 2) {
        const id2label = pipe.model?.config?.id2label || { "0": "real", "1": "ai" };
        scores = [
          { label: String(id2label["0"] ?? id2label[0] ?? "real"), score: probs[0] },
          { label: String(id2label["1"] ?? id2label[1] ?? "ai"), score: probs[1] },
        ].sort((a, b) => b.score - a.score);
      }
    }
  }

  if (!scores) {
    const output = await pipe(input, { top_k: 2 });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("AI Anime Image Detector classify cancelled by dispose or reload");
    }
    const list = Array.isArray(output?.[0]) ? output[0] : Array.isArray(output) ? output : [];
    scores = [];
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
  }

  const inferMs = performance.now() - t1;
  post({
    type: "result",
    id,
    scores,
    logits,
    nanCount,
    ms: Math.round(inferMs),
    prepMs: Math.round(prepMs * 10) / 10,
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: Q8_SIZE_MB,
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
      await enqueueOp(() =>
        ensureLoaded(data.dtype || DTYPE, {
          emitReady: true,
          loadId: data.loadId ?? null,
          reqDispose,
        })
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
