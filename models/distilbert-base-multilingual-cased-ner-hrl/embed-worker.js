// Stage 2 Web Worker for multilingual NER → cross-lingual entity linking.
//
// Model:    sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0)
// ONNX:     Xenova/paraphrase-multilingual-MiniLM-L12-v2 (onnx/model_quantized.onnx, 118.31 MB q8)
// Runtime:  CPU WASM via shared ../../lib/webai.js (Transformers.js 3.7.5)
// API:      pipeline("feature-extraction", "Xenova/paraphrase-multilingual-MiniLM-L12-v2", { device: "wasm", dtype: "q8" })
//           called with { pooling: "mean", normalize: true } → 384-dim L2-normalized vectors.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { STAGE2_DIM, STAGE2_DTYPE, STAGE2_SIZE_MB } from "./mner-core.mjs";

let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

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

function readyPayload() {
  return {
    type: "ready",
    device: "wasm",
    dtype: STAGE2_DTYPE,
    sizeMB: STAGE2_SIZE_MB,
    dim: STAGE2_DIM,
  };
}

async function disposeLoaded() {
  const prev = pipe;
  pipe = null;
  loadingPromise = null;
  if (prev) {
    try {
      await prev.dispose?.();
    } catch {
      // Ignore disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError("Stage 2 load cancelled before start");
  if (pipe) {
    if (emitReady) post(readyPayload());
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelError("Stage 2 load cancelled while awaiting");
    if (emitReady) post(readyPayload());
    return existing;
  }
  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Stage 2 load cancelled before pipeline init");
    }
    const loaded = await pipeline("feature-extraction", "Xenova/paraphrase-multilingual-MiniLM-L12-v2", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loaded?.dispose?.();
      } catch {
        // Ignore.
      }
      throw makeCancelError("Stage 2 load cancelled by dispose or newer load");
    }
    pipe = loaded;
    return loaded;
  })();
  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) post(readyPayload());
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function embedBatch(data, reqDisposeEpoch = disposeEpoch) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("Embed cancelled before start");
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }
  const texts = (Array.isArray(data.texts) ? data.texts : []).map((t) => String(t ?? ""));
  if (!texts.length) throw new Error("Stage 2 needs at least one entity mention to embed.");

  const vectors = [];
  let nanCount = 0;
  let dim = STAGE2_DIM;
  const t0 = performance.now();
  for (let i = 0; i < texts.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Embed cancelled mid-batch by dispose or reload");
    }
    const out = await pipe(texts[i], { pooling: "mean", normalize: true });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Embed result discarded after dispose or reload");
    }
    const arr = Array.from(out.data ?? [], Number);
    dim = arr.length || dim;
    for (let k = 0; k < arr.length; k++) {
      if (!Number.isFinite(arr[k])) {
        nanCount += 1;
        arr[k] = 0;
      }
    }
    vectors.push(arr);
    post({ type: "batchProgress", id: data.id, done: i + 1, total: texts.length });
  }
  post({
    type: "result",
    id: data.id,
    vectors,
    dim,
    nanCount,
    ms: Math.round(performance.now() - t0),
    device: "wasm",
    dtype: STAGE2_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  try {
    if (data.type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(() => disposeLoaded());
      return;
    }
    if (data.type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (data.type === "embedBatch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => embedBatch(data, reqDisposeEpoch));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id, message: String(err?.message ?? err) });
  }
});
