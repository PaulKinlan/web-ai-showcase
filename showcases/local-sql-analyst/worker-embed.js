// Stage 1 Worker: Semantic Column & Schema Linker (Xenova/bge-small-en-v1.5, q8, ~34.73 MB WASM).
// Uses ../../lib/webai.js (Transformers.js 3.7.5) with pooling: "cls", normalize: true,
// strict FIFO opQueue, pre-enqueue reqDisposeEpoch, single synchronous disposeEpoch += 1; loadEpoch += 1;,
// pipe.dispose?.() + pipe.model?.dispose?.(), and err.cancelledByEpoch / err.isDisposed guards.

import { loadPipeline } from "../../lib/webai.js";

const MODEL_ID = "Xenova/bge-small-en-v1.5";
const DTYPE = "q8";

let pipe = null;
let device = "wasm";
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
  err.isDisposed = true;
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
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function disposeLoaded() {
  loadingPromise = null;
  const prev = pipe;
  pipe = null;
  try {
    await prev?.dispose?.();
  } catch {
    // Ignore dispose errors on torn-down pipeline.
  }
  try {
    await prev?.model?.dispose?.();
  } catch {
    // Ignore dispose errors on torn-down model sessions.
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Schema linker load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Schema linker load cancelled by dispose");
    }
    if (emitReady) post({ type: "ready", ...info });
    return info;
  }
  if (pipe) {
    const info = { device, dtype: DTYPE };
    if (emitReady) post({ type: "ready", ...info });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDispose = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDispose !== disposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: MODEL_ID,
      backend: "wasm",
      dtype: DTYPE,
      onProgress: postProgress,
    });
    if (isStale()) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore stale dispose error.
      }
      try {
        await loaded.pipe?.model?.dispose?.();
      } catch {
        // Ignore stale model dispose error.
      }
      throw makeCancelError("Schema linker load cancelled by dispose");
    }
    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return { device, dtype: DTYPE };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info });
    }
    return info;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function embed(id, texts, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Schema embedding cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) {
    throw makeCancelError("Schema embedding cancelled by dispose");
  }

  const items = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  if (!items.length) {
    post({ type: "result", id, embeddings: [], dim: 384, nanCount: 0, ms: 0, device });
    return;
  }

  const t0 = performance.now();
  const out = await pipe(items, { pooling: "cls", normalize: true });
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Schema embedding cancelled by dispose");
  }

  const dim = out.dims[out.dims.length - 1] || 384;
  const raw = out.data;
  let nanCount = 0;
  const embeddings = [];
  for (let i = 0; i < items.length; i++) {
    const vec = new Array(dim);
    for (let j = 0; j < dim; j++) {
      const val = Number(raw[i * dim + j]);
      if (!Number.isFinite(val)) {
        nanCount += 1;
        vec[j] = 0;
      } else {
        vec[j] = val;
      }
    }
    embeddings.push(vec);
  }

  const ms = Math.round(performance.now() - t0);
  post({ type: "result", id, embeddings, dim, nanCount, ms, device });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "embed") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => embed(data.id, data.texts, reqDisposeEpoch));
    } else if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: data.id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
