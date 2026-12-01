// Stage 2 Worker: BGE Small EN v1.5 dense semantic passage embeddings
// (BAAI/bge-small-en-v1.5 -> Xenova/bge-small-en-v1.5, q8, 34.7 MB CPU WASM, MIT).
//
// Uses the shared Transformers.js 3.7.5 pin from ../../lib/webai.js so Stage 2 shares
// Cache Storage weights directly with models/bge-sentence-similarity/ and runs reliably
// across root (/), /web-ai-showcase/, and Cloudflare static deployments with clean dispose.

import { loadPipeline } from "../../lib/webai.js";

let pipe = null;
let activeDevice = "wasm";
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
  } catch { /* ignore */ }
  try {
    await prev?.model?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({
  emitReady = true,
  loadId = null,
  reqDisposeEpoch = disposeEpoch,
} = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("bge-small-en-v1.5 load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && pipe && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }
  if (pipe) {
    const info = { device: activeDevice, dtype: "q8", dim: 384, sizeMB: 34.7 };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Xenova/bge-small-en-v1.5",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });
    if (isStale()) {
      try {
        await loaded.pipe?.dispose?.();
      } catch { /* ignore */ }
      try {
        await loaded.pipe?.model?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("bge-small-en-v1.5 load cancelled by dispose");
    }
    pipe = loaded.pipe;
    activeDevice = loaded.device || "wasm";
    return { device: activeDevice, dtype: "q8", dim: 384, sizeMB: 34.7 };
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
    }
  }
}

async function embedTexts({ id, texts }, reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("bge-small-en-v1.5 embed cancelled by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("bge-small-en-v1.5 embed cancelled by dispose");
  }

  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  if (list.length === 0) {
    throw new Error("embedTexts requires at least one text passage.");
  }

  const t0 = performance.now();
  // BGE v1.5 uses CLS pooling; normalize: false exposes pre-norm magnitudes before unit normalization.
  const out = await pipe(list, { pooling: "cls", normalize: false });
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("bge-small-en-v1.5 embed cancelled by dispose");
  }

  const dim = out.dims[out.dims.length - 1];
  const rawFlat = out.data;
  let nanCount = 0;
  const embeddings = [];
  const norms = [];

  for (let i = 0; i < list.length; i++) {
    const offset = i * dim;
    let sumSq = 0;
    const raw = new Array(dim);
    for (let d = 0; d < dim; d++) {
      const v = Number(rawFlat[offset + d]);
      if (!Number.isFinite(v)) {
        nanCount += 1;
        raw[d] = 0;
      } else {
        raw[d] = v;
        sumSq += v * v;
      }
    }
    const norm = Math.sqrt(sumSq);
    norms.push(Number(norm.toFixed(4)));
    const inv = norm > 0 ? 1 / norm : 0;
    embeddings.push(raw.map((v) => v * inv));
  }

  const ms = Math.round(performance.now() - t0);
  post({
    type: "embeddings",
    id,
    texts: list,
    embeddings,
    norms,
    dim,
    nanCount,
    ms,
    device: activeDevice,
    dtype: "q8",
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({
          emitReady: true,
          loadId: data.loadId ?? null,
          reqDisposeEpoch,
        }),
      );
    } else if (type === "embed") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => embedTexts(data, reqDisposeEpoch));
    } else if (type === "dispose") {
      // Single synchronous disposeEpoch + loadEpoch increment inside type === "dispose" ONLY.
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
      message: String(err?.message ?? err),
    });
  }
});
