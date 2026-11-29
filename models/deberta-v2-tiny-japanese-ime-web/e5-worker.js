// Stage 2 Multilingual E5-Small Semantic Reranker Web Worker for
// /models/deberta-v2-tiny-japanese-ime-web/multi-model/.
//
// Upstream: intfloat/multilingual-e5-small (MIT, 100 languages, 384-d embeddings)
// ONNX:     Xenova/multilingual-e5-small (118 MB q8 WASM via shared ../../lib/webai.js 3.7.5)
// Prefix:   Mandatory E5 asymmetric prefixes: "query: " for reference intent, "passage: " for
//           completed Japanese candidate sentences; mean pooling + L2 normalization.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  cosineSimilarity,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
} from "./deberta-ja-core.mjs";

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

async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal errors on teardown.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Multilingual E5-Small load cancelled by dispose before start");
  }
  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: STAGE2_DTYPE,
        sizeMB: STAGE2_SIZE_MB,
        dim: STAGE2_DIM,
      });
    }
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced Multilingual E5-Small load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: STAGE2_DTYPE,
        sizeMB: STAGE2_SIZE_MB,
        dim: STAGE2_DIM,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Multilingual E5-Small load cancelled before pipeline init");
    }

    // Literal quoted model ID at pipeline call site.
    const loadedPipe = await pipeline(
      "feature-extraction",
      "Xenova/multilingual-e5-small",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Multilingual E5-Small load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Multilingual E5-Small load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: STAGE2_DTYPE,
        sizeMB: STAGE2_SIZE_MB,
        dim: STAGE2_DIM,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function scoreCandidates({ id, reference, candidates = [], reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("E5 scoring cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("E5 scoring cancelled by dispose or reload");
  }

  const refText = String(reference ?? "").trim();
  const list = Array.isArray(candidates) ? candidates.map((s) => String(s ?? "").trim()) : [];
  if (!refText || !list.length) {
    throw new Error("Provide a non-empty reference sentence and at least one candidate sentence.");
  }

  const t0 = performance.now();
  const prefixed = [`query: ${refText}`, ...list.map((c) => `passage: ${c}`)];
  const out = await pipe(prefixed, { pooling: "mean", normalize: true });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("E5 scoring result discarded after dispose or reload");
  }

  const dims = out?.dims || [prefixed.length, STAGE2_DIM];
  const dim = Number(dims[dims.length - 1]) || STAGE2_DIM;
  const data = out?.data || [];
  let nanCount = 0;

  const vectors = [];
  for (let i = 0; i < prefixed.length; i++) {
    const vec = new Float32Array(dim);
    const base = i * dim;
    for (let j = 0; j < dim; j++) {
      const v = Number(data[base + j]);
      if (!Number.isFinite(v)) nanCount += 1;
      vec[j] = v;
    }
    vectors.push(vec);
  }

  const refVec = vectors[0];
  const cosines = [];
  for (let i = 1; i < vectors.length; i++) {
    const c = cosineSimilarity(refVec, vectors[i]);
    if (!Number.isFinite(c)) nanCount += 1;
    cosines.push(c);
  }

  const ms = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "scored",
    id,
    cosines,
    dim,
    nanCount,
    ms,
    device,
    dtype: STAGE2_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  const reqDisposeEpoch = disposeEpoch;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "score") {
      await enqueueOp(() => scoreCandidates({ ...data, reqDisposeEpoch }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message || err),
    });
  }
});
