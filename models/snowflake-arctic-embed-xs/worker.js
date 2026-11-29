// Snowflake Arctic Embed XS Web Worker — off-main-thread 384-d CLS-pooled retrieval embeddings
// via shared ../../lib/webai.js (Transformers.js 3.7.5).
//
// Upstream / ONNX: Snowflake/snowflake-arctic-embed-xs (Apache-2.0, 22M params, 6-layer BertModel)
// Artifact:        onnx/model_quantized.onnx (q8 WASM, 22.97 MB)
// Pooling:         CRITICAL — Snowflake Arctic Embed uses pooling: "cls" + L2 normalize
//                  (pooling: "mean" is accepted solely for the live CLS vs Mean ablation demo).

import { loadPipeline } from "../../lib/webai.js";
import {
  CLS_TOKEN_ID,
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_CONTEXT_TOKENS,
  POOLING,
  SEP_TOKEN_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./arctic-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, embed, dispose).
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
    } catch { /* ignore teardown errors */ }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Load cancelled by dispose before start");
  }

  if (pipe) {
    const myLoadEpoch = loadEpoch;
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Load invalidated by newer epoch");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxContextTokens: MAX_CONTEXT_TOKENS,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxContextTokens: MAX_CONTEXT_TOKENS,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Snowflake/snowflake-arctic-embed-xs",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return pipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxContextTokens: MAX_CONTEXT_TOKENS,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

/**
 * Inspect exact WordPiece token lengths and special [CLS]/[SEP] IDs for each input text.
 */
function inspectTokens(texts) {
  const tokenizer = pipe?.tokenizer;
  const tokenCounts = [];
  const truncatedFlags = [];
  const clsIds = [];
  const sepIds = [];

  for (const raw of texts) {
    const str = String(raw ?? "");
    if (!tokenizer) {
      tokenCounts.push(0);
      truncatedFlags.push(false);
      clsIds.push(CLS_TOKEN_ID);
      sepIds.push(SEP_TOKEN_ID);
      continue;
    }
    const encoded = tokenizer(str, { truncation: false, padding: false });
    const ids = Array.from(encoded.input_ids?.data || [], Number);
    tokenCounts.push(ids.length);
    truncatedFlags.push(ids.length > MAX_CONTEXT_TOKENS);
    clsIds.push(ids.length > 0 ? ids[0] : CLS_TOKEN_ID);
    sepIds.push(ids.length > 1 ? ids[ids.length - 1] : SEP_TOKEN_ID);
  }
  return { tokenCounts, truncatedFlags, clsIds, sepIds };
}

/**
 * Run Snowflake Arctic Embed XS with CLS pooling (default) or Mean pooling (for live ablation)
 * plus L2 normalization, returning 384-d unit vectors and full tensor/token diagnostics.
 */
async function embed({ id, texts = [], pooling = POOLING, reqDisposeEpoch = disposeEpoch }) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Embed cancelled by dispose before queue start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }

  const activePooling = pooling === "mean" ? "mean" : "cls";
  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  if (list.length === 0) {
    post({
      type: "result",
      id,
      texts: [],
      embeddings: [],
      postNorms: [],
      tokenCounts: [],
      truncatedFlags: [],
      clsIds: [],
      sepIds: [],
      nanCount: 0,
      dim: EMBEDDING_DIM,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
      pooling: activePooling,
      sizeMB: WASM_SIZE_MB,
    });
    return;
  }

  const t0 = performance.now();
  const tokInfo = inspectTokens(list);

  // Snowflake Arctic Embed XS official pooling is "cls" + L2 normalize.
  const out = await pipe(list, {
    pooling: activePooling,
    normalize: true,
  });

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Embed result discarded after dispose or reload");
  }

  const dim = out.dims[out.dims.length - 1] || EMBEDDING_DIM;
  const flat = out.data;
  const embeddings = [];
  const postNorms = [];
  for (let i = 0; i < list.length; i++) {
    const vec = Array.from(flat.subarray(i * dim, (i + 1) * dim));
    embeddings.push(vec);
    postNorms.push(l2Norm(vec));
  }
  const nanCount = countNonFinite(embeddings);
  const ms = Math.round(performance.now() - t0);

  post({
    type: "result",
    id,
    texts: list,
    embeddings,
    postNorms,
    tokenCounts: tokInfo.tokenCounts,
    truncatedFlags: tokInfo.truncatedFlags,
    clsIds: tokInfo.clsIds,
    sepIds: tokInfo.sepIds,
    nanCount,
    dim,
    ms,
    device,
    dtype: WASM_DTYPE,
    pooling: activePooling,
    sizeMB: WASM_SIZE_MB,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  // Capture disposeEpoch synchronously BEFORE enqueueOp so a later dispose immediately invalidates queued ops.
  const reqDisposeEpoch = disposeEpoch;
  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "embed") {
      await enqueueOp(() => embed({ ...data, reqDisposeEpoch }));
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
    post({ type: "error", id: data.id ?? null, message: String(err?.message || err) });
  }
});
