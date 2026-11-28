// IBM Granite Embedding Small English R2 Web Worker — off-main-thread 8,192-context
// ModernBERT CLS-pooled 384-d text embeddings via shared lib/webai.js (Transformers.js 3.7.5).
//
// Upstream: ibm-granite/granite-embedding-small-english-r2 (Apache-2.0, 47M params)
// ONNX:     onnx-community/granite-embedding-small-english-r2-ONNX (q8 WASM, 54.61 MB)
// Pooling:  CRITICAL — Granite Embedding R2 uses pooling: "cls" (NOT mean) + L2 normalize.

import { loadPipeline } from "../../lib/webai.js";
import {
  CLS_TOKEN_ID,
  EMBEDDING_DIM,
  l2Norm,
  MAX_CONTEXT_TOKENS,
  POOLING,
  SEP_TOKEN_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./granite-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, embed, dispose).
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
    } catch { /* ignore disposal errors on teardown */ }
  }
}

async function ensureLoaded({ emitReady = true } = {}) {
  // Fast synchronous reuse when already loaded.
  if (pipe) {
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

  // Coalesce concurrent load() requests cleanly.
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (emitReady && pipe) {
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
  const myDisposeEpoch = disposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "onnx-community/granite-embedding-small-english-r2-ONNX",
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
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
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
 * Inspect exact ModernBERT token lengths and optionally slice each text cleanly to `maxTokens`
 * using the loaded tokenizer so basics/ can prove full 8,192-ctx vs 256/512-ctx truncation.
 */
function prepareTextsWithTokenizer(texts, maxTokens = null) {
  const tokenizer = pipe?.tokenizer;
  const limit = Number.isFinite(maxTokens) && maxTokens > 4
    ? Math.min(MAX_CONTEXT_TOKENS, Math.floor(maxTokens))
    : MAX_CONTEXT_TOKENS;

  const preparedTexts = [];
  const tokenCounts = [];
  const usedTokenCounts = [];
  const truncatedFlags = [];
  const truncatedPreviews = [];
  const clsIds = [];
  const sepIds = [];

  for (const raw of texts) {
    const str = String(raw ?? "");
    if (!tokenizer) {
      preparedTexts.push(str);
      tokenCounts.push(0);
      usedTokenCounts.push(0);
      truncatedFlags.push(false);
      truncatedPreviews.push(str);
      clsIds.push(CLS_TOKEN_ID);
      sepIds.push(SEP_TOKEN_ID);
      continue;
    }

    const encoded = tokenizer(str, { truncation: false, padding: false });
    const fullIds = Array.from(encoded.input_ids?.data || [], Number);
    const fullCount = fullIds.length;
    tokenCounts.push(fullCount);
    clsIds.push(fullIds.length > 0 ? fullIds[0] : CLS_TOKEN_ID);
    sepIds.push(fullIds.length > 1 ? fullIds[fullIds.length - 1] : SEP_TOKEN_ID);

    if (fullCount > limit) {
      // Reserve 2 positions for [CLS] and [SEP] when re-encoding the truncated text.
      const keepContentIds = fullIds.slice(1, Math.max(2, limit - 1));
      const slicedText = typeof tokenizer.decode === "function"
        ? tokenizer.decode(keepContentIds, { skip_special_tokens: true }).trim()
        : str;
      preparedTexts.push(slicedText || str);
      usedTokenCounts.push(limit);
      truncatedFlags.push(true);
      truncatedPreviews.push(slicedText);
    } else {
      preparedTexts.push(str);
      usedTokenCounts.push(fullCount);
      truncatedFlags.push(false);
      truncatedPreviews.push(str);
    }
  }

  return {
    preparedTexts,
    tokenCounts,
    usedTokenCounts,
    truncatedFlags,
    truncatedPreviews,
    clsIds,
    sepIds,
    effectiveLimit: limit,
  };
}

/**
 * Run Granite Embedding Small English R2 with exact CLS pooling + L2 normalization.
 */
async function embed({ id, texts = [], maxTokens = null }) {
  const myDisposeEpoch = disposeEpoch;
  if (!pipe) {
    await ensureLoaded({ emitReady: false });
  }
  if (myDisposeEpoch !== disposeEpoch || !pipe) {
    throw makeCancelError("Embed cancelled by dispose");
  }

  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  if (list.length === 0) {
    post({
      type: "result",
      id,
      texts: [],
      embeddings: [],
      postNorms: [],
      tokenCounts: [],
      usedTokenCounts: [],
      truncatedFlags: [],
      truncatedPreviews: [],
      clsIds: [],
      sepIds: [],
      dim: EMBEDDING_DIM,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
      pooling: POOLING,
      maxTokens: maxTokens ?? MAX_CONTEXT_TOKENS,
    });
    return;
  }

  const t0 = performance.now();
  const prep = prepareTextsWithTokenizer(list, maxTokens);

  // Granite Embedding R2 MUST use pooling: "cls" (never mean) + L2 normalization.
  const out = await pipe(prep.preparedTexts, {
    pooling: "cls",
    normalize: true,
  });

  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Embed result discarded after dispose");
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

  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    texts: list,
    embeddings,
    postNorms,
    tokenCounts: prep.tokenCounts,
    usedTokenCounts: prep.usedTokenCounts,
    truncatedFlags: prep.truncatedFlags,
    truncatedPreviews: prep.truncatedPreviews,
    clsIds: prep.clsIds,
    sepIds: prep.sepIds,
    dim,
    ms,
    device,
    dtype: WASM_DTYPE,
    pooling: POOLING,
    maxTokens: prep.effectiveLimit,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "embed") {
      await enqueueOp(() => embed(data));
    } else if (type === "dispose") {
      // Immediately advance both epochs so any in-flight load/embed aborts cleanly before disposal.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    // Suppress error posts from intentional epoch cancellations (dispose or superseding load).
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id ?? null, message: String(err?.message || err) });
  }
});
