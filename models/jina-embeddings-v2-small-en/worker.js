// Jina Embeddings v2 Small EN Web Worker — off-main-thread ALiBi 512-d English text embeddings
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 32.77 MB).
//
// Upstream: jinaai/jina-embeddings-v2-small-en (Apache-2.0, 33M params, ALiBi + GEGLU)
// ONNX:     Xenova/jina-embeddings-v2-small-en (onnx/model_quantized.onnx, 32.77 MB)
// Pooling:  mean pooling + L2 normalize -> [1, 512], zero task prefixes.
// Safe cap: 4,096 tokens verified in Chrome WASM q8 (6,144/8,192 exceed WASM heap).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  CLS_TOKEN_ID,
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_CONTEXT_TOKENS,
  POOLING,
  SEP_TOKEN_ID,
  WASM_DTYPE,
  WASM_MEASURED_CEILING,
  WASM_SIZE_MB,
} from "./jina-core.mjs";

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
    } catch {
      // Ignore disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Jina load cancelled by dispose before start");
  }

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
        wasmCeiling: WASM_MEASURED_CEILING,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Jina load cancelled by dispose while awaiting in-flight load");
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
        wasmCeiling: WASM_MEASURED_CEILING,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Jina load cancelled before pipeline init");
    }

    // Literal quoted model ID at pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline("feature-extraction", "Xenova/jina-embeddings-v2-small-en", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Jina load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    return loadedPipe;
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
        wasmCeiling: WASM_MEASURED_CEILING,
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
 * Inspect exact WordPiece token counts using Jina's loaded tokenizer and slice any sequence
 * exceeding `maxTokens` (clamped at the measured 4,096-token browser WASM safe ceiling).
 */
function prepareTextsWithTokenizer(texts, maxTokens = null) {
  const tokenizer = pipe?.tokenizer;
  const requested = Number.isFinite(maxTokens) && maxTokens > 4
    ? Math.floor(maxTokens)
    : WASM_MEASURED_CEILING;
  const effectiveLimit = Math.min(WASM_MEASURED_CEILING, requested);

  const preparedTexts = [];
  const tokenCounts = [];
  const usedTokenCounts = [];
  const truncatedFlags = [];
  const clampedFlags = [];
  const truncatedPreviews = [];

  for (const raw of texts) {
    const str = String(raw ?? "");
    if (!tokenizer) {
      preparedTexts.push(str);
      tokenCounts.push(0);
      usedTokenCounts.push(0);
      truncatedFlags.push(false);
      clampedFlags.push(false);
      truncatedPreviews.push(str);
      continue;
    }

    const encoded = tokenizer(str, { truncation: false, padding: false });
    const fullIds = Array.from(encoded.input_ids?.data || [], Number);
    const fullCount = fullIds.length;
    tokenCounts.push(fullCount);

    if (fullCount > effectiveLimit) {
      const startTok = fullIds[0] === CLS_TOKEN_ID ? 1 : 0;
      const endTok = Math.max(startTok + 1, effectiveLimit - 1);
      const keepContentIds = fullIds.slice(startTok, endTok);
      const slicedText = typeof tokenizer.decode === "function"
        ? tokenizer.decode(keepContentIds, { skip_special_tokens: true }).trim()
        : str;
      preparedTexts.push(slicedText || str);
      usedTokenCounts.push(effectiveLimit);
      truncatedFlags.push(true);
      clampedFlags.push(fullCount > WASM_MEASURED_CEILING);
      truncatedPreviews.push(slicedText);
    } else {
      preparedTexts.push(str);
      usedTokenCounts.push(fullCount);
      truncatedFlags.push(false);
      clampedFlags.push(false);
      truncatedPreviews.push(str);
    }
  }

  return {
    preparedTexts,
    tokenCounts,
    usedTokenCounts,
    truncatedFlags,
    clampedFlags,
    truncatedPreviews,
    effectiveLimit,
    clsTokenId: tokenizer?.cls_token_id ?? CLS_TOKEN_ID,
    sepTokenId: tokenizer?.sep_token_id ?? SEP_TOKEN_ID,
  };
}

/**
 * Run Jina Embeddings v2 Small EN with mean pooling + L2 normalization -> [N, 512].
 */
async function embed({ id, texts = [], maxTokens = null, reqDispose = disposeEpoch }) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Embed cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }

  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  if (list.length === 0) {
    post({
      type: "result",
      id,
      texts: [],
      embeddings: [],
      postNorms: [],
      nanCount: 0,
      tokenCounts: [],
      usedTokenCounts: [],
      truncatedFlags: [],
      clampedFlags: [],
      truncatedPreviews: [],
      dim: EMBEDDING_DIM,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
      pooling: POOLING,
      maxTokens: WASM_MEASURED_CEILING,
    });
    return;
  }

  const t0 = performance.now();
  const prep = prepareTextsWithTokenizer(list, maxTokens);

  // Jina Embeddings v2 Small EN uses mean pooling + L2 normalization -> [N, 512].
  const out = await pipe(prep.preparedTexts, {
    pooling: "mean",
    normalize: true,
  });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Embed result discarded after dispose or reload");
  }

  const dim = out.dims[out.dims.length - 1] || EMBEDDING_DIM;
  const flat = out.data;
  const embeddings = [];
  const postNorms = [];
  let nanCount = 0;

  for (let i = 0; i < list.length; i++) {
    const vec = Array.from(flat.subarray(i * dim, (i + 1) * dim));
    nanCount += countNonFinite(vec);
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
    nanCount,
    tokenCounts: prep.tokenCounts,
    usedTokenCounts: prep.usedTokenCounts,
    truncatedFlags: prep.truncatedFlags,
    clampedFlags: prep.clampedFlags,
    truncatedPreviews: prep.truncatedPreviews,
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
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Single synchronous epoch advance before enqueueing disposal.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDispose }));
    } else if (type === "embed") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() =>
        embed({
          id,
          texts: data.texts,
          maxTokens: data.maxTokens ?? null,
          reqDispose,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: id ?? null, message: String(err?.message || err) });
  }
});
