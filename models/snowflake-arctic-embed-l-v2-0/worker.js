// Snowflake/snowflake-arctic-embed-l-v2.0 Web Worker — off-main-thread 1024-d [CLS]-pooled
// multilingual embeddings via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 586.81 MB).
//
// Upstream / ONNX: Snowflake/snowflake-arctic-embed-l-v2.0 (Apache-2.0, XLMRobertaModel 24L, 16H, 1024-d)
// Artifact:        onnx/model_quantized.onnx (569,721,975 B) + tokenizer.json (17,083,074 B) + cfg = 586.81 MB
// Pooling:         1_Pooling/config.json -> pooling_mode_cls_token: true -> pooling: "cls", normalize: true
// Sequence limit:  8192 SentencePiece tokens (config.json max_position_embeddings = 8194, RoPE)

import { loadPipeline } from "../../lib/webai.js";
import {
  CLS_TOKEN_ID,
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_CONTEXT_TOKENS,
  MAX_POSITION_EMBEDDINGS,
  POOLING,
  SEP_TOKEN_ID,
  UNK_TOKEN_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./arctic-l-core.mjs";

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

function makeCancelError(message = "Operation cancelled by dispose or newer load") {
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
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

function readyPayload() {
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    pooling: POOLING,
    dim: EMBEDDING_DIM,
    maxContextTokens: MAX_CONTEXT_TOKENS,
    maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
  };
}

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single synchronous bump lives in message handler).
async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors on teardown.
    }
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Load cancelled before start by dispose");
  }

  if (pipe) {
    if (emitReady) post(readyPayload());
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    // Literal quoted model ID at loadPipeline call site (statically extractable stage contract).
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Snowflake/snowflake-arctic-embed-l-v2.0",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loaded.pipe?.model?.dispose?.();
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    if (loaded.pipe?.tokenizer) {
      loaded.pipe.tokenizer.model_max_length = MAX_CONTEXT_TOKENS;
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
    if (emitReady) post(readyPayload());
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

/**
 * Inspect real SentencePiece XLM-R token counts (<s>=0, </s>=2, <unk>=3) without truncation
 * so every route reports exact token lengths, 512-token vs 8192-token window comparisons, and pieces.
 */
function inspectTokens(texts, seqLimit = MAX_CONTEXT_TOKENS) {
  const tokenizer = pipe?.tokenizer;
  const tokenCounts = [];
  const truncatedAtLimit = [];
  const truncatedAt512 = [];
  const truncatedAt8192 = [];
  const clsIds = [];
  const sepIds = [];
  const unkCounts = [];
  const samplePieces = [];

  for (const raw of texts) {
    const str = String(raw ?? "");
    if (!tokenizer) {
      tokenCounts.push(0);
      truncatedAtLimit.push(false);
      truncatedAt512.push(false);
      truncatedAt8192.push(false);
      clsIds.push(CLS_TOKEN_ID);
      sepIds.push(SEP_TOKEN_ID);
      unkCounts.push(0);
      samplePieces.push([]);
      continue;
    }
    try {
      const encoded = tokenizer(str, { truncation: false, padding: false });
      const ids = Array.from(encoded?.input_ids?.data || [], Number);
      tokenCounts.push(ids.length);
      truncatedAtLimit.push(ids.length > seqLimit);
      truncatedAt512.push(ids.length > 512);
      truncatedAt8192.push(ids.length > MAX_CONTEXT_TOKENS);
      clsIds.push(ids.length > 0 ? ids[0] : CLS_TOKEN_ID);
      sepIds.push(ids.length > 1 ? ids[ids.length - 1] : SEP_TOKEN_ID);
      let unks = 0;
      for (const id of ids) {
        if (id === UNK_TOKEN_ID) unks += 1;
      }
      unkCounts.push(unks);
      const previewIds = ids.slice(0, 20);
      let pieces = [];
      try {
        if (typeof tokenizer.model?.convert_ids_to_tokens === "function") {
          pieces = tokenizer.model.convert_ids_to_tokens(previewIds);
        } else if (typeof tokenizer.convert_ids_to_tokens === "function") {
          pieces = tokenizer.convert_ids_to_tokens(previewIds);
        }
      } catch {
        pieces = previewIds.map((id) => `#${id}`);
      }
      samplePieces.push(pieces.map((p, idx) => ({ id: previewIds[idx], piece: String(p) })));
    } catch {
      tokenCounts.push(0);
      truncatedAtLimit.push(false);
      truncatedAt512.push(false);
      truncatedAt8192.push(false);
      clsIds.push(CLS_TOKEN_ID);
      sepIds.push(SEP_TOKEN_ID);
      unkCounts.push(0);
      samplePieces.push([]);
    }
  }

  return {
    tokenCounts,
    truncatedAtLimit,
    truncatedAt512,
    truncatedAt8192,
    clsIds,
    sepIds,
    unkCounts,
    samplePieces,
  };
}

/**
 * Run Snowflake/snowflake-arctic-embed-l-v2.0 feature-extraction with [CLS] (official
 * 1_Pooling/config.json) or Mean (ablation) pooling + L2 normalization over 1024-d hidden states.
 */
async function embed({
  id,
  texts = [],
  pooling = POOLING,
  seqLimit = MAX_CONTEXT_TOKENS,
  reqDispose = disposeEpoch,
}) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Embed cancelled before queue start by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }

  const effectivePooling = pooling === "mean" ? "mean" : "cls";
  const rawLimit = Math.floor(Number(seqLimit) || MAX_CONTEXT_TOKENS);
  const safeSeqLimit = Math.max(16, Math.min(MAX_CONTEXT_TOKENS, rawLimit));
  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];

  if (list.length === 0) {
    post({
      type: "result",
      id,
      texts: [],
      embeddings: [],
      postNorms: [],
      tokenCounts: [],
      truncatedAtLimit: [],
      truncatedAt512: [],
      truncatedAt8192: [],
      clsIds: [],
      sepIds: [],
      unkCounts: [],
      samplePieces: [],
      nanCount: 0,
      dim: EMBEDDING_DIM,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
      pooling: effectivePooling,
      seqLimit: safeSeqLimit,
      sizeMB: WASM_SIZE_MB,
    });
    return;
  }

  const t0 = performance.now();
  const tokInfo = inspectTokens(list, safeSeqLimit);

  if (pipe.tokenizer) {
    pipe.tokenizer.model_max_length = safeSeqLimit;
  }

  const out = await pipe(list, {
    pooling: effectivePooling,
    normalize: true,
  });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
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
    postNorms.push(l2Norm(vec));
    embeddings.push(vec);
  }

  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    texts: list,
    embeddings,
    postNorms,
    tokenCounts: tokInfo.tokenCounts,
    truncatedAtLimit: tokInfo.truncatedAtLimit,
    truncatedAt512: tokInfo.truncatedAt512,
    truncatedAt8192: tokInfo.truncatedAt8192,
    clsIds: tokInfo.clsIds,
    sepIds: tokInfo.sepIds,
    unkCounts: tokInfo.unkCounts,
    samplePieces: tokInfo.samplePieces,
    nanCount,
    dim,
    ms,
    device,
    dtype: WASM_DTYPE,
    pooling: effectivePooling,
    seqLimit: safeSeqLimit,
    sizeMB: WASM_SIZE_MB,
  });
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  const { type, id } = msg;

  if (type === "dispose") {
    // Single synchronous epoch bump cancels queued/in-flight ops before enqueueing disposal.
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(() => disposeLoaded()).catch(() => {});
    return;
  }

  // Capture epoch synchronously BEFORE enqueueing so dispose arriving while queued cancels cleanly.
  const reqDispose = disposeEpoch;
  if (type === "load") {
    enqueueOp(() => ensureLoaded({ emitReady: true, reqDispose })).catch((err) => {
      if (err?.cancelledByEpoch || err?.isDisposed) return;
      post({ type: "error", message: String(err?.message ?? err) });
    });
  } else if (type === "embed" || type === "run") {
    enqueueOp(() =>
      embed({
        id,
        texts: msg.texts,
        pooling: msg.pooling,
        seqLimit: msg.seqLimit,
        reqDispose,
      })
    ).catch((err) => {
      if (err?.cancelledByEpoch || err?.isDisposed) return;
      post({ type: "error", id, message: String(err?.message ?? err) });
    });
  }
});
