// sentence-transformers/msmarco-distilbert-base-v4 Web Worker — off-main-thread 768-d
// asymmetric MS MARCO passage retrieval embeddings via shared ../../lib/webai.js
// (Transformers.js 3.7.5, CPU WASM q8, 67.66 MB decimal first-visit).
//
// Upstream / ONNX: sentence-transformers/msmarco-distilbert-base-v4 -> Xenova/msmarco-distilbert-base-v4
// License:         Apache-2.0 (~66.4M params, 6-layer / 12-head DistilBertModel, 768 hidden, 3,072 FFN)
// Artifact:        onnx/model_quantized.onnx (66,946,080 B = 66.95 MB) + 712,637 B tok/cfg = 67.66 MB
// Pooling:         1_Pooling/config.json -> pooling_mode_mean_tokens: true -> pooling: "mean", normalize: true
// Sequence limit:  config.json max_position_embeddings = 512 (DistilBertTokenizer, uncased WordPiece)

import { loadPipeline } from "../../lib/webai.js";
import {
  CLS_TOKEN_ID,
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_POSITION_EMBEDDINGS,
  MODEL_TYPE,
  NORMALIZE,
  POOLING,
  SEP_TOKEN_ID,
  TOKENIZER_CLASS,
  UNK_TOKEN_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./msmarco-core.mjs";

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
    throw makeCancelError("Load cancelled before start by dispose");
  }

  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        pooling: POOLING,
        normalize: NORMALIZE,
        dim: EMBEDDING_DIM,
        maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
        modelType: MODEL_TYPE,
        tokenizerClass: TOKENIZER_CLASS,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        pooling: POOLING,
        normalize: NORMALIZE,
        dim: EMBEDDING_DIM,
        maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
        modelType: MODEL_TYPE,
        tokenizerClass: TOKENIZER_CLASS,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    // Literal quoted model ID at loadPipeline call site (statically extractable stage contract).
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Xenova/msmarco-distilbert-base-v4",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    if (loaded.pipe?.tokenizer) {
      loaded.pipe.tokenizer.model_max_length = MAX_POSITION_EMBEDDINGS;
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
        normalize: NORMALIZE,
        dim: EMBEDDING_DIM,
        maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
        modelType: MODEL_TYPE,
        tokenizerClass: TOKENIZER_CLASS,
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
 * Inspect real uncased WordPiece token counts ([CLS]=101, [SEP]=102, [UNK]=100) without truncation
 * so every route reports exact DistilBertTokenizer counts and 512-token boundary clipping.
 */
function inspectTokens(texts, seqLimit = MAX_POSITION_EMBEDDINGS) {
  const tokenizer = pipe?.tokenizer;
  const tokenCounts = [];
  const truncatedAtLimit = [];
  const truncatedAt512 = [];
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
      truncatedAt512.push(ids.length > MAX_POSITION_EMBEDDINGS);
      clsIds.push(ids.length > 0 ? ids[0] : CLS_TOKEN_ID);
      sepIds.push(ids.length > 1 ? ids[ids.length - 1] : SEP_TOKEN_ID);
      let unks = 0;
      for (const id of ids) {
        if (id === UNK_TOKEN_ID) unks += 1;
      }
      unkCounts.push(unks);
      const previewIds = ids.slice(0, 18);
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
      clsIds.push(CLS_TOKEN_ID);
      sepIds.push(SEP_TOKEN_ID);
      unkCounts.push(0);
      samplePieces.push([]);
    }
  }

  return { tokenCounts, truncatedAtLimit, truncatedAt512, clsIds, sepIds, unkCounts, samplePieces };
}

/**
 * Run Xenova/msmarco-distilbert-base-v4 feature-extraction with Mean (official) or CLS pooling
 * and configurable L2 normalization + sequence window (up to 512 WordPiece tokens).
 */
async function embed({
  id,
  texts = [],
  pooling = POOLING,
  normalize = NORMALIZE,
  seqLimit = MAX_POSITION_EMBEDDINGS,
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

  const effectivePooling = pooling === "cls" ? "cls" : "mean";
  const effectiveNorm = normalize !== false;
  const parsedLimit = Number(seqLimit);
  const safeSeqLimit = Number.isFinite(parsedLimit) && parsedLimit >= 16
    ? Math.min(MAX_POSITION_EMBEDDINGS, Math.floor(parsedLimit))
    : MAX_POSITION_EMBEDDINGS;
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
      normalize: effectiveNorm,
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
    normalize: effectiveNorm,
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

  const ms = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "result",
    id,
    texts: list,
    embeddings,
    postNorms,
    tokenCounts: tokInfo.tokenCounts,
    truncatedAtLimit: tokInfo.truncatedAtLimit,
    truncatedAt512: tokInfo.truncatedAt512,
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
    normalize: effectiveNorm,
    seqLimit: safeSeqLimit,
    sizeMB: WASM_SIZE_MB,
  });
}

self.addEventListener("message", (e) => {
  const msg = e.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "load") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await ensureLoaded({ emitReady: true, reqDispose });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "embed") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await embed({
          id: msg.id,
          texts: msg.texts,
          pooling: msg.pooling,
          normalize: msg.normalize,
          seqLimit: msg.seqLimit,
          reqDispose,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeLoaded();
      post({ type: "disposed" });
    });
  }
});
