// cambridgeltl/SapBERT-from-PubMedBERT-fulltext Web Worker — off-main-thread 768-d [CLS]
// biomedical UMLS entity-linking embeddings via shared ../../lib/webai.js
// (@huggingface/transformers@3.7.5 — CPU WASM q8, 110.79 MB first visit).
//
// Upstream / ONNX: cambridgeltl/SapBERT-from-PubMedBERT-fulltext -> Xenova/SapBERT-from-PubMedBERT-fulltext
// License:         Apache-2.0 (~109.5M params, 12-layer / 12-head BertModel, 768 hidden, 3,072 FFN)
// Artifact:        onnx/model_quantized.onnx (110,083,279 B = 110.08 MB) + 707,232 B tok/cfg = 110.79 MB
// Pooling:         [CLS] token representation of last hidden layer (pooling: "cls", normalize: true)
// Tokenizer:       PubMedBERT uncased WordPiece (vocab_size=30,522, [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4)

import { loadPipeline } from "../../lib/webai.js";
import {
  CLS_TOKEN_ID,
  countNonFinite,
  EMBEDDING_DIM,
  ENTITY_MAX_SEQ,
  FULL_MAX_SEQ,
  l2Norm,
  MAX_POSITION_EMBEDDINGS,
  POOLING,
  SEP_TOKEN_ID,
  UNK_TOKEN_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./sapbert-core.mjs";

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
        dim: EMBEDDING_DIM,
        maxSeqLength: FULL_MAX_SEQ,
        maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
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
        dim: EMBEDDING_DIM,
        maxSeqLength: FULL_MAX_SEQ,
        maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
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
      model: "Xenova/SapBERT-from-PubMedBERT-fulltext",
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
      loaded.pipe.tokenizer.model_max_length = FULL_MAX_SEQ;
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
        maxSeqLength: FULL_MAX_SEQ,
        maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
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
 * Inspect real PubMedBERT fulltext uncased WordPiece token counts and subword pieces
 * ([PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4) before truncation.
 */
function inspectTokens(texts, seqLimit = FULL_MAX_SEQ) {
  const tokenizer = pipe?.tokenizer;
  const tokenCounts = [];
  const truncatedAtLimit = [];
  const truncatedAt25 = [];
  const clsIds = [];
  const sepIds = [];
  const unkCounts = [];
  const subwordCounts = [];
  const samplePieces = [];

  for (const raw of texts) {
    const str = String(raw ?? "");
    if (!tokenizer) {
      tokenCounts.push(0);
      truncatedAtLimit.push(false);
      truncatedAt25.push(false);
      clsIds.push(CLS_TOKEN_ID);
      sepIds.push(SEP_TOKEN_ID);
      unkCounts.push(0);
      subwordCounts.push(0);
      samplePieces.push([]);
      continue;
    }
    try {
      const encoded = tokenizer(str, { truncation: false, padding: false });
      const ids = Array.from(encoded?.input_ids?.data || [], Number);
      tokenCounts.push(ids.length);
      truncatedAtLimit.push(ids.length > seqLimit);
      truncatedAt25.push(ids.length > ENTITY_MAX_SEQ);
      clsIds.push(ids.length > 0 ? ids[0] : CLS_TOKEN_ID);
      sepIds.push(ids.length > 1 ? ids[ids.length - 1] : SEP_TOKEN_ID);
      let unks = 0;
      for (const id of ids) {
        if (id === UNK_TOKEN_ID) unks += 1;
      }
      unkCounts.push(unks);
      const previewIds = ids.slice(0, 24);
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
      const mapped = pieces.map((p, idx) => ({ id: previewIds[idx], piece: String(p) }));
      subwordCounts.push(mapped.filter((m) => m.piece.startsWith("##")).length);
      samplePieces.push(mapped);
    } catch {
      tokenCounts.push(0);
      truncatedAtLimit.push(false);
      truncatedAt25.push(false);
      clsIds.push(CLS_TOKEN_ID);
      sepIds.push(SEP_TOKEN_ID);
      unkCounts.push(0);
      subwordCounts.push(0);
      samplePieces.push([]);
    }
  }

  return {
    tokenCounts,
    truncatedAtLimit,
    truncatedAt25,
    clsIds,
    sepIds,
    unkCounts,
    subwordCounts,
    samplePieces,
  };
}

/**
 * Run Xenova/SapBERT-from-PubMedBERT-fulltext feature-extraction with [CLS] (official) or
 * Mean pooling + L2 normalization. Supports 25-tok (model card snippet) or 512-tok windows.
 */
async function embed({
  id,
  texts = [],
  pooling = POOLING,
  seqLimit = FULL_MAX_SEQ,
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
  const safeSeqLimit = seqLimit === ENTITY_MAX_SEQ ? ENTITY_MAX_SEQ : FULL_MAX_SEQ;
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
      truncatedAt25: [],
      clsIds: [],
      sepIds: [],
      unkCounts: [],
      subwordCounts: [],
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
    truncation: true,
    max_length: safeSeqLimit,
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
    truncatedAt25: tokInfo.truncatedAt25,
    clsIds: tokInfo.clsIds,
    sepIds: tokInfo.sepIds,
    unkCounts: tokInfo.unkCounts,
    subwordCounts: tokInfo.subwordCounts,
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
