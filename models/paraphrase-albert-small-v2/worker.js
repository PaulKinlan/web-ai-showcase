// sentence-transformers/paraphrase-albert-small-v2 Web Worker — off-main-thread 768-d
// mean-pooled paraphrase embeddings via shared ../../lib/webai.js (Transformers.js 3.7.5,
// CPU WASM explicit int8, 13.65 MB decimal first visit / 11.38 MB ONNX graph).
//
// Upstream / ONNX: sentence-transformers/paraphrase-albert-small-v2 -> Xenova/paraphrase-albert-small-v2
// License:         Apache-2.0 (AlbertModel: 6 parameter-shared layers, 1 hidden group, 12 heads,
//                  128->768 factorized embedding, 30,000 SentencePiece Unigram vocab)
// Artifact:        onnx/model_int8.onnx (11,377,403 B) + tokenizer.json (2,272,525 B) + configs (1,515 B)
//                  = 13,651,443 B (13.65 MB decimal; avoids 39.73 MB model_quantized.onnx!)
// Pooling:         1_Pooling/config.json -> pooling_mode_mean_tokens: true -> pooling: "mean", normalize: true
// Sequence limit:  sentence_bert_config.json max_seq_length = 100 (ALBERT max_position_embeddings = 512)

import { loadPipeline } from "../../lib/webai.js";
import {
  CLS_TOKEN_ID,
  countNonFinite,
  DTYPE,
  EMBEDDING_DIM,
  l2Norm,
  MAX_POSITION_EMBEDDINGS,
  POOLING,
  SENTENCE_TRANSFORMER_MAX_SEQ,
  SEP_TOKEN_ID,
  SIZE_MB,
  UNK_TOKEN_ID,
} from "./albert-core.mjs";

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

export async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Load cancelled before start by dispose");
  }

  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxSeqLength: SENTENCE_TRANSFORMER_MAX_SEQ,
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
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxSeqLength: SENTENCE_TRANSFORMER_MAX_SEQ,
        maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    // Explicit dtype: "int8" fetches 11.38 MB onnx/model_int8.onnx instead of 39.73 MB model_quantized.onnx.
    // Literal quoted model ID at call site for static stage extraction.
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Xenova/paraphrase-albert-small-v2",
      backend: "wasm",
      dtype: "int8",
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
      loaded.pipe.tokenizer.model_max_length = SENTENCE_TRANSFORMER_MAX_SEQ;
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
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxSeqLength: SENTENCE_TRANSFORMER_MAX_SEQ,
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
 * Inspect real SentencePiece Unigram token counts and pieces ([CLS]=2, [SEP]=3, <unk>=1, <pad>=0)
 * without truncation so pages display true subword splits and 100-token SBERT vs 512-token ALBERT limits.
 */
function inspectTokens(texts, seqLimit = SENTENCE_TRANSFORMER_MAX_SEQ) {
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
      const previewIds = ids.slice(0, 48);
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
 * Run Xenova/paraphrase-albert-small-v2 feature-extraction with configurable pooling ("mean" official
 * or "cls"), optional L2 normalization (true official or false for raw-norm analysis), and sequence cap
 * (100 official sentence_bert_config.json or 512 ALBERT max_position_embeddings).
 */
export async function embed({
  id,
  texts = [],
  pooling = POOLING,
  normalize = true,
  seqLimit = SENTENCE_TRANSFORMER_MAX_SEQ,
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
  const effectiveNormalize = normalize !== false;
  const safeSeqLimit = seqLimit === MAX_POSITION_EMBEDDINGS
    ? MAX_POSITION_EMBEDDINGS
    : SENTENCE_TRANSFORMER_MAX_SEQ;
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
      dtype: DTYPE,
      pooling: effectivePooling,
      normalize: effectiveNormalize,
      seqLimit: safeSeqLimit,
      sizeMB: SIZE_MB,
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
    normalize: effectiveNormalize,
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
    dtype: DTYPE,
    pooling: effectivePooling,
    normalize: effectiveNormalize,
    seqLimit: safeSeqLimit,
    sizeMB: SIZE_MB,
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
  } else if (msg.type === "run" || msg.type === "embed") {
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
