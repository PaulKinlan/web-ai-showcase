// intfloat/multilingual-e5-large Web Worker — off-main-thread 1024-d mean-pooled embeddings
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 578.85 MB total).
//
// Upstream / ONNX: intfloat/multilingual-e5-large -> Xenova/multilingual-e5-large (MIT, XLMRobertaModel,
//                  24 layers, 16 heads, hidden_size=1024, 514 max_position_embeddings [512 usable],
//                  250,002 SentencePiece Unigram vocab, E5 "query: " / "passage: " prefix protocol).
// Artifact:        onnx/model_quantized.onnx (561,768,762 B) + tokenizer.json (17,082,660 B) + configs (1,210 B) = 578.85 MB.

import { loadPipeline } from "../../lib/webai.js";
import {
  CLS_TOKEN_ID,
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_CONTEXT_TOKENS,
  POOLING,
  SEP_TOKEN_ID,
  UNK_TOKEN_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./e5-large-core.mjs";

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

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single synchronous bump lives in message handler).
async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model session teardown errors.
    }
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore pipeline teardown errors.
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
        maxContextTokens: MAX_CONTEXT_TOKENS,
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
        maxContextTokens: MAX_CONTEXT_TOKENS,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDispose = reqDispose;

  const task = (async () => {
    // Literal quoted model ID at loadPipeline call site (statically extractable stage contract).
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Xenova/multilingual-e5-large",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDispose !== disposeEpoch) {
      try {
        await loaded.pipe?.model?.dispose?.();
      } catch {
        // Ignore model disposal error on cancelled load.
      }
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore pipeline disposal error on cancelled load.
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
    if (myLoadEpoch !== loadEpoch || myDispose !== disposeEpoch || !pipe) {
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
 * Inspect real XLM-RoBERTa 250,002-vocab SentencePiece token counts, <s> (0) / </s> (2) IDs,
 * and <unk> (3) hits without truncation so every route surfaces 512-token truncation boundaries.
 */
function inspectTokens(texts) {
  const tokenizer = pipe?.tokenizer;
  const tokenCounts = [];
  const truncatedFlags = [];
  const clsIds = [];
  const sepIds = [];
  const unkCounts = [];
  const samplePieces = [];

  const clsId = Number(tokenizer?.cls_token_id ?? tokenizer?.bos_token_id ?? CLS_TOKEN_ID);
  const sepId = Number(tokenizer?.sep_token_id ?? tokenizer?.eos_token_id ?? SEP_TOKEN_ID);
  const unkId = Number(tokenizer?.unk_token_id ?? UNK_TOKEN_ID);

  for (const raw of texts) {
    const str = String(raw ?? "");
    if (!tokenizer) {
      tokenCounts.push(0);
      truncatedFlags.push(false);
      clsIds.push(clsId);
      sepIds.push(sepId);
      unkCounts.push(0);
      samplePieces.push([]);
      continue;
    }
    try {
      const encoded = tokenizer(str, { truncation: false, padding: false });
      const ids = Array.from(encoded?.input_ids?.data || [], Number);
      tokenCounts.push(ids.length);
      truncatedFlags.push(ids.length > MAX_CONTEXT_TOKENS);
      clsIds.push(ids.length > 0 ? ids[0] : clsId);
      sepIds.push(ids.length > 1 ? ids[ids.length - 1] : sepId);
      let unks = 0;
      for (const id of ids) {
        if (id === unkId) unks += 1;
      }
      unkCounts.push(unks);
      const previewIds = ids.slice(0, 24);
      let pieces = [];
      try {
        if (typeof tokenizer.model?.convert_ids_to_tokens === "function") {
          pieces = tokenizer.model.convert_ids_to_tokens(previewIds);
        } else if (typeof tokenizer.convert_ids_to_tokens === "function") {
          pieces = tokenizer.convert_ids_to_tokens(previewIds);
        } else {
          pieces = previewIds.map((tid) =>
            tokenizer.decode([tid], {
              skip_special_tokens: false,
              clean_up_tokenization_spaces: false,
            })
          );
        }
      } catch {
        pieces = previewIds.map((tid) => `#${tid}`);
      }
      samplePieces.push(
        pieces.map((p, idx) => ({
          id: previewIds[idx],
          piece: String(p),
          isSpecial: previewIds[idx] === clsId || previewIds[idx] === sepId,
          isUnknown: previewIds[idx] === unkId,
        })),
      );
    } catch {
      tokenCounts.push(0);
      truncatedFlags.push(false);
      clsIds.push(clsId);
      sepIds.push(sepId);
      unkCounts.push(0);
      samplePieces.push([]);
    }
  }

  return { tokenCounts, truncatedFlags, clsIds, sepIds, unkCounts, samplePieces };
}

/**
 * Run Xenova/multilingual-e5-large feature-extraction with Mean pooling (official) or CLS pooling
 * (for Basics ablation) + L2 normalization. Returns [N, 1024] unit vectors and token telemetry.
 */
async function embed({ id, texts = [], pooling = POOLING, reqDispose = disposeEpoch }) {
  const myDispose = reqDispose;
  if (myDispose !== disposeEpoch) {
    throw makeCancelError("Embed cancelled before queue start by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDispose });
  }
  const myLoadEpoch = loadEpoch;
  if (myDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }

  const effectivePooling = pooling === "cls" ? "cls" : "mean";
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
      unkCounts: [],
      samplePieces: [],
      nanCount: 0,
      dim: EMBEDDING_DIM,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
      pooling: effectivePooling,
      sizeMB: WASM_SIZE_MB,
    });
    return;
  }

  const t0 = performance.now();
  const tokInfo = inspectTokens(list);

  // intfloat/multilingual-e5-large official pooling is "mean" + L2 normalize ("cls" supported for Basics ablation).
  const out = await pipe(list, {
    pooling: effectivePooling,
    normalize: true,
  });

  if (myDispose !== disposeEpoch || myLoadEpoch !== loadEpoch) {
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
    truncatedFlags: tokInfo.truncatedFlags,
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
        if (err?.cancelledByEpoch || err?.isDisposed) return;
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
          reqDispose,
        });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.isDisposed) return;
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
