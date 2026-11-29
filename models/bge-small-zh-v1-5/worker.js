// BAAI/bge-small-zh-v1.5 Web Worker — off-main-thread 512-d CLS-pooled Chinese embeddings
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 24.45 MB total).
//
// Upstream / ONNX: BAAI/bge-small-zh-v1.5 -> Xenova/bge-small-zh-v1.5 (MIT, ~24M params, 4-layer BertModel)
// Artifact:        onnx/model_quantized.onnx (24,010,842 bytes = 24.01 MB) + 0.44 MB tokenizer/config = 24.45 MB
// Pooling:         1_Pooling/config.json -> pooling_mode_cls_token: true -> pooling: "cls", normalize: true
//                  -> [N, 512] L2-normalized float32 embeddings (512 max tokens, 21,128 WordPiece vocab).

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
} from "./bge-zh-core.mjs";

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
      // Ignore teardown errors on disposal.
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
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    // Literal quoted model ID at loadPipeline call site (statically extractable stage contract).
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Xenova/bge-small-zh-v1.5",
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
 * Inspect real Chinese BERT WordPiece token counts, [CLS]/[SEP] IDs, and [UNK] (100) hits
 * without truncation so every route surfaces real 512-token boundaries and do_lower_case: false effects.
 */
function inspectTokens(texts) {
  const tokenizer = pipe?.tokenizer;
  const tokenCounts = [];
  const truncatedFlags = [];
  const clsIds = [];
  const sepIds = [];
  const unkCounts = [];
  const samplePieces = [];

  for (const raw of texts) {
    const str = String(raw ?? "");
    if (!tokenizer) {
      tokenCounts.push(0);
      truncatedFlags.push(false);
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
      truncatedFlags.push(ids.length > MAX_CONTEXT_TOKENS);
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
      truncatedFlags.push(false);
      clsIds.push(CLS_TOKEN_ID);
      sepIds.push(SEP_TOKEN_ID);
      unkCounts.push(0);
      samplePieces.push([]);
    }
  }

  return { tokenCounts, truncatedFlags, clsIds, sepIds, unkCounts, samplePieces };
}

/**
 * Run Xenova/bge-small-zh-v1.5 feature-extraction with CLS (default) or Mean pooling + L2 normalization.
 * Returns [N, 512] unit vectors, token diagnostics, real countNonFinite(), and elapsed ms.
 */
async function embed({ id, texts = [], pooling = POOLING, reqDispose = disposeEpoch }) {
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

  // BAAI/bge-small-zh-v1.5 official pooling is "cls" + L2 normalize ("mean" supported for Basics ablation).
  const out = await pipe(list, {
    pooling: effectivePooling,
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
