// paraphrase-multilingual-mpnet-base-v2 Web Worker — off-main-thread 50+ language
// XLMRobertaModel mean-pooled 768-d sentence embeddings via shared ../../lib/webai.js
// (@huggingface/transformers@3.7.5 — CPU WASM q8, 295.7 MB total).
//
// Upstream: sentence-transformers/paraphrase-multilingual-mpnet-base-v2 (Apache-2.0)
// Artifact: Xenova/paraphrase-multilingual-mpnet-base-v2
//           onnx/model_quantized.onnx (278,647,663 B) + tokenizer.json (17,082,913 B) + configs (1,449 B)
// Contract: pipeline("feature-extraction", "Xenova/paraphrase-multilingual-mpnet-base-v2",
//                    { device: "wasm", dtype: "q8" })
//           with pooling: "mean", normalize: false (so "See inside" reports real pre-norm ||v||)
//           followed by L2 normalization in the worker + transferred Float64Array buffer.
//
// Lifecycle: strictly FIFO opQueue; synchronous reqDisposeEpoch capture BEFORE enqueueOp; myLoadEpoch
// captured AFTER ensureLoaded(); single synchronous disposeEpoch += 1 inside type === "dispose" only;
// cancelledByEpoch / isDisposed errors are suppressed; Release calls pipe.dispose?.().

import { loadPipeline } from "../../lib/webai.js";
import {
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_POSITION_EMBEDDINGS,
  MODEL_MAX_LENGTH,
  POOLING,
  SBERT_MAX_SEQ_LENGTH,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./mpnet-multi-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, embed, batch, parity, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

const cancelledBatchIds = new Set();

function makeCancelError(message = "Operation cancelled by dispose or newer load") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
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
    maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
    modelMaxLength: MODEL_MAX_LENGTH,
    sbertMaxSeqLength: SBERT_MAX_SEQ_LENGTH,
    vocabSize: VOCAB_SIZE,
  };
}

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single bump lives in message handler).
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

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Load cancelled before start by dispose");
  }
  if (pipe) {
    if (emitReady) post(readyPayload());
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Xenova/paraphrase-multilingual-mpnet-base-v2",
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
    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return pipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post(readyPayload());
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

function inspectTokens(
  texts = [],
  maxLength = SBERT_MAX_SEQ_LENGTH,
  { includePieces = true } = {},
) {
  const tokenizer = pipe?.tokenizer;
  const limit = Number.isFinite(Number(maxLength)) && Number(maxLength) >= 8
    ? Math.min(MODEL_MAX_LENGTH, Math.floor(Number(maxLength)))
    : SBERT_MAX_SEQ_LENGTH;

  return texts.map((raw) => {
    const str = String(raw ?? "");
    if (!tokenizer) {
      return {
        preparedText: str,
        tokenCount: 0,
        usedTokens: 0,
        truncated: false,
        unkCount: 0,
        pieces: [],
      };
    }
    try {
      const enc = tokenizer(str, { truncation: false, padding: false });
      const ids = Array.from(enc?.input_ids?.data ?? [], Number);
      const unkId = Number(tokenizer.unk_token_id ?? 3);
      const bosId = Number(tokenizer.bos_token_id ?? 0);
      const eosId = Number(tokenizer.eos_token_id ?? 2);
      const padId = Number(tokenizer.pad_token_id ?? 1);
      const vocab = tokenizer.model?.vocab || null;

      let unkCount = 0;
      const pieces = [];
      const maxPreview = 44;
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (id === unkId) unkCount += 1;
        if (includePieces && i < maxPreview) {
          const rawTok = Array.isArray(vocab) ? vocab[id] : vocab?.[id];
          const decoded = typeof rawTok === "string" ? rawTok : tokenizer.decode([id], {
            skip_special_tokens: false,
            clean_up_tokenization_spaces: false,
          });
          pieces.push({
            index: i,
            id,
            token: decoded || `[#${id}]`,
            isSpecial: id === bosId || id === eosId || id === padId,
            isUnknown: id === unkId,
          });
        }
      }

      let preparedText = str;
      const truncated = ids.length > limit;
      if (truncated && typeof tokenizer.decode === "function") {
        // Reserve 2 positions for <s> and </s> so pipeline() encodes at most `limit` tokens.
        const keepIds = ids.slice(1, Math.max(2, limit - 1));
        preparedText = tokenizer.decode(keepIds, { skip_special_tokens: true }).trim() || str;
      }

      return {
        preparedText,
        tokenCount: ids.length,
        usedTokens: Math.min(ids.length, limit),
        truncated,
        unkCount,
        pieces,
      };
    } catch {
      return {
        preparedText: str,
        tokenCount: 0,
        usedTokens: 0,
        truncated: false,
        unkCount: 0,
        pieces: [],
      };
    }
  });
}

function normalizeEmbeddingsTensor(out, n) {
  const dims = out?.dims || [n, EMBEDDING_DIM];
  const dim = dims[dims.length - 1] || EMBEDDING_DIM;
  const src = out?.data || [];
  const flat = new Float64Array(n * dim);
  const norms = new Array(n);
  let nanCount = 0;

  for (let i = 0; i < n; i++) {
    const base = i * dim;
    const slice = new Float64Array(dim);
    for (let j = 0; j < dim; j++) {
      const val = Number(src[base + j]);
      if (!Number.isFinite(val)) {
        nanCount += 1;
        slice[j] = 0;
      } else {
        slice[j] = val;
      }
    }
    const mag = l2Norm(slice);
    norms[i] = mag;
    const inv = mag > 0 ? 1 / mag : 0;
    for (let j = 0; j < dim; j++) {
      flat[base + j] = slice[j] * inv;
    }
  }
  return { flat, norms, dim, nanCount };
}

export async function embed({
  id,
  texts = [],
  maxLength = SBERT_MAX_SEQ_LENGTH,
  includeTokens = true,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Embed cancelled before load by dispose");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }

  const list = Array.isArray(texts)
    ? texts.map((t) => String(t ?? "")).filter((t) => t.length > 0)
    : [];
  if (!list.length) throw new Error("Provide at least one non-empty text to embed.");

  const limit = Number.isFinite(Number(maxLength)) && Number(maxLength) >= 8
    ? Math.min(MODEL_MAX_LENGTH, Math.floor(Number(maxLength)))
    : SBERT_MAX_SEQ_LENGTH;

  const t0 = performance.now();
  const inspected = inspectTokens(list, limit, { includePieces: includeTokens });
  const preparedTexts = inspected.map((m) => m.preparedText);
  const tokenMeta = includeTokens ? inspected.map(({ preparedText: _p, ...rest }) => rest) : [];
  const out = await pipe(preparedTexts, {
    pooling: "mean",
    normalize: false,
  });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Embed result discarded after dispose or reload");
  }

  const { flat, norms, dim, nanCount } = normalizeEmbeddingsTensor(out, list.length);
  const ms = Math.round(performance.now() - t0);

  post(
    {
      type: "result",
      id,
      flat,
      norms,
      dim,
      n: list.length,
      maxLength: limit,
      tokenMeta,
      nanCount,
      ms,
      device,
      dtype: WASM_DTYPE,
      pooling: POOLING,
    },
    [flat.buffer],
  );
}

async function runBatch({
  id,
  items = [],
  maxLength = SBERT_MAX_SEQ_LENGTH,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch cancelled before load by dispose");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Batch cancelled by dispose or reload");
  }

  const rows = Array.isArray(items) ? items : [];
  if (!rows.length) throw new Error("No items in batch to embed.");

  const limit = Number.isFinite(Number(maxLength)) && Number(maxLength) >= 8
    ? Math.min(MODEL_MAX_LENGTH, Math.floor(Number(maxLength)))
    : SBERT_MAX_SEQ_LENGTH;

  const t0 = performance.now();
  const dim = EMBEDDING_DIM;
  const completedRows = [];
  const flatVecs = [];
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < rows.length; i++) {
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Batch cancelled mid-run by dispose or reload");
    }

    const row = rows[i];
    const text = String(row?.text ?? "");
    const tItem = performance.now();
    const tok = inspectTokens([text], limit, { includePieces: false })[0];
    const out = await pipe([tok.preparedText], {
      pooling: "mean",
      normalize: false,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch result discarded after dispose or reload");
    }

    const normRes = normalizeEmbeddingsTensor(out, 1);
    nanCount += normRes.nanCount;
    const itemMs = Math.round(performance.now() - tItem);
    flatVecs.push(normRes.flat);
    completedRows.push({
      id: String(row?.id ?? `Item ${i + 1}`),
      text,
      preNorm: normRes.norms[0] ?? 0,
      tokenCount: tok.tokenCount,
      usedTokens: tok.usedTokens,
      truncated: tok.truncated,
      unkCount: tok.unkCount,
      ms: itemMs,
    });

    post({
      type: "batch-progress",
      id,
      done: i + 1,
      total: rows.length,
      label: String(row?.id ?? `Item ${i + 1}`),
      ms: itemMs,
    });
  }

  cancelledBatchIds.delete(id);
  const doneN = completedRows.length;
  const flat = new Float64Array(doneN * dim);
  for (let i = 0; i < doneN; i++) {
    flat.set(flatVecs[i], i * dim);
  }
  const ms = Math.round(performance.now() - t0);

  post(
    {
      type: "result",
      mode: "batch",
      id,
      items: completedRows,
      flat,
      dim,
      n: doneN,
      cancelled,
      nanCount,
      ms,
      device,
      dtype: WASM_DTYPE,
      maxLength: limit,
    },
    [flat.buffer],
  );
}

async function runParity({
  id,
  texts = [],
  maxLength = SBERT_MAX_SEQ_LENGTH,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Parity cancelled before load by dispose");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Parity cancelled by dispose or reload");
  }

  const list = Array.isArray(texts) && texts.length
    ? texts.map((t) => String(t ?? "")).filter(Boolean).slice(0, 4)
    : ["I forgot my login password.", "¿Cómo restablezco mi contraseña?"];
  const limit = Number.isFinite(Number(maxLength)) && Number(maxLength) >= 8
    ? Math.min(MODEL_MAX_LENGTH, Math.floor(Number(maxLength)))
    : SBERT_MAX_SEQ_LENGTH;

  const prepared = inspectTokens(list, limit, { includePieces: false }).map((m) => m.preparedText);
  const t0 = performance.now();
  const stockOut = await pipe(prepared, {
    pooling: "mean",
    normalize: true,
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Parity discarded after stock pipe");
  }
  const manualOut = await pipe(prepared, {
    pooling: "mean",
    normalize: false,
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Parity discarded after manual pipe");
  }

  const manualNorm = normalizeEmbeddingsTensor(manualOut, list.length);
  const stockData = stockOut?.data || [];
  let maxAbsDiff = 0;
  for (let i = 0; i < manualNorm.flat.length; i++) {
    const d = Math.abs(manualNorm.flat[i] - Number(stockData[i] ?? 0));
    if (d > maxAbsDiff) maxAbsDiff = d;
  }
  const nanCount = countNonFinite(stockData) + manualNorm.nanCount;

  post({
    type: "result",
    id,
    parity: {
      maxAbsDiff,
      checkedCount: list.length,
      dim: manualNorm.dim,
      nanCount,
      ms: Math.round(performance.now() - t0),
    },
  });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  const { type, id } = msg;
  try {
    if (type === "cancel") {
      if (id != null) cancelledBatchIds.add(id);
      return;
    }

    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "embed") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        embed({
          id,
          texts: msg.texts,
          maxLength: msg.maxLength,
          includeTokens: msg.includeTokens !== false,
          reqDisposeEpoch,
        })
      );
    } else if (type === "batch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runBatch({
          id,
          items: msg.items,
          maxLength: msg.maxLength,
          reqDisposeEpoch,
        })
      );
    } else if (type === "parity") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runParity({
          id,
          texts: msg.texts,
          maxLength: msg.maxLength,
          reqDisposeEpoch,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
