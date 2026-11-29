// cl-nagoya/ruri-v3-30m Web Worker — off-main-thread 256-d Japanese ModernBERT embeddings
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 43.78 MB total download).
//
// Upstream / Tokenizer: cl-nagoya/ruri-v3-30m (Apache-2.0, SentencePiece 102,400 vocab, 8,192 ctx)
// ONNX Weights Loaded:  onnx-community/ruri-v3-30m-ONNX (onnx/model_quantized.onnx, 37,048,575 B q8)
// Note: onnx-community/ruri-v3-30m-ONNX ships config.json + ONNX graphs without tokenizer.json,
//       so AutoTokenizer loads from cl-nagoya/ruri-v3-30m while AutoModel loads from
//       onnx-community/ruri-v3-30m-ONNX — sharing the exact same SentencePiece vocabulary.
// Contract:             last_hidden_state [1, T, 256] -> masked mean pooling -> L2 norm [256].
//
// Lifecycle: strictly FIFO opQueue; synchronous reqDisposeEpoch capture BEFORE enqueueOp; myLoadEpoch
// captured AFTER ensureLoaded(); single synchronous epoch bump inside
// type === "dispose" only; err.cancelledByEpoch / err.isDisposed suppressed; Release calls
// model.dispose?.() while Cache Storage keeps downloaded weights.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  classifyTokenScript,
  CONTEXT_CAP_OPTIONS,
  countNonFinite,
  DEFAULT_CONTEXT_CAP,
  EMBEDDING_DIM,
  l2Norm,
  MAX_CONTEXT_TOKENS,
  meanPoolHidden,
  MODEL_SIZE_MB,
  POOLING,
  VOCAB_SIZE,
  WASM_DTYPE,
} from "./ruri-core.mjs";

let model = null;
let tokenizer = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let activeBatchJobId = 0;
const cancelledBatchIds = new Set();

// Strictly FIFO serialization of all ONNX Runtime model operations.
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
    sizeMB: MODEL_SIZE_MB,
    pooling: POOLING,
    dim: EMBEDDING_DIM,
    maxContextTokens: MAX_CONTEXT_TOKENS,
    vocabSize: VOCAB_SIZE,
  };
}

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 600 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

async function disposeLoaded() {
  const prevModel = model;
  model = null;
  tokenizer = null;
  loadingPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore model disposal errors on teardown.
    }
    try {
      await prevModel.model?.dispose?.();
    } catch {
      // Ignore inner session disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Load cancelled before start by dispose");
  }
  if (model && tokenizer) {
    if (emitReady) post(readyPayload());
    return { model, tokenizer };
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !model || !tokenizer) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const mod = await importWithRetry(TRANSFORMERS_URL);
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Import cancelled by dispose or newer load");
    }
    mod.env.allowLocalModels = false;
    const { AutoTokenizer, AutoModel } = mod;

    const loadedTok = await AutoTokenizer.from_pretrained("cl-nagoya/ruri-v3-30m", {
      progress_callback: (p) => {
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
        postProgress(p);
      },
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Tokenizer load cancelled by dispose or newer load");
    }

    const loadedModel = await AutoModel.from_pretrained("onnx-community/ruri-v3-30m-ONNX", {
      device: "wasm",
      dtype: "q8",
      progress_callback: (p) => {
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
        postProgress(p);
      },
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch {
        // Ignore disposal errors on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    tokenizer = loadedTok;
    model = loadedModel;
    device = "wasm";
    return { model, tokenizer };
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post(readyPayload());
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function clampMaxTokens(raw) {
  const maxCeiling = CONTEXT_CAP_OPTIONS.at(-1) || 4096;
  const n = Math.floor(Number(raw) || DEFAULT_CONTEXT_CAP);
  return Math.max(16, Math.min(maxCeiling, n));
}

function extractTokens(text, maxTokens, maxPreview = 128) {
  const str = String(text ?? "");
  const full = tokenizer(str, { padding: false, truncation: false });
  const rawIds = full?.input_ids?.data ? Array.from(full.input_ids.data, Number) : [];
  const tokenCount = rawIds.length;
  let nanIds = 0;
  for (const id of rawIds) {
    if (!Number.isFinite(id)) nanIds += 1;
  }
  const previewIds = rawIds.slice(0, maxPreview);
  let pieces = [];
  try {
    if (typeof tokenizer.model?.convert_ids_to_tokens === "function") {
      pieces = tokenizer.model.convert_ids_to_tokens(previewIds);
    } else if (typeof tokenizer.convert_ids_to_tokens === "function") {
      pieces = tokenizer.convert_ids_to_tokens(previewIds);
    }
  } catch {
    pieces = [];
  }
  const tokens = previewIds.map((id, idx) => {
    let piece = pieces[idx];
    if (piece == null) {
      try {
        piece = tokenizer.decode([id], { skip_special_tokens: false });
      } catch {
        piece = `#${id}`;
      }
    }
    const pieceStr = String(piece);
    return { id, piece: pieceStr, script: classifyTokenScript(pieceStr) };
  });
  return {
    tokenCount,
    truncated: tokenCount > maxTokens,
    nanIds,
    tokens,
  };
}

/** Embed ONE text at a time (no padding drift across lengths), masked mean pool + L2 norm. */
async function embedOne(text, maxTokens) {
  const str = String(text ?? "");
  const full = tokenizer(str, { padding: false, truncation: false });
  const tokenCount = full?.input_ids?.dims?.at(-1) ?? full?.input_ids?.data?.length ?? 0;
  const enc = tokenizer(str, { padding: false, truncation: true, max_length: maxTokens });
  const usedTokens = enc.input_ids.dims.at(-1);
  const t0 = performance.now();
  const out = await model(enc);
  const hidden = out.last_hidden_state ?? out.token_embeddings;
  if (!hidden) throw new Error("Ruri v3 ModernBERT output had no last_hidden_state tensor");
  const { vector, norm, nanCount: rawNan } = meanPoolHidden(
    hidden.data,
    hidden.dims,
    enc.attention_mask?.data,
  );
  const ms = performance.now() - t0;
  return {
    vector,
    preNorm: norm,
    rawNanCount: rawNan,
    tokenCount,
    usedTokens,
    truncated: tokenCount > usedTokens,
    ms,
  };
}

async function handleEmbed({ id, texts = [], maxTokens, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("Embed cancelled before load");
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !tokenizer) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }

  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  const cap = clampMaxTokens(maxTokens);
  const t0 = performance.now();
  const embeddings = [];
  const postNorms = [];
  const preNorms = [];
  const tokenCounts = [];
  const usedTokens = [];
  const truncatedFlags = [];
  const itemMs = [];
  let nanCount = 0;

  for (let i = 0; i < list.length; i++) {
    const r = await embedOne(list[i], cap);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Embed result discarded after dispose or reload");
    }
    const vec = Array.from(r.vector);
    nanCount += (r.rawNanCount || 0) + countNonFinite(vec);
    embeddings.push(vec);
    postNorms.push(l2Norm(vec));
    preNorms.push(r.preNorm);
    tokenCounts.push(r.tokenCount);
    usedTokens.push(r.usedTokens);
    truncatedFlags.push(r.truncated);
    itemMs.push(Math.round(r.ms));
    post({ type: "embed-progress", id, done: i + 1, total: list.length, tokens: r.usedTokens });
  }

  post({
    type: "result",
    mode: "embed",
    id,
    texts: list,
    embeddings,
    postNorms,
    preNorms,
    tokenCounts,
    usedTokens,
    truncatedFlags,
    itemMs,
    maxTokens: cap,
    nanCount,
    dim: embeddings[0]?.length ?? EMBEDDING_DIM,
    ms: Math.round(performance.now() - t0),
    device,
    dtype: WASM_DTYPE,
    pooling: POOLING,
  });
}

async function handleBatchEmbed({ id, items = [], maxTokens, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("Batch embed cancelled before load");
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !tokenizer) {
    throw makeCancelError("Batch embed cancelled by dispose or reload");
  }

  const list = Array.isArray(items) ? items : [];
  const cap = clampMaxTokens(maxTokens);
  const t0 = performance.now();
  const results = [];
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < list.length; i++) {
    // Yield a macrotask between items so incoming cancel/dispose messages are processed promptly.
    await new Promise((r) => setTimeout(r, 0));
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch embed cancelled by dispose or reload");
    }
    if (cancelledBatchIds.has(id) || activeBatchJobId !== id) {
      cancelled = true;
      break;
    }

    const entry = list[i] || {};
    const text = String(entry.text ?? "");
    const r = await embedOne(text, cap);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch embed item discarded after dispose or reload");
    }
    if (cancelledBatchIds.has(id) || activeBatchJobId !== id) {
      cancelled = true;
      break;
    }

    const vec = Array.from(r.vector);
    const itemNan = (r.rawNanCount || 0) + countNonFinite(vec);
    nanCount += itemNan;
    const itemResult = {
      index: i,
      id: entry.id || `DOC-${i + 1}`,
      title: entry.title || `Document ${i + 1}`,
      category: entry.category || "",
      text,
      embedding: vec,
      postNorm: l2Norm(vec),
      preNorm: r.preNorm,
      tokenCount: r.tokenCount,
      usedTokens: r.usedTokens,
      truncated: r.truncated,
      ms: Math.round(r.ms),
      nanCount: itemNan,
    };
    results.push(itemResult);
    post({
      type: "batchProgress",
      id,
      done: results.length,
      total: list.length,
      entry: itemResult,
    });
  }

  cancelledBatchIds.delete(id);
  if (activeBatchJobId === id) activeBatchJobId = 0;

  post({
    type: "result",
    mode: "batchEmbed",
    id,
    results,
    completed: results.length,
    total: list.length,
    cancelled,
    nanCount,
    maxTokens: cap,
    ms: Math.round(performance.now() - t0),
    device,
    dtype: WASM_DTYPE,
  });
}

async function handleTokenize({ id, texts = [], maxTokens, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("Tokenize cancelled before load");
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !tokenizer) {
    throw makeCancelError("Tokenize cancelled by dispose or reload");
  }

  const cap = clampMaxTokens(maxTokens);
  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  const t0 = performance.now();
  const rows = list.map((text) => ({ text, ...extractTokens(text, cap, 128) }));
  const nanCount = rows.reduce((s, r) => s + r.nanIds, 0);

  post({
    type: "result",
    mode: "tokenize",
    id,
    rows,
    maxTokens: cap,
    nanCount,
    ms: Math.round(performance.now() - t0),
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  if (msg.type === "cancel") {
    if (msg.id != null) cancelledBatchIds.add(msg.id);
    if (msg.id == null || activeBatchJobId === msg.id) activeBatchJobId = 0;
  } else if (msg.type === "load") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await ensureLoaded({ emitReady: true, reqDisposeEpoch });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "embed") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await handleEmbed({
          id: msg.id,
          texts: msg.texts,
          maxTokens: msg.maxTokens,
          reqDisposeEpoch,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "batchEmbed") {
    const reqDisposeEpoch = disposeEpoch;
    activeBatchJobId = msg.id;
    enqueueOp(async () => {
      try {
        await handleBatchEmbed({
          id: msg.id,
          items: msg.items,
          maxTokens: msg.maxTokens,
          reqDisposeEpoch,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "tokenize") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await handleTokenize({
          id: msg.id,
          texts: msg.texts,
          maxTokens: msg.maxTokens,
          reqDisposeEpoch,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    activeBatchJobId = 0;
    enqueueOp(async () => {
      await disposeLoaded();
      post({ type: "disposed" });
    });
  }
});
