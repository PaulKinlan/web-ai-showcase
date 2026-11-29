// nomic-ai/modernbert-embed-base Web Worker — off-main-thread 768-d long-context embeddings
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 150.34 MB).
//
// Upstream / ONNX: nomic-ai/modernbert-embed-base (Apache-2.0, 149M params, ModernBERT-base backbone)
// File loaded:     onnx/model_quantized.onnx (150,336,419 B, q8)
// Contract:        mean pooling over token_embeddings + L2 normalisation -> [1, 768] unit vectors,
//                  identical to pipe(texts, { pooling: "mean", normalize: true }) (verified by the
//                  "parity" message), but with an explicit tokenizer max_length so pages can compare
//                  a full long-context embedding against a BERT-style 512-token clipped one.
//
// Lifecycle: strictly FIFO opQueue; synchronous reqDisposeEpoch capture BEFORE enqueueOp; myLoadEpoch
// captured AFTER ensureLoaded(); cancelledByEpoch errors are swallowed (never surfaced as UI errors);
// Release calls pipe.dispose?.() while Cache Storage keeps the weights.

import { loadPipeline } from "../../lib/webai.js";
import {
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_CONTEXT_TOKENS,
  meanPoolHidden,
  POOLING,
  WASM_DTYPE,
  WASM_MEASURED_CEILING,
  WASM_SIZE_MB,
} from "./modernbert-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, embed, parity, dispose).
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

function readyPayload() {
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    pooling: POOLING,
    dim: EMBEDDING_DIM,
    maxContextTokens: MAX_CONTEXT_TOKENS,
    browserCeiling: WASM_MEASURED_CEILING,
  };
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
    if (reqDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady && pipe) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "nomic-ai/modernbert-embed-base",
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
      post(readyPayload());
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

function clampMaxTokens(raw) {
  const n = Math.floor(Number(raw) || WASM_MEASURED_CEILING);
  return Math.max(16, Math.min(WASM_MEASURED_CEILING, n));
}

/** Embed ONE text: exact full token count, clipped forward pass at maxTokens, masked mean pool. */
async function embedOne(text, maxTokens) {
  const tokenizer = pipe.tokenizer;
  const full = tokenizer(text, { truncation: false, padding: false });
  const tokenCount = full?.input_ids?.dims?.at(-1) ?? full?.input_ids?.data?.length ?? 0;
  const enc = tokenizer([text], { padding: true, truncation: true, max_length: maxTokens });
  const usedTokens = enc.input_ids.dims.at(-1);
  const t0 = performance.now();
  const out = await pipe.model(enc);
  const hidden = out.token_embeddings ?? out.last_hidden_state;
  if (!hidden) throw new Error("ModernBERT output had no token_embeddings tensor");
  const { vector, norm } = meanPoolHidden(hidden.data, hidden.dims, enc.attention_mask.data);
  const ms = performance.now() - t0;
  return { vector, preNorm: norm, tokenCount, usedTokens, truncated: tokenCount > usedTokens, ms };
}

/**
 * Embed a list of texts one at a time (long documents never pad each other) and stream progress.
 * Captures synchronous reqDisposeEpoch before enqueueOp and myLoadEpoch after ensureLoaded().
 */
async function embed({ id, texts = [], maxTokens, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("Embed cancelled before load by dispose");
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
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
    nanCount += countNonFinite(vec);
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

/** Parity check: the stock pipeline call vs our manual masked mean pool on the same text. */
async function parity({ id, text, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Parity cancelled by dispose or reload");
  }
  const str = String(text ?? "");
  const stock = await pipe([str], { pooling: "mean", normalize: true });
  const manual = await embedOne(str, WASM_MEASURED_CEILING);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Parity discarded after dispose or reload");
  }
  let maxAbsDiff = 0;
  for (let k = 0; k < manual.vector.length; k++) {
    maxAbsDiff = Math.max(maxAbsDiff, Math.abs(manual.vector[k] - stock.data[k]));
  }
  post({ type: "result", id, parity: { maxAbsDiff, dims: stock.dims, tokens: manual.usedTokens } });
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  if (msg.type === "load") {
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
        await embed({ id: msg.id, texts: msg.texts, maxTokens: msg.maxTokens, reqDisposeEpoch });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "parity") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await parity({ id: msg.id, text: msg.text, reqDisposeEpoch });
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
