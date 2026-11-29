// MS MARCO MiniLM-L-12-v2 Cross-Encoder Web Worker — off-main-thread text-ranking
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 34.20 MB).
//
// Upstream / ONNX: cross-encoder/ms-marco-MiniLM-L-12-v2 -> Xenova/ms-marco-MiniLM-L-12-v2 (Apache-2.0)
// File loaded:     onnx/model_quantized.onnx (34,201,341 bytes = 34.20 MB decimal)
// Architecture:    BertForSequenceClassification (12 layers, 12 heads, 384 hidden, num_labels=1, Identity)

import { loadPipeline } from "../../lib/webai.js";
import {
  countNonFinite,
  lexicalOverlap,
  MAX_CONTEXT_TOKENS,
  sigmoid,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./marco-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, run, audit, dispose).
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
      task: "text-classification",
      model: "Xenova/ms-marco-MiniLM-L-12-v2",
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
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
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

function idsToTokens(tok, ids) {
  if (!tok || !ids?.length) return [];
  if (typeof tok.model?.convert_ids_to_tokens === "function") {
    return tok.model.convert_ids_to_tokens(ids);
  }
  return ids.map((id) => tok.decode([id], { skip_special_tokens: false }));
}

function inspectPairBudget(tok, query, passage, maxLength, includeTokens = false) {
  const qEnc = tok(query, { truncation: false, padding: false });
  const qTotal = qEnc?.input_ids?.data?.length ?? 0;
  const fullEnc = tok(query, { text_pair: passage, truncation: false, padding: false });
  const untruncatedTokens = fullEnc?.input_ids?.data?.length ?? 0;
  const queryContentTokens = Math.max(0, qTotal - 2);
  const passageContentTokens = Math.max(0, untruncatedTokens - qTotal - 1);
  const keptTokens = Math.min(untruncatedTokens, maxLength);
  const droppedTokens = Math.max(0, untruncatedTokens - maxLength);

  let sampleTokens = null;
  if (includeTokens) {
    const truncEnc = tok(query, {
      text_pair: passage,
      truncation: true,
      max_length: maxLength,
      padding: false,
    });
    const keptIds = Array.from(truncEnc?.input_ids?.data ?? [], Number);
    sampleTokens = idsToTokens(tok, keptIds.slice(0, 28));
  }

  return {
    queryTokens: queryContentTokens,
    passageTokens: passageContentTokens,
    untruncatedTokens,
    keptTokens,
    droppedTokens,
    truncated: droppedTokens > 0,
    sampleTokens,
  };
}

/**
 * Score (query, passage) pairs via joint BertForSequenceClassification cross-attention.
 * Reads raw Identity relevance logits directly (before sigmoid) with real countNonFinite().
 */
async function rerank({
  id,
  query = "",
  passages = [],
  maxLength = MAX_CONTEXT_TOKENS,
  includeTokens = false,
  reqDispose = disposeEpoch,
}) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Rerank cancelled before start by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Rerank cancelled by dispose or reload");
  }

  const list = Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [];
  if (list.length === 0) {
    post({
      type: "result",
      id,
      query: String(query ?? ""),
      results: [],
      totalTokens: 0,
      nanCount: 0,
      ms: 0,
      perPairMs: 0,
      device,
      dtype: WASM_DTYPE,
      maxLength,
    });
    return;
  }

  const safeMaxLen = Math.max(
    16,
    Math.min(MAX_CONTEXT_TOKENS, Math.floor(Number(maxLength) || 512)),
  );
  const qStr = String(query ?? "");
  const tok = pipe.tokenizer;
  const model = pipe.model;

  const t0 = performance.now();
  const enc = tok(list.map(() => qStr), {
    text_pair: list,
    padding: true,
    truncation: true,
    max_length: safeMaxLen,
  });
  const idDims = enc.input_ids?.dims ?? [list.length, 0];
  const paddedBatchTokens = idDims.reduce((a, b) => a * b, 1);

  const out = await model(enc);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Rerank result discarded after dispose or reload");
  }

  const logitsT = out.logits;
  const nCols = logitsT.dims[logitsT.dims.length - 1] || 1;
  const flat = Array.from(logitsT.data, Number);
  const nanCount = countNonFinite(flat);

  const results = list.map((passage, i) => {
    const rawVal = flat[i * nCols];
    const logit = Number.isFinite(rawVal) ? rawVal : 0;
    const budget = inspectPairBudget(tok, qStr, passage, safeMaxLen, includeTokens);
    return {
      idx: i,
      passage,
      logit,
      prob: sigmoid(logit),
      lexical: lexicalOverlap(qStr, passage),
      ...budget,
    };
  });

  const ms = Math.round(performance.now() - t0);
  const perPairMs = list.length ? +(ms / list.length).toFixed(1) : 0;
  post({
    type: "result",
    id,
    query: qStr,
    results,
    totalTokens: paddedBatchTokens,
    nanCount,
    ms,
    perPairMs,
    device,
    dtype: WASM_DTYPE,
    maxLength: safeMaxLen,
  });
}

/**
 * Measure live cross-encoder logit shift across increasing WordPiece max_length budgets.
 */
async function budgetAudit({
  id,
  query = "",
  passage = "",
  budgets = [128, 256, 384, 512],
  reqDispose = disposeEpoch,
}) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Budget audit cancelled before start by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Budget audit cancelled by dispose or reload");
  }

  const qStr = String(query ?? "");
  const pStr = String(passage ?? "");
  const tok = pipe.tokenizer;
  const model = pipe.model;

  const t0 = performance.now();
  const fullEnc = tok(qStr, { text_pair: pStr, truncation: false, padding: false });
  const untruncatedTokens = fullEnc?.input_ids?.data?.length ?? 0;

  const rows = [];
  let totalNan = 0;
  for (const rawLimit of budgets) {
    const maxLen = Math.max(16, Math.min(MAX_CONTEXT_TOKENS, Math.floor(Number(rawLimit) || 512)));
    const enc = tok(qStr, {
      text_pair: pStr,
      padding: false,
      truncation: true,
      max_length: maxLen,
    });
    const tRun = performance.now();
    const out = await model(enc);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Budget audit discarded after dispose or reload");
    }
    const runMs = Math.round(performance.now() - tRun);
    const flat = Array.from(out.logits.data, Number);
    totalNan += countNonFinite(flat);
    const logit = Number.isFinite(flat[0]) ? flat[0] : 0;
    const keptIds = Array.from(enc.input_ids?.data ?? [], Number);
    const keptTokens = keptIds.length;
    const droppedTokens = Math.max(0, untruncatedTokens - keptTokens);
    const tailSlice = keptIds.slice(Math.max(0, keptIds.length - 8));
    rows.push({
      maxLength: maxLen,
      untruncatedTokens,
      keptTokens,
      droppedTokens,
      truncated: droppedTokens > 0,
      logit,
      prob: sigmoid(logit),
      ms: runMs,
      tailTokens: idsToTokens(tok, tailSlice),
    });
  }

  post({
    type: "budget_result",
    id,
    query: qStr,
    untruncatedTokens,
    rows,
    nanCount: totalNan,
    ms: Math.round(performance.now() - t0),
    device,
    dtype: WASM_DTYPE,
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
  } else if (msg.type === "run") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await rerank({
          id: msg.id,
          query: msg.query,
          passages: msg.passages,
          maxLength: msg.maxLength,
          includeTokens: Boolean(msg.includeTokens),
          reqDispose,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "budget_audit") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await budgetAudit({
          id: msg.id,
          query: msg.query,
          passage: msg.passage,
          budgets: msg.budgets,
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
