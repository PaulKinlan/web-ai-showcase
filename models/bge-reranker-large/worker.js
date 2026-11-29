// BAAI/bge-reranker-large Cross-Encoder Web Worker — off-main-thread multilingual text-ranking
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 580.04 MB total).
//
// Upstream:  BAAI/bge-reranker-large (MIT)
// Loaded:    Xenova/bge-reranker-large
// Artifacts: onnx/model_quantized.onnx (562,938,749 B) + tokenizer.json (17,098,079 B) + configs (1,326 B)
// Arch:      XLMRobertaForSequenceClassification (24 layers, 16 heads, 1024 hidden, 514 max_pos, 250,002 vocab)
// Contract:  Joint [<s> query </s></s> passage </s>] pair encoding -> single continuous relevance logit
//            (id2label: {"0": "LABEL_0"}), ranked by raw logit with sigmoid calibration in post-processing.
//
// Lifecycle: strictly FIFO opQueue; synchronous reqDisposeEpoch capture BEFORE enqueueOp; myLoadEpoch
// captured AFTER ensureLoaded(); single synchronous disposeEpoch += 1 inside type === "dispose" only;
// err.cancelledByEpoch / err.isDisposed suppressed; Release calls pipe.dispose?.() and model.dispose?.().

import { loadPipeline } from "../../lib/webai.js";
import {
  countNonFinite,
  DEFAULT_ID2LABEL,
  lexicalOverlap,
  MAX_CONTEXT_TOKENS,
  MAX_POSITION_EMBEDDINGS,
  resolveId2LabelNames,
  sigmoid,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./bge-reranker-large-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = DEFAULT_ID2LABEL;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, rerank, budget_audit, dispose).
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
  const classNames = resolveId2LabelNames(modelId2Label);
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    id2label: modelId2Label,
    classNames,
    maxContextTokens: MAX_CONTEXT_TOKENS,
    maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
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
      task: "text-classification",
      model: "Xenova/bge-reranker-large",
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

    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    modelId2Label = loaded.pipe?.model?.config?.id2label || DEFAULT_ID2LABEL;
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
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function idsToTokens(tok, ids) {
  if (!tok || !ids?.length) return [];
  const unkId = Number(tok.unk_token_id ?? 3);
  const bosId = Number(tok.bos_token_id ?? 0);
  const eosId = Number(tok.eos_token_id ?? 2);
  const padId = Number(tok.pad_token_id ?? 1);
  let converted = null;
  if (typeof tok.model?.convert_ids_to_tokens === "function") {
    try {
      converted = tok.model.convert_ids_to_tokens(ids);
    } catch {
      converted = null;
    }
  }
  const vocab = tok.model?.vocab || null;
  return ids.map((id, idx) => {
    const raw = converted?.[idx] ?? (Array.isArray(vocab) ? vocab[id] : vocab?.[id]);
    const token = typeof raw === "string" ? raw : tok.decode([id], {
      skip_special_tokens: false,
      clean_up_tokenization_spaces: false,
    });
    return {
      index: idx,
      id,
      token: token || `[#${id}]`,
      isSpecial: id === bosId || id === eosId || id === padId,
      isUnknown: id === unkId,
    };
  });
}

function inspectPairBudget(tok, query, passage, maxLength, includeTokens = false) {
  const qEnc = tok(query, { truncation: false, padding: false });
  const qTotal = qEnc?.input_ids?.data?.length ?? 0;
  const fullEnc = tok(query, { text_pair: passage, truncation: false, padding: false });
  const untruncatedTokens = fullEnc?.input_ids?.data?.length ?? 0;
  const queryContentTokens = Math.max(0, qTotal - 2);
  const passageContentTokens = Math.max(0, untruncatedTokens - qTotal - 2);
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
    sampleTokens = idsToTokens(tok, keptIds.slice(0, 36));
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
 * Score (query, passage) pairs via joint XLMRobertaForSequenceClassification cross-attention.
 * Reads raw unbounded relevance logits directly (before sigmoid) with real countNonFinite().
 */
async function rerank({
  id,
  query = "",
  passages = [],
  maxLength = MAX_CONTEXT_TOKENS,
  includeTokens = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Rerank cancelled before start by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Rerank cancelled by dispose or reload");
  }

  const list = Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [];
  const id2label = pipe.model?.config?.id2label || modelId2Label || DEFAULT_ID2LABEL;
  const classNames = resolveId2LabelNames(id2label);

  if (list.length === 0) {
    post({
      type: "result",
      id,
      query: String(query ?? ""),
      results: [],
      classNames,
      id2label,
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
    Math.min(MAX_CONTEXT_TOKENS, Math.floor(Number(maxLength) || MAX_CONTEXT_TOKENS)),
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
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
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
    classNames,
    id2label,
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
 * Measure live cross-encoder logit shift across increasing SentencePiece max_length budgets.
 */
async function budgetAudit({
  id,
  query = "",
  passage = "",
  budgets = [128, 256, 384, 512],
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Budget audit cancelled before start by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Budget audit cancelled by dispose or reload");
  }

  const qStr = String(query ?? "");
  const pStr = String(passage ?? "");
  const tok = pipe.tokenizer;
  const model = pipe.model;
  const id2label = model?.config?.id2label || modelId2Label || DEFAULT_ID2LABEL;
  const classNames = resolveId2LabelNames(id2label);

  const t0 = performance.now();
  const fullEnc = tok(qStr, { text_pair: pStr, truncation: false, padding: false });
  const untruncatedTokens = fullEnc?.input_ids?.data?.length ?? 0;

  const rows = [];
  let totalNan = 0;
  for (const rawLimit of budgets) {
    const maxLen = Math.max(
      16,
      Math.min(MAX_CONTEXT_TOKENS, Math.floor(Number(rawLimit) || MAX_CONTEXT_TOKENS)),
    );
    const enc = tok(qStr, {
      text_pair: pStr,
      padding: false,
      truncation: true,
      max_length: maxLen,
    });
    const tRun = performance.now();
    const out = await model(enc);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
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
      tailTokens: idsToTokens(tok, tailSlice).map((t) => t.token),
    });
  }

  post({
    type: "budget_result",
    id,
    query: qStr,
    untruncatedTokens,
    rows,
    classNames,
    id2label,
    nanCount: totalNan,
    ms: Math.round(performance.now() - t0),
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  const { type, id } = msg;
  try {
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
    } else if (type === "run") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        rerank({
          id,
          query: msg.query,
          passages: msg.passages,
          maxLength: msg.maxLength,
          includeTokens: Boolean(msg.includeTokens),
          reqDisposeEpoch,
        })
      );
    } else if (type === "budget_audit") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        budgetAudit({
          id,
          query: msg.query,
          passage: msg.passage,
          budgets: msg.budgets,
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
