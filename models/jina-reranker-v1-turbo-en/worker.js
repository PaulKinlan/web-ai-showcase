// Jina Reranker v1 Turbo EN Web Worker — off-main-thread 8K ALiBi cross-encoder reranking
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 38.30 MB).
//
// Upstream & ONNX: jinaai/jina-reranker-v1-turbo-en (Apache-2.0, 37.8M params, 6 layers, 12 heads,
//                  hidden 384, GEGLU 1536, symmetric bidirectional ALiBi, 8,192 trained context).
// Artifact:        onnx/model_quantized.onnx (38,295,104 bytes = 38.30 MB).
// API:             AutoTokenizer.from_pretrained + AutoModelForSequenceClassification.from_pretrained.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  countNonFinite,
  MAX_CONTEXT_TOKENS,
  rankScoredPassages,
  WASM_DTYPE,
  WASM_MEASURED_CEILING,
  WASM_SIZE_MB,
} from "./turbo-core.mjs";

let tokenizer = null;
let model = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime Web operations (load, run, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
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

async function disposeLoaded() {
  const prevModel = model;
  model = null;
  tokenizer = null;
  loadingPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore disposal errors during teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Turbo reranker load cancelled by dispose before start");
  }

  if (model && tokenizer) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        maxContextTokens: MAX_CONTEXT_TOKENS,
        wasmCeiling: WASM_MEASURED_CEILING,
      });
    }
    return { seqModel: model, tok: tokenizer };
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !model || !tokenizer) {
      throw makeCancelError("Turbo reranker load cancelled by dispose while awaiting load");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        maxContextTokens: MAX_CONTEXT_TOKENS,
        wasmCeiling: WASM_MEASURED_CEILING,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    const { AutoTokenizer, AutoModelForSequenceClassification, env } = await import(
      TRANSFORMERS_URL
    );
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Turbo reranker load cancelled before tokenizer init");
    }

    // Literal quoted repo IDs at both from_pretrained call sites.
    const loadedTokenizer = await AutoTokenizer.from_pretrained(
      "jinaai/jina-reranker-v1-turbo-en",
      { progress_callback: postProgress },
    );
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Turbo reranker load cancelled after tokenizer init");
    }

    // tokenizer_config.json defaults model_max_length to 512 even though ALiBi supports 8,192.
    loadedTokenizer.model_max_length = MAX_CONTEXT_TOKENS;

    const loadedModel = await AutoModelForSequenceClassification.from_pretrained(
      "jinaai/jina-reranker-v1-turbo-en",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Turbo reranker load cancelled by dispose or newer load");
    }

    tokenizer = loadedTokenizer;
    model = loadedModel;
    device = "wasm";
    return { seqModel: loadedModel, tok: loadedTokenizer };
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
        wasmCeiling: WASM_MEASURED_CEILING,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function extractPairTokens(enc, count) {
  const dims = enc?.attention_mask?.dims || enc?.input_ids?.dims || [count, 0];
  const rows = dims[0] || count;
  const cols = dims[1] || 0;
  const mask = enc?.attention_mask?.data;
  const pairTokens = new Array(rows).fill(cols);
  if (mask && cols > 0) {
    for (let r = 0; r < rows; r++) {
      let sum = 0;
      const base = r * cols;
      for (let c = 0; c < cols; c++) {
        if (Number(mask[base + c]) > 0) sum += 1;
      }
      pairTokens[r] = sum;
    }
  }
  return { pairTokens, paddedCols: cols };
}

function extractSampleTokens(enc, tok, maxInspect = 18) {
  const cols = enc?.input_ids?.dims?.[1] || 0;
  const ids = enc?.input_ids?.data;
  const mask = enc?.attention_mask?.data;
  if (!ids || !cols || typeof tok?.decode !== "function") return [];
  const out = [];
  const limit = Math.min(cols, maxInspect);
  for (let i = 0; i < limit; i++) {
    if (mask && Number(mask[i]) === 0) break;
    const tid = Number(ids[i]);
    const piece = tok.decode([tid], { skip_special_tokens: false });
    out.push({ id: tid, token: piece || `[${tid}]` });
  }
  return out;
}

/**
 * Score (query, passage) pairs jointly with Jina Reranker v1 Turbo EN (ALiBi cross-encoder).
 */
async function rerank({
  id,
  query = "",
  passages = [],
  maxLength = WASM_MEASURED_CEILING,
  reqDispose = disposeEpoch,
}) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Turbo rerank cancelled by dispose before start");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !tokenizer) {
    throw makeCancelError("Turbo rerank cancelled by dispose or reload");
  }

  const rawItems = Array.isArray(passages) ? passages : [];
  const texts = rawItems.map((p) => (typeof p === "string" ? p : String(p?.text ?? "")));
  const qStr = String(query ?? "");

  if (texts.length === 0) {
    post({
      type: "result",
      id,
      query: qStr,
      results: [],
      ranked: [],
      top1MarginVs2: 0,
      pairTokens: [],
      sampleTokens: [],
      paddedCols: 0,
      totalTokens: 0,
      nanCount: 0,
      ms: 0,
      perPairMs: 0,
      maxLength: WASM_MEASURED_CEILING,
      device,
      dtype: WASM_DTYPE,
    });
    return;
  }

  const effectiveMaxLength = Math.max(
    16,
    Math.min(
      WASM_MEASURED_CEILING,
      Number.isFinite(Number(maxLength)) ? Math.floor(Number(maxLength)) : WASM_MEASURED_CEILING,
    ),
  );

  const t0 = performance.now();
  const enc = tokenizer(texts.map(() => qStr), {
    text_pair: texts,
    padding: true,
    truncation: true,
    max_length: effectiveMaxLength,
  });

  const { pairTokens, paddedCols } = extractPairTokens(enc, texts.length);
  const totalTokens = pairTokens.reduce((a, b) => a + b, 0);
  const sampleTokens = extractSampleTokens(enc, tokenizer);

  const out = await model(enc);

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Turbo rerank result discarded after dispose or reload");
  }

  const logitsT = out.logits;
  const nCols = logitsT.dims[logitsT.dims.length - 1] || 1;
  const flat = Array.from(logitsT.data, Number);
  const nanCount = countNonFinite(flat);
  const perPairLogits = texts.map((_, i) => flat[i * nCols]);

  const { ranked, top1MarginVs2 } = rankScoredPassages(qStr, rawItems, perPairLogits, pairTokens);
  // Also preserve input-index order array for multi-model/pairwise inspection.
  const results = [...ranked].sort((a, b) => a.idx - b.idx);

  const ms = Math.max(1, Math.round(performance.now() - t0));
  const perPairMs = Number((ms / texts.length).toFixed(1));

  post({
    type: "result",
    id,
    query: qStr,
    results,
    ranked,
    top1MarginVs2,
    pairTokens,
    sampleTokens,
    paddedCols,
    totalTokens,
    nanCount,
    ms,
    perPairMs,
    maxLength: effectiveMaxLength,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDispose }));
    } else if (type === "run") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() =>
        rerank({
          id,
          query: data.query,
          passages: data.passages,
          maxLength: data.maxLength,
          reqDispose,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
