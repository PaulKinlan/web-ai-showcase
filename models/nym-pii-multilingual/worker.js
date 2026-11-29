// Nym Multilingual ModernBERT PII Web Worker — off-main-thread 81-label BIO token classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q4, 195.27 MB).
//
// ONNX Repo: onnx-community/nym-pii-multilingual-ONNX (MIT, base: Wismut/nym-pii-multilingual / mmBERT-base)
// Artifact:  onnx/model_q4.onnx (701,534 B) + onnx/model_q4.onnx_data (194,565,120 B) = 195.27 MB
// API:       pipeline("token-classification", "onnx-community/nym-pii-multilingual-ONNX", { device: "wasm", dtype: "q4" })
//            called with { ignore_labels: [] } so all 81 BIO token labels are returned for live inspection.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  BERT_LEGACY_WINDOW,
  DEFAULT_CONFIDENCE_THRESHOLD,
  ID2LABEL,
  MAX_TOKENS,
  mergeBioSpans,
  NUM_LABELS,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./nym-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, analyze, batch, dispose).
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
        numLabels: Object.keys(modelId2Label).length || NUM_LABELS,
        maxTokens: MAX_TOKENS,
        id2label: modelId2Label,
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
        numLabels: Object.keys(modelId2Label).length || NUM_LABELS,
        maxTokens: MAX_TOKENS,
        id2label: modelId2Label,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before pipeline init");
    }

    // Literal model ID at pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline(
      "token-classification",
      "onnx-community/nym-pii-multilingual-ONNX",
      {
        device: "wasm",
        dtype: "q4",
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
            postProgress(p);
          }
        },
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    modelId2Label = loadedPipe?.model?.config?.id2label || ID2LABEL;
    return loadedPipe;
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
        numLabels: Object.keys(modelId2Label).length || NUM_LABELS,
        maxTokens: MAX_TOKENS,
        id2label: modelId2Label,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function runSingleAnalysis(
  text,
  { minScore = DEFAULT_CONFIDENCE_THRESHOLD, aggregationStrategy = "simple" } = {},
) {
  const src = String(text ?? "");
  if (!src.trim()) {
    return {
      text: src,
      rawTokens: [],
      tokens: [],
      allSpans: [],
      spans: [],
      counts: {},
      nanCount: 0,
      tokenCount: 0,
      totalTokens: 0,
      exceedsBert512: false,
      truncated: false,
    };
  }

  let totalTokens = 0;
  try {
    const enc = pipe.tokenizer(src, { truncation: false, padding: false });
    totalTokens = enc?.input_ids?.data?.length || 0;
  } catch {
    totalTokens = 0;
  }

  // Pass ignore_labels: [] so raw O + B-/I- predictions across all 81 labels are returned.
  const raw = await pipe(src, { ignore_labels: [] });
  const rawList = Array.isArray(raw) ? raw : [];
  const merged = mergeBioSpans(rawList, src, {
    minScore,
    aggregationStrategy,
    bridgePunctuation: true,
    rescueSubwordTail: true,
  });

  const reportedTokens = totalTokens || merged.tokens.length + 2;
  return {
    text: src,
    rawTokens: rawList,
    tokens: merged.tokens,
    allSpans: merged.allSpans,
    spans: merged.spans,
    counts: merged.counts,
    nanCount: merged.nanCount,
    tokenCount: merged.tokens.length,
    totalTokens: reportedTokens,
    exceedsBert512: reportedTokens > BERT_LEGACY_WINDOW,
    truncated: reportedTokens > MAX_TOKENS,
  };
}

async function analyze({
  id,
  text,
  minScore = DEFAULT_CONFIDENCE_THRESHOLD,
  aggregationStrategy = "simple",
  reqDispose = disposeEpoch,
}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Analyze cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Analyze cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const out = await runSingleAnalysis(text, { minScore, aggregationStrategy });

  if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Analyze result discarded after dispose or reload");
  }

  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    ...out,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

async function analyzeBatch({
  id,
  texts = [],
  minScore = DEFAULT_CONFIDENCE_THRESHOLD,
  aggregationStrategy = "simple",
  reqDispose = disposeEpoch,
}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Batch analyze cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Batch analyze cancelled by dispose or reload");
  }

  const list = Array.isArray(texts) ? texts : [];
  const t0 = performance.now();
  const results = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Batch analyze cancelled mid-batch by dispose or reload");
    }
    const itemT0 = performance.now();
    const itemOut = await runSingleAnalysis(list[i], { minScore, aggregationStrategy });
    if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch analyze result discarded after dispose or reload");
    }
    totalNanCount += itemOut.nanCount;
    results.push({ ...itemOut, ms: Math.round(performance.now() - itemT0) });
  }

  const ms = Math.round(performance.now() - t0);
  post({
    type: "batchResult",
    id,
    results,
    totalNanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Single synchronous epoch increment before enqueueOp so pending/in-flight ops abort cleanly.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      post({ type: "disposed" });
      return;
    }

    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDispose }));
      return;
    }

    if (type === "analyze") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => analyze({ ...data, reqDispose }));
      return;
    }

    if (type === "analyzeBatch") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => analyzeBatch({ ...data, reqDispose }));
      return;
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
