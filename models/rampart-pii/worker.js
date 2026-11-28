// Rampart PII Detection & Redaction Web Worker — off-main-thread 35-label BIO token classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q4, 14.69 MB).
//
// Model:    nationaldesignstudio/rampart (CC-BY-4.0, base: nreimers/MiniLM-L6-H384-uncased)
// Artifact: onnx/model_q4.onnx (14,693,379 bytes, 4-bit MatMul + INT8 embeddings)
// API:      pipeline("token-classification", "nationaldesignstudio/rampart", { device: "wasm", dtype: "q4" })
//           with { ignore_labels: [] } so raw B-/I-/O token predictions and merged BIO spans are both live.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  ID2LABEL,
  MAX_SEQ_LEN,
  mergeBioSpans,
  NUM_LABELS,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./rampart-core.mjs";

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

function makeCancelError(message) {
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

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        numLabels: Object.keys(modelId2Label).length || NUM_LABELS,
        id2label: modelId2Label,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        numLabels: Object.keys(modelId2Label).length || NUM_LABELS,
        id2label: modelId2Label,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before pipeline init");
    }

    // Literal model ID at pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline("token-classification", "nationaldesignstudio/rampart", {
      device: "wasm",
      dtype: "q4",
      progress_callback: postProgress,
    });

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

async function runSingleAnalysis(text, { minScore = DEFAULT_CONFIDENCE_THRESHOLD } = {}) {
  const src = String(text ?? "");
  if (!src.trim()) {
    return {
      text: src,
      tokens: [],
      allSpans: [],
      spans: [],
      counts: {},
      nanCount: 0,
      tokenCount: 0,
      truncated: false,
    };
  }

  // Pass ignore_labels: [] so raw O + B-/I- predictions are returned for Basics inspection & BIO merging.
  const raw = await pipe(src, { ignore_labels: [] });
  const rawList = Array.isArray(raw) ? raw : [];
  const merged = mergeBioSpans(rawList, src, {
    minScore,
    bridgePunctuation: true,
    rescueSubwordTail: true,
  });

  return {
    text: src,
    tokens: merged.tokens,
    allSpans: merged.allSpans,
    spans: merged.spans,
    counts: merged.counts,
    nanCount: merged.nanCount,
    tokenCount: merged.tokens.length,
    truncated: rawList.length >= MAX_SEQ_LEN - 2,
  };
}

async function analyze({
  id,
  text,
  minScore = DEFAULT_CONFIDENCE_THRESHOLD,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Analyze cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Analyze cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const out = await runSingleAnalysis(text, { minScore });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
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
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch analyze cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Batch analyze cancelled by dispose or reload");
  }

  const list = Array.isArray(texts) ? texts : [];
  const t0 = performance.now();
  const results = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Batch analyze cancelled mid-batch by dispose or reload");
    }
    const itemOut = await runSingleAnalysis(list[i], { minScore });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch analyze result discarded after dispose or reload");
    }
    totalNanCount += itemOut.nanCount;
    results.push(itemOut);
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
      // Increment epochs synchronously before enqueueing so any queued/in-flight op aborts cleanly.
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
    } else if (type === "analyze") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        analyze({
          id,
          text: data.text,
          minScore: data.minScore ?? DEFAULT_CONFIDENCE_THRESHOLD,
          reqDisposeEpoch,
        }),
      );
    } else if (type === "analyzeBatch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        analyzeBatch({
          id,
          texts: data.texts,
          minScore: data.minScore ?? DEFAULT_CONFIDENCE_THRESHOLD,
          reqDisposeEpoch,
        }),
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id,
      message: String(err?.message ?? err),
    });
  }
});
