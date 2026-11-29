// BERT-Small 49-Label PII Detection Web Worker — off-main-thread token classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 28.75 MB).
//
// Upstream: gravitee-io/bert-small-pii-detection (Apache-2.0, 4-layer BERT-Small)
// ONNX:     onnx-community/bert-small-pii-detection-ONNX (onnx/model_quantized.onnx, 28,748,527 B)
// Pipeline: pipeline("token-classification", "onnx-community/bert-small-pii-detection-ONNX", { device: "wasm", dtype: "q8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  ID2LABEL,
  MAX_SEQ_LEN,
  mergeBioSpans,
  NUM_LABELS,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./bert-pii-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, analyze, dispose).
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
      // Ignore teardown errors on release.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (pipe) {
    const myLoadEpoch = loadEpoch;
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Model load invalidated by newer epoch");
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
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced model load cancelled by dispose");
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

    // Literal quoted model ID at pipeline call site.
    const loadedPipe = await pipeline(
      "token-classification",
      "onnx-community/bert-small-pii-detection-ONNX",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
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
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load invalidated right after completion");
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

  // Pass ignore_labels: [] so raw O + B-/I- token scores are returned for inspection & deterministic merging.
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

  const elapsedMs = Math.max(0.1, performance.now() - t0);
  const ms = Math.round(elapsedMs);
  const charsPerSec = Math.round((out.text.length / elapsedMs) * 1000);
  post({
    type: "result",
    id,
    ...out,
    ms,
    charsPerSec,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  // Capture disposeEpoch synchronously BEFORE enqueueOp so a later dispose invalidates queued ops immediately.
  const reqDisposeEpoch = disposeEpoch;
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
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "analyze") {
      await enqueueOp(() => analyze({ ...data, reqDisposeEpoch }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message || err),
    });
  }
});
