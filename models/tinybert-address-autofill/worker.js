// Firefox TinyBERT 66-Class Address Autofill Web Worker — off-main-thread text-classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 15.32 MB decimal total).
//
// Upstream: rolf-mozilla/tinybert-address-autofill (v0.2.2, MPL-2.0, strip_type_marker=True)
// Artifact: onnx/model_quantized.onnx (14,601,388 B) + tokenizer.json (711,494 B) + configs (5,640 B)
// API:      AutoTokenizer + AutoModelForSequenceClassification("rolf-mozilla/tinybert-address-autofill", { device: "wasm", dtype: "q8" })
//           exposing exact [1, 66] raw logits, numerically-stable softmax, entropy, margins, and WordPiece tokens.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  decodeAutofillLogits,
  DEFAULT_TOP_K,
  FIREFOX_AUTOFILL_LABELS,
  MAX_SEQ_LEN,
  NUM_LABELS,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./autofill-core.mjs";

let modelInstance = null;
let tokenizerInstance = null;
let device = "wasm";
let modelId2Label = FIREFOX_AUTOFILL_LABELS;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Cooperative mid-batch Pause / Resume / Cancel controls.
let activeBatchCancelId = null;
let activeBatchPausedId = null;
let pauseResumeWaiters = [];

// Strictly FIFO serialization across load, classify, classifyBatch, and dispose.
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

function releasePauseWaiters() {
  const list = pauseResumeWaiters.splice(0);
  for (const resolve of list) resolve();
}

async function waitWhilePaused(batchId, reqDisposeEpoch, myLoadEpoch) {
  while (
    activeBatchPausedId === batchId &&
    activeBatchCancelId !== batchId &&
    reqDisposeEpoch === disposeEpoch &&
    myLoadEpoch === loadEpoch
  ) {
    await new Promise((resolve) => pauseResumeWaiters.push(resolve));
  }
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
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function disposeLoaded() {
  const prevModel = modelInstance;
  modelInstance = null;
  tokenizerInstance = null;
  loadingPromise = null;
  activeBatchCancelId = null;
  activeBatchPausedId = null;
  releasePauseWaiters();
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore ORT session teardown error on release.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (modelInstance && tokenizerInstance) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        numLabels: Object.keys(modelId2Label || {}).length || NUM_LABELS,
        id2label: modelId2Label,
      });
    }
    return { modelInstance, tokenizerInstance };
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !modelInstance || !tokenizerInstance) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        numLabels: Object.keys(modelId2Label || {}).length || NUM_LABELS,
        id2label: modelId2Label,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const {
      AutoModelForSequenceClassification,
      AutoTokenizer,
      env,
    } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before initialization");
    }

    // Literal quoted model IDs at from_pretrained call sites (statically extractable contract).
    const loadedTokenizer = await AutoTokenizer.from_pretrained(
      "rolf-mozilla/tinybert-address-autofill",
      { progress_callback: postProgress },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled after tokenizer load");
    }

    const loadedModel = await AutoModelForSequenceClassification.from_pretrained(
      "rolf-mozilla/tinybert-address-autofill",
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
        // Ignore teardown error on cancelled load.
      }
      throw makeCancelError("Model load cancelled after model load");
    }

    tokenizerInstance = loadedTokenizer;
    modelInstance = loadedModel;
    device = "wasm";
    modelId2Label = loadedModel?.config?.id2label || FIREFOX_AUTOFILL_LABELS;
    return { modelInstance, tokenizerInstance };
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !modelInstance) {
      throw makeCancelError("Model load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        numLabels: Object.keys(modelId2Label || {}).length || NUM_LABELS,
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

function extractWordPieceTokens(enc) {
  const ids = Array.from(enc?.input_ids?.data || [], Number);
  const vocab = tokenizerInstance?.model?.vocab;
  const tokens = ids.map((tid) => {
    if (Array.isArray(vocab) && vocab[tid] != null) return String(vocab[tid]);
    return String(tid);
  });
  return { tokenIds: ids, tokens, truncated: ids.length >= MAX_SEQ_LEN };
}

async function runSingleClassify(text, { topK = DEFAULT_TOP_K, includeTokens = true, includeAllLogits = true } = {}) {
  const inputText = String(text ?? "").trim() || "other";
  const t0 = performance.now();
  const enc = await tokenizerInstance(inputText, {
    padding: false,
    truncation: true,
    max_length: MAX_SEQ_LEN,
  });
  const outputs = await modelInstance(enc);
  const elapsedMs = Math.max(0.1, performance.now() - t0);

  const decoded = decodeAutofillLogits(outputs?.logits?.data, modelId2Label, { topK });
  const tokInfo = includeTokens
    ? extractWordPieceTokens(enc)
    : { tokenIds: [], tokens: [], truncated: false };

  return {
    inputText,
    decoded: includeAllLogits ? decoded : { ...decoded, allScores: undefined },
    tokens: tokInfo.tokens,
    tokenIds: tokInfo.tokenIds,
    tokenCount: tokInfo.tokens.length || Array.from(enc?.input_ids?.data || []).length,
    truncated: tokInfo.truncated,
    ms: Number(elapsedMs.toFixed(1)),
  };
}

async function handleClassify({
  id,
  text,
  topK = DEFAULT_TOP_K,
  includeTokens = true,
  includeAllLogits = true,
  reqDisposeEpoch = disposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Classify cancelled by dispose before start");
  }
  if (!modelInstance || !tokenizerInstance) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !modelInstance) {
    throw makeCancelError("Classify cancelled by dispose or reload");
  }

  const out = await runSingleClassify(text, { topK, includeTokens, includeAllLogits });
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }

  post({
    type: "result",
    id,
    ...out,
    device,
    dtype: WASM_DTYPE,
  });
}

async function handleClassifyBatch({
  id,
  items = [],
  topK = DEFAULT_TOP_K,
  stepDelayMs = 0,
  reqDisposeEpoch = disposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch cancelled by dispose before start");
  }
  if (!modelInstance || !tokenizerInstance) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !modelInstance) {
    throw makeCancelError("Batch cancelled by dispose or reload");
  }

  const list = Array.isArray(items) ? items : [];
  const delay = Math.max(0, Math.min(500, Number(stepDelayMs) || 0));
  const t0 = performance.now();
  const results = [];
  let cancelled = false;
  let totalNan = 0;

  for (let i = 0; i < list.length; i++) {
    await waitWhilePaused(id, reqDisposeEpoch, myLoadEpoch);
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !modelInstance) {
      throw makeCancelError("Batch cancelled mid-run by dispose or reload");
    }
    if (activeBatchCancelId === id) {
      cancelled = true;
      break;
    }

    const item = list[i] || {};
    const out = await runSingleClassify(item.text, {
      topK,
      includeTokens: false,
      includeAllLogits: false,
    });

    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch item discarded after dispose or reload");
    }

    totalNan += out.decoded?.nanCount ?? 0;
    const entry = {
      key: item.key ?? String(i),
      index: i,
      inputText: out.inputText,
      decoded: out.decoded,
      tokenCount: out.tokenCount,
      ms: out.ms,
    };
    results.push(entry);

    post({
      type: "batchItem",
      id,
      index: i,
      total: list.length,
      item: entry,
    });

    if (delay > 0 && i < list.length - 1) {
      await new Promise((r) => setTimeout(r, delay));
    }
  }

  if (activeBatchCancelId === id) activeBatchCancelId = null;
  if (activeBatchPausedId === id) activeBatchPausedId = null;

  const totalMs = Math.round(performance.now() - t0);
  const avgMs = results.length ? Number((totalMs / results.length).toFixed(1)) : 0;

  post({
    type: "batchResult",
    id,
    results,
    completed: results.length,
    total: list.length,
    cancelled,
    totalMs,
    avgMs,
    nanCount: totalNan,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;

  // Immediate control messages bypass opQueue so mid-batch Pause / Resume / Cancel respond instantly.
  if (type === "pauseBatch") {
    activeBatchPausedId = data.targetId ?? null;
    post({ type: "batchPaused", id: activeBatchPausedId });
    return;
  }
  if (type === "resumeBatch") {
    if (activeBatchPausedId === data.targetId || data.targetId == null) {
      activeBatchPausedId = null;
      releasePauseWaiters();
      post({ type: "batchResumed", id: data.targetId ?? null });
    }
    return;
  }
  if (type === "cancelBatch") {
    activeBatchCancelId = data.targetId ?? null;
    activeBatchPausedId = null;
    releasePauseWaiters();
    return;
  }

  const reqDisposeEpoch = disposeEpoch;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchCancelId = null;
      activeBatchPausedId = null;
      releasePauseWaiters();
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "classify") {
      await enqueueOp(() => handleClassify({ ...data, reqDisposeEpoch }));
    } else if (type === "classifyBatch") {
      await enqueueOp(() => handleClassifyBatch({ ...data, reqDisposeEpoch }));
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
