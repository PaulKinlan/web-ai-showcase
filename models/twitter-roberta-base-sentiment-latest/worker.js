// CardiffNLP Twitter-RoBERTa-Base Sentiment Latest Web Worker — off-main-thread 3-class sentiment
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 125.91 MB).
//
// Upstream: cardiffnlp/twitter-roberta-base-sentiment-latest (CC-BY-4.0)
// Artifact: Xenova/twitter-roberta-base-sentiment-latest onnx/model_quantized.onnx (125,905,426 B)
// API:      pipeline("text-classification", "Xenova/twitter-roberta-base-sentiment-latest", { device: "wasm", dtype: "q8" })
//           with { top_k: 3 } so all 3 classes (negative, neutral, positive) return.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ID2LABEL,
  MAX_SEQ_LEN,
  normalizeSentimentScores,
  preprocessTwitterText,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./twitter-roberta-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, classify, classifyBatch, dispose).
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

// Note: disposeLoaded() MUST NOT increment disposeEpoch again (single synchronous bump happens in message handler).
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
    const loadedPipe = await pipeline(
      "text-classification",
      "Xenova/twitter-roberta-base-sentiment-latest",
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
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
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

function estimateTokenInfo(src) {
  if (!pipe?.tokenizer || !src.trim()) {
    return { tokenCount: 0, truncated: false };
  }
  try {
    const encoded = pipe.tokenizer(src, { truncation: false, padding: false });
    const ids = encoded?.input_ids?.data;
    const tokenCount = ids ? ids.length : 0;
    return {
      tokenCount,
      truncated: tokenCount > MAX_SEQ_LEN,
    };
  } catch {
    return { tokenCount: 0, truncated: false };
  }
}

async function runSingleClassify(text, { preprocess = true } = {}) {
  const raw = String(text ?? "");
  const prep = preprocessTwitterText(raw);
  const inputUsed = preprocess ? prep.normalizedText : raw;

  if (!inputUsed.trim()) {
    return {
      rawText: raw,
      normalizedText: prep.normalizedText,
      inputUsed,
      preprocessed: Boolean(preprocess),
      mentionCount: prep.mentionCount,
      urlCount: prep.urlCount,
      ...normalizeSentimentScores([]),
      tokenCount: 0,
      truncated: false,
    };
  }

  const tokenInfo = estimateTokenInfo(inputUsed);
  // top_k: 3 returns full negative / neutral / positive 3-class distribution.
  const rawOut = await pipe(inputUsed, { top_k: 3 });
  const normalized = normalizeSentimentScores(rawOut);

  return {
    rawText: raw,
    normalizedText: prep.normalizedText,
    inputUsed,
    preprocessed: Boolean(preprocess),
    mentionCount: prep.mentionCount,
    urlCount: prep.urlCount,
    ...normalized,
    tokenCount: tokenInfo.tokenCount,
    truncated: tokenInfo.truncated,
  };
}

async function classify({
  id,
  text,
  preprocess = true,
  comparePreprocess = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Classify cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Classify cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const primary = await runSingleClassify(text, { preprocess });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }

  let alternate = null;
  if (comparePreprocess) {
    alternate = await runSingleClassify(text, { preprocess: !preprocess });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Classify comparison discarded after dispose or reload");
    }
  }

  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    ...primary,
    alternate,
    ms,
    device,
    dtype: WASM_DTYPE,
    id2label: modelId2Label,
  });
}

async function classifyBatch(
  { id, items = [], preprocess = true, reqDisposeEpoch = disposeEpoch },
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch classify cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Batch classify cancelled by dispose or reload");
  }

  const list = Array.isArray(items) ? items : [];
  const t0 = performance.now();
  const results = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Batch classify cancelled mid-batch by dispose or reload");
    }
    const entry = list[i];
    const itemText = typeof entry === "string" ? entry : String(entry?.text ?? "");
    const itemPreprocess = typeof entry === "object" && entry !== null && "preprocess" in entry
      ? Boolean(entry.preprocess)
      : Boolean(preprocess);
    const itemOut = await runSingleClassify(itemText, { preprocess: itemPreprocess });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch classify result discarded after dispose or reload");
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
    id2label: modelId2Label,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Single synchronous epoch increment before enqueueing so any queued/in-flight op aborts cleanly.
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
    } else if (type === "classify") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        classify({
          id,
          text: data.text,
          preprocess: data.preprocess !== false,
          comparePreprocess: Boolean(data.comparePreprocess),
          reqDisposeEpoch,
        })
      );
    } else if (type === "classifyBatch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        classifyBatch({
          id,
          items: data.items,
          preprocess: data.preprocess !== false,
          reqDisposeEpoch,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id,
      message: String(err?.message ?? err),
    });
  }
});
