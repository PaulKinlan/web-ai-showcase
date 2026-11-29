// DistilRoBERTa Financial News Sentiment Web Worker — off-main-thread text classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 82.76 MB).
//
// Upstream: mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis (Apache-2.0)
// ONNX:     Xenova/distilroberta-finetuned-financial-news-sentiment-analysis (onnx/model_quantized.onnx, 82,763,251 B)
// Pipeline: pipeline("text-classification", "Xenova/distilroberta-finetuned-financial-news-sentiment-analysis", { device: "wasm", dtype: "q8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  buildLeaveOneOutVariants,
  computeLeaveOneOutAttribution,
  ID2LABEL,
  MAX_SEQ_LEN,
  normalizeScores,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./fin-news-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, classify, attribute, dispose).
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
      "text-classification",
      "Xenova/distilroberta-finetuned-financial-news-sentiment-analysis",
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

async function countBpeTokens(text) {
  try {
    const enc = await pipe.tokenizer(text, { truncation: false });
    const len = Number(enc?.input_ids?.data?.length ?? 0);
    return {
      tokenCount: len,
      truncated: len > MAX_SEQ_LEN,
    };
  } catch {
    return { tokenCount: 0, truncated: false };
  }
}

async function classify({ id, text, reqDisposeEpoch = disposeEpoch }) {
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

  const src = String(text ?? "");
  if (!src.trim()) {
    post({
      type: "result",
      id,
      text: src,
      ...normalizeScores([]),
      tokenCount: 0,
      truncated: false,
      ms: 0,
      charsPerSec: 0,
      device,
      dtype: WASM_DTYPE,
    });
    return;
  }

  const t0 = performance.now();
  const { tokenCount, truncated } = await countBpeTokens(src);
  const raw = await pipe(src, { top_k: 3 });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }

  const norm = normalizeScores(raw);
  const elapsedMs = Math.max(0.1, performance.now() - t0);
  const ms = Math.round(elapsedMs);
  const charsPerSec = Math.round((src.length / elapsedMs) * 1000);

  post({
    type: "result",
    id,
    text: src,
    ...norm,
    tokenCount,
    truncated,
    ms,
    charsPerSec,
    device,
    dtype: WASM_DTYPE,
  });
}

async function attribute({ id, text, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Attribution cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Attribution cancelled by dispose or reload");
  }

  const src = String(text ?? "").trim();
  const { words, variants } = buildLeaveOneOutVariants(src);
  if (!words.length) {
    post({
      type: "attrResult",
      id,
      text: src,
      ...normalizeScores([]),
      words: [],
      attribution: computeLeaveOneOutAttribution([], normalizeScores([]), []),
      passes: 0,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
    });
    return;
  }

  const t0 = performance.now();
  const normResults = [];
  for (let i = 0; i < variants.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Attribution cancelled mid-pass by dispose or reload");
    }
    const raw = await pipe(variants[i], { top_k: 3 });
    normResults.push(normalizeScores(raw));
  }

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Attribution result discarded after dispose or reload");
  }

  const baseline = normResults[0];
  const attribution = computeLeaveOneOutAttribution(words, baseline, normResults.slice(1));
  const totalNanCount = normResults.reduce((s, r) => s + r.nanCount, 0);
  const ms = Math.round(Math.max(0.1, performance.now() - t0));

  post({
    type: "attrResult",
    id,
    text: src,
    ...baseline,
    nanCount: totalNanCount,
    words,
    attribution,
    passes: variants.length,
    ms,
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
    } else if (type === "classify") {
      await enqueueOp(() => classify({ ...data, reqDisposeEpoch }));
    } else if (type === "attribute") {
      await enqueueOp(() => attribute({ ...data, reqDisposeEpoch }));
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
