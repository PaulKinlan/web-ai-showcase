// Form X-Ray Stage 1 Web Worker — Firefox TinyBERT 66-class HTML form-field autofill classifier
// strictly off the main thread via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM int8).
//
// Model:    Mozilla/tinybert-address-autofill (Apache-2.0, BertForSequenceClassification, 4L/384d)
// Artifact: onnx/model_int8.onnx (14,747,815 B) + tokenizer.json (1,483,535 B) + configs = 16.24 MB
// API:      pipeline("text-classification", "Mozilla/tinybert-address-autofill", { device: "wasm", dtype: "int8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";

const STAGE1_DTYPE = "int8";
const STAGE1_SIZE_MB = 16.24;
const STAGE1_NUM_LABELS = 66;

let pipe = null;
let device = "wasm";
let modelId2Label = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization across load, classifyBatch, and dispose.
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
  if (finished || now - prev >= 120) {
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
      // Ignore disposal errors during teardown.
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
        dtype: STAGE1_DTYPE,
        sizeMB: STAGE1_SIZE_MB,
        numLabels: Object.keys(modelId2Label || {}).length || STAGE1_NUM_LABELS,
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
        dtype: STAGE1_DTYPE,
        sizeMB: STAGE1_SIZE_MB,
        numLabels: Object.keys(modelId2Label || {}).length || STAGE1_NUM_LABELS,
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

    // Literal quoted model ID at pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline(
      "text-classification",
      "Mozilla/tinybert-address-autofill",
      {
        device: "wasm",
        dtype: "int8",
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
        // Ignore teardown error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    modelId2Label = loadedPipe?.model?.config?.id2label || null;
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
        dtype: STAGE1_DTYPE,
        sizeMB: STAGE1_SIZE_MB,
        numLabels: Object.keys(modelId2Label || {}).length || STAGE1_NUM_LABELS,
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

async function classifyBatch({ id, items = [], topK = 5, reqDispose = disposeEpoch }) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Classification cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Classification cancelled by dispose or reload");
  }

  const list = Array.isArray(items) ? items : [];
  const k = Math.max(1, Math.min(10, Number(topK) || 5));
  const t0 = performance.now();
  const results = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Classification cancelled mid-batch by dispose or reload");
    }
    const item = list[i] || {};
    const inputText = String(item.text || "").trim() || "other";
    const fieldT0 = performance.now();
    const raw = await pipe(inputText, { top_k: k });
    const fieldMs = Math.max(0.1, performance.now() - fieldT0);

    if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Classification result discarded after dispose or reload");
    }

    const rawList = Array.isArray(raw) ? raw : raw ? [raw] : [];
    const topPredictions = [];
    for (const pred of rawList) {
      const score = Number(pred?.score);
      if (!Number.isFinite(score)) {
        totalNanCount += 1;
        continue;
      }
      const label = typeof pred?.label === "string" && pred.label.trim() ? pred.label.trim() : "other";
      topPredictions.push({ label, score });
    }
    const best = topPredictions[0] || { label: "other", score: 0 };

    results.push({
      key: item.key ?? String(i),
      inputText,
      label: best.label,
      score: best.score,
      topPredictions,
      ms: Number(fieldMs.toFixed(1)),
    });
  }

  const totalMs = Math.round(performance.now() - t0);
  const avgMs = results.length ? Number((totalMs / results.length).toFixed(1)) : 0;

  post({
    type: "result",
    id,
    results,
    fieldCount: results.length,
    totalMs,
    avgMs,
    nanCount: totalNanCount,
    device,
    dtype: STAGE1_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  const reqDispose = disposeEpoch;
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
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDispose }));
      return;
    }
    if (type === "classifyBatch") {
      await enqueueOp(() => classifyBatch({ ...data, reqDispose }));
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
