// IBM Granite Time-Series PatchTST Web Worker — runs PatchTSTForPrediction strictly off the main thread.
//
// Upstream repo: ibm-granite/granite-timeseries-patchtst (Apache-2.0)
// Browser ONNX:  onnx-community/granite-timeseries-patchtst · onnx/model_quantized.onnx (0.77 MB q8)
// Runtime:       Shared @huggingface/transformers@3.7.5 via lib/webai.js (CPU WASM, ~9–14 ms/forecast)
// Tensor I/O:    past_values [1, 512, 7] float32 -> prediction_outputs [1, 96, 7] float32

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  CONTEXT_LENGTH,
  NUM_CHANNELS,
  NUM_PATCHES,
  packPastValues,
  PATCH_LENGTH,
  PATCH_STRIDE,
  PREDICTION_LENGTH,
} from "./patchtst-core.mjs";

let transformers = null;
let model = null;
let loadPromise = null;

// Separate loadEpoch and disposeEpoch counters prevent stale loads/runs after Release from memory
// from leaking orphan sessions or posting spurious errors (cancelledByEpoch suppression).
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all ONNX/Transformers.js session operations.
let opQueue = Promise.resolve();
let activeBatchJobId = 0;
const cancelledBatchIds = new Set();

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

function makeCancelledError() {
  const err = new Error("Operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 700 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

/** Coalesced Transformers.js AutoModel loader with epoch-safe cleanup. */
async function ensureLoaded() {
  if (model) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      mod.env.allowLocalModels = false;
      transformers = mod;

      const created = await mod.AutoModel.from_pretrained(
        "onnx-community/granite-timeseries-patchtst",
        {
          device: "wasm",
          dtype: "q8",
          progress_callback: (p) => {
            if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
              post({ type: "progress", p });
            }
          },
        },
      );

      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created.dispose?.();
        } catch { /* ignore */ }
        throw makeCancelledError();
      }
      model = created;
    })().catch((err) => {
      if (myLoadEpoch === loadEpoch) {
        loadPromise = null;
        model = null;
      }
      throw err;
    });
  }
  await loadPromise;
}

/**
 * Run one real PatchTSTForPrediction forward pass on CPU WASM:
 *   past_values [1, 512, 7] float32 -> prediction_outputs [1, 96, 7] float32.
 */
async function runForecast(pastValues, myDisposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!model || !transformers) throw makeCancelledError();

  const expected = CONTEXT_LENGTH * NUM_CHANNELS;
  const arr = pastValues instanceof Float32Array
    ? pastValues
    : Float32Array.from(pastValues || []);
  if (arr.length !== expected) {
    throw new Error(`Expected past_values length ${expected} ([1, 512, 7]), got ${arr.length}.`);
  }

  const t0 = performance.now();
  const inputTensor = new transformers.Tensor("float32", arr, [1, CONTEXT_LENGTH, NUM_CHANNELS]);
  const tInf0 = performance.now();
  const out = await model({ past_values: inputTensor });
  const inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const predTensor = out?.prediction_outputs;
  if (!predTensor?.data || predTensor.data.length < PREDICTION_LENGTH * NUM_CHANNELS) {
    throw new Error("PatchTST returned an unexpected prediction_outputs tensor.");
  }

  const predictions = new Float32Array(predTensor.data);
  let nanCount = 0;
  for (let i = 0; i < predictions.length; i++) {
    if (!Number.isFinite(predictions[i])) nanCount++;
  }
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  return {
    predictions,
    outputShape: Array.from(predTensor.dims || [1, PREDICTION_LENGTH, NUM_CHANNELS]),
    nanCount,
    inferMs,
    ms,
    device: "wasm",
    dtype: "q8",
  };
}

async function handleForecast(id, pastValues, myDisposeEpoch) {
  const res = await runForecast(pastValues, myDisposeEpoch);
  post(
    {
      type: "result",
      mode: "forecast",
      id,
      ...res,
    },
    [res.predictions.buffer],
  );
}

async function handleRollingBacktest(id, channelsRaw, windows, myDisposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const results = [];
  const t0 = performance.now();
  let cancelled = false;

  for (let i = 0; i < windows.length; i++) {
    if (
      cancelledBatchIds.has(id) ||
      activeBatchJobId !== id ||
      myLoadEpoch !== loadEpoch ||
      myDisposeEpoch !== disposeEpoch
    ) {
      cancelled = true;
      break;
    }
    const w = windows[i];
    const start = Math.max(0, w.splitIndex - CONTEXT_LENGTH);
    const ctxSlice = channelsRaw.map((ch) => ch.slice(start, w.splitIndex));
    const packed = packPastValues(ctxSlice);
    const res = await runForecast(packed.pastValues, myDisposeEpoch);
    if (
      cancelledBatchIds.has(id) ||
      activeBatchJobId !== id ||
      myLoadEpoch !== loadEpoch ||
      myDisposeEpoch !== disposeEpoch
    ) {
      cancelled = true;
      break;
    }
    const item = {
      windowIndex: i,
      splitIndex: w.splitIndex,
      horizon: w.horizon || PREDICTION_LENGTH,
      predictions: Array.from(res.predictions),
      outputShape: res.outputShape,
      inferMs: res.inferMs,
      ms: res.ms,
      nanCount: res.nanCount,
    };
    results.push(item);
    post({
      type: "batchProgress",
      id,
      step: i + 1,
      total: windows.length,
      item,
    });
  }

  cancelledBatchIds.delete(id);
  const totalMs = Math.round((performance.now() - t0) * 10) / 10;
  post({
    type: "result",
    mode: "rollingBacktest",
    id,
    results,
    totalMs,
    cancelled,
    device: "wasm",
    dtype: "q8",
  });
}

async function handleDispose() {
  const old = model;
  model = null;
  loadPromise = null;
  if (old) {
    try {
      await old.dispose?.();
    } catch {
      // Ignore teardown errors during disposal.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "cancel") {
      if (id != null) cancelledBatchIds.add(id);
      if (id == null || activeBatchJobId === id) activeBatchJobId = 0;
      return;
    }
    if (type === "dispose") {
      disposeEpoch++;
      loadEpoch++;
      activeBatchJobId = 0;
      await enqueueOp(() => handleDispose());
      return;
    }
    // Capture disposeEpoch synchronously BEFORE enqueueOp so a dispose arriving while queued
    // cancels this operation cleanly without surfacing spurious errors.
    const capturedDisposeEpoch = disposeEpoch;
    if (type === "load") {
      await enqueueOp(async () => {
        if (capturedDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded();
        if (capturedDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device: "wasm",
          dtype: "q8",
          contextLength: CONTEXT_LENGTH,
          predictionLength: PREDICTION_LENGTH,
          numChannels: NUM_CHANNELS,
          patchLength: PATCH_LENGTH,
          patchStride: PATCH_STRIDE,
          numPatches: NUM_PATCHES,
        });
      });
    } else if (type === "forecast") {
      await enqueueOp(() => handleForecast(id, e.data.pastValues, capturedDisposeEpoch));
    } else if (type === "rollingBacktest") {
      activeBatchJobId = id;
      cancelledBatchIds.delete(id);
      await enqueueOp(() => handleRollingBacktest(id, e.data.channelsRaw, e.data.windows || [], capturedDisposeEpoch));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return; // Suppress spurious error notifications after dispose/epoch bump.
    console.error("[granite-timeseries-patchtst worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
