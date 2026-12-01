// IBM Granite Time-Series PatchTSMixer Web Worker — runs PatchTSMixerForPrediction off the main thread.
//
// Upstream repo: ibm-granite/granite-timeseries-patchtsmixer (Apache-2.0)
// Browser ONNX:  onnx-community/granite-timeseries-patchtsmixer · onnx/model_int8.onnx (293,870 B · 0.29 MB int8)
// Runtime:       Shared Transformers.js 3.7.5 via ../../lib/webai.js (CPU WASM, ~2.4 ms warm/forecast)
// Tensor I/O:    past_values [1, 512, 7] float32 -> prediction_outputs [1, 96, 7] float32

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  CONTEXT_LENGTH,
  D_MODEL,
  MIXER_MODE,
  NUM_CHANNELS,
  NUM_LAYERS,
  NUM_PATCHES,
  PATCH_LENGTH,
  PATCH_STRIDE,
  PREDICTION_LENGTH,
} from "./patchtsmixer-core.mjs";

let transformers = null;
let loadedModel = null;
let loadPromise = null;

// Separate loadEpoch and disposeEpoch counters prevent stale loads or queued runs after Release
// from memory from leaking orphan sessions or posting spurious errors (cancelledByEpoch suppression).
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all ONNX/Transformers.js session operations.
let opQueue = Promise.resolve();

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

/** Coalesced Transformers.js AutoModel loader with epoch-safe disposal. */
async function ensureLoaded() {
  if (loadedModel) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      mod.env.allowLocalModels = false;
      transformers = mod;

      const created = await mod.AutoModel.from_pretrained(
        "onnx-community/granite-timeseries-patchtsmixer",
        {
          device: "wasm",
          dtype: "int8",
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
        } catch {
          // Ignore teardown errors during cancelled load.
        }
        throw makeCancelledError();
      }
      loadedModel = created;
    })().catch((err) => {
      if (myLoadEpoch === loadEpoch) {
        loadPromise = null;
        loadedModel = null;
      }
      throw err;
    });
  }
  await loadPromise;
}

/**
 * Run one real PatchTSMixerForPrediction forward pass on CPU WASM:
 *   past_values [1, 512, 7] float32 -> prediction_outputs [1, 96, 7] float32.
 */
async function runForecast(pastValues, myDisposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!loadedModel || !transformers) throw makeCancelledError();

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
  const out = await loadedModel({ past_values: inputTensor });
  const inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const predTensor = out?.prediction_outputs;
  if (!predTensor?.data || predTensor.data.length < PREDICTION_LENGTH * NUM_CHANNELS) {
    throw new Error("PatchTSMixer returned an unexpected prediction_outputs tensor.");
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
    dtype: "int8",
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

async function handleDispose() {
  const old = loadedModel;
  loadedModel = null;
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
    if (type === "dispose") {
      disposeEpoch++;
      loadEpoch++;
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
          dtype: "int8",
          contextLength: CONTEXT_LENGTH,
          predictionLength: PREDICTION_LENGTH,
          numChannels: NUM_CHANNELS,
          patchLength: PATCH_LENGTH,
          patchStride: PATCH_STRIDE,
          numPatches: NUM_PATCHES,
          dModel: D_MODEL,
          numLayers: NUM_LAYERS,
          mixerMode: MIXER_MODE,
        });
      });
    } else if (type === "forecast") {
      await enqueueOp(() => handleForecast(id, e.data.pastValues, capturedDisposeEpoch));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    console.error("[granite-timeseries-patchtsmixer worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
