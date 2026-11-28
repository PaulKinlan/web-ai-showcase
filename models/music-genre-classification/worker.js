// Music genre classification worker — ALL inference off the main thread.
// The main thread decodes/records/synthesizes audio into a 16 kHz mono Float32Array and transfers it here;
// the worker runs the audio-classification pipeline and returns the full 10-genre probability distribution,
// latency, backend, and clip duration.
//
// Model: onnx-community/Musical-genres-Classification-Hubert-V1-ONNX (task: audio-classification), q8 ONNX,
// WASM. A DistilHuBERT fine-tune on GTZAN — 10 genres: blues, classical, country, disco, hiphop, jazz,
// metal, pop, reggae, rock. Weights Apache-2.0 (base SeyedAli/Musical-genres-Classification-Hubert-V1 ->
// ntu-spml/distilhubert, both Apache-2.0).
//
// Lifecycle guarantees:
//   - Literal repo ID "onnx-community/Musical-genres-Classification-Hubert-V1-ONNX" on shared lib/webai.js.
//   - Strictly FIFO opQueue serialization across load, run, and dispose.
//   - Coalesced ensureLoaded() with separated loadEpoch & disposeEpoch and cancelledByEpoch suppression.
//   - Genuine dispose() calling pipe.dispose?.() and freeing session memory.

import { loadPipeline } from "/web-ai-showcase/lib/webai.js";

const MODEL = "onnx-community/Musical-genres-Classification-Hubert-V1-ONNX";
const TASK = "audio-classification";
const SR = 16000;

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of ONNX Runtime WASM operations (load, run, dispose).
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

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
}

async function disposeLoaded() {
  disposeEpoch += 1;
  loadEpoch += 1;
  loadingPromise = null;
  const prevPipe = pipe;
  pipe = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch { /* ignore ORT disposal errors on teardown */ }
  }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (pipe) {
    if (emitReady) post({ type: "ready", device });
    return { pipe, device };
  }
  if (loadingPromise) {
    const res = await loadingPromise;
    if (emitReady && pipe) post({ type: "ready", device });
    return res;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const loaded = await loadPipeline({
      task: TASK,
      model: MODEL,
      backend: "wasm",
      dtype: "q8",
      onProgress: (p) => {
        if (myEpoch === loadEpoch) post({ type: "progress", p });
      },
    });
    if (myEpoch !== loadEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Music genre model load cancelled by dispose or newer load");
    }
    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return { pipe, device };
  })();

  loadingPromise = task;
  try {
    const res = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({ type: "ready", device: res.device });
    }
    return res;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function classifyClip(id, audio, reqDisposeEpoch = disposeEpoch, topK = 10) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Music genre classification cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) {
    throw makeCancelError("Music genre classification cancelled by dispose");
  }
  const pcm = audio instanceof Float32Array ? audio : Float32Array.from(audio || []);
  if (!pcm.length) {
    throw new Error("Audio clip is empty — provide at least a short mono waveform.");
  }
  const k = Math.max(1, Math.min(10, Math.round(Number(topK) || 10)));
  const t0 = performance.now();
  const output = await pipe(pcm, { top_k: k });
  const ms = Math.round(performance.now() - t0);
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Music genre classification cancelled by dispose");
  }
  const labels = (Array.isArray(output) ? output : [output]).map((o) => ({
    label: o.label,
    score: o.score,
  }));
  post({ type: "result", id, labels, ms, device, durationS: pcm.length / SR });
}

self.addEventListener("message", async (e) => {
  const d = e.data || {};
  const { type, id } = d;
  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "run") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => classifyClip(id, d.audio, reqDisposeEpoch, d.topK ?? 10));
    } else if (type === "dispose") {
      // Synchronously invalidate any in-flight load/classify before enqueuing final pipeline disposal.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    // Suppress spurious error frames caused by intentional dispose/epoch cancellations.
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
