// Bird species classification worker — inference off the main thread.
// Model: dennisjooo/Birds-Classifier-EfficientNetB2 (task: image-classification), WASM, fp32 (~34 MB).
// An EfficientNet-B2 fine-tuned on the "BIRDS 525 SPECIES" dataset — it names which of 525 bird species is
// in a photo. DISTINCT from the built general image classifiers (ImageNet ViT/ResNet/ConvNeXt have only ~50
// coarse bird classes): this is FINE-GRAINED species recognition, the way food-classification is fine-grained
// vs ImageNet. Apache-2.0.
//
// Lifecycle guarantees:
//   - Literal repo ID "dennisjooo/Birds-Classifier-EfficientNetB2" on shared lib/webai.js (WASM fp32).
//   - Strictly FIFO opQueue serialization across load, classify, and dispose.
//   - Coalesced ensureLoaded() with separate loadEpoch vs disposeEpoch invalidation.
//   - Genuine dispose() invoking pipe.dispose?.() and cancelledByEpoch error suppression.
// Nothing leaves the tab.

import { loadPipeline } from "/web-ai-showcase/lib/webai.js";

const MODEL = "dennisjooo/Birds-Classifier-EfficientNetB2";
const TASK = "image-classification";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of ONNX Runtime WASM operations (load, classify, dispose).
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

async function disposeLoaded() {
  disposeEpoch += 1;
  loadEpoch += 1;
  loadingPromise = null;
  const prevPipe = pipe;
  pipe = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch { /* ignore disposal errors */ }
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
      model: "dennisjooo/Birds-Classifier-EfficientNetB2",
      backend: "wasm",
      dtype: "fp32",
      onProgress: (p) => {
        if (myEpoch === loadEpoch) post({ type: "progress", p });
      },
    });
    if (myEpoch !== loadEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Bird species model load cancelled by dispose or newer load");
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

// Classify one image (URL / data URL) → top-k species with probabilities.
async function classify(id, imageURL, topK, reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Bird classification cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) {
    throw makeCancelError("Bird classification cancelled by dispose");
  }
  const k = Math.max(1, Math.min(20, Math.round(Number(topK) || 5)));
  const t0 = performance.now();
  const out = await pipe(imageURL, { top_k: k });
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Bird classification cancelled by dispose");
  }
  const labels = (Array.isArray(out) ? out : [out]).map((o) => ({
    label: String(o?.label ?? ""),
    score: Number(o?.score) || 0,
  }));
  post({ type: "result", id, labels, ms: Math.round(performance.now() - t0), device });
}

self.addEventListener("message", async (e) => {
  const d = e.data || {};
  const { type, id } = d;
  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "classify") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => classify(id, d.imageURL, d.topK, reqDisposeEpoch));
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
