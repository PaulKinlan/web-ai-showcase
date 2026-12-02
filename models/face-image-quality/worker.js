// Face image-quality assessment worker — scores how usable a face crop is (sharpness, pose, lighting)
// for face recognition, entirely on-device via raw ONNX Runtime Web (off the main thread).
//
// Why raw ORT and not transformers.js: transformers.js has no face-IQA class and no such task, so we run
// the ONNX graph directly with onnxruntime-web. This is the isolated per-worker ORT-web escape hatch
// (like models/raft-optical-flow/worker.js) — onnxruntime-web is pinned HERE only, never in shared libs.
//
// Model: opencv/face_image_quality_assessment_ediffiqa — eDifFIQA(T) (OpenCV Zoo, Apache-2.0). A tiny
// (~7.3 MB) network distilled from a denoising-diffusion FIQA teacher. Input "input" [1,3,112,112] float32
// in [0,1] (plain RGB, CHW) -> "output" [1,1]: a single scalar QUALITY score (higher = a better face for
// recognition).
//
// Lifecycle guarantees:
//   - Exact onnxruntime-web@1.21.0 pin and literal "opencv/face_image_quality_assessment_ediffiqa" ID.
//   - Strictly FIFO opQueue serialization across load, assess, and dispose.
//   - Coalesced ensureLoaded() with separate loadEpoch vs disposeEpoch invalidation.
//   - Genuine dispose() calling session.release?.() and cancelledByEpoch error suppression.
// Nothing leaves the tab.

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_ID = "opencv/face_image_quality_assessment_ediffiqa";
const MODEL_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/ediffiqa_tiny_jun2024.onnx`;
const CACHE_NAME = "face-image-quality-onnx-cache";
const IN = 112; // fixed square face-crop input

let ort = null;
let session = null;
let inName = null;
let outName = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of ONNX Runtime Web WASM operations (load, assess, dispose).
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

// Fetch THROUGH Cache Storage so lib/model-cache.js (which scans caches for
// "/opencv/face_image_quality_assessment_ediffiqa/") sees it -> auto-init on a returning visit,
// honest Download on first visit, and the per-model "Clear cached model" control all work.
async function fetchCached(url, cache, onChunk, myEpoch) {
  const hit = await cache.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const net = await fetch(url);
  if (!net.ok || !net.body) throw new Error(`fetch failed (${net.status}) for ${url}`);
  const total = Number(net.headers.get("content-length")) || 0;
  const reader = net.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    if (myEpoch !== loadEpoch) {
      try {
        await reader.cancel();
      } catch { /* ignore */ }
      throw makeCancelError("Model download cancelled by dispose or newer load");
    }
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onChunk?.(received, total);
  }
  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    buf.set(c, off);
    off += c.length;
  }
  await cache.put(
    url,
    new Response(buf, {
      headers: { "content-length": String(received), "content-type": "application/octet-stream" },
    }),
  );
  return buf;
}

async function disposeLoaded() {
  loadingPromise = null;
  const prevSession = session;
  session = null;
  inName = null;
  outName = null;
  if (prevSession) {
    try {
      await prevSession.release?.();
    } catch { /* ignore release errors */ }
  }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (session) {
    if (emitReady) post({ type: "ready", device: "wasm", inName, outName });
    return { session, inName, outName };
  }
  if (loadingPromise) {
    const res = await loadingPromise;
    if (emitReady && session) post({ type: "ready", device: "wasm", inName, outName });
    return res;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const ortMod = ort || (await import(ORT_URL));
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("eDifFIQA load cancelled before runtime init");
    }
    ort = ortMod;
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1; // single-threaded WASM works everywhere regardless of COOP/COEP
    const cache = await caches.open(CACHE_NAME);
    const modelBytes = await fetchCached(
      MODEL_URL,
      cache,
      (r, t) => {
        if (t && myEpoch === loadEpoch) {
          post({ type: "progress", p: { status: "progress", progress: (r / t) * 98 } });
        }
      },
      myEpoch,
    );
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("eDifFIQA load cancelled after weight fetch");
    }
    const created = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
    if (myEpoch !== loadEpoch) {
      try {
        await created.release?.();
      } catch { /* ignore */ }
      throw makeCancelError("eDifFIQA load cancelled after session creation");
    }
    session = created;
    inName = session.inputNames[0];
    outName = session.outputNames[0];
    return { session, inName, outName };
  })();

  loadingPromise = task;
  try {
    const res = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({ type: "ready", device: "wasm", inName: res.inName, outName: res.outName });
    }
    return res;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

// Score a face crop (RGBA Uint8ClampedArray, already INxIN) -> scalar eDifFIQA quality score.
async function assess(id, rgba, reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Face quality assessment cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false });
  if (reqDisposeEpoch !== disposeEpoch || !session) {
    throw makeCancelError("Face quality assessment cancelled by dispose");
  }
  const t0 = performance.now();
  const N = IN * IN;
  const a = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    a[i] = rgba[i * 4] / 255;
    a[N + i] = rgba[i * 4 + 1] / 255;
    a[2 * N + i] = rgba[i * 4 + 2] / 255;
  }
  const inputTensor = new ort.Tensor("float32", a, [1, 3, IN, IN]);
  let outTensor = null;
  let score = 0;
  try {
    const res = await session.run({ [inName]: inputTensor });
    outTensor = res[outName];
    score = Number(outTensor?.data?.[0] ?? 0);
  } finally {
    try {
      inputTensor.dispose?.();
      outTensor?.dispose?.();
    } catch { /* ignore tensor disposal errors */ }
  }
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Face quality assessment cancelled by dispose");
  }
  post({
    type: "quality",
    id,
    score,
    ms: Math.round(performance.now() - t0),
    device: "wasm",
    inputShape: [1, 3, IN, IN],
    outputShape: [1, 1],
  });
}

self.addEventListener("message", async (e) => {
  const d = e.data || {};
  const { type, id } = d;
  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "assess") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => assess(id, d.crop, reqDisposeEpoch));
    } else if (type === "dispose") {
      // Synchronously invalidate any in-flight load/assess before enqueuing final session release.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
