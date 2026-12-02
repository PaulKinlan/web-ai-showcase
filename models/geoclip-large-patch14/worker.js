// GeoCLIP ViT-L/14 (Xenova/geoclip-large-patch14, MIT) Dedicated Web Worker.
//
// Artifacts (208.1 MB decimal total, CPU WASM — universal, zero WebGPU required):
//   - onnx/location_model_int8.onnx  (9.52 MB int8 · [N, 2] -> [N, 512])
//   - onnx/vision_model_q4.onnx      (198.56 MB q4 · [1, 3, 224, 224] -> [1, 512])
//
// Runtime:  onnxruntime-web@1.21.0 CPU WebAssembly EP
// Caching:  Resumable Range + SHA-256 verified downloads via ../../lib/model-download.js,
//           stored in Cache Storage ("geoclip-onnx-cache") under exact Hugging Face resolve URLs
//           so ../../lib/model-cache.js auto-initialises on repeat visits and Clear Cache works cleanly.

import { downloadModelFile } from "../../lib/model-download.js";
import {
  CLIP_IMAGE_SIZE,
  countNonFinite,
  DEVICE,
  DTYPE,
  EMBED_DIM,
  GEO_GALLERY,
  GEOCLIP_LOGIT_SCALE,
  l2Normalize,
  LOCATION_FILE,
  LOCATION_SIZE_MB,
  LOCATION_URL,
  MODEL_ID,
  MODEL_SIZE_MB,
  rankGalleryMatches,
  vectorL2Norm,
  VISION_FILE,
  VISION_SIZE_MB,
  VISION_URL,
} from "./geoclip-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "geoclip-onnx-cache";

let ort = null;
let locationSession = null;
let visionSession = null;
let galleryMatrix = null;
let galleryEncodeMs = 0;
let lastImageEmbed = null;
let loadPromise = null;
let activeAbortController = null;

// Separate loadEpoch and disposeEpoch counters prevent stale loads/runs after Release from memory
// from leaking orphan ORT sessions or posting spurious errors (cancelledByEpoch suppression).
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  if (transfer.length) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

function makeCancelledError() {
  const err = new Error("GeoCLIP operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  err.isDisposed = true;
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
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 700 * (i + 1)));
    }
  }
  throw lastErr;
}

const lastProgressAt = new Map();
function emitProgress(file, status, loaded, total) {
  const now = performance.now();
  const prev = lastProgressAt.get(file) || 0;
  const done = status !== "progress" || (total > 0 && loaded >= total);
  if (!done && now - prev < 150) return;
  lastProgressAt.set(file, now);
  const progress = total > 0 ? Math.min(100, (loaded / total) * 100) : 0;
  post({
    type: "progress",
    p: {
      status,
      name: MODEL_ID,
      file,
      loaded,
      total,
      progress,
    },
  });
}

async function fetchCachedOnnx(url, fileLabel, expectedMB, myLoadEpoch, myDisposeEpoch, signal) {
  const expectedBytes = Math.round(expectedMB * 1e6);
  emitProgress(fileLabel, "initiate", 0, expectedBytes);

  let cache = null;
  try {
    if ("caches" in self) {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const ab = await hit.arrayBuffer();
        assertEpoch(myLoadEpoch, myDisposeEpoch);
        emitProgress(fileLabel, "progress", ab.byteLength, ab.byteLength);
        emitProgress(fileLabel, "done", ab.byteLength, ab.byteLength);
        return new Uint8Array(ab);
      }
    }
  } catch (err) {
    if (err?.cancelledByEpoch) throw err;
    cache = null;
  }

  const dl = await downloadModelFile({
    url,
    signal,
    deferCleanup: true,
    onProgress: (p) => {
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
      const loaded = Number(p.receivedBytes ?? p.loaded ?? 0);
      const total = Number(p.total || expectedBytes);
      emitProgress(fileLabel, "progress", loaded, total);
    },
  });

  assertEpoch(myLoadEpoch, myDisposeEpoch);
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(dl.blob, {
          status: 200,
          headers: {
            "Content-Length": String(dl.bytes),
            "Content-Type": "application/octet-stream",
          },
        }),
      );
      await dl.cleanup();
    } catch {
      // Cache write failure is non-fatal; keep bytes for current session.
    }
  } else {
    await dl.cleanup().catch(() => {});
  }

  emitProgress(fileLabel, "done", dl.bytes, dl.bytes);
  const ab = await dl.blob.arrayBuffer();
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  return new Uint8Array(ab);
}

/** Encode all 180 global coordinates into an L2-normalized [180, 512] Float32 matrix. */
async function encodeGalleryMatrix(session) {
  const count = GEO_GALLERY.length;
  const coords = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    coords[i * 2] = GEO_GALLERY[i].lat;
    coords[i * 2 + 1] = GEO_GALLERY[i].lon;
  }
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const tensor = new ort.Tensor("float32", coords, [count, 2]);
  let out = null;
  try {
    const t0 = performance.now();
    out = await session.run({ [inputName]: tensor });
    const elapsed = Math.round(performance.now() - t0);
    const emb = out[outputName];
    const nanCount = countNonFinite(emb.data);
    if (nanCount > 0) {
      throw new Error(`GeoCLIP location encoder produced ${nanCount} non-finite values`);
    }
    const dim = emb.dims[1] || EMBED_DIM;
    const matrix = new Float32Array(count * dim);
    for (let i = 0; i < count; i++) {
      const slice = emb.data.subarray(i * dim, (i + 1) * dim);
      matrix.set(l2Normalize(slice), i * dim);
    }
    return { matrix, dim, elapsed, nanCount };
  } finally {
    try {
      tensor.dispose?.();
    } catch { /* ignore */ }
    if (out) {
      for (const t of Object.values(out)) {
        try {
          t?.dispose?.();
        } catch { /* ignore */ }
      }
    }
  }
}

async function releaseSessions() {
  if (activeAbortController) {
    try {
      activeAbortController.abort(makeCancelledError());
    } catch { /* ignore */ }
    activeAbortController = null;
  }
  const prevLoc = locationSession;
  const prevVis = visionSession;
  locationSession = null;
  visionSession = null;
  galleryMatrix = null;
  lastImageEmbed = null;
  try {
    await prevVis?.release?.();
  } catch { /* ignore */ }
  try {
    await prevLoc?.release?.();
  } catch { /* ignore */ }
}

async function ensureLoaded(reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (locationSession && visionSession && galleryMatrix) {
    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: MODEL_SIZE_MB,
      galleryCount: GEO_GALLERY.length,
      locationMs: galleryEncodeMs,
      embedDim: EMBED_DIM,
      locationInputNames: [...locationSession.inputNames],
      locationOutputNames: [...locationSession.outputNames],
      visionInputNames: [...visionSession.inputNames],
      visionOutputNames: [...visionSession.outputNames],
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = disposeEpoch;
  const ac = new AbortController();
  activeAbortController = ac;

  const task = (async () => {
    if (!ort) {
      ort = await importWithRetry(ORT_URL);
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
    }
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    // 1) Location encoder (9.52 MB int8 · Random Fourier Features + MLP)
    const locBytes = await fetchCachedOnnx(
      LOCATION_URL,
      LOCATION_FILE,
      LOCATION_SIZE_MB,
      myLoadEpoch,
      myDisposeEpoch,
      ac.signal,
    );
    const tLocInit = performance.now();
    const locSess = await ort.InferenceSession.create(locBytes, {
      executionProviders: ["wasm"],
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      await locSess.release?.().catch(() => {});
      throw makeCancelledError();
    }
    const locInitMs = Math.round(performance.now() - tLocInit);

    const encoded = await encodeGalleryMatrix(locSess);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    // 2) Vision encoder (198.56 MB q4 · CLIP ViT-L/14 + linear geo projection)
    const visBytes = await fetchCachedOnnx(
      VISION_URL,
      VISION_FILE,
      VISION_SIZE_MB,
      myLoadEpoch,
      myDisposeEpoch,
      ac.signal,
    );
    const tVisInit = performance.now();
    const visSess = await ort.InferenceSession.create(visBytes, {
      executionProviders: ["wasm"],
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      await visSess.release?.().catch(() => {});
      await locSess.release?.().catch(() => {});
      throw makeCancelledError();
    }
    const visInitMs = Math.round(performance.now() - tVisInit);

    locationSession = locSess;
    visionSession = visSess;
    galleryMatrix = encoded.matrix;
    galleryEncodeMs = encoded.elapsed;
    if (activeAbortController === ac) activeAbortController = null;

    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: MODEL_SIZE_MB,
      galleryCount: GEO_GALLERY.length,
      locationInitMs: locInitMs,
      locationMs: encoded.elapsed,
      visionInitMs: visInitMs,
      embedDim: encoded.dim,
      locationInputNames: [...locSess.inputNames],
      locationOutputNames: [...locSess.outputNames],
      visionInputNames: [...visSess.inputNames],
      visionOutputNames: [...visSess.outputNames],
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

/** Run vision_model_q4.onnx on a CLIP-normalized [1, 3, 224, 224] Float32 tensor and rank 180 anchors. */
async function runGeolocate(msg, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const chw = new Float32Array(msg.chwBuffer);
  const inputName = visionSession.inputNames[0];
  const outputName = visionSession.outputNames[0];
  const tensor = new ort.Tensor("float32", chw, [1, 3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE]);
  let out = null;
  try {
    const t0 = performance.now();
    out = await visionSession.run({ [inputName]: tensor });
    const visionMs = Math.round(performance.now() - t0);
    if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();

    const embTensor = out[outputName];
    const nanCount = countNonFinite(embTensor.data);
    if (nanCount > 0) {
      throw new Error(`GeoCLIP vision encoder produced ${nanCount} non-finite values`);
    }
    const rawL2Norm = Number(vectorL2Norm(embTensor.data).toFixed(4));
    const normImg = l2Normalize(embTensor.data);
    lastImageEmbed = normImg;

    const logitScale = Number.isFinite(msg.logitScale) ? msg.logitScale : GEOCLIP_LOGIT_SCALE;
    const { ranked, allCosines, entropyNorm, galleryCount, scale } = rankGalleryMatches(
      normImg,
      galleryMatrix,
      GEO_GALLERY,
      { topK: msg.topK || 15, logitScale },
    );

    const embedSample = Array.from(normImg.subarray(0, 64), (v) => Number(v.toFixed(4)));
    post({
      type: "result",
      id: msg.id ?? null,
      ranked,
      allCosines,
      entropyNorm,
      galleryCount,
      scale,
      visionMs,
      locMs: galleryEncodeMs,
      locationMs: galleryEncodeMs,
      nanCount,
      rawL2Norm,
      dims: [...embTensor.dims],
      embedSample,
    });
  } finally {
    try {
      tensor.dispose?.();
    } catch { /* ignore */ }
    if (out) {
      for (const t of Object.values(out)) {
        try {
          t?.dispose?.();
        } catch { /* ignore */ }
      }
    }
  }
}

/** Run location_model_int8.onnx on a single custom [lat, lon] coordinate against the active image embedding. */
async function runProbeCoord(msg, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!lastImageEmbed) {
    throw new Error("Run GeoCLIP on an image before probing custom coordinates.");
  }
  const lat = Math.max(-85, Math.min(85, Number(msg.lat)));
  const lon = Math.max(-180, Math.min(180, Number(msg.lon)));
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    throw new Error("Custom coordinate probe requires finite latitude and longitude values.");
  }
  const tensor = new ort.Tensor("float32", new Float32Array([lat, lon]), [1, 2]);
  let out = null;
  try {
    const t0 = performance.now();
    out = await locationSession.run({ [locationSession.inputNames[0]]: tensor });
    const probeMs = Math.round(performance.now() - t0);
    if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();

    const emb = out[locationSession.outputNames[0]];
    const nanCount = countNonFinite(emb.data);
    if (nanCount > 0) throw new Error("Custom coordinate probe returned NaN");
    const normLoc = l2Normalize(emb.data);
    let cosine = 0;
    for (let i = 0; i < normLoc.length; i++) cosine += normLoc[i] * lastImageEmbed[i];

    post({
      type: "probeResult",
      id: msg.id ?? null,
      lat: Number(lat.toFixed(4)),
      lon: Number(lon.toFixed(4)),
      cosine: Number(cosine.toFixed(4)),
      logit: Number((Math.exp(GEOCLIP_LOGIT_SCALE) * cosine).toFixed(3)),
      probeMs,
      nanCount,
    });
  } finally {
    try {
      tensor.dispose?.();
    } catch { /* ignore */ }
    if (out) {
      for (const t of Object.values(out)) {
        try {
          t?.dispose?.();
        } catch { /* ignore */ }
      }
    }
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data || {};

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    loadPromise = null;
    if (activeAbortController) {
      try {
        activeAbortController.abort(makeCancelledError());
      } catch { /* ignore */ }
      activeAbortController = null;
    }
    enqueueOp(async () => {
      await releaseSessions();
      post({ type: "disposed", id: msg.id ?? null });
    });
    return;
  }

  if (msg.type === "load") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        const info = await ensureLoaded(reqDisposeEpoch);
        if (reqDisposeEpoch !== disposeEpoch) return;
        post({ type: "ready", id: msg.id ?? null, ...info });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: msg.id ?? null,
          message: String(err?.message || err || "GeoCLIP load failed"),
        });
      }
    });
    return;
  }

  if (msg.type === "geolocate") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await runGeolocate(msg, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: msg.id ?? null,
          message: String(err?.message || err || "GeoCLIP inference failed"),
        });
      }
    });
    return;
  }

  if (msg.type === "probeCoord") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await runProbeCoord(msg, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: msg.id ?? null,
          message: String(err?.message || err || "Coordinate probe failed"),
        });
      }
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
