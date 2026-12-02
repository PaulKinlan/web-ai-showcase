// Dedicated Module Web Worker for PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx (Document Orientation).
//
// Artifacts (6.8 MB decimal total, Apache-2.0, CPU WASM — universal, zero WebGPU required):
//   - inference.onnx (6,788,069 B fp32 · input x [1, 3, 224, 224] -> output fetch_name_0 [1, 4])
//   - inference.yml  (766 B PaddleX PreProcess / PostProcess label_list ['0', '90', '180', '270'])
//
// Runtime:  isolated allowlisted onnxruntime-web@1.21.0 CPU WebAssembly EP
//           (ort.env.logLevel = 'error', session logSeverityLevel: 3 — zero benign graph notices)
// Caching:  Cache Storage ("pp-lcnet-doc-ori-onnx-cache") keyed by exact Hugging Face resolve URLs
//           so ../../lib/model-cache.js detects cached files for warm auto-init & Clear Cache.
// Progress: Clean per-file initiate / download / progress / done events matching lib/download-tracker.mjs
//           so each file reports ONLY its own bytes (never doubling aggregate byte totals).

import {
  analyzeOrientationScores,
  computeResizeAndCropPlan,
  CROP_SIZE,
  DEVICE,
  DTYPE,
  INPUT_NAME,
  MODEL_SIZE_MB,
  ONNX_BYTES,
  ONNX_FILE,
  ONNX_URL,
  ORIENTATION_ANGLES,
  OUTPUT_NAME,
  parseOrientationLabels,
  RESIZE_SHORT,
  rgbaToBgrImageNetCHW,
  YML_BYTES,
  YML_FILE,
  YML_URL,
} from "./doc-ori-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "pp-lcnet-doc-ori-onnx-cache";

let ort = null;
let session = null;
let inputName = INPUT_NAME;
let outputName = OUTPUT_NAME;
let labelAngles = [...ORIENTATION_ANGLES];
let loadPromise = null;
let activeAbortController = null;

// Separate loadEpoch and disposeEpoch counters keep Release -> Reload race-free and suppress
// spurious error banners when an in-flight load or inference is cancelled by disposal.
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  if (typeof self === "undefined" || typeof self.postMessage !== "function") return;
  if (transfer.length) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

function makeCancelledError() {
  const err = new Error("PP-LCNet operation cancelled by dispose/reload epoch");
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
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 600 * (i + 1)));
    }
  }
  throw lastErr;
}

const lastProgressAt = new Map();

function postPerFileProgress(evt) {
  const key = String(evt.file || evt.name || "");
  if (evt.status !== "progress") {
    lastProgressAt.delete(key);
    post({ type: "progress", p: evt });
    return;
  }
  const now = performance.now();
  const prev = lastProgressAt.get(key) ?? -Infinity;
  const isComplete = evt.total > 0 && evt.loaded >= evt.total;
  if (isComplete || now - prev >= 100) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p: evt });
  }
}

export async function fetchCachedArtifact({
  url,
  fileLabel,
  defaultTotal,
  contentType = "application/octet-stream",
  signal,
  onEvent = postPerFileProgress,
  checkEpoch = null,
}) {
  let cache = null;
  try {
    if (typeof caches !== "undefined") {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const ab = await hit.arrayBuffer();
        checkEpoch?.();
        const bytes = ab.byteLength || defaultTotal;
        onEvent({
          status: "done",
          file: fileLabel,
          name: fileLabel,
          total: bytes,
        });
        return new Uint8Array(ab);
      }
    }
  } catch (err) {
    if (err?.cancelledByEpoch) throw err;
    cache = null;
  }

  const resp = await fetch(url, { signal });
  if (!resp.ok || !resp.body) {
    throw new Error(`Failed to fetch ${fileLabel} (HTTP ${resp.status})`);
  }

  const fileTotal = Number(resp.headers.get("content-length")) || defaultTotal;
  onEvent({
    status: "download",
    file: fileLabel,
    name: fileLabel,
    total: fileTotal,
  });

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;

  for (;;) {
    const { done, value } = await reader.read();
    checkEpoch?.();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onEvent({
      status: "progress",
      file: fileLabel,
      name: fileLabel,
      loaded: received,
      total: fileTotal || received,
      progress: fileTotal > 0 ? Math.min(100, (received / fileTotal) * 100) : 0,
    });
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  checkEpoch?.();
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(merged, {
          status: 200,
          headers: {
            "content-length": String(received),
            "content-type": contentType,
          },
        }),
      );
    } catch {
      // Cache quota or private-mode error must not prevent live inference.
    }
  }

  onEvent({
    status: "done",
    file: fileLabel,
    name: fileLabel,
    loaded: received,
    total: received || fileTotal,
    progress: 100,
  });
  return merged;
}

async function releaseSession() {
  if (activeAbortController) {
    try {
      activeAbortController.abort(makeCancelledError());
    } catch {
      /* ignore */
    }
    activeAbortController = null;
  }
  const prev = session;
  session = null;
  if (prev) {
    try {
      await prev.release?.();
    } catch {
      /* session already released */
    }
  }
}

async function ensureLoaded(reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (session) {
    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: MODEL_SIZE_MB,
      inputName,
      outputName,
      labels: [...labelAngles],
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = disposeEpoch;
  const ac = new AbortController();
  activeAbortController = ac;
  const checkEpoch = () => assertEpoch(myLoadEpoch, myDisposeEpoch);

  const task = (async () => {
    if (!ort) {
      ort = await importWithRetry(ORT_URL);
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      // Suppress benign ORT CleanUnusedInitializersAndNodeArgs notices so console stays 0-error clean.
      ort.env.logLevel = "error";
    }
    checkEpoch();

    // Seed both required files upfront with their exact individual byte counts so download-tracker
    // establishes an accurate 6,788,835 B denominator without ever doubling totals.
    postPerFileProgress({
      status: "initiate",
      file: ONNX_FILE,
      name: ONNX_FILE,
      total: ONNX_BYTES,
    });
    postPerFileProgress({
      status: "initiate",
      file: YML_FILE,
      name: YML_FILE,
      total: YML_BYTES,
    });

    const [onnxBytes, ymlBytes] = await Promise.all([
      fetchCachedArtifact({
        url: ONNX_URL,
        fileLabel: ONNX_FILE,
        defaultTotal: ONNX_BYTES,
        contentType: "application/octet-stream",
        signal: ac.signal,
        checkEpoch,
      }),
      fetchCachedArtifact({
        url: YML_URL,
        fileLabel: YML_FILE,
        defaultTotal: YML_BYTES,
        contentType: "text/yaml; charset=utf-8",
        signal: ac.signal,
        checkEpoch,
      }),
    ]);

    checkEpoch();
    const ymlText = new TextDecoder("utf-8").decode(ymlBytes);
    labelAngles = parseOrientationLabels(ymlText);

    const tInit = performance.now();
    const created = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
      logSeverityLevel: 3,
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      await created.release?.().catch(() => {});
      throw makeCancelledError();
    }

    session = created;
    inputName = session.inputNames[0] || INPUT_NAME;
    outputName = session.outputNames[0] || OUTPUT_NAME;
    const initMs = Math.round(performance.now() - tInit);

    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: MODEL_SIZE_MB,
      initMs,
      inputName,
      outputName,
      labels: [...labelAngles],
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
    if (activeAbortController === ac) activeAbortController = null;
  }
}

function preprocessBitmap(bitmap, opts = {}) {
  const plan = computeResizeAndCropPlan(bitmap.width, bitmap.height, {
    resizeShort: opts.resizeShort ?? RESIZE_SHORT,
    cropSize: opts.cropSize ?? CROP_SIZE,
    cropMode: opts.cropMode ?? "center",
    stretchToSquare: Boolean(opts.stretchToSquare),
  });

  const resized = new OffscreenCanvas(plan.resizedWidth, plan.resizedHeight);
  const rctx = resized.getContext("2d", { willReadFrequently: true });
  rctx.drawImage(bitmap, 0, 0, bitmap.width, bitmap.height, 0, 0, plan.resizedWidth, plan.resizedHeight);

  const cropped = new OffscreenCanvas(plan.cropSize, plan.cropSize);
  const cctx = cropped.getContext("2d", { willReadFrequently: true });
  cctx.drawImage(
    resized,
    plan.cropX,
    plan.cropY,
    plan.cropSize,
    plan.cropSize,
    0,
    0,
    plan.cropSize,
    plan.cropSize,
  );

  const { data } = cctx.getImageData(0, 0, plan.cropSize, plan.cropSize);
  const chw = rgbaToBgrImageNetCHW(data, plan.cropSize, plan.cropSize);
  return {
    chw,
    plan,
    cropRgba: opts.returnCropPreview ? new Uint8ClampedArray(data) : null,
  };
}

async function classifyOrientation(msg, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  if (reqDisposeEpoch !== disposeEpoch || !session) throw makeCancelledError();

  const bitmap = msg.bitmap;
  if (!bitmap) {
    throw new Error("Missing ImageBitmap for PP-LCNet orientation classification.");
  }

  const t0 = performance.now();
  let prep;
  try {
    prep = preprocessBitmap(bitmap, msg.opts || {});
  } finally {
    try {
      bitmap.close?.();
    } catch {
      /* already closed */
    }
  }

  const tensor = new ort.Tensor("float32", prep.chw, [1, 3, prep.plan.cropSize, prep.plan.cropSize]);
  let outputs = null;
  try {
    outputs = await session.run({ [inputName]: tensor });
    if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
    const outTensor = outputs[outputName];
    const raw = outTensor?.data;
    const ms = Math.round(performance.now() - t0);
    if (!raw || raw.length < 4) {
      throw new Error("PP-LCNet returned an unexpected output tensor shape.");
    }

    const analysis = analyzeOrientationScores(raw, labelAngles);
    if (analysis.nanCount > 0) {
      throw new Error(`PP-LCNet produced ${analysis.nanCount} non-finite orientation scores.`);
    }

    const payload = {
      type: "result",
      id: msg.id,
      predictedAngle: analysis.predictedAngle,
      correctionCW: analysis.correctionCW,
      confidence: analysis.confidence,
      secondBestAngle: analysis.secondBestAngle,
      secondBestConfidence: analysis.secondBestConfidence,
      margin: analysis.margin,
      entropyNorm: analysis.entropyNorm,
      scores: analysis.scores,
      rawValues: Array.from(raw.slice(0, 4), (v) => Number(Number(v).toFixed(6))),
      alreadyNormalized: analysis.alreadyNormalized,
      nanCount: analysis.nanCount,
      inputShape: [1, 3, prep.plan.cropSize, prep.plan.cropSize],
      outputShape: outTensor?.dims ? [...outTensor.dims] : [1, 4],
      plan: prep.plan,
      ms,
      device: DEVICE,
      dtype: DTYPE,
    };

    const transfer = [];
    if (prep.cropRgba) {
      payload.cropRgba = prep.cropRgba;
      transfer.push(prep.cropRgba.buffer);
    }
    post(payload, transfer);
  } finally {
    try {
      tensor.dispose?.();
    } catch {
      /* ignore */
    }
    if (outputs) {
      for (const t of Object.values(outputs)) {
        try {
          t?.dispose?.();
        } catch {
          /* ignore */
        }
      }
    }
  }
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", (e) => {
    const msg = e.data || {};

    if (msg.type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      enqueueOp(async () => {
        await releaseSession();
        post({ type: "disposed" });
      });
      return;
    }

    const reqDisposeEpoch = disposeEpoch;
    if (msg.type === "load") {
      enqueueOp(async () => {
        try {
          const info = await ensureLoaded(reqDisposeEpoch);
          if (reqDisposeEpoch === disposeEpoch) {
            post({ type: "ready", ...info });
          }
        } catch (err) {
          if (err?.cancelledByEpoch) return;
          post({
            type: "error",
            id: msg.id ?? null,
            message: String(err?.message ?? err),
          });
        }
      });
      return;
    }

    if (msg.type === "classify") {
      enqueueOp(async () => {
        try {
          await classifyOrientation(msg, reqDisposeEpoch);
        } catch (err) {
          if (msg.bitmap) {
            try {
              msg.bitmap.close?.();
            } catch {
              /* ignore */
            }
          }
          if (err?.cancelledByEpoch) return;
          post({
            type: "error",
            id: msg.id ?? null,
            message: String(err?.message ?? err),
          });
        }
      });
    }
  });
}

import "../../lib/cos-worker-bridge.mjs";
