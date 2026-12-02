// Dedicated Stage 2 Web Worker — PaddlePaddle/PP-OCRv6_small_rec_onnx (SVTR/LCNetV4 CTC Recognizer)
//
// Artifacts (Apache-2.0, official PaddlePaddle ONNX export, 21.31 MB decimal total):
//   - inference.onnx (21,159,378 B): input "x" [1, 3, 48, W] BGR (v/255 - 0.5)/0.5 float32
//                                    output "fetch_name_0" [1, T, 18710] CTC probabilities
//   - inference.yml  (150,579 B):    18,708-character multilingual dictionary (18,710 vocab incl. blank + space)
//
// Runtime: isolated allowlisted onnxruntime-web@1.21.0 CPU WASM EP (ort.env.logLevel = "error",
//          logSeverityLevel: 3, single-threaded, independent lifecycle from Stage 1 detector).
// Caching: exact Hugging Face resolve URLs in Cache Storage ("pp-ocrv6-small-rec-onnx-cache") so
//          ../../lib/model-cache.js tracks Stage 2 independently of Stage 1.

import {
  decodeCtcLogits,
  DEVICE,
  DTYPE,
  parsePaddleCharacterDict,
  preprocessRecRgbaToBgrChw,
  REC_EXACT_MB,
  REC_ONNX_BYTES,
  REC_ONNX_FILE,
  REC_ONNX_URL,
  REC_SIZE_MB,
  REC_YML_BYTES,
  REC_YML_FILE,
  REC_YML_URL,
} from "./ppocr-det-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "pp-ocrv6-small-rec-onnx-cache";

let ort = null;
let recSession = null;
let recInputName = "x";
let recOutputName = "fetch_name_0";
let charset = null;
let loadPromise = null;
let activeAbortController = null;

let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  if (transfer.length) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

function makeCancelError(message = "PP-OCRv6 recognizer operation cancelled by dispose/reload epoch") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) ?? -Infinity;
  const done = p.total > 0 && p.loaded >= p.total;
  if (done || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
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

async function fetchCachedArtifact({
  url,
  fileLabel,
  defaultBytes,
  contentType,
  myLoadEpoch,
  myDisposeEpoch,
  signal,
}) {
  let cache = null;
  try {
    if ("caches" in self) {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const ab = await hit.arrayBuffer();
        assertEpoch(myLoadEpoch, myDisposeEpoch);
        postProgress({
          status: "done",
          file: fileLabel,
          name: fileLabel,
          total: ab.byteLength || defaultBytes,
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
    throw new Error(`PP-OCRv6 recognizer artifact fetch failed (${fileLabel}: HTTP ${resp.status})`);
  }
  const fileTotal = Number(resp.headers.get("content-length")) || defaultBytes;
  postProgress({
    status: "download",
    file: fileLabel,
    name: fileLabel,
    total: fileTotal,
  });

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await reader.cancel();
      } catch {
        // Ignore cancellation error
      }
      throw makeCancelError("PP-OCRv6 recognizer download cancelled");
    }
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    postProgress({
      status: "progress",
      file: fileLabel,
      name: fileLabel,
      loaded: received,
      total: fileTotal,
      progress: fileTotal > 0 ? Math.min(100, (received / fileTotal) * 100) : 0,
    });
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }

  assertEpoch(myLoadEpoch, myDisposeEpoch);
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(merged.slice(), {
          status: 200,
          headers: {
            "content-type": contentType,
            "content-length": String(received),
          },
        }),
      );
    } catch {
      // Best-effort Cache Storage write
    }
  }

  postProgress({
    status: "done",
    file: fileLabel,
    name: fileLabel,
    loaded: received,
    total: received || fileTotal,
  });
  return merged;
}

async function releaseSession() {
  if (activeAbortController) {
    try {
      activeAbortController.abort(makeCancelError());
    } catch {
      // Ignore abort errors
    }
    activeAbortController = null;
  }
  const prev = recSession;
  recSession = null;
  charset = null;
  loadPromise = null;
  try {
    await prev?.release?.();
  } catch {
    // Ignore ORT release errors
  }
}

export async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError();
  if (recSession && charset) {
    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: REC_SIZE_MB,
      exactMB: REC_EXACT_MB,
      vocabSize: charset.length,
      dictChars: charset.length - 2,
      inputName: recInputName,
      outputName: recOutputName,
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const ac = new AbortController();
  activeAbortController = ac;

  const task = (async () => {
    const t0 = performance.now();
    if (!ort) {
      ort = await importWithRetry(ORT_URL);
      ort.env.logLevel = "error";
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
    }
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    postProgress({
      status: "initiate",
      file: REC_ONNX_FILE,
      name: REC_ONNX_FILE,
      total: REC_ONNX_BYTES,
    });
    postProgress({
      status: "initiate",
      file: REC_YML_FILE,
      name: REC_YML_FILE,
      total: REC_YML_BYTES,
    });

    const [onnxBytes, ymlBytes] = await Promise.all([
      fetchCachedArtifact({
        url: REC_ONNX_URL,
        fileLabel: REC_ONNX_FILE,
        defaultBytes: REC_ONNX_BYTES,
        contentType: "application/octet-stream",
        myLoadEpoch,
        myDisposeEpoch,
        signal: ac.signal,
      }),
      fetchCachedArtifact({
        url: REC_YML_URL,
        fileLabel: REC_YML_FILE,
        defaultBytes: REC_YML_BYTES,
        contentType: "text/yaml; charset=utf-8",
        myLoadEpoch,
        myDisposeEpoch,
        signal: ac.signal,
      }),
    ]);

    assertEpoch(myLoadEpoch, myDisposeEpoch);
    const parsedCharset = parsePaddleCharacterDict(new TextDecoder("utf-8").decode(ymlBytes));

    const nextSess = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
      logSeverityLevel: 3,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await nextSess?.release?.();
      } catch {
        // Ignore teardown error
      }
      throw makeCancelError();
    }

    recSession = nextSess;
    recInputName = nextSess.inputNames[0] || "x";
    recOutputName = nextSess.outputNames[0] || "fetch_name_0";
    charset = parsedCharset;
    if (activeAbortController === ac) activeAbortController = null;

    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: REC_SIZE_MB,
      exactMB: REC_EXACT_MB,
      loadMs: Math.round(performance.now() - t0),
      vocabSize: parsedCharset.length,
      dictChars: parsedCharset.length - 2,
      inputName: recInputName,
      outputName: recOutputName,
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

export async function runRecognizeCrops(msg, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  if (reqDisposeEpoch !== disposeEpoch || !recSession || !charset) throw makeCancelError();

  const crops = Array.isArray(msg.crops) ? msg.crops : [];
  const minRecScore = Number(msg.minRecScore ?? 0.25);
  const tAll = performance.now();
  const results = [];
  let totalNan = 0;

  for (const crop of crops) {
    if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError();
    const w = Number(crop.width);
    const h = Number(crop.height);
    const rgba = new Uint8ClampedArray(crop.rgbaBuffer);
    const chw = preprocessRecRgbaToBgrChw(rgba, w, h);

    let recTensor = null;
    let recOutMap = null;
    const t0 = performance.now();
    try {
      recTensor = new ort.Tensor("float32", chw, [1, 3, h, w]);
      recOutMap = await recSession.run({ [recInputName]: recTensor });
      const out = recOutMap[recOutputName];
      const decoded = decodeCtcLogits(out.data, out.dims[1], out.dims[2], charset);
      totalNan += decoded.nanCount;
      results.push({
        boxIndex: crop.boxIndex,
        text: decoded.text,
        recScore: decoded.recScore,
        passedScore: decoded.text.length > 0 && decoded.recScore >= minRecScore,
        charCount: decoded.charCount,
        timesteps: out.dims[1],
        vocabSize: out.dims[2],
        recMs: Math.max(1, Math.round(performance.now() - t0)),
        nanCount: decoded.nanCount,
      });
    } finally {
      try {
        recTensor?.dispose?.();
      } catch {
        // Ignore tensor disposal error
      }
      if (recOutMap) {
        for (const t of Object.values(recOutMap)) {
          try {
            t?.dispose?.();
          } catch {
            // Ignore tensor disposal error
          }
        }
      }
    }
  }

  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError();
  post({
    type: "recResult",
    id: msg.id ?? null,
    results,
    totalRecMs: Math.max(1, Math.round(performance.now() - tAll)),
    nanCount: totalNan,
    vocabSize: charset.length,
    device: DEVICE,
    dtype: DTYPE,
  });
}

self.addEventListener("message", (event) => {
  const msg = event.data || {};

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    loadPromise = null;
    if (activeAbortController) {
      try {
        activeAbortController.abort(makeCancelError());
      } catch {
        // Ignore abort errors
      }
      activeAbortController = null;
    }
    enqueueOp(async () => {
      await releaseSession();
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
          message: String(err?.message || err || "PP-OCRv6 recognizer load failed"),
        });
      }
    });
    return;
  }

  if (msg.type === "recognizeCrops") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await runRecognizeCrops(msg, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: msg.id ?? null,
          message: String(err?.message || err || "PP-OCRv6 recognizer inference failed"),
        });
      }
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
