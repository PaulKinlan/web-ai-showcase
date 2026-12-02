// Dedicated Web Worker — PaddlePaddle/PP-OCRv6_small_det_onnx (DBNet Text-Line Detector)
//
// Artifacts (Apache-2.0, official PaddlePaddle ONNX export, 9.88 MB decimal total):
//   - inference.onnx (9,880,512 B): input "x" [1, 3, H, W] BGR ImageNet-normalized float32
//                                   output "fetch_name_0" [1, 1, H, W] DBNet probability map
//   - inference.yml  (885 B):       official DBPostProcess defaults (thresh 0.2, box_thresh 0.45, unclip_ratio 1.4)
//
// Runtime: isolated allowlisted onnxruntime-web@1.21.0 CPU WASM EP (ort.env.logLevel = "error",
//          logSeverityLevel: 3, single-threaded, zero SharedArrayBuffer requirement).
// Caching: exact Hugging Face resolve URLs in Cache Storage ("pp-ocrv6-small-det-onnx-cache") so
//          ../../lib/model-cache.js validates integrity and auto-initializes repeat visits.

import {
  decodeDbProbabilityMap,
  DET_DEFAULT_BOX_THRESH,
  DET_DEFAULT_MEAN,
  DET_DEFAULT_STD,
  DET_DEFAULT_THRESH,
  DET_DEFAULT_UNCLIP_RATIO,
  DET_EXACT_MB,
  DET_ONNX_BYTES,
  DET_ONNX_FILE,
  DET_ONNX_URL,
  DET_SIZE_MB,
  DET_YML_BYTES,
  DET_YML_FILE,
  DET_YML_URL,
  DEVICE,
  DTYPE,
  parseDetInferenceYaml,
  preprocessDetRgbaToBgrChw,
} from "./ppocr-det-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "pp-ocrv6-small-det-onnx-cache";

let ort = null;
let detSession = null;
let detInputName = "x";
let detOutputName = "fetch_name_0";
let yamlConfig = null;
let loadPromise = null;
let activeAbortController = null;

// Separate loadEpoch and disposeEpoch counters keep Release-from-memory teardowns leak-free
// and suppress spurious errors from superseded/cancelled work.
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  if (transfer.length) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

function makeCancelError(message = "PP-OCRv6 detector operation cancelled by dispose/reload epoch") {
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
    throw new Error(`PP-OCRv6 detector artifact fetch failed (${fileLabel}: HTTP ${resp.status})`);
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
        // Ignore stream cancellation error
      }
      throw makeCancelError("PP-OCRv6 detector download cancelled");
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
      // Best-effort Cache Storage write (quota/private-mode safe)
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
  const prev = detSession;
  detSession = null;
  yamlConfig = null;
  loadPromise = null;
  try {
    await prev?.release?.();
  } catch {
    // Ignore ORT release errors
  }
}

export async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError();
  if (detSession && yamlConfig) {
    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: DET_SIZE_MB,
      exactMB: DET_EXACT_MB,
      inputName: detInputName,
      outputName: detOutputName,
      yamlDefaults: yamlConfig,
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

    // Emit per-file initiate events up-front so download-tracker knows exact total bytes (never doubled)
    postProgress({
      status: "initiate",
      file: DET_ONNX_FILE,
      name: DET_ONNX_FILE,
      total: DET_ONNX_BYTES,
    });
    postProgress({
      status: "initiate",
      file: DET_YML_FILE,
      name: DET_YML_FILE,
      total: DET_YML_BYTES,
    });

    const [onnxBytes, ymlBytes] = await Promise.all([
      fetchCachedArtifact({
        url: DET_ONNX_URL,
        fileLabel: DET_ONNX_FILE,
        defaultBytes: DET_ONNX_BYTES,
        contentType: "application/octet-stream",
        myLoadEpoch,
        myDisposeEpoch,
        signal: ac.signal,
      }),
      fetchCachedArtifact({
        url: DET_YML_URL,
        fileLabel: DET_YML_FILE,
        defaultBytes: DET_YML_BYTES,
        contentType: "text/yaml; charset=utf-8",
        myLoadEpoch,
        myDisposeEpoch,
        signal: ac.signal,
      }),
    ]);

    assertEpoch(myLoadEpoch, myDisposeEpoch);
    const parsedYml = parseDetInferenceYaml(new TextDecoder("utf-8").decode(ymlBytes));

    const nextSess = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
      logSeverityLevel: 3,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await nextSess?.release?.();
      } catch {
        // Ignore teardown error on cancelled load
      }
      throw makeCancelError();
    }

    detSession = nextSess;
    detInputName = nextSess.inputNames[0] || "x";
    detOutputName = nextSess.outputNames[0] || "fetch_name_0";
    yamlConfig = parsedYml;
    if (activeAbortController === ac) activeAbortController = null;

    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: DET_SIZE_MB,
      exactMB: DET_EXACT_MB,
      loadMs: Math.round(performance.now() - t0),
      inputName: detInputName,
      outputName: detOutputName,
      yamlDefaults: parsedYml,
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

export async function runDetect(msg, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  if (reqDisposeEpoch !== disposeEpoch || !detSession) throw makeCancelError();

  const nw = Number(msg.nw);
  const nh = Number(msg.nh);
  const origWidth = Number(msg.origWidth || nw);
  const origHeight = Number(msg.origHeight || nh);
  const opts = msg.opts || {};

  const rgba = new Uint8ClampedArray(msg.rgbaBuffer);
  const mean = yamlConfig?.mean || DET_DEFAULT_MEAN;
  const std = yamlConfig?.std || DET_DEFAULT_STD;
  const chw = preprocessDetRgbaToBgrChw(rgba, nw, nh, mean, std);

  let detTensor = null;
  let detResults = null;
  let probCopy = null;
  let outDims = null;
  const t0 = performance.now();
  try {
    detTensor = new ort.Tensor("float32", chw, [1, 3, nh, nw]);
    detResults = await detSession.run({ [detInputName]: detTensor });
    const detOut = detResults[detOutputName];
    outDims = [...detOut.dims];
    probCopy = new Float32Array(detOut.data);
  } finally {
    try {
      detTensor?.dispose?.();
    } catch {
      // Ignore tensor disposal error
    }
    if (detResults) {
      for (const t of Object.values(detResults)) {
        try {
          t?.dispose?.();
        } catch {
          // Ignore tensor disposal error
        }
      }
    }
  }
  const detMs = Math.max(1, Math.round(performance.now() - t0));
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError();

  const decoded = decodeDbProbabilityMap(
    probCopy,
    nw,
    nh,
    {
      thresh: opts.thresh ?? opts.detThresh ?? yamlConfig?.thresh ?? DET_DEFAULT_THRESH,
      boxThresh: opts.boxThresh ?? yamlConfig?.boxThresh ?? DET_DEFAULT_BOX_THRESH,
      unclipRatio: opts.unclipRatio ?? yamlConfig?.unclipRatio ?? DET_DEFAULT_UNCLIP_RATIO,
      minPixels: opts.minPixels ?? 6,
      minSidePx: opts.minSidePx ?? 5,
    },
    origWidth,
    origHeight,
  );

  post(
    {
      type: "result",
      id: msg.id ?? null,
      nw,
      nh,
      origWidth,
      origHeight,
      outDims,
      detMs,
      device: DEVICE,
      dtype: DTYPE,
      boxes: decoded.boxes,
      rawComponentCount: decoded.rawComponentCount,
      filteredSmallCount: decoded.filteredSmallCount,
      filteredLowScoreCount: decoded.filteredLowScoreCount,
      meanBoxScore: decoded.meanBoxScore,
      meanBoxAreaPx: decoded.meanBoxAreaPx,
      probStats: decoded.probStats,
      params: decoded.params,
      nanCount: decoded.nanCount,
      probBuffer: probCopy.buffer,
    },
    [probCopy.buffer],
  );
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
          message: String(err?.message || err || "PP-OCRv6 detector load failed"),
        });
      }
    });
    return;
  }

  if (msg.type === "detect") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await runDetect(msg, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: msg.id ?? null,
          message: String(err?.message || err || "PP-OCRv6 detector inference failed"),
        });
      }
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
