// Depth Anything V3 Small Web Worker — runs 5D ImageNet preprocessing, ONNX Runtime Web
// CPU WASM multi-view inference (with externalData sidecar), and depth/confidence/pose
// post-processing strictly off the main thread.
//
// Upstream repo: depth-anything/DA3-SMALL (Apache-2.0)
// ONNX weights:  onnx-community/depth-anything-v3-small
//                onnx/model.onnx (0.64 MB) + onnx/model.onnx_data (104.70 MB) = 105.34 MB fp32
// Runtime:       onnxruntime-web@1.21.0 CPU WASM + externalData (transformers.js pipeline
//                cannot load this repo because preprocessor_config.json is omitted).
// Tensor I/O:    pixel_values [B, S, 3, H, W] float32 (H, W multiples of 14) ->
//                predicted_depth [B, S, H, W], confidence [B, S, H, W],
//                intrinsics [B, S, 3, 3], extrinsics [B, S, 3, 4].

import {
  computeFieldStats,
  computeRelativePose,
  confidenceToColormapRgba,
  DEFAULT_RES,
  depthToColormapRgba,
  extractExtrinsicsPose,
  extractIntrinsicsInfo,
  MODEL_DATA_BYTES,
  MODEL_DATA_FILE,
  MODEL_GRAPH_BYTES,
  MODEL_GRAPH_FILE,
  preprocessRgbaViewsTo5D,
} from "./da3-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_ID = "onnx-community/depth-anything-v3-small";
const GRAPH_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${MODEL_GRAPH_FILE}`;
const DATA_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${MODEL_DATA_FILE}`;
const CACHE_NAME = "da3-small-onnx-cache";

let ort = null;
let session = null;
let loadPromise = null;

// Separate loadEpoch and disposeEpoch counters prevent stale loads/runs after Release from memory
// from leaking orphan ORT sessions or posting spurious errors (cancelledByEpoch suppression).
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all ONNX Runtime WASM session operations.
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  if (transfer && transfer.length) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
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

/**
 * Fetch and cache one Hugging Face artifact under its exact HF resolve URL in Cache Storage
 * so lib/model-cache.js detects both onnx/model.onnx and onnx/model.onnx_data cleanly for
 * auto-init and Clear cached model.
 */
async function fetchCachedArtifact({ url, file, expectedBytes, myLoadEpoch, myDisposeEpoch }) {
  let cache = null;
  try {
    if ("caches" in self) {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const ab = await hit.arrayBuffer();
        assertEpoch(myLoadEpoch, myDisposeEpoch);
        post({
          type: "progress",
          p: {
            status: "progress",
            name: MODEL_ID,
            file,
            loaded: ab.byteLength,
            total: ab.byteLength,
            progress: 100,
          },
        });
        post({
          type: "progress",
          p: { status: "done", name: MODEL_ID, file, loaded: ab.byteLength, total: ab.byteLength },
        });
        return new Uint8Array(ab);
      }
    }
  } catch (err) {
    if (err?.cancelledByEpoch) throw err;
    cache = null;
  }

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    try {
      const net = await fetch(url);
      if (!net.ok || !net.body) {
        throw new Error(`HTTP ${net.status} downloading ${file}`);
      }
      const headerLen = Number(net.headers.get("content-length")) || 0;
      const total = headerLen || expectedBytes || 0;
      const reader = net.body.getReader();
      const chunks = [];
      let received = 0;
      let lastReport = 0;

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
          try {
            await reader.cancel();
          } catch { /* ignore */ }
          throw makeCancelledError();
        }
        chunks.push(value);
        received += value.length;
        const now = performance.now();
        if (now - lastReport >= 100 || (total > 0 && received >= total)) {
          lastReport = now;
          const denom = total || received;
          post({
            type: "progress",
            p: {
              status: "progress",
              name: MODEL_ID,
              file,
              loaded: received,
              total: denom,
              progress: denom > 0 ? Math.min(100, (received / denom) * 100) : 0,
            },
          });
        }
      }

      if (headerLen > 0 && received < headerLen) {
        throw new Error(`Truncated download for ${file} (${received}/${headerLen} bytes)`);
      }

      const buf = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        buf.set(c, off);
        off += c.length;
      }

      if (cache) {
        try {
          await cache.put(
            url,
            new Response(buf, {
              headers: {
                "content-length": String(received),
                "content-type": "application/octet-stream",
              },
            }),
          );
        } catch {
          // Storage quota exceeded or opaque cache failure; inference still proceeds cleanly.
        }
      }

      assertEpoch(myLoadEpoch, myDisposeEpoch);
      post({
        type: "progress",
        p: {
          status: "progress",
          name: MODEL_ID,
          file,
          loaded: received,
          total: received,
          progress: 100,
        },
      });
      post({
        type: "progress",
        p: { status: "done", name: MODEL_ID, file, loaded: received, total: received },
      });
      return buf;
    } catch (err) {
      if (err?.cancelledByEpoch) throw err;
      lastErr = err;
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 900 * (attempt + 1)));
      }
    }
  }
  throw lastErr;
}

/** Coalesced ONNX Runtime Web WASM session loader with externalData and epoch-safe cleanup. */
async function ensureLoaded() {
  if (session) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      // Announce both files up front so <model-download-status> tracks true combined 105.34 MB progress.
      post({
        type: "progress",
        p: { status: "initiate", name: MODEL_ID, file: MODEL_GRAPH_FILE, total: MODEL_GRAPH_BYTES },
      });
      post({
        type: "progress",
        p: { status: "initiate", name: MODEL_ID, file: MODEL_DATA_FILE, total: MODEL_DATA_BYTES },
      });

      const [ortMod, graphBytes, dataBytes] = await Promise.all([
        importWithRetry(ORT_URL),
        fetchCachedArtifact({
          url: GRAPH_URL,
          file: MODEL_GRAPH_FILE,
          expectedBytes: MODEL_GRAPH_BYTES,
          myLoadEpoch,
          myDisposeEpoch,
        }),
        fetchCachedArtifact({
          url: DATA_URL,
          file: MODEL_DATA_FILE,
          expectedBytes: MODEL_DATA_BYTES,
          myLoadEpoch,
          myDisposeEpoch,
        }),
      ]);
      assertEpoch(myLoadEpoch, myDisposeEpoch);

      ort = ortMod;
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;

      const created = await ort.InferenceSession.create(graphBytes, {
        executionProviders: ["wasm"],
        externalData: [{ path: "model.onnx_data", data: dataBytes }],
      });
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created.release?.();
        } catch { /* ignore */ }
        throw makeCancelledError();
      }
      session = created;
    })().catch((err) => {
      if (myLoadEpoch === loadEpoch) {
        loadPromise = null;
        session = null;
      }
      throw err;
    });
  }
  await loadPromise;
}

function copyFloat32(tensor) {
  if (!tensor || !tensor.data) return new Float32Array(0);
  return new Float32Array(tensor.data);
}

/**
 * Execute one real 1-view or multi-view Depth Anything V3 Small pass on CPU WASM:
 *   1) Pack S RGBA views into 5D float32 pixel_values [1, S, 3, H, W] (ImageNet mean/std).
 *   2) Run onnxruntime-web@1.21.0 WASM session -> predicted_depth, confidence, intrinsics, extrinsics.
 *   3) Copy owned buffers, dispose ORT tensors, compute stats, poses, and colormap RGBA off-thread.
 */
async function runInference({
  id,
  views,
  width = DEFAULT_RES,
  height = DEFAULT_RES,
  palette = "turbo",
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!session) throw makeCancelledError();

  const t0 = performance.now();
  const prep = preprocessRgbaViewsTo5D(views, width, height);
  const prepMs = Math.round((performance.now() - t0) * 10) / 10;

  let inputTensor = null;
  let outputs = null;
  let depthAll = null;
  let confAll = null;
  let intrinsicsAll = null;
  let extrinsicsAll = null;
  let outputShapes = {};
  let inferMs = 0;

  try {
    const tInf0 = performance.now();
    inputTensor = new ort.Tensor("float32", prep.data, prep.dims);
    const inputName = session.inputNames.includes("pixel_values")
      ? "pixel_values"
      : session.inputNames[0];
    outputs = await session.run({ [inputName]: inputTensor });
    inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const depthTensor = outputs.predicted_depth || outputs[session.outputNames[0]];
    const confTensor = outputs.confidence || outputs[session.outputNames[1]];
    const intrTensor = outputs.intrinsics || outputs[session.outputNames[2]];
    const extTensor = outputs.extrinsics || outputs[session.outputNames[3]];

    if (!depthTensor || !confTensor || !intrTensor || !extTensor) {
      throw new Error(
        `Depth Anything V3 ONNX output mismatch. Found: [${Object.keys(outputs).join(", ")}]`,
      );
    }

    outputShapes = {
      predicted_depth: Array.from(depthTensor.dims || []),
      confidence: Array.from(confTensor.dims || []),
      intrinsics: Array.from(intrTensor.dims || []),
      extrinsics: Array.from(extTensor.dims || []),
    };

    // Copy owned buffers before releasing ORT WASM heap tensors.
    depthAll = copyFloat32(depthTensor);
    confAll = copyFloat32(confTensor);
    intrinsicsAll = copyFloat32(intrTensor);
    extrinsicsAll = copyFloat32(extTensor);
  } finally {
    try {
      inputTensor?.dispose?.();
    } catch { /* ignore */ }
    if (outputs) {
      for (const t of Object.values(outputs)) {
        try {
          t?.dispose?.();
        } catch { /* ignore */ }
      }
    }
  }

  const tPost0 = performance.now();
  const numViews = prep.numViews;
  const hw = prep.width * prep.height;
  const viewSummaries = [];
  const transfer = [];

  for (let s = 0; s < numViews; s++) {
    const depthSlice = depthAll.slice(s * hw, (s + 1) * hw);
    const confSlice = confAll.slice(s * hw, (s + 1) * hw);
    const intrSlice = intrinsicsAll.slice(s * 9, (s + 1) * 9);
    const extSlice = extrinsicsAll.slice(s * 12, (s + 1) * 12);

    const depthStats = computeFieldStats(depthSlice);
    const confStats = computeFieldStats(confSlice);
    const intrinsicsInfo = extractIntrinsicsInfo(intrSlice, prep.width, prep.height);
    const extrinsicsPose = extractExtrinsicsPose(extSlice);
    const depthRgba = depthToColormapRgba(depthSlice, prep.width, prep.height, {
      palette,
      invert: true,
      minVal: depthStats.p02,
      maxVal: depthStats.p98,
    });
    const confRgba = confidenceToColormapRgba(confSlice, prep.width, prep.height, {
      minVal: confStats.p02,
      maxVal: confStats.p98,
    });

    transfer.push(
      depthSlice.buffer,
      confSlice.buffer,
      intrSlice.buffer,
      extSlice.buffer,
      depthRgba.buffer,
      confRgba.buffer,
    );

    viewSummaries.push({
      viewIndex: s,
      width: prep.width,
      height: prep.height,
      depth: depthSlice,
      confidence: confSlice,
      intrinsics: intrSlice,
      extrinsics: extSlice,
      depthRgba,
      confRgba,
      depthStats,
      confStats,
      intrinsicsInfo,
      extrinsicsPose,
    });
  }

  const relativePose = numViews >= 2
    ? computeRelativePose(viewSummaries[0].extrinsics, viewSummaries[1].extrinsics)
    : null;
  const totalNanCount = viewSummaries.reduce(
    (acc, v) => acc + v.depthStats.nanCount + v.confStats.nanCount,
    0,
  );
  const postMs = Math.round((performance.now() - tPost0) * 10) / 10;
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  assertEpoch(myLoadEpoch, myDisposeEpoch);

  post(
    {
      type: "result",
      id,
      numViews,
      width: prep.width,
      height: prep.height,
      inputDims: prep.dims,
      outputShapes,
      views: viewSummaries,
      relativePose,
      nanCount: totalNanCount,
      prepMs,
      inferMs,
      postMs,
      ms,
      device: "wasm",
      dtype: "fp32",
    },
    transfer,
  );
}

async function handleDispose() {
  const old = session;
  session = null;
  loadPromise = null;
  if (old) {
    try {
      await old.release?.();
    } catch { /* ignore */ }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch++;
      loadEpoch++;
      await enqueueOp(() => handleDispose());
      return;
    }
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded();
        if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device: "wasm",
          dtype: "fp32",
          inputNames: session ? [...session.inputNames] : ["pixel_values"],
          outputNames: session
            ? [...session.outputNames]
            : ["predicted_depth", "confidence", "intrinsics", "extrinsics"],
        });
      });
    } else if (type === "infer") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runInference({
          id,
          views: data.views,
          width: data.width,
          height: data.height,
          palette: data.palette || "turbo",
          reqDisposeEpoch,
        }),
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    console.error("[depth-anything-v3-small worker] error:", err);
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
