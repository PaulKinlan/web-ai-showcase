// NVIDIA Kumo Tabular Small (classifier) Web Worker — runs context-only tabular preprocessing,
// ONNX Runtime Web CPU WASM inference with externalData sidecar, leave-one-column-out feature
// ablation, and 2D decision-boundary contour grid evaluation strictly off the main thread.
//
// Upstream repo:  nvidia/Kumo-Tabular (small/classifier.pt, v1.0.0)
// License:        OpenMDW-1.1 (NVIDIA Open Model Data & Weights License Agreement, version 1.1;
//                 Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES)
// ONNX weights:   onnx-community/kumo-tabular-small-classifier-ONNX
//                 onnx/model.onnx (6.02 MB) + onnx/model.onnx_data (109.80 MB) = 115.81 MB fp32
// Runtime:        onnxruntime-web@1.21.0 CPU WASM + externalData (~145 ms/pass, zero training).
// Tensor I/O:     x [Rc+Rq, C] f32, y_context [Rc] int32, categorical_mask [C] bool -> logits [Rq, 10] f32.

import {
  computeFeatureAblationRank,
  decodeLogits,
  LOGIT_WIDTH,
  MODEL_DATA_BYTES,
  MODEL_DATA_FILE,
  MODEL_ONNX_BYTES,
  MODEL_ONNX_FILE,
  MODEL_TOTAL_BYTES,
  prepareKumoTensors,
} from "./kumo-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_ID = "onnx-community/kumo-tabular-small-classifier-ONNX";
const MODEL_ONNX_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${MODEL_ONNX_FILE}`;
const MODEL_DATA_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${MODEL_DATA_FILE}`;
const CACHE_NAME = "kumo-tabular-classifier-onnx-cache";

let ort = null;
let session = null;
let loadPromise = null;

// Separate loadEpoch and disposeEpoch counters prevent stale loads/runs after Release from memory
// from leaking orphan ORT sessions or posting spurious errors (cancelledByEpoch suppression).
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all ONNX Runtime WASM session operations.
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

/**
 * Fetch and cache a single Hugging Face binary artifact inside Cache Storage under its exact URL
 * so lib/model-cache.js auto-initialises on repeat visits and Clear cached model removes BOTH
 * onnx/model.onnx and onnx/model.onnx_data cleanly.
 */
async function fetchCachedBinary(url, fileLabel, knownBytes, myLoadEpoch, myDisposeEpoch) {
  let cache = null;
  try {
    if ("caches" in self) {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const ab = await hit.arrayBuffer();
        assertEpoch(myLoadEpoch, myDisposeEpoch);
        const total = ab.byteLength || knownBytes;
        post({
          type: "progress",
          p: {
            status: "progress",
            name: MODEL_ID,
            file: fileLabel,
            loaded: total,
            total,
            progress: 100,
          },
        });
        post({
          type: "progress",
          p: { status: "done", name: MODEL_ID, file: fileLabel, loaded: total, total },
        });
        return new Uint8Array(ab);
      }
    }
  } catch (err) {
    if (err?.cancelledByEpoch) throw err;
    cache = null;
  }

  post({
    type: "progress",
    p: { status: "download", name: MODEL_ID, file: fileLabel, total: knownBytes },
  });

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    try {
      const net = await fetch(url);
      if (!net.ok || !net.body) {
        throw new Error(`HTTP ${net.status} downloading ${fileLabel}`);
      }
      const total = Number(net.headers.get("content-length")) || knownBytes || 0;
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
        if (now - lastReport >= 60 || (total > 0 && received >= total)) {
          lastReport = now;
          const denom = total || received;
          post({
            type: "progress",
            p: {
              status: "progress",
              name: MODEL_ID,
              file: fileLabel,
              loaded: received,
              total: denom,
              progress: denom > 0 ? (received / denom) * 100 : 0,
            },
          });
        }
      }

      if (total > 0 && received < total) {
        throw new Error(`Truncated download for ${fileLabel} (${received}/${total} bytes)`);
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
          file: fileLabel,
          loaded: received,
          total: received,
          progress: 100,
        },
      });
      post({
        type: "progress",
        p: { status: "done", name: MODEL_ID, file: fileLabel, loaded: received, total: received },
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

/** Coalesced ONNX Runtime Web WASM session loader with externalData sidecar and epoch-safe cleanup. */
async function ensureLoaded() {
  if (session) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      // Seed BOTH files upfront so lib/download-tracker.mjs knows the exact 115.81 MB denominator.
      post({
        type: "progress",
        p: { status: "initiate", name: MODEL_ID, file: MODEL_ONNX_FILE, total: MODEL_ONNX_BYTES },
      });
      post({
        type: "progress",
        p: { status: "initiate", name: MODEL_ID, file: MODEL_DATA_FILE, total: MODEL_DATA_BYTES },
      });

      const [ortMod, onnxBytes, dataBytes] = await Promise.all([
        importWithRetry(ORT_URL),
        fetchCachedBinary(MODEL_ONNX_URL, MODEL_ONNX_FILE, MODEL_ONNX_BYTES, myLoadEpoch, myDisposeEpoch),
        fetchCachedBinary(MODEL_DATA_URL, MODEL_DATA_FILE, MODEL_DATA_BYTES, myLoadEpoch, myDisposeEpoch),
      ]);
      assertEpoch(myLoadEpoch, myDisposeEpoch);

      ort = ortMod;
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1; // Universal single-thread WASM (~145 ms); safe without COOP/COEP.

      const created = await ort.InferenceSession.create(onnxBytes, {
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

/**
 * Execute one real Kumo Tabular Small forward pass on CPU WASM:
 *   1) Context-only standardization, constant-column drop, [-100,100] + [-4,4] sigma-clip, sorted cat coding.
 *   2) Run onnxruntime-web@1.21.0 WASM session -> logits [R_query, 10] float32.
 *   3) Slice active logits[:, :K] before softmax, compute probabilities, entropy, margin, and dispose tensors.
 */
async function runClassify(payload, myDisposeEpoch = disposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!session) throw makeCancelledError();

  const t0 = performance.now();
  const prep = prepareKumoTensors(payload);
  const prepMs = Math.round((performance.now() - t0) * 10) / 10;

  const tInf0 = performance.now();
  const xTensor = new ort.Tensor("float32", prep.x, [prep.totalRows, prep.numFeatures]);
  const yTensor = new ort.Tensor("int32", prep.yContext, [prep.contextCount]);
  const maskTensor = new ort.Tensor("bool", prep.categoricalMask, [prep.numFeatures]);
  const feeds = {
    x: xTensor,
    y_context: yTensor,
    categorical_mask: maskTensor,
  };

  let out = null;
  try {
    out = await session.run(feeds);
    const inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const outName = session.outputNames.includes("logits") ? "logits" : session.outputNames[0];
    const outTensor = out[outName];
    if (!outTensor || !outTensor.data || outTensor.data.length < prep.queryCount * LOGIT_WIDTH) {
      throw new Error(`ONNX session returned unexpected output "${outName}".`);
    }

    const tPost0 = performance.now();
    const rawLogits = outTensor.data instanceof Float32Array
      ? outTensor.data
      : new Float32Array(outTensor.data);
    const decoded = decodeLogits(rawLogits, prep.queryCount, prep.classes);
    const postMs = Math.round((performance.now() - tPost0) * 10) / 10;
    const ms = Math.round((performance.now() - t0) * 10) / 10;

    return {
      predictions: decoded.predictions,
      probsFlat: decoded.probsFlat,
      predIndices: decoded.predIndices,
      nanCount: decoded.nanCount,
      meanConfidence: decoded.meanConfidence,
      meanEntropy: decoded.meanEntropy,
      meanEntropyNorm: decoded.meanEntropyNorm,
      classes: prep.classes,
      contextCount: prep.contextCount,
      queryCount: prep.queryCount,
      numFeatures: prep.numFeatures,
      keptColumns: prep.keptColumns,
      droppedColumns: prep.droppedColumns,
      columnStats: prep.columnStats,
      categoricalMask: Array.from(prep.categoricalMask, Boolean),
      inputShapes: {
        x: [prep.totalRows, prep.numFeatures],
        y_context: [prep.contextCount],
        categorical_mask: [prep.numFeatures],
      },
      outputShape: Array.from(outTensor.dims || [prep.queryCount, LOGIT_WIDTH]),
      prepMs,
      inferMs,
      postMs,
      ms,
      device: "wasm",
    };
  } finally {
    try { xTensor.dispose?.(); } catch { /* ignore */ }
    try { yTensor.dispose?.(); } catch { /* ignore */ }
    try { maskTensor.dispose?.(); } catch { /* ignore */ }
    if (out && typeof out === "object") {
      for (const tensor of Object.values(out)) {
        try { tensor?.dispose?.(); } catch { /* ignore */ }
      }
    }
  }
}

async function handleClassify(id, payload, myDisposeEpoch) {
  const res = await runClassify(payload, myDisposeEpoch);
  post(
    {
      type: "result",
      mode: "classify",
      id,
      ...res,
    },
    [res.probsFlat.buffer, res.predIndices.buffer],
  );
}

async function handleContourGrid(id, payload, myDisposeEpoch) {
  const res = await runClassify(payload, myDisposeEpoch);
  post(
    {
      type: "result",
      mode: "contourGrid",
      id,
      gridSize: payload.gridSize,
      bounds: payload.bounds,
      classes: res.classes,
      contextCount: res.contextCount,
      queryCount: res.queryCount,
      probsFlat: res.probsFlat,
      predIndices: res.predIndices,
      meanConfidence: res.meanConfidence,
      meanEntropy: res.meanEntropy,
      meanEntropyNorm: res.meanEntropyNorm,
      nanCount: res.nanCount,
      prepMs: res.prepMs,
      inferMs: res.inferMs,
      postMs: res.postMs,
      ms: res.ms,
      device: "wasm",
    },
    [res.probsFlat.buffer, res.predIndices.buffer],
  );
}

/**
 * Run baseline prediction + leave-one-column-out feature ablation inside the worker.
 * Each step omits 1 column and re-runs Kumo Tabular to measure exact total-variation shift.
 */
async function handleAblate(id, payload, myDisposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const t0 = performance.now();
  const baseline = await runClassify(payload, myDisposeEpoch);
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const cols = payload.featureColumns || baseline.keptColumns;
  const queryRow = payload.queryRows?.[0] || {};
  const ablatedItems = [];
  let cancelled = false;

  if (cols.length >= 2) {
    for (let i = 0; i < cols.length; i++) {
      if (
        cancelledBatchIds.has(id) ||
        activeBatchJobId !== id ||
        myLoadEpoch !== loadEpoch ||
        myDisposeEpoch !== disposeEpoch
      ) {
        cancelled = true;
        break;
      }
      const droppedCol = cols[i];
      const subCols = cols.filter((c) => c !== droppedCol);
      const subRes = await runClassify(
        {
          ...payload,
          featureColumns: subCols,
        },
        myDisposeEpoch,
      );
      if (
        cancelledBatchIds.has(id) ||
        activeBatchJobId !== id ||
        myLoadEpoch !== loadEpoch ||
        myDisposeEpoch !== disposeEpoch
      ) {
        cancelled = true;
        break;
      }
      ablatedItems.push({
        column: droppedCol,
        value: queryRow[droppedCol] ?? "—",
        prediction: subRes.predictions[0],
        inferMs: subRes.inferMs,
      });
      post({
        type: "batchProgress",
        id,
        step: i + 1,
        total: cols.length,
        column: droppedCol,
      });
    }
  }

  cancelledBatchIds.delete(id);
  const ranking = computeFeatureAblationRank(baseline.predictions[0], ablatedItems);
  const totalMs = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    mode: "ablate",
    id,
    baseline: {
      prediction: baseline.predictions[0],
      classes: baseline.classes,
      contextCount: baseline.contextCount,
      numFeatures: baseline.numFeatures,
      keptColumns: baseline.keptColumns,
      droppedColumns: baseline.droppedColumns,
      inputShapes: baseline.inputShapes,
      outputShape: baseline.outputShape,
      nanCount: baseline.nanCount,
      inferMs: baseline.inferMs,
      ms: baseline.ms,
    },
    ranking,
    totalMs,
    cancelled,
    device: "wasm",
  });
}

async function handleDispose() {
  const old = session;
  session = null;
  loadPromise = null;
  if (old) {
    try {
      await old.release?.();
    } catch {
      // Ignore ORT release errors during teardown.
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
    if (type === "load") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded();
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device: "wasm",
          inputNames: session?.inputNames || ["x", "y_context", "categorical_mask"],
          outputNames: session?.outputNames || ["logits"],
          totalBytes: MODEL_TOTAL_BYTES,
        });
      });
      return;
    }
    if (type === "classify") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleClassify(id, e.data.payload, myDisposeEpoch));
      return;
    }
    if (type === "contourGrid") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleContourGrid(id, e.data.payload, myDisposeEpoch));
      return;
    }
    if (type === "ablate") {
      const myDisposeEpoch = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleAblate(id, e.data.payload, myDisposeEpoch));
      return;
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
