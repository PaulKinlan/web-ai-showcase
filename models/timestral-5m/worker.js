// Timestral-5M probabilistic time-series forecasting worker — runs causal Welford + asinh
// preprocessing, ONNX Runtime Web CPU WASM inference, and symmetric sign-flip postprocessing
// strictly off the main thread.
//
// Upstream repo:  mistralai/Timestral-5M (Mistral Modified MIT License: $20M/mo revenue cap;
//                 attribution notice: 2026 - Mistral AI; upstream code Apache-2.0)
// ONNX weights:   onnx-community/Timestral-5M-ONNX · onnx/model.onnx (21.21 MB fp32)
// Runtime:        onnxruntime-web@1.21.0 CPU WASM ONLY (~23 ms/forecast; ORT 1.21 WebGPU
//                 aborts on mixed-EP shape ops with WASM pointer error 57234728).
// Tensor I/O:     scaled [2,512] f32, missing [2,512] f32, time_mask [2,1,17,17] bool,
//                 variate_mask [17,1,2,2] bool, positions [2,17] int64 -> preds [2,32,21] f32.

import {
  CONTEXT,
  extractHorizonSummary,
  finishForecastDetailed,
  HORIZON,
  MODEL_FILE,
  NQ,
  prepareRows,
  TOKENS,
} from "./timestral-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_ID = "onnx-community/Timestral-5M-ONNX";
const MODEL_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${MODEL_FILE}`;
const CACHE_NAME = "timestral-5m-onnx-cache";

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
 * Fetch and cache onnx/model.onnx under its exact Hugging Face URL inside Cache Storage so
 * lib/model-cache.js auto-initialises on repeat visits and Clear cached model works cleanly.
 */
async function fetchCachedOnnx(myLoadEpoch, myDisposeEpoch) {
  post({ type: "progress", p: { status: "initiate", name: MODEL_ID, file: MODEL_FILE } });

  let cache = null;
  try {
    if ("caches" in self) {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(MODEL_URL);
      if (hit) {
        const ab = await hit.arrayBuffer();
        assertEpoch(myLoadEpoch, myDisposeEpoch);
        post({
          type: "progress",
          p: {
            status: "progress",
            name: MODEL_ID,
            file: MODEL_FILE,
            loaded: ab.byteLength,
            total: ab.byteLength,
            progress: 100,
          },
        });
        post({
          type: "progress",
          p: { status: "done", name: MODEL_ID, file: MODEL_FILE, loaded: ab.byteLength, total: ab.byteLength },
        });
        return new Uint8Array(ab);
      }
    }
  } catch (err) {
    if (err?.cancelledByEpoch) throw err;
    cache = null; // Cache Storage unavailable (e.g., private browsing); fall back to network.
  }

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    try {
      const net = await fetch(MODEL_URL);
      if (!net.ok || !net.body) {
        throw new Error(`HTTP ${net.status} downloading ${MODEL_FILE}`);
      }
      const total = Number(net.headers.get("content-length")) || 0;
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
              file: MODEL_FILE,
              loaded: received,
              total: denom,
              progress: denom > 0 ? (received / denom) * 100 : 0,
            },
          });
        }
      }

      if (total > 0 && received < total) {
        throw new Error(`Truncated download for ${MODEL_FILE} (${received}/${total} bytes)`);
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
            MODEL_URL,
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
          file: MODEL_FILE,
          loaded: received,
          total: received,
          progress: 100,
        },
      });
      post({
        type: "progress",
        p: { status: "done", name: MODEL_ID, file: MODEL_FILE, loaded: received, total: received },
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

/** Coalesced ONNX Runtime Web WASM session loader with epoch-safe cleanup. */
async function ensureLoaded() {
  if (session) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      const [ortMod, onnxBytes] = await Promise.all([
        importWithRetry(ORT_URL),
        fetchCachedOnnx(myLoadEpoch, myDisposeEpoch),
      ]);
      assertEpoch(myLoadEpoch, myDisposeEpoch);

      ort = ortMod;
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1; // Universal single-thread WASM (~23 ms); safe without COOP/COEP.

      const created = await ort.InferenceSession.create(onnxBytes, {
        executionProviders: ["wasm"],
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
 * Execute one real Timestral-5M R=2 symmetric probabilistic forecast on CPU WASM:
 *   1) Prepare causal float64 Welford + asinh tensors (row 0 = +x, row 1 = -x).
 *   2) Run onnxruntime-web@1.21.0 WASM session -> preds [2, 32, 21] float32.
 *   3) Denormalize via sinh, clamp, symmetric-average across [+x, -x], and summarize 21 quantiles.
 */
async function runForecast(context, {
  horizon = HORIZON,
  symmetric = true,
  clipNonnegative = true,
  includeBranches = false,
} = {}) {
  const myDisposeEpoch = disposeEpoch;
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!session) throw makeCancelledError();

  const t0 = performance.now();
  const prep = prepareRows(context);
  const prepMs = Math.round((performance.now() - t0) * 10) / 10;

  const tInf0 = performance.now();
  const feeds = {
    scaled: new ort.Tensor("float32", prep.scaled, [2, CONTEXT]),
    missing: new ort.Tensor("float32", prep.missing, [2, CONTEXT]),
    time_mask: new ort.Tensor("bool", prep.timeMask, [2, 1, TOKENS, TOKENS]),
    variate_mask: new ort.Tensor("bool", prep.variateMask, [TOKENS, 1, 2, 2]),
    positions: new ort.Tensor("int64", prep.positions, [2, TOKENS]),
  };
  const out = await session.run(feeds);
  const inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const outName = session.outputNames.includes("preds") ? "preds" : session.outputNames[0];
  const outTensor = out[outName];
  if (!outTensor || !outTensor.data || outTensor.data.length < 2 * HORIZON * NQ) {
    throw new Error(`ONNX session returned unexpected output "${outName}".`);
  }

  const tPost0 = performance.now();
  const preds = outTensor.data instanceof Float32Array
    ? outTensor.data
    : new Float32Array(outTensor.data);
  const detailed = finishForecastDetailed(preds, prep, { symmetric, clipNonnegative });
  const summary = extractHorizonSummary(detailed.quantiles, { horizon });
  const postMs = Math.round((performance.now() - tPost0) * 10) / 10;
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  return {
    quantiles: detailed.quantiles,
    posQuantiles: includeBranches ? detailed.posQuantiles : null,
    negQuantiles: includeBranches ? detailed.negQuantiles : null,
    signFlipDivergence: detailed.signFlipDivergence,
    summary,
    loc: prep.loc,
    scale: prep.scale,
    nonnegative: prep.nonnegative,
    observedCount: prep.observedCount,
    missingCount: prep.missingCount,
    validPatchCount: prep.validPatchCount,
    firstObservedPatch: prep.firstObservedPatch,
    patchStats: prep.patchStats,
    outputShape: Array.from(outTensor.dims || [2, HORIZON, NQ]),
    nanCount: summary.nanCount,
    prepMs,
    inferMs,
    postMs,
    ms,
    device: "wasm",
  };
}

async function handleForecast(id, context, opts = {}) {
  const res = await runForecast(context, opts);
  const transfer = [res.quantiles.buffer];
  if (res.posQuantiles) transfer.push(res.posQuantiles.buffer);
  if (res.negQuantiles) transfer.push(res.negQuantiles.buffer);
  post(
    {
      type: "result",
      mode: "forecast",
      id,
      ...res,
    },
    transfer,
  );
}

async function handleRollingBacktest(id, series, windows = [], opts = {}) {
  const myDisposeEpoch = disposeEpoch;
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const results = [];
  const t0 = performance.now();
  let cancelled = false;

  for (let i = 0; i < windows.length; i++) {
    if (
      cancelledBatchIds.has(id) ||
      activeBatchJobId !== id ||
      myLoadEpoch !== loadEpoch ||
      myDisposeEpoch !== disposeEpoch
    ) {
      cancelled = true;
      break;
    }
    const w = windows[i];
    const ctx = series.slice(0, w.splitIndex);
    const res = await runForecast(ctx, {
      horizon: w.horizon || HORIZON,
      symmetric: opts.symmetric !== false,
      clipNonnegative: opts.clipNonnegative !== false,
      includeBranches: false,
    });
    if (
      cancelledBatchIds.has(id) ||
      activeBatchJobId !== id ||
      myLoadEpoch !== loadEpoch ||
      myDisposeEpoch !== disposeEpoch
    ) {
      cancelled = true;
      break;
    }
    const item = {
      windowIndex: i,
      splitIndex: w.splitIndex,
      horizon: w.horizon || HORIZON,
      quantiles: Array.from(res.quantiles),
      summary: res.summary,
      inferMs: res.inferMs,
      ms: res.ms,
      nanCount: res.nanCount,
    };
    results.push(item);
    post({
      type: "batchProgress",
      id,
      step: i + 1,
      total: windows.length,
      item,
    });
  }

  cancelledBatchIds.delete(id);
  const totalMs = Math.round((performance.now() - t0) * 10) / 10;
  post({
    type: "result",
    mode: "rollingBacktest",
    id,
    results,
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
      await enqueueOp(async () => {
        const myDisposeEpoch = disposeEpoch;
        await ensureLoaded();
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device: "wasm",
          dtype: "fp32",
          inputNames: session ? [...session.inputNames] : ["scaled", "missing", "time_mask", "variate_mask", "positions"],
          outputNames: session ? [...session.outputNames] : ["preds"],
          contextLength: CONTEXT,
          horizonLength: HORIZON,
          quantileCount: NQ,
        });
      });
    } else if (type === "forecast") {
      await enqueueOp(() => handleForecast(id, e.data.context, e.data.opts));
    } else if (type === "rollingBacktest") {
      activeBatchJobId = id;
      cancelledBatchIds.delete(id);
      await enqueueOp(() => handleRollingBacktest(id, e.data.series, e.data.windows, e.data.opts));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return; // Suppress spurious error notifications after dispose/epoch bump.
    console.error("[timestral-5m worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
