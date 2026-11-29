// Nomic Embed Text v1.5 Web Worker — off-main-thread feature-extraction via the shared
// Transformers.js 3.7.5 loader (lib/webai.js → TRANSFORMERS_URL).
//
// Model:   nomic-ai/nomic-embed-text-v1.5 (Apache-2.0, NomicBertModel, 137M params, 768-d)
// ONNX:    onnx/model_quantized.onnx (q8, 137.30 MB) on the WASM backend
// Output:  the RAW mean-pooled vector (pooling "mean", normalize false) so the page can apply the
//          model card's exact Matryoshka recipe: layer_norm → slice [:d] → L2 normalize. When the
//          caller asks for a `dim`, the worker also returns that truncated unit vector + telemetry.

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";
import {
  countNaN,
  FULL_DIM,
  l2Norm,
  matryoshkaEmbed,
  POOLING,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./nomic-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
const BATCH = 8;

// Strict FIFO serialization of every ONNX Runtime operation (load, embed, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function cancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") return post({ type: "progress", p });
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const done = p.total && p.loaded >= p.total;
  if (done || now - (lastProgressAt.get(key) || 0) >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

function readyInfo() {
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    pooling: POOLING,
    dim: FULL_DIM,
    runtime: TRANSFORMERS_URL,
  };
}

async function disposeLoaded() {
  const prev = pipe;
  pipe = null;
  loadingPromise = null;
  if (prev) {
    try {
      await prev.dispose?.();
    } catch { /* ignore teardown errors */ }
  }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (pipe) {
    if (emitReady) post(readyInfo());
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (emitReady && pipe) post(readyInfo());
    return existing;
  }
  const myLoad = ++loadEpoch;
  const myDispose = disposeEpoch;
  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false; // the library owns its Cache Storage (no double-storing in sw.js)
    const loaded = await pipeline("feature-extraction", "nomic-ai/nomic-embed-text-v1.5", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });
    if (myLoad !== loadEpoch || myDispose !== disposeEpoch) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw cancelError("Model load cancelled by dispose or a newer load");
    }
    pipe = loaded;
    device = "wasm";
    return pipe;
  })();
  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoad === loadEpoch && myDispose === disposeEpoch) post(readyInfo());
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

/** Exact token counts (including [CLS]/[SEP]) from the real NomicBert WordPiece tokenizer. */
function tokenCount(text) {
  try {
    const enc = pipe.tokenizer(text, { truncation: false, padding: false });
    return enc.input_ids?.dims?.at(-1) ?? enc.input_ids?.data?.length ?? 0;
  } catch {
    return 0;
  }
}

/**
 * Embed already-prefixed texts in batches of 8. Returns raw mean vectors (+ optional Matryoshka
 * `dim` unit vectors), raw norms, token counts, and a NaN count across every float produced.
 */
async function embed({ id, texts = [], dim = null }) {
  const myDispose = disposeEpoch;
  if (!pipe) await ensureLoaded({ emitReady: false });
  if (myDispose !== disposeEpoch || !pipe) throw cancelError("Embed cancelled by dispose");

  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  const t0 = performance.now();
  const raw = [];
  const truncated = [];
  const rawNorms = [];
  const tokenCounts = [];
  let nanCount = 0;
  let hiddenDim = FULL_DIM;

  for (let start = 0; start < list.length; start += BATCH) {
    const chunk = list.slice(start, start + BATCH);
    const out = await pipe(chunk, { pooling: "mean", normalize: false });
    if (myDispose !== disposeEpoch) throw cancelError("Embed result discarded after dispose");
    hiddenDim = out.dims.at(-1) || FULL_DIM;
    for (let i = 0; i < chunk.length; i++) {
      const vec = Float32Array.from(out.data.subarray(i * hiddenDim, (i + 1) * hiddenDim));
      nanCount += countNaN(vec);
      raw.push(vec);
      rawNorms.push(l2Norm(vec));
      tokenCounts.push(tokenCount(chunk[i]));
      if (dim) truncated.push(matryoshkaEmbed(vec, dim).vector);
    }
    out.dispose?.();
    if (list.length > BATCH) {
      post({ type: "batch", id, done: Math.min(start + BATCH, list.length), total: list.length });
    }
  }

  const ms = Math.round(performance.now() - t0);
  post(
    {
      type: "result",
      id,
      texts: list,
      raw,
      truncated,
      rawNorms,
      tokenCounts,
      nanCount,
      hiddenDim,
      dim,
      ms,
      device,
      dtype: WASM_DTYPE,
    },
    [...raw.map((v) => v.buffer), ...truncated.map((v) => v.buffer)],
  );
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  try {
    if (data.type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (data.type === "embed") {
      await enqueueOp(() => embed(data));
    } else if (data.type === "dispose") {
      // Advance both epochs immediately so any in-flight load/embed aborts before disposal.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id ?? null, message: String(err?.message || err) });
  }
});
