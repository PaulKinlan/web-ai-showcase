// Stage 2 BAAI/bge-reranker-base Cross-Encoder Web Worker — off-main-thread multilingual reranking
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 296.40 MB total).
//
// Upstream / ONNX: BAAI/bge-reranker-base -> Xenova/bge-reranker-base (MIT, XLMRobertaForSequenceClassification,
//                  num_labels=1, config.id2label={0: "LABEL_0"}).
// Artifact:        onnx/model_quantized.onnx (279,301,077 B) + tokenizer.json (17,098,079 B) + configs (1,225 B) = 296.40 MB.

import { loadPipeline } from "../../lib/webai.js";
import {
  countNonFinite,
  MAX_CONTEXT_TOKENS,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
} from "./e5-large-core.mjs";

let pipe = null;
let device = "wasm";
let modelClassNames = ["LABEL_0"];
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, rerank, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message = "Operation cancelled by dispose or newer load") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function post(msg) {
  self.postMessage(msg);
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

function resolveClassNames(id2label) {
  if (!id2label || typeof id2label !== "object") return ["LABEL_0"];
  const entries = Object.entries(id2label)
    .map(([k, v]) => [Number(k), String(v)])
    .filter(([k]) => Number.isFinite(k))
    .sort((a, b) => a[0] - b[0]);
  return entries.length ? entries.map(([, name]) => name) : ["LABEL_0"];
}

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single synchronous bump lives in message handler).
async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model session teardown errors.
    }
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore pipeline teardown errors.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 2 load cancelled before start by dispose");
  }

  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: STAGE2_DTYPE,
        sizeMB: STAGE2_SIZE_MB,
        classNames: modelClassNames,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced Stage 2 load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: STAGE2_DTYPE,
        sizeMB: STAGE2_SIZE_MB,
        classNames: modelClassNames,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDispose = reqDispose;

  const task = (async () => {
    // Literal quoted model ID at loadPipeline call site (statically extractable stage contract).
    const loaded = await loadPipeline({
      task: "text-classification",
      model: "Xenova/bge-reranker-base",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDispose !== disposeEpoch) {
      try {
        await loaded.pipe?.model?.dispose?.();
      } catch {
        // Ignore model disposal error on cancelled load.
      }
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore pipeline disposal error on cancelled load.
      }
      throw makeCancelError("Stage 2 load cancelled by dispose or newer load");
    }

    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    modelClassNames = resolveClassNames(loaded.pipe?.model?.config?.id2label);
    return pipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Stage 2 load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: STAGE2_DTYPE,
        sizeMB: STAGE2_SIZE_MB,
        classNames: modelClassNames,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

const STOP = new Set(
  ("the a an of to in on and or is are was were be been for with as at by from this that it its into " +
    "el la los las un una de a en y o que es son con por para del al lo se su " +
    "le les de la des un une et ou que est sont dans pour par sur au aux ce cette " +
    "der die das den und oder ist sind mit für von im auf zu ein eine")
    .split(" "),
);

function contentWords(s) {
  return new Set(
    String(s ?? "")
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, " ")
      .split(/\s+/)
      .filter((w) => w.length > 1 && !STOP.has(w)),
  );
}

function lexicalOverlap(query, passage) {
  const q = contentWords(query);
  if (q.size === 0) return 0;
  const p = contentWords(passage);
  let hit = 0;
  for (const w of q) if (p.has(w)) hit += 1;
  return hit / q.size;
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

/**
 * Score every (query, passage) pair jointly with Xenova/bge-reranker-base cross-encoder
 * and return raw logits, sigmoids, dynamic config.id2label classNames, and ranked order.
 */
async function rerank({ id, query = "", passages = [], reqDispose = disposeEpoch }) {
  const myDispose = reqDispose;
  if (myDispose !== disposeEpoch) {
    throw makeCancelError("Rerank cancelled before queue start by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDispose });
  }
  const myLoadEpoch = loadEpoch;
  if (myDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Rerank cancelled by dispose or reload");
  }

  const cleanQuery = String(query ?? "").trim();
  const list = Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [];
  if (!cleanQuery) throw new Error("Provide a query before Stage 2 reranking.");
  if (!list.length) throw new Error("Provide at least one passage for Stage 2 reranking.");

  const t0 = performance.now();
  const tok = pipe.tokenizer;
  const model = pipe.model;
  const classNames = resolveClassNames(model?.config?.id2label || modelClassNames);

  const enc = tok(list.map(() => cleanQuery), {
    text_pair: list,
    padding: true,
    truncation: true,
    max_length: MAX_CONTEXT_TOKENS,
  });
  const out = await model(enc);

  if (myDispose !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Rerank result discarded after dispose or reload");
  }

  const logitsT = out.logits;
  const nCols = logitsT.dims[logitsT.dims.length - 1] || 1;
  const flat = Array.from(logitsT.data, Number);
  const nanCount = countNonFinite(flat);

  const results = list.map((passage, i) => {
    const logit = flat[i * nCols] ?? 0;
    return {
      idx: i,
      passage,
      logit,
      prob: Number.isFinite(logit) ? sigmoid(logit) : 0,
      lexical: lexicalOverlap(cleanQuery, passage),
    };
  });
  const ranked = [...results].sort((a, b) => b.logit - a.logit);
  const ms = Math.max(1, Math.round(performance.now() - t0));

  post({
    type: "result",
    id,
    query: cleanQuery,
    results,
    ranked,
    classNames,
    nanCount,
    ms,
    device,
    dtype: STAGE2_DTYPE,
  });
}

self.addEventListener("message", (e) => {
  const msg = e.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "load") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await ensureLoaded({ emitReady: true, reqDispose });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.isDisposed) return;
        post({ type: "error", id: null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "rerank") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await rerank({
          id: msg.id,
          query: msg.query,
          passages: msg.passages,
          reqDispose,
        });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.isDisposed) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeLoaded();
      post({ type: "disposed" });
    });
  }
});
