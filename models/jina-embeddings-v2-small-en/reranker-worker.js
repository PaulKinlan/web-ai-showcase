// MS MARCO MiniLM Cross-Encoder Stage 2 Web Worker — off-main-thread relevance reranking
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 22.7 MB).
//
// Model: Xenova/ms-marco-MiniLM-L-6-v2 (Apache-2.0, text-classification, num_labels=1)
// Reads raw relevance logits for [CLS] query [SEP] passage [SEP] pairs with FIFO serialization
// and epoch-safe disposal so Release never flashes stale errors.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { countNonFinite, RERANKER_DTYPE, RERANKER_SIZE_MB } from "./jina-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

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

async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Reranker load cancelled by dispose before start");
  }

  if (pipe) {
    if (emitReady) {
      post({ type: "ready", device, dtype: RERANKER_DTYPE, sizeMB: RERANKER_SIZE_MB });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Reranker load cancelled by dispose while awaiting load");
    }
    if (emitReady) {
      post({ type: "ready", device, dtype: RERANKER_DTYPE, sizeMB: RERANKER_SIZE_MB });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Reranker load cancelled before pipeline init");
    }

    // Literal quoted model ID at pipeline call site.
    const loadedPipe = await pipeline("text-classification", "Xenova/ms-marco-MiniLM-L-6-v2", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Reranker load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({ type: "ready", device, dtype: RERANKER_DTYPE, sizeMB: RERANKER_SIZE_MB });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

const STOP = new Set(
  "the a an of to in on and or is are was were be been for with as at by from this that it its into their his her our your"
    .split(" "),
);

function contentWords(s) {
  return new Set(
    String(s ?? "")
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, " ")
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

async function rerank({ id, query = "", passages = [], reqDispose = disposeEpoch }) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Rerank cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Rerank cancelled by dispose or reload");
  }

  const list = Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [];
  if (list.length === 0) {
    post({
      type: "result",
      id,
      query: String(query ?? ""),
      results: [],
      nanCount: 0,
      ms: 0,
      device,
    });
    return;
  }

  const t0 = performance.now();
  const tok = pipe.tokenizer;
  const model = pipe.model;
  const qStr = String(query ?? "");

  const enc = tok(list.map(() => qStr), {
    text_pair: list,
    padding: true,
    truncation: true,
  });
  const out = await model(enc);

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Rerank result discarded after dispose or reload");
  }

  const logitsT = out.logits;
  const nCols = logitsT.dims[logitsT.dims.length - 1] || 1;
  const flat = Array.from(logitsT.data, Number);
  const nanCount = countNonFinite(flat);

  const results = list.map((passage, i) => {
    const logit = Number.isFinite(flat[i * nCols]) ? flat[i * nCols] : 0;
    return {
      idx: i,
      passage,
      logit,
      prob: sigmoid(logit),
      lexical: lexicalOverlap(qStr, passage),
    };
  });
  results.sort((a, b) => b.logit - a.logit);

  const ms = Math.round(performance.now() - t0);
  post({ type: "result", id, query: qStr, results, nanCount, ms, device });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDispose }));
    } else if (type === "run") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() =>
        rerank({
          id,
          query: data.query,
          passages: data.passages,
          reqDispose,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: id ?? null, message: String(err?.message || err) });
  }
});
