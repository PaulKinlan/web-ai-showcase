// Stage 2 cross-encoder reranker worker for the Nomic Embed v1.5 multi-model funnel.
// Model: Xenova/ms-marco-MiniLM-L-6-v2 (ONNX port of cross-encoder/ms-marco-MiniLM-L-6-v2, Apache-2.0)
// q8 on WASM via the shared Transformers.js 3.7.5 URL. A cross-encoder reads the query and one passage
// TOGETHER ([CLS] query [SEP] passage [SEP]) and emits a single relevance logit; we read the RAW logit
// from the model (no sigmoid squashing) so ranks are honest. Same epoch + FIFO discipline as worker.js.

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";

let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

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

const post = (msg) => self.postMessage(msg);
const readyInfo = () => ({ type: "ready", device: "wasm", dtype: "q8" });

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") return post({ type: "progress", p });
  const key = String(p.file || "");
  const now = performance.now();
  if ((p.total && p.loaded >= p.total) || now - (lastProgressAt.get(key) || 0) >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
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
    env.allowLocalModels = false;
    const loaded = await pipeline("text-classification", "Xenova/ms-marco-MiniLM-L-6-v2", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });
    if (myLoad !== loadEpoch || myDispose !== disposeEpoch) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw cancelError("Reranker load cancelled");
    }
    pipe = loaded;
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

/** Score (query, passage) pairs jointly; returns raw logits in input order + sigmoid probs. */
async function rerank({ id, query, passages = [] }) {
  const myDispose = disposeEpoch;
  if (!pipe) await ensureLoaded({ emitReady: false });
  if (myDispose !== disposeEpoch || !pipe) throw cancelError("Rerank cancelled by dispose");
  const list = passages.map((p) => String(p ?? ""));
  const t0 = performance.now();
  if (!list.length) return post({ type: "result", id, logits: [], probs: [], nanCount: 0, ms: 0 });
  const enc = pipe.tokenizer(list.map(() => String(query ?? "")), {
    text_pair: list,
    padding: true,
    truncation: true,
  });
  const out = await pipe.model(enc);
  if (myDispose !== disposeEpoch) throw cancelError("Rerank result discarded after dispose");
  const cols = out.logits.dims.at(-1);
  const flat = Array.from(out.logits.data, Number);
  const logits = list.map((_, i) => flat[i * cols]);
  const nanCount = logits.filter((v) => !Number.isFinite(v)).length;
  post({
    type: "result",
    id,
    logits,
    probs: logits.map((x) => 1 / (1 + Math.exp(-x))),
    nanCount,
    ms: Math.round(performance.now() - t0),
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  try {
    if (data.type === "load") await enqueueOp(() => ensureLoaded({ emitReady: true }));
    else if (data.type === "rerank") await enqueueOp(() => rerank(data));
    else if (data.type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        const prev = pipe;
        pipe = null;
        loadingPromise = null;
        try {
          await prev?.dispose?.();
        } catch { /* ignore */ }
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id ?? null, message: String(err?.message || err) });
  }
});
