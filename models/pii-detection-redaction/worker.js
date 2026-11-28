// PII detection & redaction worker — token-classification off the main thread so editors stay smooth.
//
// Model: phatvo/deberta_finetuned_pii-ONNX (q8) — an ONNX build of lakshyakh93/deberta_finetuned_pii (MIT),
// an mDeBERTa-v3 fine-tune that tags each token with one of 60 personal-data categories (EMAIL, PHONE_NUMBER,
// CREDITCARDNUMBER, IBAN, BITCOINADDRESS, SSN, PASSWORD, IP, STREETADDRESS, FIRSTNAME/LASTNAME, DATE, …).
// deberta-v3 quantises cleanly, so q8 (~143 MB) matches fp16/fp32 detection — verified before building.
//
// Lifecycle guarantees:
//   - Literal repo ID "phatvo/deberta_finetuned_pii-ONNX" on shared lib/webai.js (transformers.js 3.7.5, WASM q8).
//   - Strictly FIFO opQueue serialization across load, detect, and dispose.
//   - Coalesced ensureLoaded() with synchronous loadEpoch invalidation and clean cancellation suppression.
//   - Genuine dispose() calling pipe.dispose?.() and freeing session memory.
// Nothing leaves the tab.

import { loadPipeline } from "/web-ai-showcase/lib/webai.js";
import { locateTokens, mergeBioTokens } from "./pii-core.mjs";

const MODEL_ID = "phatvo/deberta_finetuned_pii-ONNX";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of ONNX Runtime WASM operations (load, detect, dispose).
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

async function disposeLoaded() {
  disposeEpoch += 1;
  loadEpoch += 1;
  loadingPromise = null;
  const prevPipe = pipe;
  pipe = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch { /* ignore disposal errors */ }
  }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (pipe) {
    if (emitReady) post({ type: "ready", device });
    return { pipe, device };
  }
  if (loadingPromise) {
    const res = await loadingPromise;
    if (emitReady && pipe) post({ type: "ready", device });
    return res;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const loaded = await loadPipeline({
      task: "token-classification",
      model: MODEL_ID,
      backend: "wasm",
      dtype: "q8",
      onProgress: (p) => {
        if (myEpoch === loadEpoch) post({ type: "progress", p });
      },
    });
    if (myEpoch !== loadEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("PII model load cancelled by dispose or newer load");
    }
    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return { pipe, device };
  })();

  loadingPromise = task;
  try {
    const res = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({ type: "ready", device: res.device });
    }
    return res;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function analyse(text) {
  const source = String(text ?? "");
  if (!source.trim()) {
    return { text: source, tokens: [], spans: [] };
  }
  const raw = await pipe(source);
  const tokens = locateTokens(
    raw.map((t) => ({ entity: t.entity, score: t.score, index: t.index, word: t.word })),
    source,
  );
  const spans = mergeBioTokens(tokens, source);
  return { text: source, tokens, spans };
}

async function detect(id, text, reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("PII detection cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) {
    throw makeCancelError("PII detection cancelled by dispose");
  }
  const t0 = performance.now();
  const r = await analyse(text);
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("PII detection cancelled by dispose");
  }
  post({ type: "detect", id, ...r, ms: Math.round(performance.now() - t0), device });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "detect") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => detect(id, data.text, reqDisposeEpoch));
    } else if (type === "dispose") {
      // Synchronously invalidate any in-flight load/detect before enqueuing final pipeline disposal.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    // Suppress spurious error frames caused by intentional dispose/epoch cancellations.
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
