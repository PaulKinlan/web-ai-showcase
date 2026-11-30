// NeuroBERT-NER Web Worker — off-main-thread 18-class OntoNotes token classification.
//
// Upstream: boltuix/NeuroBERT-NER (Apache-2.0, ~11M params, 2-layer 256-d uncased BERT)
// ONNX:     onnx-community/NeuroBERT-NER-ONNX (10,374,043 B = 10.37 MB decimal q8 WASM)
// Runtime:  Shared Transformers.js 3.7.5 pin via ../../lib/webai.js (zero local override)
// Quirk:    Transformers.js emits subword-level BIO items (37 tags: 18 B-*, 18 I-*, O).
//           This worker invokes pipeline("token-classification", ...) with ignore_labels and
//           runs our deterministic JS BIO + WordPiece ## merger in neurobert-core.mjs.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { DEVICE, DTYPE, mergeBioSubwords, SIZE_MB, VERIFIED_BYTES } from "./neurobert-core.mjs";

let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime WASM operations (load, extract, dispose).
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
      // Ignore pipeline disposal errors on teardown.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("NeuroBERT-NER load cancelled by dispose before start");
  }
  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        verifiedBytes: VERIFIED_BYTES,
      });
    }
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced NeuroBERT-NER load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        verifiedBytes: VERIFIED_BYTES,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("NeuroBERT-NER load cancelled before pipeline init");
    }

    // Literal quoted model ID at pipeline() call site for static currency & stage scanners.
    const loadedPipe = await pipeline(
      "token-classification",
      "onnx-community/NeuroBERT-NER-ONNX",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("NeuroBERT-NER load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    const loadMs = Math.round(performance.now() - t0);
    return { loadedPipe, loadMs };
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("NeuroBERT-NER load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        verifiedBytes: VERIFIED_BYTES,
        loadMs: resolved.loadMs ?? 0,
      });
    }
    return resolved.loadedPipe;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function extractEntities({
  id,
  text,
  includeAllTokens = false,
  threshold = 0,
  aggregation = "mean",
  mode = "bio-merged",
  promoteOrphanI = true,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("NeuroBERT-NER extraction cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("NeuroBERT-NER extraction cancelled by dispose or reload");
  }

  const inputText = String(text ?? "");
  if (!inputText.trim()) {
    post({
      type: "result",
      id,
      text: inputText,
      rawTokens: [],
      allTokens: [],
      spans: [],
      stats: mergeBioSubwords(inputText, []).stats,
      inferMs: 0,
      device: DEVICE,
      dtype: DTYPE,
    });
    return;
  }

  const t0 = performance.now();
  const ignoreLabels = includeAllTokens ? [] : ["O"];
  const rawOutput = await pipe(inputText, { ignore_labels: ignoreLabels });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("NeuroBERT-NER extraction discarded after dispose or reload");
  }

  const items = Array.isArray(rawOutput) ? rawOutput : [];
  const cleanAll = items.map((tok) => ({
    entity: String(tok?.entity ?? "O"),
    score: Number(tok?.score),
    index: Number(tok?.index),
    word: String(tok?.word ?? ""),
    start: tok?.start ?? null,
    end: tok?.end ?? null,
  }));

  const nonORaw = includeAllTokens ? cleanAll.filter((t) => t.entity !== "O") : cleanAll;

  const merged = mergeBioSubwords(inputText, nonORaw, {
    threshold,
    aggregation,
    mode,
    promoteOrphanI,
  });

  const inferMs = Math.max(1, Math.round(performance.now() - t0));

  post({
    type: "result",
    id,
    text: inputText,
    rawTokens: nonORaw,
    allTokens: includeAllTokens ? cleanAll : nonORaw,
    spans: merged.spans,
    tokens: merged.tokens,
    stats: merged.stats,
    inferMs,
    device: DEVICE,
    dtype: DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  const reqDisposeEpoch = disposeEpoch;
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
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "extract") {
      await enqueueOp(() => extractEntities({ ...data, reqDisposeEpoch }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message || err),
    });
  }
});
