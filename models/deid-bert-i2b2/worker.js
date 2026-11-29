// Clinical DeID-BERT Web Worker — off-main-thread 45-label BILOU HIPAA PHI token classification.
//
// Upstream: obi/deid_bert_i2b2 (MIT, Bio_ClinicalBERT fine-tuned on i2b2/UTHealth 2014).
// ONNX:     onnx-community/deid_bert_i2b2-ONNX (onnx/model_quantized.onnx, 108.51 MB q8, WASM).
// Runtime:  shared Transformers.js 3.7.5 via TRANSFORMERS_URL from lib/webai.js (no local pin).
//
// Lifecycle guarantees:
// - Separate loadEpoch / disposeEpoch counters; cancelled work is tagged cancelledByEpoch and never
//   surfaces as a page error after Release from memory.
// - Strict FIFO opQueue serialisation of load / analyze / analyzeBatch / dispose on the single ONNX session.
// - pipe.dispose?.() on Release (Cache Storage weights stay; transformers.js owns its cache).

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";
import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  ID2LABEL,
  MAX_TOKENS,
  mergeBilouSpans,
  NUM_LABELS,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./deid-core.mjs";

let pipe = null;
let loadPromise = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError() {
  const err = new Error("Operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  return err;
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
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - (lastProgressAt.get(key) || 0) >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

/** Coalesced Transformers.js token-classification loader with epoch-safe cleanup. */
async function ensureLoaded() {
  if (pipe) return pipe;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      const { pipeline, env } = await import(TRANSFORMERS_URL);
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
      env.allowLocalModels = false;
      const loaded = await pipeline("token-classification", "onnx-community/deid_bert_i2b2-ONNX", {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) postProgress(p);
        },
      });
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await loaded.dispose?.();
        } catch { /* ignore */ }
        throw makeCancelledError();
      }
      pipe = loaded;
      device = "wasm";
      modelId2Label = loaded?.model?.config?.id2label || ID2LABEL;
      return pipe;
    })().catch((err) => {
      loadPromise = null;
      throw err;
    });
  }
  return loadPromise;
}

async function runSingleAnalysis(text, { minScore = DEFAULT_CONFIDENCE_THRESHOLD } = {}) {
  const src = String(text ?? "");
  if (!src.trim()) {
    return {
      text: src,
      tokens: [],
      allSpans: [],
      spans: [],
      counts: {},
      nanCount: 0,
      tokenCount: 0,
      totalWordPieces: 0,
      truncated: false,
    };
  }

  let totalWordPieces = 0;
  try {
    const enc = pipe.tokenizer(src, { truncation: false, padding: false });
    totalWordPieces = enc?.input_ids?.data?.length || 0;
  } catch {
    totalWordPieces = 0;
  }

  // Pass ignore_labels: [] so raw O + B-/I-/L-/U- predictions are returned for Basics & BILOU merging.
  const raw = await pipe(src, { ignore_labels: [] });
  const rawList = Array.isArray(raw) ? raw : [];
  const merged = mergeBilouSpans(rawList, src, {
    minScore,
    bridgePunctuation: true,
    rescueSubwordTail: true,
  });

  return {
    text: src,
    tokens: merged.tokens,
    allSpans: merged.allSpans,
    spans: merged.spans,
    counts: merged.counts,
    nanCount: merged.nanCount,
    tokenCount: merged.tokens.length,
    totalWordPieces: totalWordPieces || merged.tokens.length + 2,
    truncated: totalWordPieces > MAX_TOKENS || rawList.length >= MAX_TOKENS - 2,
  };
}

async function runAnalyze({ id, text, minScore = DEFAULT_CONFIDENCE_THRESHOLD, reqDisposeEpoch }) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();

  const t0 = performance.now();
  const out = await runSingleAnalysis(text, { minScore });
  if (myLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();

  const ms = Math.round((performance.now() - t0) * 10) / 10;
  post({
    type: "result",
    id,
    ...out,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

async function runAnalyzeBatch({ id, texts = [], minScore = DEFAULT_CONFIDENCE_THRESHOLD, reqDisposeEpoch }) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();

  const list = Array.isArray(texts) ? texts : [];
  const t0 = performance.now();
  const results = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    if (myLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
    const res = await runSingleAnalysis(list[i], { minScore });
    totalNanCount += res.nanCount;
    results.push(res);
  }

  if (myLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  post({
    type: "result",
    id,
    results,
    nanCount: totalNanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

async function handleDispose() {
  const old = pipe;
  pipe = null;
  loadPromise = null;
  if (old) {
    try {
      await old.dispose?.();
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
    } else if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded();
        if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device,
          dtype: WASM_DTYPE,
          sizeMB: WASM_SIZE_MB,
          numLabels: Object.keys(modelId2Label).length || NUM_LABELS,
          id2label: modelId2Label,
          maxTokens: MAX_TOKENS,
        });
      });
    } else if (type === "analyze") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => runAnalyze({ ...data, reqDisposeEpoch }));
    } else if (type === "analyzeBatch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => runAnalyzeBatch({ ...data, reqDisposeEpoch }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
