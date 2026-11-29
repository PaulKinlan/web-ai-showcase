// DistilBERT-NER Web Worker — off-main-thread CoNLL-2003 token classification.
//
// Model:    dslim/distilbert-NER (Apache-2.0) — browser ONNX onnx-community/distilbert-NER-ONNX
// Artifact: onnx/model_quantized.onnx (65,772,734 B, int8 "q8"), CPU WASM via shared ../../lib/webai.js
// API:      pipeline("token-classification", "onnx-community/distilbert-NER-ONNX", { device: "wasm", dtype: "q8" })
//           called with { ignore_labels: [] } so every WordPiece (including O) comes back. Transformers.js
//           3.7.5 returns { entity, score, index, word } per token and no character offsets, so the shared
//           ner-core.mjs aligner recovers offsets and merges BIO spans. Optionally (withProbs) the same
//           loaded model runs one extra forward pass to expose the full 9-way softmax per token for the
//           "average" word strategy and the probability inspector; a parity counter checks its argmax
//           matches the pipeline's label for every token.
//
// Concurrency: one strict FIFO opQueue for load / extract / extractBatch / dispose; separate
// loadEpoch / disposeEpoch counters so a Release or reload cancels queued + in-flight work cleanly.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  argmax,
  chunkText,
  DEFAULT_STRATEGY,
  ID2LABEL,
  MAX_SEQ_LEN,
  mergeEntities,
  NUM_LABELS,
  shiftOffsets,
  softmax,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./ner-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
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

function readyPayload() {
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    numLabels: Object.keys(modelId2Label).length || NUM_LABELS,
    id2label: modelId2Label,
  };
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

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }
  if (pipe) {
    if (emitReady) post(readyPayload());
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before pipeline init");
    }
    // Literal model ID at the pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline("token-classification", "onnx-community/distilbert-NER-ONNX", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on a cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }
    pipe = loadedPipe;
    device = "wasm";
    modelId2Label = loadedPipe?.model?.config?.id2label || ID2LABEL;
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) post(readyPayload());
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

/** Extra forward pass on the SAME loaded model → full 9-way softmax row per input position. */
async function forwardProbs(text) {
  const inputs = pipe.tokenizer(text, { truncation: true });
  const out = await pipe.model(inputs);
  const logits = out.logits;
  const [, seq, nl] = logits.dims;
  const data = logits.data;
  const rows = [];
  let nanCount = 0;
  for (let j = 0; j < seq; j++) {
    const row = Array.from(data.subarray(j * nl, (j + 1) * nl), Number);
    for (const v of row) if (!Number.isFinite(v)) nanCount += 1;
    rows.push(softmax(row));
  }
  return { rows, seq, nanCount };
}

async function runOne(text, { withProbs = false, strategy = DEFAULT_STRATEGY } = {}) {
  const src = String(text ?? "");
  const empty = {
    text: src,
    tokens: [],
    words: [],
    allSpans: [],
    nanCount: 0,
    tokenCount: 0,
    chunks: 0,
    truncated: false,
    disagreements: 0,
    unaligned: 0,
    parity: null,
    pipelineMs: 0,
    probsMs: 0,
  };
  if (!src.trim()) return empty;

  const chunks = chunkText(src, { maxChars: 1400 });
  const tokens = [];
  const words = [];
  const allSpans = [];
  let nanCount = 0;
  let tokenCount = 0;
  let truncated = false;
  let disagreements = 0;
  let unaligned = 0;
  let parityChecked = 0;
  let parityAgree = 0;
  let pipelineMs = 0;
  let probsMs = 0;

  for (let c = 0; c < chunks.length; c++) {
    const chunk = chunks[c];
    const t0 = performance.now();
    const raw = await pipe(chunk.text, { ignore_labels: [] });
    pipelineMs += performance.now() - t0;
    let rawList = Array.isArray(raw) ? raw : [];

    if (withProbs) {
      const t1 = performance.now();
      const fp = await forwardProbs(chunk.text);
      probsMs += performance.now() - t1;
      nanCount += fp.nanCount;
      if (fp.seq >= MAX_SEQ_LEN) truncated = true;
      rawList = rawList.map((t) => {
        const row = fp.rows[t.index];
        if (!row) return t;
        parityChecked += 1;
        if (modelId2Label[argmax(row)] === t.entity) parityAgree += 1;
        return { ...t, probs: row };
      });
    }
    if (rawList.length >= MAX_SEQ_LEN - 2) truncated = true;

    const merged = mergeEntities(rawList, chunk.text, { strategy, id2label: modelId2Label });
    nanCount += merged.nanCount;
    tokenCount += merged.tokens.length;
    disagreements += merged.disagreements;
    unaligned += merged.unaligned;
    for (const t of shiftOffsets(merged.tokens, chunk.start)) tokens.push({ ...t, chunk: c });
    for (const w of shiftOffsets(merged.words, chunk.start)) {
      words.push({ ...w, chunk: c, pieces: shiftOffsets(w.pieces, chunk.start) });
    }
    for (const s of shiftOffsets(merged.allSpans, chunk.start)) allSpans.push({ ...s, text: src.slice(s.start, s.end), chunk: c });
  }

  return {
    text: src,
    tokens,
    words,
    allSpans,
    nanCount,
    tokenCount,
    chunks: chunks.length,
    truncated,
    disagreements,
    unaligned,
    parity: withProbs ? { checked: parityChecked, agree: parityAgree } : null,
    pipelineMs: Math.round(pipelineMs),
    probsMs: Math.round(probsMs),
  };
}

async function extract(data, reqDisposeEpoch = disposeEpoch) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("Extract cancelled by dispose before start");
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Extract cancelled by dispose or reload");
  }
  const t0 = performance.now();
  const out = await runOne(data.text, { withProbs: Boolean(data.withProbs), strategy: data.strategy || DEFAULT_STRATEGY });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Extract result discarded after dispose or reload");
  }
  post({ type: "result", id: data.id, ...out, ms: Math.round(performance.now() - t0), device, dtype: WASM_DTYPE });
}

async function extractBatch(data, reqDisposeEpoch = disposeEpoch) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("Batch cancelled by dispose before start");
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Batch cancelled by dispose or reload");
  }
  const docs = Array.isArray(data.docs) ? data.docs : [];
  const results = [];
  const t0 = performance.now();
  let totalNan = 0;
  for (let i = 0; i < docs.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Batch cancelled mid-run by dispose or reload");
    }
    const d = docs[i] || {};
    // Full softmax rows keep the "average" word strategy identical to the single-text routes.
    const out = await runOne(d.text, { withProbs: data.withProbs !== false, strategy: data.strategy || DEFAULT_STRATEGY });
    totalNan += out.nanCount;
    // Keep batch payloads lean: spans + counts per doc (tokens are not needed for the corpus view).
    results.push({
      id: d.id,
      title: d.title,
      text: out.text,
      allSpans: out.allSpans,
      tokenCount: out.tokenCount,
      chunks: out.chunks,
      nanCount: out.nanCount,
      pipelineMs: out.pipelineMs,
    });
    post({ type: "batchProgress", id: data.id, done: i + 1, total: docs.length });
  }
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Batch result discarded after dispose or reload");
  }
  post({
    type: "batchResult",
    id: data.id,
    results,
    totalNanCount: totalNan,
    ms: Math.round(performance.now() - t0),
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Bump both epochs synchronously so queued and in-flight work aborts before the pipe is freed.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      return;
    }
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "extract") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => extract(data, reqDisposeEpoch));
    } else if (type === "extractBatch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => extractBatch(data, reqDisposeEpoch));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
