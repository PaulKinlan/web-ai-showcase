// BERT-Base Uncased NER Web Worker — off-main-thread CoNLL-2003 token classification.
//
// Upstream: dslim/bert-base-NER-uncased (MIT, google-bert/bert-base-uncased fine-tuned on CoNLL-2003)
// Browser:  Xenova/bert-base-NER-uncased (onnx/model_quantized.onnx, 110.84 MB q8 WASM)
// Runtime:  shared Transformers.js 3.7.5 via TRANSFORMERS_URL from ../../lib/webai.js (no local pin).
//
// Lifecycle guarantees:
// - Strict FIFO opQueue serializing load / extract / compareCases / dispose on the single ORT session.
// - Single synchronous disposeEpoch += 1 inside type === "dispose" before enqueueOp().
// - Pre-enqueueOp synchronous reqDispose capture on every operation.
// - Cancelled operations throw err.cancelledByEpoch = true so Release never flashes .status.err.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  argmax,
  chunkText,
  countNonFinite,
  DEFAULT_STRATEGY,
  DO_LOWER_CASE,
  ID2LABEL,
  MAX_SEQ_LEN,
  mergeEntities,
  NUM_LABELS,
  shiftOffsets,
  softmax,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./bert-ner-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
let doLowerCase = DO_LOWER_CASE;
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
    doLowerCase,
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

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }
  if (pipe) {
    if (emitReady) post(readyPayload());
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before pipeline init");
    }
    const loadedPipe = await pipeline(
      "token-classification",
      "Xenova/bert-base-NER-uncased",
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
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }
    pipe = loadedPipe;
    device = "wasm";
    modelId2Label = loadedPipe?.model?.config?.id2label || ID2LABEL;
    const tokCfg = loadedPipe?.tokenizer?.config;
    doLowerCase = Boolean(
      loadedPipe?.tokenizer?.do_lower_case ?? tokCfg?.do_lower_case ?? DO_LOWER_CASE,
    );
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post(readyPayload());
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

/** Extra forward pass on the SAME loaded model for 9-way softmax, input_ids, and raw logits. */
async function forwardDetails(text) {
  const inputs = pipe.tokenizer(text, { truncation: true });
  const inputIds = Array.from(inputs?.input_ids?.data || [], Number);
  const out = await pipe.model(inputs);
  const logits = out.logits;
  const [, seq, nl] = logits.dims;
  const data = logits.data;
  const rows = [];
  let nanCount = 0;
  for (let j = 0; j < seq; j++) {
    const row = Array.from(data.subarray(j * nl, (j + 1) * nl), Number);
    nanCount += countNonFinite(row);
    rows.push(softmax(row));
  }
  const headLogits = Array.from(data.subarray(0, Math.min(data.length, 64)), Number);
  return { rows, seq, inputIds, headLogits, nanCount };
}

async function runOne(text, { withProbs = false, strategy = DEFAULT_STRATEGY } = {}) {
  const src = String(text ?? "");
  if (!src.trim()) {
    return {
      text: src,
      tokens: [],
      words: [],
      allSpans: [],
      inputIds: [],
      headLogits: [],
      nanCount: 0,
      tokenCount: 0,
      chunks: 0,
      truncated: false,
      parity: null,
      pipelineMs: 0,
      probsMs: 0,
    };
  }

  const chunks = chunkText(src, { maxChars: 1400 });
  const tokens = [];
  const words = [];
  const allSpans = [];
  let firstChunkIds = [];
  let firstHeadLogits = [];
  let nanCount = 0;
  let tokenCount = 0;
  let truncated = false;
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
      const fp = await forwardDetails(chunk.text);
      probsMs += performance.now() - t1;
      nanCount += fp.nanCount;
      if (c === 0) {
        firstChunkIds = fp.inputIds;
        firstHeadLogits = fp.headLogits;
      }
      if (fp.seq >= MAX_SEQ_LEN) truncated = true;
      rawList = rawList.map((t) => {
        const row = fp.rows[t.index];
        if (!row) return t;
        parityChecked += 1;
        if (modelId2Label[argmax(row)] === t.entity) parityAgree += 1;
        return { ...t, probs: row };
      });
    } else if (c === 0) {
      try {
        const enc = pipe.tokenizer(chunk.text, { truncation: true });
        firstChunkIds = Array.from(enc?.input_ids?.data || [], Number);
      } catch {
        firstChunkIds = [];
      }
    }

    if (rawList.length >= MAX_SEQ_LEN - 2) truncated = true;

    const merged = mergeEntities(rawList, chunk.text, {
      strategy,
      id2label: modelId2Label,
    });
    nanCount += merged.nanCount;
    tokenCount += merged.tokens.length;
    for (const t of shiftOffsets(merged.tokens, chunk.start)) tokens.push({ ...t, chunk: c });
    for (const w of shiftOffsets(merged.words, chunk.start)) {
      words.push({ ...w, chunk: c, pieces: shiftOffsets(w.pieces, chunk.start) });
    }
    for (const s of shiftOffsets(merged.allSpans, chunk.start)) {
      allSpans.push({ ...s, text: src.slice(s.start, s.end), chunk: c });
    }
  }

  return {
    text: src,
    tokens,
    words,
    allSpans,
    inputIds: firstChunkIds,
    headLogits: firstHeadLogits,
    nanCount,
    tokenCount,
    chunks: chunks.length,
    truncated,
    parity: withProbs ? { checked: parityChecked, agree: parityAgree } : null,
    pipelineMs: Math.round(pipelineMs),
    probsMs: Math.round(probsMs),
  };
}

async function extract(data, reqDispose = disposeEpoch) {
  const myDispose = reqDispose;
  if (myDispose !== disposeEpoch) {
    throw makeCancelError("Extract cancelled by dispose before start");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDispose: myDispose });
  const myLoadEpoch = loadEpoch;
  if (myDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Extract cancelled by dispose or reload");
  }
  const t0 = performance.now();
  const out = await runOne(data.text, {
    withProbs: Boolean(data.withProbs),
    strategy: data.strategy || DEFAULT_STRATEGY,
  });
  if (myDispose !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Extract result discarded after dispose or reload");
  }
  post({
    type: "result",
    id: data.id,
    ...out,
    ms: Math.max(1, Math.round(performance.now() - t0)),
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(() => disposeLoaded());
      return;
    }

    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDispose }));
    } else if (type === "extract") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => extract(data, reqDispose));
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
