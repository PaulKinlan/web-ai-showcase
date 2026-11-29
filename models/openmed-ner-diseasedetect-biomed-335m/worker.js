// OpenMed DiseaseDetect BioMed 335M Web Worker — off-main-thread 3-label BIO disease NER.
//
// Upstream: OpenMed/OpenMed-NER-DiseaseDetect-BioMed-335M (Apache-2.0)
// ONNX:     onnx-community/OpenMed-NER-DiseaseDetect-BioMed-335M-ONNX (336.51 MB q8, WASM)
// Runtime:  shared Transformers.js 3.7.5 via TRANSFORMERS_URL from ../../lib/webai.js (no local pin).
//
// Lifecycle:
// - Strict FIFO opQueue serialization of all ONNX Runtime operations (load, analyze, analyzeBatch, dispose).
// - Synchronous pre-enqueueOp reqDisposeEpoch capture, post-ensureLoaded loadEpoch capture, and
//   single synchronous `disposeEpoch += 1; loadEpoch += 1;` inside `type === "dispose"`.
// - Disposes both `pipe.dispose?.()` and `pipe.model?.dispose?.()` on Release.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  CONFIG_VOCAB_SIZE,
  DEFAULT_CONFIDENCE_THRESHOLD,
  ID2LABEL,
  MAX_POSITION_EMBEDDINGS,
  mergeDiseaseBioSpans,
  NUM_LABELS,
  softmax,
  TOKENIZER_VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./openmed-disease-core.mjs";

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

function makeCancelError(message = "Operation cancelled by dispose or reload epoch") {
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
      // Ignore pipeline disposal error on Release.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal error on Release.
    }
  }
}

function buildReadyPayload() {
  const cfg = pipe?.model?.config || {};
  const tokModel = pipe?.tokenizer?.model || {};
  const tokVocabCount = Array.isArray(tokModel.vocab)
    ? tokModel.vocab.length
    : tokModel.tokens_to_ids instanceof Map
    ? tokModel.tokens_to_ids.size
    : TOKENIZER_VOCAB_SIZE;
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    numLabels: Object.keys(modelId2Label).length || NUM_LABELS,
    id2label: modelId2Label,
    maxPositionEmbeddings: Number(cfg.max_position_embeddings ?? MAX_POSITION_EMBEDDINGS),
    vocabSize: Number(cfg.vocab_size ?? CONFIG_VOCAB_SIZE),
    tokenizerVocabSize: tokVocabCount || TOKENIZER_VOCAB_SIZE,
  };
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Load cancelled by dispose before start");
  }
  if (pipe) {
    if (emitReady) post(buildReadyPayload());
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) post(buildReadyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Load cancelled before pipeline initialization");
    }

    const loadedPipe = await pipeline(
      "token-classification",
      "onnx-community/OpenMed-NER-DiseaseDetect-BioMed-335M-ONNX",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) postProgress(p);
        },
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      try {
        await loadedPipe?.model?.dispose?.();
      } catch {
        // Ignore model disposal error on cancelled load.
      }
      throw makeCancelError("Load cancelled right after pipeline creation");
    }

    pipe = loadedPipe;
    device = "wasm";
    modelId2Label = loadedPipe?.model?.config?.id2label || ID2LABEL;
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Load invalidated right after completion");
    }
    if (emitReady) post(buildReadyPayload());
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function extractTokenLogits(src) {
  try {
    const enc = pipe.tokenizer(src, {
      padding: true,
      truncation: true,
      max_length: MAX_POSITION_EMBEDDINGS,
    });
    const out = await pipe.model(enc);
    const dims = out?.logits?.dims || [];
    const seqLen = Number(dims[1] ?? 0);
    const numClasses = Number(dims[2] ?? NUM_LABELS);
    const data = out?.logits?.data;
    if (!data || !seqLen || !numClasses) return null;
    return { data, seqLen, numClasses };
  } catch {
    return null;
  }
}

async function clipToMaxWordPieces(src, maxTokens = MAX_POSITION_EMBEDDINGS) {
  let totalWordPieces = 0;
  try {
    const enc = pipe.tokenizer(src, { truncation: false, padding: false });
    totalWordPieces = enc?.input_ids?.dims?.at(-1) ?? enc?.input_ids?.data?.length ?? 0;
  } catch {
    totalWordPieces = 0;
  }
  if (totalWordPieces <= maxTokens) {
    return { clippedSrc: src, totalWordPieces, truncated: false };
  }
  // Binary-search the longest character prefix whose WordPiece count fits within maxTokens
  // (tokenizer_config.json sets model_max_length = 1e30 while BertModel max_position_embeddings = 512).
  let lo = 0;
  let hi = src.length;
  let best = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const candidate = src.slice(0, mid);
    const enc = pipe.tokenizer(candidate, { truncation: false, padding: false });
    const len = enc?.input_ids?.dims?.at(-1) ?? enc?.input_ids?.data?.length ?? 0;
    if (len <= maxTokens) {
      best = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  let snapped = best;
  if (best < src.length && best > 0 && !/\s/.test(src[best])) {
    const ws = src.lastIndexOf(" ", best);
    if (ws > Math.floor(best * 0.7)) snapped = ws;
  }
  return {
    clippedSrc: src.slice(0, snapped),
    totalWordPieces,
    truncated: true,
  };
}

async function runSingleAnalysis(
  text,
  {
    minScore = DEFAULT_CONFIDENCE_THRESHOLD,
    repairOrphanI = true,
    mergeSubwordO = true,
    bridgeHyphens = true,
    includeLogits = false,
  } = {},
) {
  const src = String(text ?? "");
  if (!src.trim()) {
    return {
      text: src,
      tokens: [],
      allSpans: [],
      spans: [],
      bioStats: {
        bCount: 0,
        iCount: 0,
        oCount: 0,
        orphanICount: 0,
        repairedSpans: 0,
        strictDroppedTokens: 0,
      },
      nanCount: 0,
      tokenCount: 0,
      totalWordPieces: 0,
      truncated: false,
    };
  }

  const { clippedSrc, totalWordPieces, truncated } = await clipToMaxWordPieces(
    src,
    MAX_POSITION_EMBEDDINGS,
  );

  // Pass ignore_labels: [] so O, B-DISEASE, and I-DISEASE scores are all returned for inspection.
  const raw = await pipe(clippedSrc, { ignore_labels: [] });
  const rawList = Array.isArray(raw) ? raw : [];

  let enrichedRaw = rawList;
  if (includeLogits && rawList.length > 0) {
    const tensor = await extractTokenLogits(clippedSrc);
    if (tensor) {
      enrichedRaw = rawList.map((item) => {
        const pos = Number(item?.index);
        if (Number.isInteger(pos) && pos >= 0 && pos < tensor.seqLen) {
          const base = pos * tensor.numClasses;
          const logits = [];
          for (let c = 0; c < tensor.numClasses; c++) {
            logits.push(Number(tensor.data[base + c]));
          }
          const probs = softmax(logits);
          return { ...item, logits, probs };
        }
        return item;
      });
    }
  }

  const merged = mergeDiseaseBioSpans(enrichedRaw, clippedSrc, {
    minScore,
    repairOrphanI,
    mergeSubwordO,
    bridgeHyphens,
  });

  return {
    text: src,
    tokens: merged.tokens,
    allSpans: merged.allSpans,
    spans: merged.spans,
    bioStats: merged.bioStats,
    nanCount: merged.nanCount,
    tokenCount: merged.tokens.length,
    totalWordPieces: totalWordPieces || merged.tokens.length + 2,
    truncated: truncated || rawList.length >= MAX_POSITION_EMBEDDINGS - 2,
  };
}

async function runAnalyze({
  id,
  text,
  minScore = DEFAULT_CONFIDENCE_THRESHOLD,
  repairOrphanI = true,
  mergeSubwordO = true,
  bridgeHyphens = true,
  includeLogits = false,
  reqDisposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError();
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError();
  }

  const t0 = performance.now();
  const out = await runSingleAnalysis(text, {
    minScore,
    repairOrphanI,
    mergeSubwordO,
    bridgeHyphens,
    includeLogits,
  });
  if (myLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Analyze result discarded after dispose or reload");
  }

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

async function runAnalyzeBatch({
  id,
  texts = [],
  minScore = DEFAULT_CONFIDENCE_THRESHOLD,
  repairOrphanI = true,
  mergeSubwordO = true,
  bridgeHyphens = true,
  reqDisposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError();
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError();
  }

  const list = Array.isArray(texts) ? texts : [];
  const t0 = performance.now();
  const results = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    if (myLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Batch analyze cancelled mid-loop");
    }
    const res = await runSingleAnalysis(list[i], {
      minScore,
      repairOrphanI,
      mergeSubwordO,
      bridgeHyphens,
      includeLogits: false,
    });
    totalNanCount += res.nanCount;
    results.push(res);
  }

  if (myLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch result discarded after dispose or reload");
  }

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

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  // Capture disposeEpoch synchronously BEFORE enqueueOp so later dispose cancels queued work.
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
    } else if (type === "analyze") {
      await enqueueOp(() => runAnalyze({ ...data, reqDisposeEpoch }));
    } else if (type === "analyzeBatch") {
      await enqueueOp(() => runAnalyzeBatch({ ...data, reqDisposeEpoch }));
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
