// DeBERTa-v3-XSmall Zero-Shot Web Worker — off-main-thread 2-class entailment/not_entailment
// zero-shot classification via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 95.9 MB).
//
// Model:    MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33 (MIT, base: microsoft/deberta-v3-xsmall)
// Artifact: onnx/model_quantized.onnx (87,246,195 B) + tokenizer.json (8,656,646 B) + configs (1,597 B) = 95,904,438 B (95.9 MB)
// Contract: pipeline("zero-shot-classification", "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
//                    { device: "wasm", dtype: "q8" })
//           with dynamic config.id2label mapping (0: entailment, 1: not_entailment).
//
// Lifecycle: strictly FIFO opQueue; synchronous reqDisposeEpoch capture BEFORE enqueueOp; myLoadEpoch
// captured AFTER ensureLoaded(); cancelledByEpoch errors are swallowed (never surfaced as UI errors);
// Release calls pipe.dispose?.() while Cache Storage keeps the weights.

import { loadPipeline } from "../../lib/webai.js";
import {
  buildHypothesis,
  DEFAULT_HYPOTHESIS_TEMPLATE,
  DEFAULT_ID2LABEL,
  MAX_POSITION_EMBEDDINGS,
  scoreFromBinaryNliLogits,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./deberta-zs-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = DEFAULT_ID2LABEL;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, classify, parity, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message = "Operation cancelled by dispose or newer load") {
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
    id2label: modelId2Label,
    maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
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
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Load cancelled before start by dispose");
  }
  if (pipe) {
    if (emitReady) post(readyPayload());
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "zero-shot-classification",
      model: "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }
    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    modelId2Label = loaded.pipe?.model?.config?.id2label || DEFAULT_ID2LABEL;
    return pipe;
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

async function scoreRawHypotheses({
  id,
  premise,
  cleanLabels,
  tpl,
  myLoadEpoch,
  myDisposeEpoch,
  emitProgress = true,
}) {
  const tokenizer = pipe.tokenizer;
  const model = pipe.model;
  const fullPremise = tokenizer(premise, { truncation: false, padding: false });
  const premiseTokens = fullPremise?.input_ids?.dims?.at(-1) ??
    fullPremise?.input_ids?.data?.length ?? 0;

  const nliRows = [];
  for (let i = 0; i < cleanLabels.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Classify cancelled mid-pass by dispose or reload");
    }
    const label = cleanLabels[i];
    const hypothesis = buildHypothesis(tpl, label);
    const fullPair = tokenizer(premise, {
      text_pair: hypothesis,
      truncation: false,
      padding: false,
    });
    const fullPairTokens = fullPair?.input_ids?.dims?.at(-1) ??
      fullPair?.input_ids?.data?.length ?? 0;

    const enc = tokenizer(premise, {
      text_pair: hypothesis,
      padding: true,
      truncation: true,
      max_length: MAX_POSITION_EMBEDDINGS,
    });
    const usedTokens = enc?.input_ids?.dims?.at(-1) ?? 0;
    const out = await model(enc);

    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Classify result discarded after dispose or reload");
    }

    const logits = Array.from(out.logits.data, Number);
    nliRows.push({
      label,
      hypothesis,
      logits,
      tokenCount: fullPairTokens,
      usedTokens,
      truncated: fullPairTokens > usedTokens,
    });
    if (emitProgress) {
      post({
        type: "classify-progress",
        id,
        done: i + 1,
        total: cleanLabels.length,
        label,
        usedTokens,
      });
    }
  }

  return { nliRows, premiseTokens };
}

async function runClassification({
  id,
  text = "",
  labels = [],
  hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE,
  multiLabel = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Classify cancelled before load by dispose");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Classify cancelled by dispose or reload");
  }

  const premise = String(text ?? "");
  const cleanLabels = (Array.isArray(labels) ? labels : [])
    .map((l) => String(l ?? "").trim())
    .filter(Boolean);
  if (!premise.trim()) throw new Error("Provide input text to classify.");
  if (!cleanLabels.length) throw new Error("Provide at least one candidate label.");

  const tpl = String(hypothesisTemplate || DEFAULT_HYPOTHESIS_TEMPLATE).trim() ||
    DEFAULT_HYPOTHESIS_TEMPLATE;
  const id2label = pipe.model?.config?.id2label || modelId2Label || DEFAULT_ID2LABEL;

  const t0 = performance.now();
  const { nliRows, premiseTokens } = await scoreRawHypotheses({
    id,
    premise,
    cleanLabels,
    tpl,
    myLoadEpoch,
    myDisposeEpoch,
  });

  const scoredPack = scoreFromBinaryNliLogits(nliRows, id2label, Boolean(multiLabel));
  const ms = Math.round(performance.now() - t0);
  const maxPairTokens = nliRows.reduce((m, r) => Math.max(m, r.tokenCount), 0);
  const maxUsedTokens = nliRows.reduce((m, r) => Math.max(m, r.usedTokens), 0);

  post({
    type: "result",
    id,
    text: premise,
    hypothesisTemplate: tpl,
    multiLabel: Boolean(multiLabel),
    premiseTokens,
    tokenCount: maxPairTokens,
    usedTokens: maxUsedTokens,
    truncated: nliRows.some((r) => r.truncated),
    id2label,
    ...scoredPack,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

async function runCalibrationComparison({
  id,
  text = "",
  labels = [],
  hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Calibration cancelled before load by dispose");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Calibration cancelled by dispose or reload");
  }

  const premise = String(text ?? "");
  const cleanLabels = (Array.isArray(labels) ? labels : [])
    .map((l) => String(l ?? "").trim())
    .filter(Boolean);
  if (!premise.trim()) throw new Error("Provide input text to calibrate.");
  if (!cleanLabels.length) throw new Error("Provide at least one candidate label.");

  const tpl = String(hypothesisTemplate || DEFAULT_HYPOTHESIS_TEMPLATE).trim() ||
    DEFAULT_HYPOTHESIS_TEMPLATE;
  const id2label = pipe.model?.config?.id2label || modelId2Label || DEFAULT_ID2LABEL;

  const t0 = performance.now();
  const { nliRows, premiseTokens } = await scoreRawHypotheses({
    id,
    premise,
    cleanLabels,
    tpl,
    myLoadEpoch,
    myDisposeEpoch,
  });

  const singlePack = scoreFromBinaryNliLogits(nliRows, id2label, false);
  const multiPack = scoreFromBinaryNliLogits(nliRows, id2label, true);
  const ms = Math.round(performance.now() - t0);

  post({
    type: "result",
    id,
    calibration: {
      premiseTokens,
      hypothesisTemplate: tpl,
      id2label,
      single: singlePack,
      multi: multiPack,
      ms,
      device,
      dtype: WASM_DTYPE,
    },
  });
}

async function runPipelineParity({
  id,
  text = "",
  labels = [],
  hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE,
  multiLabel = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Parity cancelled before load by dispose");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Parity cancelled by dispose or reload");
  }

  const premise = String(text ?? "");
  const cleanLabels = (Array.isArray(labels) ? labels : [])
    .map((l) => String(l ?? "").trim())
    .filter(Boolean);
  const tpl = String(hypothesisTemplate || DEFAULT_HYPOTHESIS_TEMPLATE).trim() ||
    DEFAULT_HYPOTHESIS_TEMPLATE;
  const id2label = pipe.model?.config?.id2label || modelId2Label || DEFAULT_ID2LABEL;

  const t0 = performance.now();
  const stock = await pipe(premise, cleanLabels, {
    hypothesis_template: tpl,
    multi_label: Boolean(multiLabel),
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Parity discarded after dispose or reload");
  }
  const { nliRows } = await scoreRawHypotheses({
    id,
    premise,
    cleanLabels,
    tpl,
    myLoadEpoch,
    myDisposeEpoch,
    emitProgress: false,
  });
  const manual = scoreFromBinaryNliLogits(nliRows, id2label, Boolean(multiLabel));
  const stockMap = new Map(
    (stock?.labels || []).map((lbl, idx) => [lbl, Number(stock?.scores?.[idx] ?? 0)]),
  );
  let maxAbsDiff = 0;
  for (const row of manual.scored) {
    const diff = Math.abs(row.score - (stockMap.get(row.label) ?? 0));
    if (diff > maxAbsDiff) maxAbsDiff = diff;
  }

  post({
    type: "result",
    id,
    parity: {
      maxAbsDiff,
      stockLabels: stock?.labels || [],
      stockScores: stock?.scores || [],
      entailmentId: pipe.entailment_id,
      contradictionId: pipe.contradiction_id,
      id2label,
      ms: Math.round(performance.now() - t0),
    },
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  // Capture disposeEpoch synchronously BEFORE enqueueOp so dispose immediately invalidates queued ops.
  const reqDisposeEpoch = disposeEpoch;

  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "classify") {
      await enqueueOp(() => runClassification({ ...data, reqDisposeEpoch }));
    } else if (type === "calibrate") {
      await enqueueOp(() => runCalibrationComparison({ ...data, reqDisposeEpoch }));
    } else if (type === "parity") {
      await enqueueOp(() => runPipelineParity({ ...data, reqDisposeEpoch }));
    } else if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: data.id ?? null,
      message: String(err?.message || err),
    });
  }
});
