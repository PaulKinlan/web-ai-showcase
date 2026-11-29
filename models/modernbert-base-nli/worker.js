// ModernBERT-Base NLI Web Worker — off-main-thread long-context zero-shot classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 150.87 MB).
//
// Model:    onnx-community/ModernBERT-base-nli-ONNX (Apache-2.0, base: tasksource/ModernBERT-base-nli)
// Artifact: onnx/model_quantized.onnx / onnx/model_int8.onnx (150,873,420 B, q8)
// Contract: pipeline("zero-shot-classification", "onnx-community/ModernBERT-base-nli-ONNX",
//                    { device: "wasm", dtype: "q8" })
//           with dynamic config.id2label mapping (0: entailment, 1: neutral, 2: contradiction)
//           and optional maxLength truncation for 512-tok BERT-clip vs full RoPE context audits.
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
  MEASURED_TOKEN_CEILING,
  scoreFromNliLogits,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./modernbert-nli-core.mjs";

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
    measuredCeiling: MEASURED_TOKEN_CEILING,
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
      model: "onnx-community/ModernBERT-base-nli-ONNX",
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

function clampMaxLength(raw) {
  if (raw == null || raw === "" || Number(raw) <= 0) return null;
  const n = Math.floor(Number(raw));
  return Math.max(32, Math.min(MEASURED_TOKEN_CEILING, n));
}

async function runClassification({
  id,
  text = "",
  labels = [],
  hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE,
  multiLabel = false,
  maxLength = null,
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
  const cap = clampMaxLength(maxLength);
  const tokenizer = pipe.tokenizer;
  const model = pipe.model;
  const id2label = model?.config?.id2label || modelId2Label || DEFAULT_ID2LABEL;

  const t0 = performance.now();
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

    let effectivePremise = premise;
    if (cap && fullPairTokens > cap) {
      // Truncate ONLY the premise ("only_first") so the hypothesis text_pair is never sliced off.
      const hypOnly = tokenizer(hypothesis, { truncation: false, padding: false });
      const hypLen = hypOnly?.input_ids?.dims?.at(-1) ?? hypOnly?.input_ids?.data?.length ?? 16;
      const premiseBudget = Math.max(8, cap - hypLen);
      const clippedIds = fullPremise?.input_ids?.data
        ? Array.from(fullPremise.input_ids.data.slice(0, premiseBudget), Number)
        : [];
      if (clippedIds.length) {
        effectivePremise = tokenizer.decode(clippedIds, { skip_special_tokens: true });
      }
    }

    const tokOpts = {
      text_pair: hypothesis,
      padding: true,
      truncation: true,
      ...(cap ? { max_length: cap } : {}),
    };
    const enc = tokenizer(effectivePremise, tokOpts);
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
    post({
      type: "classify-progress",
      id,
      done: i + 1,
      total: cleanLabels.length,
      label,
      usedTokens,
    });
  }

  const computed = scoreFromNliLogits(nliRows, id2label, Boolean(multiLabel));
  const ms = Math.round(performance.now() - t0);
  const maxUsedTokens = nliRows.reduce((m, r) => Math.max(m, r.usedTokens), 0);
  const maxFullTokens = nliRows.reduce((m, r) => Math.max(m, r.tokenCount), 0);

  post({
    type: "result",
    id,
    text: premise,
    hypothesisTemplate: tpl,
    multiLabel: Boolean(multiLabel),
    maxLength: cap,
    premiseTokens,
    tokenCount: maxFullTokens,
    usedTokens: maxUsedTokens,
    truncated: nliRows.some((r) => r.truncated),
    scored: computed.scored,
    nli: computed.nli,
    classNames: computed.classNames,
    indices: computed.indices,
    nanCount: computed.nanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

async function runParity({
  id,
  text = "",
  labels = [],
  hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE,
  multiLabel = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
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

  const t0 = performance.now();
  const stock = await pipe(premise, cleanLabels, {
    hypothesis_template: tpl,
    multi_label: Boolean(multiLabel),
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Parity discarded after dispose or reload");
  }

  const id2label = pipe.model?.config?.id2label || modelId2Label || DEFAULT_ID2LABEL;
  const manualRows = [];
  for (const label of cleanLabels) {
    const hypothesis = buildHypothesis(tpl, label);
    const enc = pipe.tokenizer(premise, { text_pair: hypothesis, padding: true, truncation: true });
    const out = await pipe.model(enc);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Parity discarded mid-pass after dispose or reload");
    }
    manualRows.push({
      label,
      hypothesis,
      logits: Array.from(out.logits.data, Number),
      tokenCount: enc.input_ids.dims.at(-1),
      usedTokens: enc.input_ids.dims.at(-1),
      truncated: false,
    });
  }

  const manual = scoreFromNliLogits(manualRows, id2label, Boolean(multiLabel));
  const stockMap = new Map(stock.labels.map((lbl, idx) => [lbl, stock.scores[idx]]));
  let maxAbsDiff = 0;
  for (const row of manual.scored) {
    const ref = stockMap.get(row.label) ?? 0;
    maxAbsDiff = Math.max(maxAbsDiff, Math.abs(row.score - ref));
  }

  post({
    type: "result",
    id,
    parity: {
      maxAbsDiff,
      labels: stock.labels,
      stockScores: stock.scores,
      manualScores: manual.scored.map((s) => s.score),
      ms: Math.round(performance.now() - t0),
    },
  });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  const { type, id } = msg;
  try {
    if (type === "dispose") {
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
    } else if (type === "classify") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runClassification({
          id,
          text: msg.text,
          labels: msg.labels,
          hypothesisTemplate: msg.hypothesisTemplate,
          multiLabel: msg.multiLabel,
          maxLength: msg.maxLength,
          reqDisposeEpoch,
        })
      );
    } else if (type === "parity") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runParity({
          id,
          text: msg.text,
          labels: msg.labels,
          hypothesisTemplate: msg.hypothesisTemplate,
          multiLabel: msg.multiLabel,
          reqDisposeEpoch,
        })
      );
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
