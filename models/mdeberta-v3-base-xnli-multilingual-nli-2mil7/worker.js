// mDeBERTa-v3 Multilingual XNLI Web Worker — off-main-thread 100-language zero-shot NLI
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 355.0 MB total).
//
// Upstream: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (MIT)
// Artifact: Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
//           onnx/model_quantized.onnx (338,679,132 B) + tokenizer.json (16,316,151 B) + configs (1,553 B)
// Contract: pipeline("zero-shot-classification", "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
//                    { device: "wasm", dtype: "q8" })
//           with dynamic config.id2label mapping ({0: entailment, 1: neutral, 2: contradiction})
//           and SentencePiece 251k subword inspection.
//
// Lifecycle: strictly FIFO opQueue; synchronous reqDisposeEpoch capture BEFORE enqueueOp; myLoadEpoch
// captured AFTER ensureLoaded(); single synchronous disposeEpoch += 1 inside type === "dispose" only;
// cancelledByEpoch / isDisposed errors are suppressed; Release calls pipe.dispose?.().

import { loadPipeline } from "../../lib/webai.js";
import {
  buildHypothesis,
  DEFAULT_HYPOTHESIS_TEMPLATE,
  DEFAULT_ID2LABEL,
  detectScriptFamily,
  MAX_POSITION_EMBEDDINGS,
  scoreFromNliLogits,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./mdeberta-core.mjs";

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
  err.isDisposed = true;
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
    vocabSize: VOCAB_SIZE,
  };
}

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single bump lives in message handler).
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
      model: "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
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

function inspectSentencePieceTokens(tokenizer, premise) {
  try {
    const enc = tokenizer(premise, { truncation: false, padding: false });
    const ids = Array.from(enc?.input_ids?.data ?? [], Number);
    const unkId = Number(tokenizer.unk_token_id ?? 3);
    const clsId = Number(tokenizer.cls_token_id ?? 1);
    const sepId = Number(tokenizer.sep_token_id ?? 2);
    const padId = Number(tokenizer.pad_token_id ?? 0);
    const vocab = tokenizer.model?.vocab || null;

    let unkCount = 0;
    const pieces = [];
    const maxPreview = 48;
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (id === unkId) unkCount += 1;
      if (i < maxPreview) {
        const rawTok = Array.isArray(vocab) ? vocab[id] : vocab?.[id];
        const decoded = typeof rawTok === "string" ? rawTok : tokenizer.decode([id], {
          skip_special_tokens: false,
          clean_up_tokenization_spaces: false,
        });
        pieces.push({
          index: i,
          id,
          token: decoded || `[#${id}]`,
          isSpecial: id === clsId || id === sepId || id === padId,
          isUnknown: id === unkId,
        });
      }
    }
    return {
      premiseTokens: ids.length,
      unkCount,
      pieces,
    };
  } catch {
    return { premiseTokens: 0, unkCount: 0, pieces: [] };
  }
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
  const tokenizer = pipe.tokenizer;
  const model = pipe.model;
  const id2label = model?.config?.id2label || modelId2Label || DEFAULT_ID2LABEL;

  const t0 = performance.now();
  const tokInfo = inspectSentencePieceTokens(tokenizer, premise);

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
    scriptFamily: detectScriptFamily(premise),
    hypothesisTemplate: tpl,
    multiLabel: Boolean(multiLabel),
    premiseTokens: tokInfo.premiseTokens,
    unkCount: tokInfo.unkCount,
    pieces: tokInfo.pieces,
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
    const enc = pipe.tokenizer(premise, {
      text_pair: hypothesis,
      padding: true,
      truncation: true,
      max_length: MAX_POSITION_EMBEDDINGS,
    });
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
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
