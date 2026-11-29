// DistilBERT Cased Distilled SQuAD Web Worker — extractive Question Answering (SQuAD v1.1)
// strictly off the main thread.
//
// Upstream model: distilbert/distilbert-base-cased-distilled-squad (Apache-2.0, 6-layer DistilBERT, do_lower_case: false)
// Loaded ONNX:    Xenova/distilbert-base-cased-distilled-squad (onnx/model_quantized.onnx, 65.81 MB, q8)
// Runtime:        shared Transformers.js 3.7.5 via ../../lib/webai.js (CPU WASM q8)
//
// Lifecycle guarantees:
// - Synchronous pre-enqueueOp reqDisposeEpoch capture + post-ensureLoaded() loadEpoch capture.
// - Single synchronous disposeEpoch increment inside type === "dispose" + err.cancelledByEpoch suppression.
// - Strictly FIFO opQueue serialization across load, answer, probeCasedVsLower, probeWindows, and dispose.
// - Genuine pipe.dispose?.() on Release from memory (Cache Storage assets stay cached).

import { loadPipeline } from "../../lib/webai.js";
import {
  analyzeCaseFidelity,
  clampNumber,
  computeSquadV1Margins,
  countNonFinite,
  decodeCandidateSpans,
  DEFAULT_MAX_ANSWER_LEN,
  DEFAULT_TOPK,
  findContextTokenRange,
  locateSpanInContext,
  MAX_ALLOWED_ANSWER_LEN,
  MAX_SEQ_LENGTH,
  mergeWindowAnswers,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  softmaxOverIndices,
  splitContextWindows,
  summarizeTokenCasing,
  summarizeWordPieceSpan,
} from "./squad-cased-core.mjs";

let pipe = null;
let loadPromise = null;
let device = "wasm";

let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Operation cancelled by dispose/reload epoch") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

const lastProgressAt = new Map();
function postProgress(p, myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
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

/** Coalesced Transformers.js pipeline loader with epoch-safe cleanup on dispose. */
async function ensureLoaded({ emitReady = false, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("Load cancelled before start by dispose");
  }
  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        maxSeqLength: MAX_SEQ_LENGTH,
      });
    }
    return pipe;
  }

  if (loadPromise) {
    const existing = await loadPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelledError("Coalesced load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        maxSeqLength: MAX_SEQ_LENGTH,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "question-answering",
      model: "Xenova/distilbert-base-cased-distilled-squad",
      backend: "wasm",
      dtype: "q8",
      onProgress: (p) => postProgress(p, myLoadEpoch, myDisposeEpoch),
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelledError("Model load cancelled by dispose or newer load");
    }

    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return pipe;
  })();

  loadPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelledError("Model load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        maxSeqLength: MAX_SEQ_LENGTH,
      });
    }
    return resolved;
  } finally {
    if (loadPromise === task) {
      loadPromise = null;
    }
  }
}

function idsToWordPieces(tok, ids) {
  if (!tok || !ids?.length) return [];
  if (typeof tok.model?.convert_ids_to_tokens === "function") {
    return tok.model.convert_ids_to_tokens(ids);
  }
  return ids.map((id) => tok.decode([id], { skip_special_tokens: false }));
}

/**
 * Inspect raw DistilBertForQuestionAnswering start_logits & end_logits on the shared loaded model:
 * - Sequence layout: [CLS] question [SEP] context [SEP] (DistilBERT omits token_type_ids).
 * - Cased WordPiece (do_lower_case: false, 28,996 vocab) preserves proper nouns, acronyms, and symbols.
 * - Softmax normalized strictly across valid context tokens [ctxStart..ctxEnd] (SQuAD v1.1).
 * - Decodes top_k spans constrained by max_answer_len with WordPiece ## & casing telemetry.
 */
async function runLogitPass(
  question,
  context,
  {
    topK = DEFAULT_TOPK,
    maxAnswerLen = DEFAULT_MAX_ANSWER_LEN,
    includeInternals = false,
  } = {},
) {
  const tok = pipe.tokenizer;
  const model = pipe.model;

  const fullEnc = tok(question, { text_pair: context, padding: false, truncation: false });
  const rawTokenCount = fullEnc?.input_ids?.data?.length ?? 0;
  const truncated = rawTokenCount > MAX_SEQ_LENGTH;

  const enc = tok(question, {
    text_pair: context,
    padding: true,
    truncation: true,
    max_length: MAX_SEQ_LENGTH,
  });

  const modelInputs = {
    input_ids: enc.input_ids,
    attention_mask: enc.attention_mask,
  };
  const logits = await model(modelInputs);

  const ids = Array.from(enc.input_ids.data, Number);
  const startLogits = Array.from(logits.start_logits.data, Number);
  const endLogits = Array.from(logits.end_logits.data, Number);
  const nanCount = countNonFinite(startLogits, endLogits);

  const { questionStart, questionEnd, ctxStart, ctxEnd } = findContextTokenRange(
    ids,
    tok.sep_token_id ?? 102,
  );
  const validIndices = [];
  for (let i = ctxStart; i <= ctxEnd; i++) validIndices.push(i);

  const startProbsFull = softmaxOverIndices(startLogits, validIndices);
  const endProbsFull = softmaxOverIndices(endLogits, validIndices);

  const clsStartLogit = Number(startLogits[0] ?? 0);
  const clsEndLogit = Number(endLogits[0] ?? 0);

  let argStart = ctxStart;
  let argEnd = ctxStart;
  for (let i = ctxStart; i <= ctxEnd; i++) {
    if ((startProbsFull[i] ?? 0) > (startProbsFull[argStart] ?? -1)) argStart = i;
    if ((endProbsFull[i] ?? 0) > (endProbsFull[argEnd] ?? -1)) argEnd = i;
  }

  const k = Math.round(clampNumber(topK, 1, 10, DEFAULT_TOPK));
  const maxLen = Math.round(
    clampNumber(maxAnswerLen, 1, MAX_ALLOWED_ANSWER_LEN, DEFAULT_MAX_ANSWER_LEN),
  );
  const rawCands = decodeCandidateSpans({
    startLogits,
    endLogits,
    startProbs: startProbsFull,
    endProbs: endProbsFull,
    ctxStart,
    ctxEnd,
    topK: k,
    maxAnswerLen: maxLen,
  });

  const allTokens = idsToWordPieces(tok, ids);
  const casingStats = summarizeTokenCasing(allTokens);
  const answers = [];
  const seen = new Set();
  for (const c of rawCands) {
    if (answers.length >= k) break;
    const decoded = tok.decode(ids.slice(c.i, c.j + 1), { skip_special_tokens: true });
    const loc = locateSpanInContext(context, decoded);
    if (!loc.answer) continue;
    const key = `${loc.start}:${loc.end}:${loc.answer}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const subwordMeta = summarizeWordPieceSpan(allTokens, c.i, c.j);
    answers.push({
      answer: loc.answer,
      rawAnswer: loc.rawAnswer,
      score: c.score,
      startLogit: c.startLogit,
      endLogit: c.endLogit,
      logitSum: c.logitSum,
      tokenLen: c.tokenLen,
      seqStart: c.i,
      seqEnd: c.j,
      tokenStart: c.i - ctxStart,
      tokenEnd: c.j - ctxStart,
      start: loc.start,
      end: loc.end,
      located: loc.located,
      subwordCount: subwordMeta.subwordCount,
      uppercaseTokens: subwordMeta.uppercaseTokens,
      mixedCaseTokens: subwordMeta.mixedCaseTokens,
      startsMidWord: subwordMeta.startsMidWord,
      pieces: subwordMeta.pieces,
    });
  }

  const margins = computeSquadV1Margins(answers, clsStartLogit, clsEndLogit);

  let internals = null;
  if (includeInternals) {
    const contextTokens = [];
    const contextStartProbs = [];
    const contextEndProbs = [];
    for (let i = ctxStart; i <= ctxEnd; i++) {
      contextTokens.push(allTokens[i] ?? "");
      contextStartProbs.push(startProbsFull[i] ?? 0);
      contextEndProbs.push(endProbsFull[i] ?? 0);
    }
    internals = {
      allTokens,
      questionStart,
      questionEnd,
      ctxStart,
      ctxEnd,
      contextTokens,
      contextStartProbs,
      contextEndProbs,
      argStart: Math.max(0, argStart - ctxStart),
      argEnd: Math.max(0, argEnd - ctxStart),
      startPeak: startProbsFull[argStart] || 0,
      endPeak: endProbsFull[argEnd] || 0,
      clsStartLogit,
      clsEndLogit,
      casingStats,
    };
  }

  return {
    answers,
    margins,
    casingStats,
    tokenCount: ids.length,
    rawTokenCount,
    ctxTokenCount: Math.max(0, ctxEnd - ctxStart + 1),
    truncated,
    nanCount,
    clsStartLogit,
    clsEndLogit,
    internals,
  };
}

/** Run extractive QA using the real Transformers.js pipeline + raw DistilBERT logit inspection. */
async function runAnswer({
  id,
  question,
  context,
  topK = DEFAULT_TOPK,
  maxAnswerLen = DEFAULT_MAX_ANSWER_LEN,
  includeInternals = true,
  reqDisposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const cleanQ = String(question ?? "").trim();
  const cleanCtx = String(context ?? "").trim();
  if (!cleanQ) throw new Error("Please enter a question to ask the passage.");
  if (!cleanCtx) {
    throw new Error("Please provide a passage of text for DistilBERT Cased SQuAD to read.");
  }

  const k = Math.round(clampNumber(topK, 1, 10, DEFAULT_TOPK));
  const maxLen = Math.round(
    clampNumber(maxAnswerLen, 1, MAX_ALLOWED_ANSWER_LEN, DEFAULT_MAX_ANSWER_LEN),
  );

  const t0 = performance.now();
  // Real Transformers.js question-answering pipeline call on Xenova/distilbert-base-cased-distilled-squad.
  const pipeOut = await pipe(cleanQ, cleanCtx, { top_k: k });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const pipeMs = Math.round((performance.now() - t0) * 10) / 10;

  const tInsp0 = performance.now();
  const logitInfo = await runLogitPass(cleanQ, cleanCtx, {
    topK: k,
    maxAnswerLen: maxLen,
    includeInternals: Boolean(includeInternals),
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const inspectMs = Math.round((performance.now() - tInsp0) * 10) / 10;

  const pipeList = Array.isArray(pipeOut) ? pipeOut : [pipeOut];
  const pipeTopAnswer = pipeList[0]?.answer ? String(pipeList[0].answer) : "";
  const pipeTopScore = Number(pipeList[0]?.score ?? 0);

  const nanCount = logitInfo.nanCount +
    countNonFinite(
      logitInfo.answers.map((a) => a.score),
      [pipeTopScore],
    );
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    id,
    question: cleanQ,
    context: cleanCtx,
    answers: logitInfo.answers,
    pipeTopAnswer,
    pipeTopScore,
    topScore: logitInfo.margins.topScore,
    runnerUpScore: logitInfo.margins.runnerUpScore,
    scoreGap: logitInfo.margins.scoreGap,
    bestSpanLogitSum: logitInfo.margins.bestSpanLogitSum,
    runnerUpLogitSum: logitInfo.margins.runnerUpLogitSum,
    logitMargin: logitInfo.margins.logitMargin,
    clsStartLogit: logitInfo.clsStartLogit,
    clsEndLogit: logitInfo.clsEndLogit,
    clsLogitSum: logitInfo.margins.clsLogitSum,
    spanMinusClsLogit: logitInfo.margins.spanMinusClsLogit,
    nullRiskBand: logitInfo.margins.nullRiskBand,
    casingStats: logitInfo.casingStats,
    tokenCount: logitInfo.tokenCount,
    rawTokenCount: logitInfo.rawTokenCount,
    ctxTokenCount: logitInfo.ctxTokenCount,
    maxSeqLength: MAX_SEQ_LENGTH,
    maxAnswerLen: maxLen,
    truncated: logitInfo.truncated,
    internals: logitInfo.internals,
    nanCount,
    pipeMs,
    inspectMs,
    ms,
    device,
    dtype: MODEL_DTYPE,
  });
}

/**
 * Compare Original cased input vs all-lowercase vs ALL-CAPS under do_lower_case: false.
 */
async function runProbeCasedVsLower({
  id,
  question,
  context,
  topK = 3,
  maxAnswerLen = DEFAULT_MAX_ANSWER_LEN,
  reqDisposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const cleanQ = String(question ?? "").trim();
  const cleanCtx = String(context ?? "").trim();
  if (!cleanQ || !cleanCtx) {
    throw new Error("Question and passage are required for cased vs lowercased comparison.");
  }

  const t0 = performance.now();
  const orig = await runLogitPass(cleanQ, cleanCtx, {
    topK,
    maxAnswerLen,
    includeInternals: true,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const lower = await runLogitPass(cleanQ.toLowerCase(), cleanCtx.toLowerCase(), {
    topK,
    maxAnswerLen,
    includeInternals: true,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const upper = await runLogitPass(cleanQ.toUpperCase(), cleanCtx.toUpperCase(), {
    topK,
    maxAnswerLen,
    includeInternals: false,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const casedSummary = {
    answers: orig.answers,
    topScore: orig.margins.topScore,
    bestSpanLogitSum: orig.margins.bestSpanLogitSum,
    logitMargin: orig.margins.logitMargin,
    tokenCount: orig.tokenCount,
    casingStats: orig.casingStats,
    internals: orig.internals,
  };
  const lowerSummary = {
    answers: lower.answers,
    topScore: lower.margins.topScore,
    bestSpanLogitSum: lower.margins.bestSpanLogitSum,
    logitMargin: lower.margins.logitMargin,
    tokenCount: lower.tokenCount,
    casingStats: lower.casingStats,
    internals: lower.internals,
  };
  const upperSummary = {
    answers: upper.answers,
    topScore: upper.margins.topScore,
    bestSpanLogitSum: upper.margins.bestSpanLogitSum,
    logitMargin: upper.margins.logitMargin,
    tokenCount: upper.tokenCount,
    casingStats: upper.casingStats,
  };

  const delta = analyzeCaseFidelity(casedSummary, lowerSummary, upperSummary);
  const nanCount = orig.nanCount + lower.nanCount + upper.nanCount;
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "case-result",
    id,
    question: cleanQ,
    context: cleanCtx,
    cased: casedSummary,
    lower: lowerSummary,
    upper: upperSummary,
    delta,
    nanCount,
    ms,
    device,
    dtype: MODEL_DTYPE,
  });
}

/**
 * Compare single-pass 512-token truncation vs sliding-window doc_stride extraction on long text.
 */
async function runProbeWindows({
  id,
  question,
  context,
  maxChars = 1300,
  strideChars = 350,
  reqDisposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const cleanQ = String(question ?? "").trim();
  const cleanCtx = String(context ?? "").trim();
  if (!cleanQ || !cleanCtx) {
    throw new Error("Question and context are required for sliding-window inspection.");
  }

  const t0 = performance.now();
  const singlePass = await runLogitPass(cleanQ, cleanCtx, {
    topK: 3,
    maxAnswerLen: DEFAULT_MAX_ANSWER_LEN,
    includeInternals: false,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const windows = splitContextWindows(cleanCtx, { maxChars, strideChars });
  const windowRuns = [];
  for (const win of windows) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const tWin0 = performance.now();
    const res = await runLogitPass(cleanQ, win.text, {
      topK: 3,
      maxAnswerLen: DEFAULT_MAX_ANSWER_LEN,
      includeInternals: false,
    });
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    windowRuns.push({
      windowIndex: win.index,
      windowStart: win.start,
      windowEnd: win.end,
      answers: res.answers,
      bestSpanLogitSum: res.margins.bestSpanLogitSum,
      tokenCount: res.tokenCount,
      truncated: res.truncated,
      nanCount: res.nanCount,
      ms: Math.round((performance.now() - tWin0) * 10) / 10,
    });
  }

  const merged = mergeWindowAnswers(windowRuns);
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  const singleTop = singlePass.answers[0] || null;
  const totalNan = singlePass.nanCount + merged.nanCount;

  post({
    type: "window-result",
    id,
    singlePass: {
      answer: singleTop?.answer ?? "",
      score: singleTop?.score ?? 0,
      logitSum: singlePass.margins.bestSpanLogitSum,
      rawTokenCount: singlePass.rawTokenCount,
      tokenCount: singlePass.tokenCount,
      truncated: singlePass.truncated,
    },
    slidingWindow: merged,
    windowCount: windows.length,
    windowRuns: windowRuns.map((w) => ({
      windowIndex: w.windowIndex,
      windowStart: w.windowStart,
      windowEnd: w.windowEnd,
      answer: w.answers[0]?.answer ?? "",
      score: w.answers[0]?.score ?? 0,
      logitSum: w.bestSpanLogitSum,
      tokenCount: w.tokenCount,
      ms: w.ms,
    })),
    nanCount: totalNan,
    ms,
    device,
    dtype: MODEL_DTYPE,
  });
}

async function handleDispose() {
  const old = pipe;
  pipe = null;
  loadPromise = null;
  if (old) {
    try {
      await old.dispose?.();
    } catch {
      // Ignore disposal errors on teardown.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  // Capture disposeEpoch synchronously BEFORE enqueueOp so a later dispose immediately cancels queued ops.
  const reqDisposeEpoch = disposeEpoch;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(() => handleDispose());
      return;
    }
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "answer") {
      await enqueueOp(() =>
        runAnswer({
          id,
          question: data.question,
          context: data.context,
          topK: data.topK ?? data.topk,
          maxAnswerLen: data.maxAnswerLen,
          includeInternals: data.includeInternals,
          reqDisposeEpoch,
        })
      );
    } else if (type === "probeCasedVsLower") {
      await enqueueOp(() =>
        runProbeCasedVsLower({
          id,
          question: data.question,
          context: data.context,
          topK: data.topK ?? data.topk,
          maxAnswerLen: data.maxAnswerLen,
          reqDisposeEpoch,
        })
      );
    } else if (type === "probeWindows") {
      await enqueueOp(() =>
        runProbeWindows({
          id,
          question: data.question,
          context: data.context,
          maxChars: data.maxChars,
          strideChars: data.strideChars,
          reqDisposeEpoch,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    console.error("[distilbert-base-cased-distilled-squad worker] error:", err);
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
