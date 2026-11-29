// BERT-Large Uncased Whole-Word Masking (SQuAD 2.0) Web Worker — 24-layer extractive
// Question Answering with [CLS] unanswerable abstention strictly off the main thread.
//
// Upstream model: deepset/bert-large-uncased-whole-word-masking-squad2
//   (CC-BY-4.0, fine-tuned from google-bert/bert-large-uncased-whole-word-masking on SQuAD 2.0)
// Loaded ONNX:    onnx-community/bert-large-uncased-whole-word-masking-squad2-ONNX
//   (onnx/model_quantized.onnx: 336,960,166 B = 336.96 MB q8; 337.67 MB first visit)
// Runtime:        shared Transformers.js 3.7.5 via ../../lib/webai.js (CPU WASM q8)
//
// Lifecycle guarantees:
// - Synchronous pre-enqueueOp reqDisposeEpoch capture + post-ensureLoaded() loadEpoch capture.
// - Single synchronous disposeEpoch increment inside type === "dispose" + err.cancelledByEpoch / err.isDisposed suppression.
// - Strictly FIFO opQueue serialization across load, answer, probeSharpness, probeWindows, batch, and dispose.
// - Genuine pipe.dispose?.() and model.dispose?.() on Release from memory (Cache Storage stays intact).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  clampNumber,
  computeBoundarySharpness,
  countNonFinite,
  decideAbstention,
  DEFAULT_ABSTENTION_THRESHOLD,
  DEFAULT_MAX_ANSWER_LEN,
  DEFAULT_TOPK,
  findContextTokenRange,
  FIRST_VISIT_SIZE_MB,
  locateSpanInContext,
  MAX_ALLOWED_ANSWER_LEN,
  MAX_SEQ_LENGTH,
  mergeWindowAnswers,
  MODEL_DTYPE,
  softmaxOverIndices,
  splitContextWindows,
  summarizeWordPieceSpan,
} from "./bert-large-wwm-core.mjs";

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

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 600 * (i + 1)));
      }
    }
  }
  throw lastErr;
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
        sizeMB: FIRST_VISIT_SIZE_MB,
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
        sizeMB: FIRST_VISIT_SIZE_MB,
        maxSeqLength: MAX_SEQ_LENGTH,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, env } = await importWithRetry(TRANSFORMERS_URL);
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    // Let Transformers.js own "transformers-cache"; never double-store weights.
    env.allowLocalModels = false;

    const loadedPipe = await pipeline(
      "question-answering",
      "onnx-community/bert-large-uncased-whole-word-masking-squad2-ONNX",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => postProgress(p, myLoadEpoch, myDisposeEpoch),
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe.dispose?.();
        await loadedPipe.model?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelledError("Model load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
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
        sizeMB: FIRST_VISIT_SIZE_MB,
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
 * Inspect raw 24-layer BertForQuestionAnswering start_logits & end_logits on the shared
 * loaded model (passing token_type_ids for BERT segment 0/1 separation):
 * - Exact SQuAD 2.0 [CLS] null sink probability: P_start([CLS]) * P_end([CLS])
 * - Context-only softmax + joint [CLS]+context softmax for entropy & sharpness diagnostics
 * - Exact token counts, truncation flag (>512 tokens), and optional top-K span decoding
 */
async function runLogitPass(
  question,
  context,
  {
    topK = DEFAULT_TOPK,
    maxAnswerLen = DEFAULT_MAX_ANSWER_LEN,
    includeInternals = false,
    extractSpans = false,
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
  if (enc.token_type_ids) {
    modelInputs.token_type_ids = enc.token_type_ids;
  }

  const logits = await model(modelInputs);

  const ids = Array.from(enc.input_ids.data, Number);
  const typeIds = enc.token_type_ids ? Array.from(enc.token_type_ids.data, Number) : null;
  const startLogits = Array.from(logits.start_logits.data, Number);
  const endLogits = Array.from(logits.end_logits.data, Number);
  const nanCount = countNonFinite(startLogits, endLogits);

  const { questionStart, questionEnd, ctxStart, ctxEnd } = findContextTokenRange(
    ids,
    tok.sep_token_id ?? 102,
  );
  const validWithCls = [0];
  const validCtxOnly = [];
  for (let i = ctxStart; i <= ctxEnd; i++) {
    validWithCls.push(i);
    validCtxOnly.push(i);
  }

  const startProbsWithCls = softmaxOverIndices(startLogits, validWithCls);
  const endProbsWithCls = softmaxOverIndices(endLogits, validWithCls);
  const startProbsCtx = softmaxOverIndices(startLogits, validCtxOnly);
  const endProbsCtx = softmaxOverIndices(endLogits, validCtxOnly);

  const clsStartProb = startProbsWithCls[0] || 0;
  const clsEndProb = endProbsWithCls[0] || 0;
  const nullProb = clsStartProb * clsEndProb;
  const clsStartLogit = Number(startLogits[0] ?? 0);
  const clsEndLogit = Number(endLogits[0] ?? 0);
  const nullLogitSum = clsStartLogit + clsEndLogit;

  let argStart = ctxStart;
  let argEnd = ctxStart;
  for (let i = ctxStart; i <= ctxEnd; i++) {
    if ((startProbsCtx[i] ?? 0) > (startProbsCtx[argStart] ?? -1)) argStart = i;
    if ((endProbsCtx[i] ?? 0) > (endProbsCtx[argEnd] ?? -1)) argEnd = i;
  }

  const maxLen = Math.round(
    clampNumber(maxAnswerLen, 1, MAX_ALLOWED_ANSWER_LEN, DEFAULT_MAX_ANSWER_LEN),
  );
  const k = Math.round(clampNumber(topK, 1, 10, DEFAULT_TOPK));

  let bestSpanLogitSum = -Infinity;
  const candidateSpans = [];
  for (let i = ctxStart; i <= ctxEnd; i++) {
    const sp = startProbsWithCls[i];
    const maxJ = Math.min(ctxEnd, i + maxLen - 1);
    for (let j = i; j <= maxJ; j++) {
      const logitSum = startLogits[i] + endLogits[j];
      if (logitSum > bestSpanLogitSum) bestSpanLogitSum = logitSum;
      if (extractSpans && sp >= 1e-9) {
        const sc = sp * endProbsWithCls[j];
        if (sc > 0) {
          candidateSpans.push({
            i,
            j,
            tokenLen: j - i + 1,
            startLogit: startLogits[i],
            endLogit: endLogits[j],
            logitSum,
            score: sc,
          });
        }
      }
    }
  }
  if (!Number.isFinite(bestSpanLogitSum)) bestSpanLogitSum = 0;

  const allTokens = idsToWordPieces(tok, ids);
  let extractedAnswers = null;
  if (extractSpans) {
    candidateSpans.sort((a, b) => b.logitSum - a.logitSum);
    extractedAnswers = [];
    const seen = new Set();
    for (const c of candidateSpans) {
      if (extractedAnswers.length >= k) break;
      const decoded = tok.decode(ids.slice(c.i, c.j + 1), { skip_special_tokens: true });
      const loc = locateSpanInContext(context, decoded);
      if (!loc.answer) continue;
      const key = `${loc.start}:${loc.end}:${loc.answer.toLowerCase()}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const wp = summarizeWordPieceSpan(allTokens, c.i, c.j);
      extractedAnswers.push({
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
        subwordCount: wp.subwordCount,
        startsMidWord: wp.startsMidWord,
        pieces: wp.pieces,
      });
    }
  }

  const contextStartProbs = [];
  const contextEndProbs = [];
  const contextTokens = [];
  for (let i = ctxStart; i <= ctxEnd; i++) {
    contextTokens.push(allTokens[i] ?? "");
    contextStartProbs.push(startProbsCtx[i] ?? 0);
    contextEndProbs.push(endProbsCtx[i] ?? 0);
  }

  const internals = includeInternals
    ? {
      allTokens,
      tokenTypeIds: typeIds,
      questionStart,
      questionEnd,
      ctxStart,
      ctxEnd,
      contextTokens,
      startProbs: contextStartProbs,
      endProbs: contextEndProbs,
      argStart: Math.max(0, argStart - ctxStart),
      argEnd: Math.max(0, argEnd - ctxStart),
      startPeak: startProbsCtx[argStart] || 0,
      endPeak: endProbsCtx[argEnd] || 0,
      clsStartLogit,
      clsEndLogit,
      clsStartProb,
      clsEndProb,
    }
    : null;

  return {
    nullProb,
    clsStartProb,
    clsEndProb,
    clsStartLogit,
    clsEndLogit,
    nullLogitSum,
    bestSpanLogitSum,
    spanMinusClsLogit: bestSpanLogitSum - nullLogitSum,
    contextStartProbs,
    contextEndProbs,
    contextTokens,
    tokenCount: ids.length,
    rawTokenCount,
    ctxTokenCount: Math.max(0, ctxEnd - ctxStart + 1),
    truncated,
    nanCount,
    extractedAnswers,
    internals,
  };
}

/** Run single-question extractive QA using the real Transformers.js pipeline + SQuAD 2.0 logits. */
async function runAnswer({
  id,
  question,
  context,
  topK = DEFAULT_TOPK,
  maxAnswerLen = DEFAULT_MAX_ANSWER_LEN,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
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
    throw new Error("Please provide a passage of text for BERT-Large WWM SQuAD2 to read.");
  }

  const k = Math.round(clampNumber(topK, 1, 10, DEFAULT_TOPK));
  const maxLen = Math.round(
    clampNumber(maxAnswerLen, 1, MAX_ALLOWED_ANSWER_LEN, DEFAULT_MAX_ANSWER_LEN),
  );
  const t0 = performance.now();

  // Official Transformers.js question-answering pipeline call on BERT-Large WWM SQuAD2.
  const pipeOut = await pipe(cleanQ, cleanCtx, { top_k: k, max_answer_len: maxLen });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const pipeMs = Math.round((performance.now() - t0) * 10) / 10;

  const rawList = Array.isArray(pipeOut) ? pipeOut : [pipeOut];
  const answers = [];
  const seen = new Set();
  for (const item of rawList) {
    if (!item || item.answer == null) continue;
    const loc = locateSpanInContext(cleanCtx, item.answer);
    const key = `${loc.start}:${loc.end}:${loc.answer.toLowerCase()}`;
    if (seen.has(key)) continue;
    seen.add(key);
    answers.push({
      answer: loc.answer,
      rawAnswer: loc.rawAnswer,
      score: Number(item.score ?? 0),
      start: loc.start,
      end: loc.end,
      located: loc.located,
    });
  }

  const tInsp0 = performance.now();
  const logitInfo = await runLogitPass(cleanQ, cleanCtx, {
    topK: k,
    maxAnswerLen: maxLen,
    includeInternals: Boolean(includeInternals),
    extractSpans: true,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const inspectMs = Math.round((performance.now() - tInsp0) * 10) / 10;

  // Enrich pipeline answers with raw start/end logits when offsets align, or fallback to extractedAnswers.
  const enriched = answers.length
    ? answers.map((a, idx) => {
      const match = logitInfo.extractedAnswers?.find(
        (c) => c.start === a.start && c.end === a.end,
      ) || logitInfo.extractedAnswers?.[idx];
      return {
        ...a,
        startLogit: match?.startLogit,
        endLogit: match?.endLogit,
        logitSum: match?.logitSum,
        tokenLen: match?.tokenLen,
        seqStart: match?.seqStart,
        seqEnd: match?.seqEnd,
        subwordCount: match?.subwordCount,
      };
    })
    : (logitInfo.extractedAnswers || []);

  const topScore = enriched[0]?.score ?? 0;
  const decision = decideAbstention(
    topScore,
    logitInfo.nullProb,
    threshold,
    logitInfo.spanMinusClsLogit,
  );
  const sharpness = computeBoundarySharpness({
    answers: logitInfo.extractedAnswers || enriched,
    startProbs: logitInfo.contextStartProbs,
    endProbs: logitInfo.contextEndProbs,
    clsStartLogit: logitInfo.clsStartLogit,
    clsEndLogit: logitInfo.clsEndLogit,
    nullProb: logitInfo.nullProb,
    tokens: logitInfo.contextTokens,
  });
  const nanCount = logitInfo.nanCount + countNonFinite(enriched.map((a) => a.score));
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    id,
    question: cleanQ,
    context: cleanCtx,
    answers: enriched,
    topScore,
    nullProb: logitInfo.nullProb,
    clsStartProb: logitInfo.clsStartProb,
    clsEndProb: logitInfo.clsEndProb,
    clsStartLogit: logitInfo.clsStartLogit,
    clsEndLogit: logitInfo.clsEndLogit,
    nullLogitSum: logitInfo.nullLogitSum,
    bestSpanLogitSum: logitInfo.bestSpanLogitSum,
    spanMinusClsLogit: logitInfo.spanMinusClsLogit,
    abstained: decision.abstained,
    verdict: decision.verdict,
    verdictTone: decision.verdictTone,
    reason: decision.reason,
    threshold: decision.threshold,
    sharpness,
    tokenCount: logitInfo.tokenCount,
    rawTokenCount: logitInfo.rawTokenCount,
    ctxTokenCount: logitInfo.ctxTokenCount,
    maxSeqLength: MAX_SEQ_LENGTH,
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
 * Inspect 24-layer WWM boundary sharpness, Shannon entropy, [CLS] null sink,
 * and top_k / max_answer_len calibration on-device.
 */
async function runProbeSharpness({
  id,
  question,
  context,
  topK = DEFAULT_TOPK,
  maxAnswerLen = DEFAULT_MAX_ANSWER_LEN,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
  reqDisposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const cleanQ = String(question ?? "").trim();
  const cleanCtx = String(context ?? "").trim();
  if (!cleanQ || !cleanCtx) {
    throw new Error("Question and passage are required for 24-layer sharpness inspection.");
  }

  const t0 = performance.now();
  const logitInfo = await runLogitPass(cleanQ, cleanCtx, {
    topK,
    maxAnswerLen,
    includeInternals: true,
    extractSpans: true,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const answers = logitInfo.extractedAnswers || [];
  const topScore = answers[0]?.score ?? 0;
  const decision = decideAbstention(
    topScore,
    logitInfo.nullProb,
    threshold,
    logitInfo.spanMinusClsLogit,
  );
  const sharpness = computeBoundarySharpness({
    answers,
    startProbs: logitInfo.contextStartProbs,
    endProbs: logitInfo.contextEndProbs,
    clsStartLogit: logitInfo.clsStartLogit,
    clsEndLogit: logitInfo.clsEndLogit,
    nullProb: logitInfo.nullProb,
    tokens: logitInfo.contextTokens,
  });
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "sharpness-result",
    id,
    question: cleanQ,
    context: cleanCtx,
    answers,
    topScore,
    nullProb: logitInfo.nullProb,
    clsStartLogit: logitInfo.clsStartLogit,
    clsEndLogit: logitInfo.clsEndLogit,
    nullLogitSum: logitInfo.nullLogitSum,
    bestSpanLogitSum: logitInfo.bestSpanLogitSum,
    spanMinusClsLogit: logitInfo.spanMinusClsLogit,
    abstained: decision.abstained,
    verdict: decision.verdict,
    verdictTone: decision.verdictTone,
    reason: decision.reason,
    threshold: decision.threshold,
    sharpness,
    tokenCount: logitInfo.tokenCount,
    rawTokenCount: logitInfo.rawTokenCount,
    ctxTokenCount: logitInfo.ctxTokenCount,
    maxSeqLength: MAX_SEQ_LENGTH,
    truncated: logitInfo.truncated,
    internals: logitInfo.internals,
    nanCount: logitInfo.nanCount,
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
  maxChars = 1150,
  strideChars = 350,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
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
    extractSpans: true,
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
      extractSpans: true,
    });
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    windowRuns.push({
      windowIndex: win.index,
      windowStart: win.start,
      windowEnd: win.end,
      answers: res.extractedAnswers || [],
      nullProb: res.nullProb,
      spanMinusClsLogit: res.spanMinusClsLogit,
      bestSpanLogitSum: res.bestSpanLogitSum,
      tokenCount: res.tokenCount,
      truncated: res.truncated,
      nanCount: res.nanCount,
      ms: Math.round((performance.now() - tWin0) * 10) / 10,
    });
  }

  const merged = mergeWindowAnswers(windowRuns, threshold);
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  const singleTop = singlePass.extractedAnswers?.[0] || null;
  const totalNan = singlePass.nanCount + merged.nanCount;

  post({
    type: "window-result",
    id,
    singlePass: {
      answer: singleTop?.answer ?? "",
      score: singleTop?.score ?? 0,
      nullProb: singlePass.nullProb,
      spanMinusClsLogit: singlePass.spanMinusClsLogit,
      logitSum: singlePass.bestSpanLogitSum,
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
      nullProb: w.nullProb,
      spanMinusClsLogit: w.spanMinusClsLogit,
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
      await old.model?.dispose?.();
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
          threshold: data.threshold,
          includeInternals: data.includeInternals,
          reqDisposeEpoch,
        })
      );
    } else if (type === "probeSharpness") {
      await enqueueOp(() =>
        runProbeSharpness({
          id,
          question: data.question,
          context: data.context,
          topK: data.topK ?? data.topk,
          maxAnswerLen: data.maxAnswerLen,
          threshold: data.threshold,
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
          threshold: data.threshold,
          reqDisposeEpoch,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    console.error("[bert-large-uncased-whole-word-masking-squad2 worker] error:", err);
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
