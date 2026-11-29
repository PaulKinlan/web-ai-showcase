// mDeBERTa-v3-base SQuAD2 Web Worker — 12-layer multilingual extractive Question Answering
// with SQuAD v2 [CLS] unanswerable / abstention detection strictly off the main thread.
//
// Upstream model: timpal0l/mdeberta-v3-base-squad2 (MIT, DeBERTa-v3, 251k SPM vocab, 80.88 EM / 84.01 F1)
// Loaded ONNX:    onnx-community/mdeberta-v3-base-squad2-ONNX (onnx/model_quantized.onnx 317.13 MB + tokenizer.json 16.32 MB = 333.45 MB q8)
// Runtime:        shared Transformers.js 3.7.5 via ../../lib/webai.js (WASM q8)
//
// Lifecycle guarantees:
// - Synchronous pre-enqueueOp disposeEpoch capture + post-ensureLoaded() loadEpoch capture.
// - Separate loadEpoch & disposeEpoch counters with cancelledByEpoch error suppression.
// - Strictly FIFO opQueue serialization across load, answer, batch, and dispose.
// - Explicit pipe.dispose?.() and model.dispose?.() on Release from memory (Cache Storage intact).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  clampNumber,
  countNonFinite,
  decideAbstention,
  DEFAULT_ABSTENTION_THRESHOLD,
  DEFAULT_TOPK,
  findContextTokenRange,
  locateSpanInContext,
  MAX_SEQ_LENGTH,
  MAX_SPAN_TOKENS,
  softmaxOverIndices,
} from "./mdeberta-core.mjs";

let pipe = null;
let loadPromise = null;
let device = "wasm";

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
async function ensureLoaded() {
  if (pipe) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      const { pipeline, env } = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      // Let Transformers.js manage its Cache Storage ("transformers-cache"); never double-store.
      env.allowLocalModels = false;

      const loadedPipe = await pipeline(
        "question-answering",
        "onnx-community/mdeberta-v3-base-squad2-ONNX",
        {
          device: "wasm",
          dtype: "q8",
          progress_callback: (p) => {
            if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
              post({ type: "progress", p });
            }
          },
        },
      );

      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await loadedPipe.dispose?.();
          await loadedPipe.model?.dispose?.();
        } catch { /* ignore */ }
        throw makeCancelledError();
      }

      pipe = loadedPipe;
      device = "wasm";
    })().catch((err) => {
      loadPromise = null;
      throw err;
    });
  }
  await loadPromise;
}

/**
 * Inspect raw 12-layer mDeBERTa-v3 start_logits / end_logits on the shared loaded
 * DebertaV2ForQuestionAnswering instance to recover:
 * - Exact SQuAD v2 [CLS] null probability: nullProb = P_start([CLS]) * P_end([CLS])
 * - Exact null logit sum vs best context span logit sum (clsMargin)
 * - Per-token SentencePiece start/end probabilities for "See inside" visualizations
 * - Exact token counts & truncation signal (512-token relative-attention window)
 * - Optional top-K span extraction (matching Transformers.js pipeline math to float64 precision)
 */
async function runLogitPass(
  question,
  context,
  { topk = DEFAULT_TOPK, includeInternals = false, extractSpans = false } = {},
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
    ...(enc.token_type_ids ? { token_type_ids: enc.token_type_ids } : {}),
  };
  const logits = await model(modelInputs);

  const ids = Array.from(enc.input_ids.data, Number);
  const tokenTypeIds = enc.token_type_ids ? Array.from(enc.token_type_ids.data, Number) : null;
  const startLogits = Array.from(logits.start_logits.data, Number);
  const endLogits = Array.from(logits.end_logits.data, Number);
  const nanCount = countNonFinite(startLogits, endLogits);

  const { ctxStart, ctxEnd } = findContextTokenRange(ids, tok.sep_token_id ?? 2, tokenTypeIds);
  const validIndices = [0];
  for (let i = ctxStart; i <= ctxEnd; i++) validIndices.push(i);

  const startProbsFull = softmaxOverIndices(startLogits, validIndices);
  const endProbsFull = softmaxOverIndices(endLogits, validIndices);

  const clsStartProb = startProbsFull[0] || 0;
  const clsEndProb = endProbsFull[0] || 0;
  const nullProb = clsStartProb * clsEndProb;
  const nullLogitSum = (startLogits[0] ?? 0) + (endLogits[0] ?? 0);

  let argStart = ctxStart;
  let argEnd = ctxStart;
  for (let i = ctxStart; i <= ctxEnd; i++) {
    if (startProbsFull[i] > startProbsFull[argStart]) argStart = i;
    if (endProbsFull[i] > endProbsFull[argEnd]) argEnd = i;
  }

  let bestSpanLogitSum = -Infinity;
  const candidateSpans = [];
  for (let i = ctxStart; i <= ctxEnd; i++) {
    const sp = startProbsFull[i];
    const maxJ = Math.min(ctxEnd, i + MAX_SPAN_TOKENS);
    for (let j = i; j <= maxJ; j++) {
      const logitSum = startLogits[i] + endLogits[j];
      if (logitSum > bestSpanLogitSum) bestSpanLogitSum = logitSum;
      if (extractSpans && sp >= 1e-9) {
        const sc = sp * endProbsFull[j];
        if (sc > 0) candidateSpans.push({ i, j, score: sc });
      }
    }
  }
  if (!Number.isFinite(bestSpanLogitSum)) bestSpanLogitSum = 0;

  let extractedAnswers = null;
  if (extractSpans) {
    candidateSpans.sort((a, b) => b.score - a.score);
    extractedAnswers = [];
    const seen = new Set();
    const k = Math.round(clampNumber(topk, 1, 10, DEFAULT_TOPK));
    for (const c of candidateSpans) {
      if (extractedAnswers.length >= k) break;
      const decoded = tok.decode(ids.slice(c.i, c.j + 1), { skip_special_tokens: true });
      const loc = locateSpanInContext(context, decoded);
      if (!loc.answer) continue;
      const key = `${loc.start}:${loc.end}:${loc.answer.toLowerCase()}`;
      if (seen.has(key)) continue;
      seen.add(key);
      extractedAnswers.push({
        answer: loc.answer,
        rawAnswer: loc.rawAnswer,
        score: c.score,
        start: loc.start,
        end: loc.end,
        located: loc.located,
        tokenStart: c.i - ctxStart,
        tokenEnd: c.j - ctxStart,
      });
    }
  }

  let internals = null;
  if (includeInternals) {
    const tokens = [];
    const startProbs = [];
    const endProbs = [];
    for (let i = ctxStart; i <= ctxEnd; i++) {
      tokens.push(tok.decode([ids[i]], { skip_special_tokens: false }));
      startProbs.push(startProbsFull[i]);
      endProbs.push(endProbsFull[i]);
    }
    internals = {
      tokens,
      startProbs,
      endProbs,
      argStart: Math.max(0, argStart - ctxStart),
      argEnd: Math.max(0, argEnd - ctxStart),
      startPeak: startProbsFull[argStart] || 0,
      endPeak: endProbsFull[argEnd] || 0,
    };
  }

  return {
    nullProb,
    clsStartProb,
    clsEndProb,
    nullLogitSum,
    bestSpanLogitSum,
    clsMargin: bestSpanLogitSum - nullLogitSum,
    tokenCount: ids.length,
    rawTokenCount,
    ctxTokenCount: Math.max(0, ctxEnd - ctxStart + 1),
    truncated,
    nanCount,
    extractedAnswers,
    internals,
  };
}

/** Run single-question extractive QA using the real Transformers.js pipeline + SQuAD v2 logits. */
async function runAnswer({
  id,
  question,
  context,
  topk = DEFAULT_TOPK,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
  includeInternals = true,
  reqDisposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const cleanQ = String(question ?? "").trim();
  const cleanCtx = String(context ?? "").trim();
  if (!cleanQ) throw new Error("Please enter a question to ask the passage.");
  if (!cleanCtx) {
    throw new Error("Please provide a passage of text for mDeBERTa-v3-base SQuAD2 to read.");
  }

  const k = Math.round(clampNumber(topk, 1, 10, DEFAULT_TOPK));
  const t0 = performance.now();

  const pipeOut = await pipe(cleanQ, cleanCtx, { top_k: k });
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
    topk: k,
    includeInternals: Boolean(includeInternals),
    extractSpans: false,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const inspectMs = Math.round((performance.now() - tInsp0) * 10) / 10;

  const topScore = answers[0]?.score ?? 0;
  const decision = decideAbstention(topScore, logitInfo.nullProb, threshold);
  const nanCount = logitInfo.nanCount + countNonFinite(answers.map((a) => a.score));
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    id,
    question: cleanQ,
    context: cleanCtx,
    answers,
    topScore,
    nullProb: logitInfo.nullProb,
    clsStartProb: logitInfo.clsStartProb,
    clsEndProb: logitInfo.clsEndProb,
    nullLogitSum: logitInfo.nullLogitSum,
    bestSpanLogitSum: logitInfo.bestSpanLogitSum,
    clsMargin: logitInfo.clsMargin,
    abstained: decision.abstained,
    verdict: decision.verdict,
    reason: decision.reason,
    threshold: decision.threshold,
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
    dtype: "q8",
  });
}

/**
 * Run a batch of (question, context) pairs sequentially in the worker with incremental progress
 * and per-item epoch checks so Release from memory cleanly aborts mid-batch.
 */
async function runBatch({
  id,
  items,
  topk = 3,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
  reqDisposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const list = Array.isArray(items) ? items : [];
  if (!list.length) throw new Error("At least one question/passage item is required for batch QA.");

  const k = Math.round(clampNumber(topk, 1, 10, 3));
  const t0 = performance.now();
  const results = [];
  let totalNanCount = 0;

  for (let idx = 0; idx < list.length; idx++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const item = list[idx] || {};
    const cleanQ = String(item.question ?? "").trim();
    const cleanCtx = String(item.context ?? "").trim();

    if (!cleanQ || !cleanCtx) {
      results.push({
        key: item.key ?? `item-${idx}`,
        question: cleanQ,
        answers: [],
        topScore: 0,
        nullProb: 1,
        abstained: true,
        verdict: "ABSTAINED (empty input)",
        nanCount: 0,
        ms: 0,
      });
      continue;
    }

    const tItem0 = performance.now();
    const logitInfo = await runLogitPass(cleanQ, cleanCtx, {
      topk: k,
      includeInternals: false,
      extractSpans: true,
    });
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const itemMs = Math.round((performance.now() - tItem0) * 10) / 10;

    const answers = logitInfo.extractedAnswers || [];
    const topScore = answers[0]?.score ?? 0;
    const decision = decideAbstention(topScore, logitInfo.nullProb, threshold);
    const itemNan = logitInfo.nanCount + countNonFinite(answers.map((a) => a.score));
    totalNanCount += itemNan;

    results.push({
      key: item.key ?? `item-${idx}`,
      question: cleanQ,
      answers,
      topScore,
      nullProb: logitInfo.nullProb,
      nullLogitSum: logitInfo.nullLogitSum,
      bestSpanLogitSum: logitInfo.bestSpanLogitSum,
      clsMargin: logitInfo.clsMargin,
      abstained: decision.abstained,
      verdict: decision.verdict,
      tokenCount: logitInfo.tokenCount,
      truncated: logitInfo.truncated,
      nanCount: itemNan,
      ms: itemMs,
    });

    post({
      type: "batch-progress",
      id,
      completed: idx + 1,
      total: list.length,
    });
  }

  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "batch-result",
    id,
    results,
    totalNanCount,
    ms,
    device,
    dtype: "q8",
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
    } catch { /* ignore */ }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(() => handleDispose());
      return;
    }
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded();
        if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device,
          dtype: "q8",
          maxSeqLength: MAX_SEQ_LENGTH,
        });
      });
    } else if (type === "answer") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runAnswer({
          id,
          question: data.question,
          context: data.context,
          topk: data.topk,
          threshold: data.threshold,
          includeInternals: data.includeInternals,
          reqDisposeEpoch,
        })
      );
    } else if (type === "batch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runBatch({
          id,
          items: data.items,
          topk: data.topk,
          threshold: data.threshold,
          reqDisposeEpoch,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    console.error("[mdeberta-v3-base-squad2 worker] error:", err);
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
