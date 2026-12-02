// DeBERTa-v2 Tiny Japanese IME Web Worker — off-main-thread 18.01 MB Japanese fill-mask
// and finite-candidate contextual scoring.
//
// Upstream: ku-nlp/deberta-v2-tiny-japanese (CC BY-SA 4.0, rev 0427645e8cf44ee83b4a0b5f4498274d89e02adb)
// ONNX:     limoXD/deberta-v2-tiny-japanese-ime-web (ONNX opset 18 + dynamic q8, CC BY-SA 4.0)
// Arch:     DebertaV2ForMaskedLM (3 layers, 192-d, 3 heads, 32,000 SentencePiece vocab, [MASK] = ID 4)
// Runtime:  Local pin @huggingface/transformers@4.3.0 in this worker ONLY (shared 3.7.5 splits
//           DeBERTa-v2 [MASK] decoding into leading-space subword fragments; 4.3.0 decodes clean
//           Japanese tokens: 専攻, いい, もの, ラーメン).
// Backend:  CPU WASM q8 (15.60 MB onnx/model_quantized.onnx + 2.41 MB tokenizer.json = 18.01 MB).

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

import {
  applyFillMaskSlots,
  buildSubwordChips,
  computeDistributionMetrics,
  countMaskTokens,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_SEQ_LEN,
  normalizeFiniteCandidateScores,
  segmentJapaneseWakati,
  unsegmentJapanese,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./deberta-ja-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, fill, dispose).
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

async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal errors during teardown.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors during teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("DeBERTa-v2 Tiny Japanese load cancelled by dispose before start");
  }

  if (pipe) {
    const myLoadEpoch = loadEpoch;
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("DeBERTa-v2 Tiny Japanese load invalidated by newer epoch");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        maskToken: pipe.tokenizer?.mask_token || MASK_TOKEN,
        vocabSize: Number(pipe.model?.config?.vocab_size ?? VOCAB_SIZE),
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced DeBERTa-v2 Tiny Japanese load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        maskToken: pipe.tokenizer?.mask_token || MASK_TOKEN,
        vocabSize: Number(pipe.model?.config?.vocab_size ?? VOCAB_SIZE),
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("DeBERTa-v2 Tiny Japanese load cancelled before pipeline init");
    }

    // Literal quoted model ID at pipeline call site.
    const loadedPipe = await pipeline(
      "fill-mask",
      "limoXD/deberta-v2-tiny-japanese-ime-web",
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
      throw makeCancelError("DeBERTa-v2 Tiny Japanese load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("DeBERTa-v2 Tiny Japanese load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        maskToken: resolved.tokenizer?.mask_token || MASK_TOKEN,
        vocabSize: Number(resolved.model?.config?.vocab_size ?? VOCAB_SIZE),
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function vocabPiece(tok, id) {
  const fromVocab = tok?.model?.vocab?.[id];
  if (typeof fromVocab === "string" && fromVocab.length > 0) return fromVocab;
  try {
    return tok.decode([id], { skip_special_tokens: false });
  } catch {
    return String(id);
  }
}

async function inspectTokens(text) {
  const tok = pipe.tokenizer;
  const fullEnc = await tok(text, { truncation: false });
  const allIds = Array.from(fullEnc?.input_ids?.data || [], Number);
  const maskId = Number(tok?.mask_token_id ?? MASK_TOKEN_ID);
  const tokenCount = allIds.length;
  const truncated = tokenCount > MAX_SEQ_LEN;
  const clippedIds = truncated ? allIds.slice(0, MAX_SEQ_LEN) : allIds;
  const maskPositions = [];
  for (let i = 0; i < clippedIds.length; i++) {
    if (clippedIds[i] === maskId) maskPositions.push(i);
  }
  const subwordChips = buildSubwordChips(
    clippedIds.map((id) => ({ id, piece: vocabPiece(tok, id) })),
  );
  return {
    tokenCount,
    truncated,
    maskPositions,
    subwordChips,
  };
}

function summarizeLogitsAtPosition(logitsData, vocabSize, pos) {
  const start = pos * vocabSize;
  const end = start + vocabSize;
  let max = -Infinity;
  let nanCount = 0;
  for (let i = start; i < end; i++) {
    const v = logitsData[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    if (v > max) max = v;
  }
  if (!Number.isFinite(max)) {
    return { max: 0, sumExp: 1, fullEntropyBits: NaN, nanCount: Math.max(1, nanCount), start };
  }
  let sumExp = 0;
  for (let i = start; i < end; i++) {
    const v = logitsData[i];
    if (Number.isFinite(v)) sumExp += Math.exp(v - max);
  }
  if (!(sumExp > 0)) sumExp = 1;
  let fullEntropyBits = 0;
  for (let i = start; i < end; i++) {
    const v = logitsData[i];
    if (!Number.isFinite(v)) continue;
    const p = Math.exp(v - max) / sumExp;
    if (p > 0) fullEntropyBits -= p * Math.log2(p);
  }
  return { max, sumExp, fullEntropyBits, nanCount, start };
}

async function scoreCandidatesAtFirstMask(candidateTokens, logitsData, vocabSize, logitStats) {
  if (!Array.isArray(candidateTokens) || candidateTokens.length === 0 || !logitsData || !logitStats) {
    return [];
  }
  const tok = pipe.tokenizer;
  const entries = [];
  for (const rawCand of candidateTokens) {
    const text = String(rawCand ?? "").trim();
    if (!text) continue;
    let ids = [];
    try {
      const enc = await tok(text, { add_special_tokens: false });
      ids = Array.from(enc?.input_ids?.data || [], Number);
    } catch {
      ids = [];
    }
    // Filter leading bare ▁ marker if tokenizer prepends a separate space token.
    const meaningfulIds = ids.filter((id) => vocabPiece(tok, id) !== "\u2581");
    const effective = meaningfulIds.length > 0 ? meaningfulIds : ids;
    const tokenId = effective.length === 1 ? effective[0] : (effective[0] ?? null);
    const multiToken = effective.length !== 1;
    let rawLogit = null;
    let vocabProb = null;
    if (tokenId != null && tokenId >= 0 && tokenId < vocabSize) {
      const v = Number(logitsData[logitStats.start + tokenId]);
      if (Number.isFinite(v)) {
        rawLogit = v;
        vocabProb = Math.exp(v - logitStats.max) / logitStats.sumExp;
      }
    }
    entries.push({
      text,
      tokenId,
      rawPiece: tokenId != null ? vocabPiece(tok, tokenId) : "",
      rawLogit,
      vocabProb,
      multiToken,
      pieceCount: effective.length,
    });
  }
  return normalizeFiniteCandidateScores(entries);
}

async function runSingleFill({
  text,
  segment = true,
  topk = 8,
  includeRawLogits = true,
  candidateTokens = [],
}) {
  const rawInput = String(text ?? "");
  const segInfo = segmentJapaneseWakati(rawInput, { enabled: Boolean(segment) });
  const preparedText = segInfo.segmented;

  const declaredMasks = countMaskTokens(preparedText);
  if (declaredMasks === 0) {
    throw new Error("Input must contain at least one exact [MASK] token.");
  }

  const t0 = performance.now();
  const tokInfo = await inspectTokens(preparedText);
  if (tokInfo.maskPositions.length === 0) {
    throw new Error(
      `All [MASK] tokens fell past the ${MAX_SEQ_LEN}-token DeBERTa-v2 context limit.`,
    );
  }

  const k = Math.max(1, Math.min(20, Math.floor(Number(topk) || 8)));
  const rawPipe = await pipe(preparedText, { top_k: k });
  const slotGroups = tokInfo.maskPositions.length === 1
    ? [Array.isArray(rawPipe) ? rawPipe : []]
    : (Array.isArray(rawPipe) ? rawPipe : []);

  let logitsData = null;
  let vocabSize = Number(pipe.model?.config?.vocab_size ?? VOCAB_SIZE);
  const needLogits = includeRawLogits || (Array.isArray(candidateTokens) && candidateTokens.length > 0);
  if (needLogits) {
    const truncEnc = await pipe.tokenizer(preparedText, {
      truncation: true,
      max_length: MAX_SEQ_LEN,
    });
    const out = await pipe.model(truncEnc);
    logitsData = out?.logits?.data || null;
    if (out?.logits?.dims?.length >= 3) {
      vocabSize = Number(out.logits.dims[2]) || vocabSize;
    }
  }

  let firstLogitStats = null;
  const slots = tokInfo.maskPositions.map((pos, slotIdx) => {
    const predsRaw = Array.isArray(slotGroups[slotIdx]) ? slotGroups[slotIdx] : [];
    const logitStats = logitsData ? summarizeLogitsAtPosition(logitsData, vocabSize, pos) : null;
    if (slotIdx === 0) firstLogitStats = logitStats;
    const enriched = predsRaw.map((p) => {
      const tid = Number(p?.token ?? -1);
      const rawPiece = tid >= 0 ? vocabPiece(pipe.tokenizer, tid) : "";
      const rawLogit = logitStats && tid >= 0 && tid < vocabSize
        ? Number(logitsData[logitStats.start + tid])
        : null;
      return {
        token: tid,
        token_str: p?.token_str ?? "",
        rawPiece,
        prob: Number(p?.score ?? 0),
        rawLogit,
        sequence: p?.sequence ?? "",
      };
    });
    const metrics = computeDistributionMetrics(
      enriched,
      logitStats ? logitStats.fullEntropyBits : null,
    );
    const totalNan = metrics.nanCount + (logitStats ? logitStats.nanCount : 0);
    return {
      slotIndex: slotIdx,
      tokenPosition: pos,
      ...metrics,
      nanCount: totalNan,
    };
  });

  const candidateScores = await scoreCandidatesAtFirstMask(
    candidateTokens,
    logitsData,
    vocabSize,
    firstLogitStats,
  );

  const ms = Math.max(1, Math.round(performance.now() - t0));
  const totalNanCount = slots.reduce((acc, s) => acc + s.nanCount, 0);
  const firstSlot = slots[0] || {
    predictions: [],
    topToken: "–",
    topProb: 0,
    topLogit: null,
    entropyBits: 0,
    topkMass: 0,
    nanCount: 0,
  };
  const topTokens = slots.map((s) => s.topToken);
  const completedText = applyFillMaskSlots(preparedText, topTokens);
  const naturalCompleted = unsegmentJapanese(completedText);

  return {
    originalText: rawInput,
    preparedText,
    segmented: Boolean(segment),
    segInfo,
    completedText,
    naturalCompleted,
    maskCount: tokInfo.maskPositions.length,
    tokenCount: tokInfo.tokenCount,
    truncated: tokInfo.truncated,
    subwordChips: tokInfo.subwordChips,
    slots,
    predictions: firstSlot.predictions,
    candidateScores,
    topToken: firstSlot.topToken,
    topProb: firstSlot.topProb,
    topLogit: firstSlot.topLogit,
    entropyBits: firstSlot.entropyBits,
    topkMass: firstSlot.topkMass,
    nanCount: totalNanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
  };
}

async function fill({
  id,
  text,
  segment = true,
  topk = 8,
  includeRawLogits = true,
  candidateTokens = [],
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Fill-mask cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Fill-mask cancelled by dispose or reload");
  }

  const res = await runSingleFill({
    text,
    segment,
    topk,
    includeRawLogits,
    candidateTokens,
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Fill-mask result discarded after dispose or reload");
  }

  post({ type: "result", id, ...res });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  // Capture disposeEpoch synchronously BEFORE enqueueOp so a later dispose invalidates queued ops immediately.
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
    } else if (type === "fill") {
      await enqueueOp(() => fill({ ...data, reqDisposeEpoch }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message || err),
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
