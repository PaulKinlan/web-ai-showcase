// DistilBART CNN 12-6 Web Worker — off-main-thread abstractive summarization.
// Upstream: sshleifer/distilbart-cnn-12-6 (Apache-2.0, pipeline_tag: summarization)
// ONNX:     Xenova/distilbart-cnn-12-6 (encoder_model_quantized.onnx 205.10 MB +
//           decoder_model_merged_quantized.onnx 155.10 MB + tokenizer/configs 2.11 MB = 362.31 MB q8 WASM)
// Runtime:  Shared ../../lib/webai.js (@huggingface/transformers@3.7.5 — zero local pin override)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ARCHITECTURE_NAME,
  calcCompressionStats,
  calcTokensPerSec,
  clampNumBeams,
  computeExtractiveOverlap,
  computeFaithfulnessHeuristics,
  computeRougeL,
  computeTruncationAudit,
  D_MODEL,
  DECODER_LAYERS,
  DEFAULT_LENGTH_PENALTY,
  DEFAULT_MAX_LENGTH,
  DEFAULT_MIN_LENGTH,
  DEFAULT_NUM_BEAMS,
  ENCODER_LAYERS,
  formatBpePieces,
  MAX_POSITION_EMBEDDINGS,
  normalizeLengthRange,
  tokenizeWords,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./distilbart-core.mjs";

let pipe = null;
let TextStreamerClass = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations.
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
  TextStreamerClass = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore disposal errors during teardown.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors during teardown.
    }
  }
}

function buildReadyPayload() {
  const cfg = pipe?.model?.config || {};
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    architecture: cfg.architectures?.[0] ?? ARCHITECTURE_NAME,
    vocabSize: cfg.vocab_size ?? VOCAB_SIZE,
    encoderLayers: cfg.encoder_layers ?? ENCODER_LAYERS,
    decoderLayers: cfg.decoder_layers ?? DECODER_LAYERS,
    dModel: cfg.d_model ?? D_MODEL,
    maxPositions: cfg.max_position_embeddings ?? MAX_POSITION_EMBEDDINGS,
  };
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (pipe) {
    if (emitReady) post(buildReadyPayload());
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) post(buildReadyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, TextStreamer, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before pipeline init");
    }

    // Literal model ID at pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline("summarization", "Xenova/distilbart-cnn-12-6", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
        await loadedPipe?.model?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    TextStreamerClass = TextStreamer;
    device = "wasm";
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post(buildReadyPayload());
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function inspectBpeTokens(text, { includePieces = true } = {}) {
  const src = String(text ?? "");
  if (!src || !pipe?.tokenizer) {
    return {
      ids: [],
      formatted: formatBpePieces([], []),
      nanCount: 0,
    };
  }
  const tok = pipe.tokenizer;
  // Pass truncation: false so we accurately measure whether the raw input exceeds 1,024 positions.
  const enc = tok(src, { truncation: false });
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nanCount = 0;
  const ids = rawIds.map((v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return v;
  });

  if (!includePieces) {
    return {
      ids,
      formatted: formatBpePieces([], []),
      nanCount,
    };
  }

  let rawTokens = [];
  if (typeof tok.model?.convert_ids_to_tokens === "function") {
    rawTokens = tok.model.convert_ids_to_tokens(ids);
  } else if (typeof tok.convert_ids_to_tokens === "function") {
    rawTokens = tok.convert_ids_to_tokens(ids);
  } else {
    rawTokens = ids.map((id) => tok.decode([id], { skip_special_tokens: false }));
  }

  return {
    ids,
    formatted: formatBpePieces(rawTokens, ids),
    nanCount,
  };
}

async function runSingleSummary(
  text,
  {
    minLength = DEFAULT_MIN_LENGTH,
    maxLength = DEFAULT_MAX_LENGTH,
    numBeams = DEFAULT_NUM_BEAMS,
    lengthPenalty = DEFAULT_LENGTH_PENALTY,
    stream = true,
    includePieces = true,
    onStream = null,
  } = {},
) {
  const cleanText = String(text ?? "").trim();
  const beams = clampNumBeams(numBeams);
  const { minLength: minLen, maxLength: maxLen } = normalizeLengthRange(minLength, maxLength);

  if (!cleanText) {
    return {
      sourceText: "",
      summary: "",
      inTokens: 0,
      outTokens: 0,
      inChars: 0,
      outChars: 0,
      inWords: 0,
      outWords: 0,
      minLength: minLen,
      maxLength: maxLen,
      numBeams: beams,
      intervals: [],
      sourceTokens: formatBpePieces([], []),
      targetTokens: formatBpePieces([], []),
      truncation: computeTruncationAudit(0),
      compression: calcCompressionStats({}),
      rougeL: computeRougeL("", ""),
      overlap: computeExtractiveOverlap("", ""),
      faithfulness: computeFaithfulnessHeuristics("", ""),
      ms: 0,
      tokPerSec: 0,
      nanCount: 0,
    };
  }

  const srcInfo = inspectBpeTokens(cleanText, { includePieces });
  const truncation = computeTruncationAudit(srcInfo.ids.length, MAX_POSITION_EMBEDDINGS);
  const times = [];

  const genOpts = {
    min_length: minLen,
    max_length: maxLen,
    num_beams: beams,
    no_repeat_ngram_size: 3,
    length_penalty: Number.isFinite(Number(lengthPenalty)) ? Number(lengthPenalty) : 1.0,
  };

  if (beams === 1 && stream && TextStreamerClass && pipe?.tokenizer) {
    let partial = "";
    genOpts.streamer = new TextStreamerClass(pipe.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        partial += chunk;
        onStream?.(partial.trimStart());
      },
      token_callback_function: () => {
        times.push(performance.now());
      },
    });
  }

  const t0 = performance.now();
  const out = await pipe(cleanText, genOpts);
  const ms = Math.max(1, Math.round(performance.now() - t0));

  const summary = String(out?.[0]?.summary_text ?? "").trim();
  const tgtInfo = inspectBpeTokens(summary, { includePieces });
  const unexpectedNaN = /\bNaN\b/.test(summary) && !/\bNaN\b/.test(cleanText) ? 1 : 0;
  const nanCount = srcInfo.nanCount + tgtInfo.nanCount + unexpectedNaN;

  const intervals = times.map((t, idx) => (idx ? Math.round(t - times[idx - 1]) : 0)).slice(1);
  const outTokens = Math.max(1, tgtInfo.ids.length || times.length);
  const inWords = tokenizeWords(cleanText).length;
  const outWords = tokenizeWords(summary).length;

  return {
    sourceText: cleanText,
    summary,
    inTokens: srcInfo.ids.length,
    outTokens,
    inChars: cleanText.length,
    outChars: summary.length,
    inWords,
    outWords,
    minLength: minLen,
    maxLength: maxLen,
    numBeams: beams,
    intervals,
    sourceTokens: srcInfo.formatted,
    targetTokens: tgtInfo.formatted,
    truncation,
    compression: calcCompressionStats({
      inTokens: srcInfo.ids.length,
      outTokens,
      inChars: cleanText.length,
      outChars: summary.length,
      inWords,
      outWords,
    }),
    rougeL: computeRougeL(cleanText, summary),
    overlap: computeExtractiveOverlap(cleanText, summary),
    faithfulness: computeFaithfulnessHeuristics(cleanText, summary),
    ms,
    tokPerSec: calcTokensPerSec(outTokens, ms),
    nanCount,
  };
}

async function handleSummarize({
  id,
  text,
  minLength = DEFAULT_MIN_LENGTH,
  maxLength = DEFAULT_MAX_LENGTH,
  numBeams = DEFAULT_NUM_BEAMS,
  lengthPenalty = DEFAULT_LENGTH_PENALTY,
  stream = true,
  includePieces = true,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Summarization cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Summarization cancelled by dispose or reload");
  }

  const res = await runSingleSummary(text, {
    minLength,
    maxLength,
    numBeams,
    lengthPenalty,
    stream,
    includePieces,
    onStream: (partial) => {
      if (myDisposeEpoch === disposeEpoch && myLoadEpoch === loadEpoch) {
        post({ type: "stream", id, text: partial });
      }
    },
  });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Summarization result discarded after dispose or reload");
  }

  post({
    type: "summaryResult",
    id,
    ...res,
    device,
    dtype: WASM_DTYPE,
  });
}

async function handleCompareLengths({
  id,
  text,
  configs = [],
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Length comparison cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Length comparison cancelled by dispose or reload");
  }

  const list = Array.isArray(configs) && configs.length ? configs : [
    { id: "tight", label: "Tight (min 15 · max 42)", minLength: 15, maxLength: 42, numBeams: 1 },
    {
      id: "balanced",
      label: "Balanced (min 35 · max 84)",
      minLength: 35,
      maxLength: 84,
      numBeams: 1,
    },
    {
      id: "expanded",
      label: "Expanded (min 56 · max 142)",
      minLength: 56,
      maxLength: 142,
      numBeams: 1,
    },
  ];

  const runs = [];
  let totalNan = 0;
  const t0 = performance.now();

  for (let i = 0; i < list.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Length comparison cancelled mid-sweep");
    }
    const cfg = list[i];
    const res = await runSingleSummary(text, {
      minLength: cfg.minLength,
      maxLength: cfg.maxLength,
      numBeams: cfg.numBeams ?? 1,
      stream: false,
      includePieces: false,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Length comparison result discarded");
    }
    totalNan += res.nanCount;
    runs.push({ id: cfg.id, label: cfg.label, ...res });
    post({
      type: "step",
      id,
      done: i + 1,
      total: list.length,
      stepLabel: cfg.label,
    });
  }

  const ms = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "compareResult",
    id,
    runs,
    nanCount: totalNan,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Increment epochs synchronously before enqueueing so any queued/in-flight op aborts cleanly.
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
    } else if (type === "summarize") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        handleSummarize({
          id,
          text: data.text,
          minLength: data.minLength ?? DEFAULT_MIN_LENGTH,
          maxLength: data.maxLength ?? DEFAULT_MAX_LENGTH,
          numBeams: data.numBeams ?? DEFAULT_NUM_BEAMS,
          lengthPenalty: data.lengthPenalty ?? DEFAULT_LENGTH_PENALTY,
          stream: data.stream !== false,
          includePieces: data.includePieces !== false,
          reqDisposeEpoch,
        })
      );
    } else if (type === "compareLengths") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        handleCompareLengths({
          id,
          text: data.text,
          configs: data.configs,
          reqDisposeEpoch,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id,
      message: String(err?.message ?? err),
    });
  }
});
