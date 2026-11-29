// Google T5-Small (60M) Unified Text-to-Text Web Worker
// Off-main-thread T5 encoder-decoder inference via shared ../../lib/webai.js
// (Transformers.js 3.7.5, CPU WASM q8, 78.07 MB).
//
// Upstream: google-t5/t5-small (Apache-2.0, pipeline_tag: translation)
// ONNX:     Xenova/t5-small (encoder_model_quantized.onnx 35.64 MB + decoder_model_merged_quantized.onnx 42.43 MB)
// API:      pipeline("text2text-generation", "Xenova/t5-small", { device: "wasm", dtype: "q8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ALL_TRANSLATION_CODES,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampNumBeams,
  D_FF,
  D_MODEL,
  DECODER_LAYERS,
  DEFAULT_MAX_NEW_TOKENS,
  DEFAULT_NUM_BEAMS,
  ENCODER_LAYERS,
  formatT5SubwordPieces,
  getTranslationTarget,
  normalizeTranslationCodes,
  NUM_HEADS,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./t5-core.mjs";

let pipe = null;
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
    vocabSize: cfg.vocab_size ?? VOCAB_SIZE,
    encoderLayers: cfg.num_layers ?? ENCODER_LAYERS,
    decoderLayers: cfg.num_decoder_layers ?? DECODER_LAYERS,
    dModel: cfg.d_model ?? D_MODEL,
    dFf: cfg.d_ff ?? D_FF,
    numHeads: cfg.num_heads ?? NUM_HEADS,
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
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before pipeline init");
    }

    // Literal model ID at pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline("text2text-generation", "Xenova/t5-small", {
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

function encodeT5Ids(text) {
  const src = String(text ?? "");
  if (!src || !pipe?.tokenizer) return { ids: [], nanCount: 0 };
  const enc = pipe.tokenizer(src);
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nanCount = 0;
  const ids = rawIds.map((v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return v;
  });
  return { ids, nanCount };
}

function tokenizeT5(text, prefixText = "") {
  const src = String(text ?? "");
  if (!src.trim() || !pipe?.tokenizer) {
    return {
      ids: [],
      tokens: [],
      formatted: formatT5SubwordPieces([], [], 0),
      nanCount: 0,
    };
  }

  const tok = pipe.tokenizer;
  const { ids, nanCount } = encodeT5Ids(src);

  let prefixTokenCount = 0;
  const cleanPrefix = String(prefixText ?? "").trimEnd();
  if (cleanPrefix) {
    const prefixEnc = encodeT5Ids(cleanPrefix);
    // Exclude trailing </s> (ID 1) from prefix token count.
    prefixTokenCount = prefixEnc.ids.filter((id) => id !== 1).length;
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
    tokens: rawTokens,
    formatted: formatT5SubwordPieces(rawTokens, ids, prefixTokenCount),
    nanCount,
  };
}

async function runSinglePrompt(
  prompt,
  prefixText = "",
  { numBeams = DEFAULT_NUM_BEAMS, maxNewTokens = DEFAULT_MAX_NEW_TOKENS } = {},
) {
  const cleanPrompt = String(prompt ?? "").trim();
  const beams = clampNumBeams(numBeams);
  const maxTokens = clampMaxNewTokens(maxNewTokens);

  if (!cleanPrompt) {
    return {
      prompt: "",
      prefixText,
      output: "",
      sourceTokens: formatT5SubwordPieces([], [], 0),
      targetTokens: formatT5SubwordPieces([], [], 0),
      inTokens: 0,
      outTokens: 0,
      numBeams: beams,
      maxNewTokens: maxTokens,
      ms: 0,
      tokPerSec: 0,
      nanCount: 0,
    };
  }

  const srcInfo = tokenizeT5(cleanPrompt, prefixText);
  const t0 = performance.now();
  const out = await pipe(cleanPrompt, {
    num_beams: beams,
    max_new_tokens: maxTokens,
  });
  const ms = Math.max(1, Math.round(performance.now() - t0));
  const rawOutput = String(out?.[0]?.generated_text ?? "").trim();
  const tgtInfo = tokenizeT5(rawOutput, "");
  const nanCount = srcInfo.nanCount + tgtInfo.nanCount + (/\bNaN\b/.test(rawOutput) ? 1 : 0);
  const outTokens = Math.max(1, tgtInfo.formatted.contentPieces || tgtInfo.ids.length);

  return {
    prompt: cleanPrompt,
    prefixText,
    output: rawOutput,
    sourceTokens: srcInfo.formatted,
    targetTokens: tgtInfo.formatted,
    inTokens: srcInfo.ids.length,
    outTokens,
    numBeams: beams,
    maxNewTokens: maxTokens,
    ms,
    tokPerSec: calcTokensPerSec(outTokens, ms),
    nanCount,
  };
}

async function runTask({
  id,
  prompt,
  prefixText = "",
  numBeams = DEFAULT_NUM_BEAMS,
  maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Task cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Task cancelled by dispose or reload");
  }

  const res = await runSinglePrompt(prompt, prefixText, { numBeams, maxNewTokens });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Task result discarded after dispose or reload");
  }

  post({
    type: "taskResult",
    id,
    ...res,
    device,
    dtype: WASM_DTYPE,
  });
}

async function ablatePrefix({
  id,
  text,
  targetCode = "fr",
  numBeams = 1,
  maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
  includeBeamSweep = true,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Prefix ablation cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Prefix ablation cancelled by dispose or reload");
  }

  const cleanText = String(text ?? "").trim();
  const target = getTranslationTarget(targetCode);
  const beams = clampNumBeams(numBeams);
  const maxTokens = clampMaxNewTokens(maxNewTokens);

  const prefixVariants = [
    {
      id: "exact",
      label: "Exact C4 Training Prefix",
      prefix: target.prefix,
      note: "Exact canonical WMT/C4 prefix seen during T5 pre-training.",
    },
    {
      id: "casual",
      label: "Casual Instruction Wording",
      prefix: `Please translate this into ${target.name}: `,
      note: "Natural conversational prompt (works on Flan-T5, ungrounded on base T5-Small).",
    },
    {
      id: "missing",
      label: "Missing Prefix (Bare Text)",
      prefix: "",
      note: "No task prefix — base T5 receives raw English without a conditioning signal.",
    },
  ];

  const beamWidths = includeBeamSweep ? [1, 2, 4] : [];
  const totalSteps = prefixVariants.length + beamWidths.length;
  const t0 = performance.now();
  const prefixRuns = [];
  const beamRuns = [];
  let nanCount = 0;

  for (let i = 0; i < prefixVariants.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Prefix ablation cancelled mid-run");
    }
    const v = prefixVariants[i];
    const prompt = v.prefix ? `${v.prefix}${cleanText}` : cleanText;
    const res = await runSinglePrompt(prompt, v.prefix, {
      numBeams: beams,
      maxNewTokens: maxTokens,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Prefix ablation result discarded");
    }
    nanCount += res.nanCount;
    prefixRuns.push({ ...v, ...res });
    post({ type: "step", id, done: i + 1, total: totalSteps, stepLabel: v.label });
  }

  for (let i = 0; i < beamWidths.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Beam sweep cancelled mid-run");
    }
    const bw = beamWidths[i];
    const prompt = `${target.prefix}${cleanText}`;
    const res = await runSinglePrompt(prompt, target.prefix, {
      numBeams: bw,
      maxNewTokens: maxTokens,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Beam sweep result discarded");
    }
    nanCount += res.nanCount;
    beamRuns.push({ numBeams: bw, ...res });
    post({
      type: "step",
      id,
      done: prefixVariants.length + i + 1,
      total: totalSteps,
      stepLabel: `Beam ${bw}`,
    });
  }

  const ms = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "ablationResult",
    id,
    sourceText: cleanText,
    targetCode: target.code,
    targetName: target.name,
    prefixRuns,
    beamRuns,
    nanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

async function summarizeAndTranslate({
  id,
  text,
  targetCodes = ALL_TRANSLATION_CODES,
  summaryMaxTokens = 96,
  translateMaxTokens = 160,
  numBeams = 1,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Two-step pipeline cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Two-step pipeline cancelled by dispose or reload");
  }

  const cleanText = String(text ?? "").trim();
  const targets = normalizeTranslationCodes(targetCodes);
  const beams = clampNumBeams(numBeams);
  const sumTokens = clampMaxNewTokens(summaryMaxTokens);
  const trTokens = clampMaxNewTokens(translateMaxTokens);
  const totalSteps = 1 + targets.length;
  const t0 = performance.now();

  const summaryPrompt = `summarize: ${cleanText}`;
  const summaryResult = await runSinglePrompt(summaryPrompt, "summarize: ", {
    numBeams: beams,
    maxNewTokens: sumTokens,
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Two-step summary discarded after dispose or reload");
  }
  post({ type: "step", id, done: 1, total: totalSteps, stepLabel: "Summarize" });

  const englishSummary = summaryResult.output || cleanText;
  const translations = [];
  let nanCount = summaryResult.nanCount;

  for (let i = 0; i < targets.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Two-step translation cancelled mid-run");
    }
    const meta = getTranslationTarget(targets[i]);
    const trPrompt = `${meta.prefix}${englishSummary}`;
    const res = await runSinglePrompt(trPrompt, meta.prefix, {
      numBeams: beams,
      maxNewTokens: trTokens,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Two-step translation discarded after dispose or reload");
    }
    nanCount += res.nanCount;
    translations.push({
      code: meta.code,
      name: meta.name,
      nativeName: meta.nativeName,
      bcp47: meta.bcp47,
      prefix: meta.prefix,
      translation: res.output,
      inTokens: res.inTokens,
      outTokens: res.outTokens,
      ms: res.ms,
      tokPerSec: res.tokPerSec,
      nanCount: res.nanCount,
    });
    post({ type: "step", id, done: i + 2, total: totalSteps, stepLabel: meta.code.toUpperCase() });
  }

  const ms = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "twoStepResult",
    id,
    sourceText: cleanText,
    englishSummary,
    summaryResult,
    translations,
    nanCount,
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
    } else if (type === "runTask") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runTask({
          id,
          prompt: data.prompt,
          prefixText: data.prefixText ?? "",
          numBeams: data.numBeams ?? DEFAULT_NUM_BEAMS,
          maxNewTokens: data.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS,
          reqDisposeEpoch,
        })
      );
    } else if (type === "ablatePrefix") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ablatePrefix({
          id,
          text: data.text,
          targetCode: data.targetCode ?? "fr",
          numBeams: data.numBeams ?? 1,
          maxNewTokens: data.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS,
          includeBeamSweep: data.includeBeamSweep !== false,
          reqDisposeEpoch,
        })
      );
    } else if (type === "summarizeAndTranslate") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        summarizeAndTranslate({
          id,
          text: data.text,
          targetCodes: data.targetCodes ?? ALL_TRANSLATION_CODES,
          summaryMaxTokens: data.summaryMaxTokens ?? 96,
          translateMaxTokens: data.translateMaxTokens ?? 160,
          numBeams: data.numBeams ?? 1,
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
