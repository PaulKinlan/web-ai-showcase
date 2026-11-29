// OPUS-MT EN→Romance (1→Many) Neural Translation Web Worker
// Off-main-thread MarianMT encoder-decoder inference via shared ../../lib/webai.js
// (Transformers.js 3.7.5, CPU WASM q8, 113.11 MB).
//
// Upstream: Helsinki-NLP/opus-mt-en-ROMANCE (Apache-2.0)
// ONNX:     Xenova/opus-mt-en-ROMANCE (encoder_model_quantized.onnx 52.90 MB + decoder_model_merged_quantized.onnx 60.21 MB)
// API:      pipeline("translation", "Xenova/opus-mt-en-ROMANCE", { device: "wasm", dtype: "q8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ALL_TARGET_CODES,
  ATTENTION_HEADS,
  buildTaggedInput,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampNumBeams,
  D_MODEL,
  DECODER_LAYERS,
  DEFAULT_MAX_NEW_TOKENS,
  DEFAULT_NUM_BEAMS,
  ENCODER_LAYERS,
  formatSubwordPieces,
  getLanguageMeta,
  normalizeTargetCodes,
  splitEnglishSentences,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./romance-core.mjs";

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
    encoderLayers: cfg.encoder_layers ?? ENCODER_LAYERS,
    decoderLayers: cfg.decoder_layers ?? DECODER_LAYERS,
    dModel: cfg.d_model ?? D_MODEL,
    attentionHeads: cfg.encoder_attention_heads ?? ATTENTION_HEADS,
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
    const loadedPipe = await pipeline("translation", "Xenova/opus-mt-en-ROMANCE", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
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

function tokenizeSentencePiece(text) {
  const src = String(text ?? "");
  if (!src.trim() || !pipe?.tokenizer) {
    return {
      ids: [],
      tokens: [],
      formatted: formatSubwordPieces([], [], src),
      nanCount: 0,
    };
  }

  const tok = pipe.tokenizer;
  const enc = tok(src);
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nanCount = 0;
  const ids = rawIds.map((v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return v;
  });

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
    formatted: formatSubwordPieces(rawTokens, ids, src),
    nanCount,
  };
}

async function runTaggedTranslation(
  cleanSource,
  langCode,
  { numBeams = DEFAULT_NUM_BEAMS, maxNewTokens = DEFAULT_MAX_NEW_TOKENS } = {},
) {
  const src = String(cleanSource ?? "").trim();
  const beams = clampNumBeams(numBeams);
  const maxTokens = clampMaxNewTokens(maxNewTokens);
  const meta = langCode ? getLanguageMeta(langCode) : null;
  const taggedInput = langCode ? buildTaggedInput(src, langCode) : src;

  if (!taggedInput) {
    return {
      code: langCode || "untagged",
      tag: meta?.tag || "(none)",
      tagTokenId: meta?.tokenId ?? null,
      name: meta?.name || "Untagged",
      nativeName: meta?.nativeName || "No tag",
      bcp47: meta?.bcp47 || "und",
      taggedInput: "",
      translation: "",
      sourceTokens: formatSubwordPieces([], [], ""),
      targetTokens: formatSubwordPieces([], [], ""),
      inTokens: 0,
      outTokens: 0,
      numBeams: beams,
      maxNewTokens: maxTokens,
      ms: 0,
      tokPerSec: 0,
      nanCount: 0,
    };
  }

  const srcInfo = tokenizeSentencePiece(taggedInput);
  const t0 = performance.now();
  const out = await pipe(taggedInput, {
    num_beams: beams,
    max_new_tokens: maxTokens,
  });
  const ms = Math.max(1, Math.round(performance.now() - t0));
  const translation = String(out?.[0]?.translation_text ?? "").trim();
  const tgtInfo = tokenizeSentencePiece(translation);
  const nanCount = srcInfo.nanCount + tgtInfo.nanCount;
  const outTokens = Math.max(1, tgtInfo.formatted.contentPieces || tgtInfo.ids.length);

  return {
    code: langCode || "untagged",
    tag: meta?.tag || "(none)",
    tagTokenId: srcInfo.formatted.langTagId ?? meta?.tokenId ?? null,
    name: meta?.name || "Untagged",
    nativeName: meta?.nativeName || "No tag",
    bcp47: meta?.bcp47 || "und",
    taggedInput,
    translation,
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

async function translateFanout({
  id,
  text,
  targetCodes = ALL_TARGET_CODES,
  numBeams = DEFAULT_NUM_BEAMS,
  maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
  sentenceAlign = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Translate cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Translate cancelled by dispose or reload");
  }

  const src = String(text ?? "")
    .trim()
    .replace(/^(?:>>[A-Za-z0-9_+-]+<<\s*)+/, "");
  const targets = normalizeTargetCodes(targetCodes);
  const beams = clampNumBeams(numBeams);
  const maxTokens = clampMaxNewTokens(maxNewTokens);
  const sentences = sentenceAlign ? splitEnglishSentences(src) : [src];

  const t0 = performance.now();
  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let totalNanCount = 0;

  for (let tIdx = 0; tIdx < targets.length; tIdx++) {
    const code = targets[tIdx];
    const sentenceRows = [];
    let langMs = 0;
    let langInTokens = 0;
    let langOutTokens = 0;
    let langNan = 0;
    let firstSourceTokens = null;

    for (let sIdx = 0; sIdx < sentences.length; sIdx++) {
      if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
        throw makeCancelError("Translate cancelled mid-fanout by dispose or reload");
      }
      const item = await runTaggedTranslation(sentences[sIdx], code, {
        numBeams: beams,
        maxNewTokens: maxTokens,
      });
      if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
        throw makeCancelError("Translate result discarded after dispose or reload");
      }
      if (!firstSourceTokens) firstSourceTokens = item.sourceTokens;
      sentenceRows.push({
        index: sIdx + 1,
        source: sentences[sIdx],
        taggedInput: item.taggedInput,
        translation: item.translation,
        inTokens: item.inTokens,
        outTokens: item.outTokens,
        ms: item.ms,
      });
      langMs += item.ms;
      langInTokens += item.inTokens;
      langOutTokens += item.outTokens;
      langNan += item.nanCount;
    }

    const joinedTranslation = sentenceRows.map((s) => s.translation).join(" ").trim();
    const fullTagged = buildTaggedInput(src, code);
    const fullSrcInfo = tokenizeSentencePiece(fullTagged);
    const fullTgtInfo = tokenizeSentencePiece(joinedTranslation);
    const meta = getLanguageMeta(code);

    results.push({
      code,
      tag: meta.tag,
      tagTokenId: fullSrcInfo.formatted.langTagId ?? meta.tokenId,
      name: meta.name,
      nativeName: meta.nativeName,
      bcp47: meta.bcp47,
      taggedInput: fullTagged,
      translation: joinedTranslation,
      sentences: sentenceRows,
      sourceTokens: fullSrcInfo.formatted,
      targetTokens: fullTgtInfo.formatted,
      inTokens: langInTokens,
      outTokens: langOutTokens,
      ms: langMs,
      tokPerSec: calcTokensPerSec(langOutTokens, langMs),
      nanCount: langNan + fullSrcInfo.nanCount + fullTgtInfo.nanCount,
    });

    totalInTokens += langInTokens;
    totalOutTokens += langOutTokens;
    totalNanCount += langNan + fullSrcInfo.nanCount + fullTgtInfo.nanCount;

    if (targets.length > 1) {
      post({ type: "step", id, done: tIdx + 1, total: targets.length, code });
    }
  }

  const totalMs = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "fanoutResult",
    id,
    source: src,
    targets,
    results,
    totalInTokens,
    totalOutTokens,
    nanCount: totalNanCount,
    numBeams: beams,
    maxNewTokens: maxTokens,
    ms: totalMs,
    tokPerSec: calcTokensPerSec(totalOutTokens, totalMs),
    device,
    dtype: WASM_DTYPE,
  });
}

async function ablateTags({
  id,
  text,
  targetCodes = ALL_TARGET_CODES,
  beamWidth = 1,
  maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
  includeUntagged = true,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Tag ablation cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Tag ablation cancelled by dispose or reload");
  }

  const src = String(text ?? "")
    .trim()
    .replace(/^(?:>>[A-Za-z0-9_+-]+<<\s*)+/, "");
  const targets = normalizeTargetCodes(targetCodes);
  const beams = clampNumBeams(beamWidth);
  const maxTokens = clampMaxNewTokens(maxNewTokens);
  const runs = [];
  const totalSteps = targets.length + (includeUntagged ? 1 : 0);
  const t0 = performance.now();

  for (let i = 0; i < targets.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Tag ablation cancelled mid-run");
    }
    const res = await runTaggedTranslation(src, targets[i], {
      numBeams: beams,
      maxNewTokens: maxTokens,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Tag ablation result discarded");
    }
    runs.push({ ...res, isAblation: false });
    post({ type: "step", id, done: i + 1, total: totalSteps, code: targets[i] });
  }

  let untagged = null;
  if (includeUntagged) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Tag ablation cancelled before untagged run");
    }
    untagged = await runTaggedTranslation(src, null, {
      numBeams: beams,
      maxNewTokens: maxTokens,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Tag ablation untagged result discarded");
    }
    post({ type: "step", id, done: totalSteps, total: totalSteps, code: "untagged" });
  }

  const ms = Math.max(1, Math.round(performance.now() - t0));
  const nanCount =
    runs.reduce((acc, r) => acc + r.nanCount, 0) + (untagged ? untagged.nanCount : 0);

  post({
    type: "ablationResult",
    id,
    source: src,
    runs,
    untagged,
    numBeams: beams,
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
    } else if (type === "translateFanout") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        translateFanout({
          id,
          text: data.text,
          targetCodes: data.targetCodes ?? ALL_TARGET_CODES,
          numBeams: data.numBeams ?? DEFAULT_NUM_BEAMS,
          maxNewTokens: data.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS,
          sentenceAlign: Boolean(data.sentenceAlign),
          reqDisposeEpoch,
        }),
      );
    } else if (type === "ablateTags") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ablateTags({
          id,
          text: data.text,
          targetCodes: data.targetCodes ?? ALL_TARGET_CODES,
          beamWidth: data.beamWidth ?? DEFAULT_NUM_BEAMS,
          maxNewTokens: data.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS,
          includeUntagged: data.includeUntagged !== false,
          reqDisposeEpoch,
        }),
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
