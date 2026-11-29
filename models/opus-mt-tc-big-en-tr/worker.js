// OPUS-MT TC-Big English→Turkish (Helsinki-NLP/opus-mt-tc-big-en-tr → onnx-community/opus-mt-tc-big-en-tr) Web Worker.
// Runs MarianMT Transformer-big 6+6 encoder-decoder NMT strictly off the main thread via
// shared ../../lib/webai.js (@huggingface/transformers@3.7.5 on CPU WebAssembly, q8:
// 538,557,362 B = 538.56 MB total first-visit download including canonical vocab.json).
//
// Strict lifecycle guarantees:
//   - Synchronous pre-enqueueOp() reqDisposeEpoch capture on every worker request.
//   - Single synchronous disposeEpoch/loadEpoch increment inside type === "dispose" ONLY.
//   - Strictly FIFO-serialized opQueue for all ONNX Runtime WASM calls.
//   - oldPipe.dispose?.() + oldPipe.model?.dispose?.() teardown on Release from memory.
//   - err.cancelledByEpoch / err.isDisposed suppression so intentional Release emits zero errors.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  buildAlignedVocabArrays,
  clampMaxNewTokens,
  clampNumBeams,
  clampRepetitionPenalty,
  computeTranslationMetrics,
  DECODER_BYTES,
  DEVICE,
  ENCODER_BYTES,
  MODEL_MAX_LENGTH,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  splitEnglishSentences,
  summarizeSentencePieceTokens,
  WASM_DTYPE,
} from "./opus-entr-core.mjs";

let pipelineFn = null;
let TextStreamerCtor = null;
let pipe = null;
let loadPromise = null;

// Separate loadEpoch and disposeEpoch counters guard every async boundary.
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all Transformers.js WASM calls.
let opQueue = Promise.resolve();
let activeBatchJobId = 0;
const cancelledBatchIds = new Set();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Operation cancelled by dispose/reload epoch") {
  const err = new Error(message);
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
  if (finished || now - prev >= 140) {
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
        await new Promise((r) => setTimeout(r, 700 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

const VOCAB_URL = `https://huggingface.co/${MODEL_REPO}/resolve/main/vocab.json`;

async function loadCanonicalVocab() {
  let cache = null;
  if (typeof caches !== "undefined") {
    try {
      cache = await caches.open("transformers-cache");
      const cached = await cache.match(VOCAB_URL);
      if (cached && cached.ok) {
        return await cached.json();
      }
    } catch {
      // Cache lookup failed; fall through to network fetch.
    }
  }
  const res = await fetch(VOCAB_URL);
  if (!res.ok) {
    throw new Error(`Failed to fetch canonical vocab.json (${res.status})`);
  }
  const copy = res.clone();
  const vocab = await res.json();
  if (cache) {
    try {
      await cache.put(VOCAB_URL, copy);
    } catch {
      // Ignore cache write errors.
    }
  }
  return vocab;
}

function alignMarianTokenizer(createdPipe, vocabMap) {
  const tokModel = createdPipe?.tokenizer?.model;
  if (!tokModel || !Array.isArray(tokModel.vocab) || !vocabMap) return;
  const { newVocab, newScores, newMap } = buildAlignedVocabArrays(
    tokModel.vocab,
    tokModel.scores,
    vocabMap,
  );
  tokModel.vocab = newVocab;
  if (tokModel.scores) tokModel.scores = newScores;
  tokModel.tokens_to_ids = newMap;
  if ("unk_token_id" in tokModel && Number.isInteger(vocabMap["<unk>"])) {
    tokModel.unk_token_id = vocabMap["<unk>"];
  }
}

/** Coalesced pipeline loader using literal "onnx-community/opus-mt-tc-big-en-tr" (q8 WASM via lib/webai.js). */
async function ensureLoaded(reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (pipe) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = reqDisposeEpoch;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      mod.env.allowLocalModels = false;
      pipelineFn = mod.pipeline;
      TextStreamerCtor = mod.TextStreamer;

      const created = await pipelineFn("translation", MODEL_REPO, {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => postProgress(p, myLoadEpoch, myDisposeEpoch),
      });

      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created?.dispose?.();
          await created?.model?.dispose?.();
        } catch {
          // Ignore teardown errors on cancelled load.
        }
        throw makeCancelledError();
      }

      const canonicalVocab = await loadCanonicalVocab();
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created?.dispose?.();
          await created?.model?.dispose?.();
        } catch {
          // Ignore teardown errors on cancelled load.
        }
        throw makeCancelledError();
      }
      alignMarianTokenizer(created, canonicalVocab);
      pipe = created;
    })().catch((err) => {
      if (myLoadEpoch === loadEpoch) {
        loadPromise = null;
        pipe = null;
      }
      throw err;
    });
  }
  await loadPromise;
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();
}

/** Extract real MarianTokenizer SentencePiece token IDs, pieces, and non-finite NaN checks. */
export function inspectTokens(activePipe, text, maxPreview = 96) {
  const src = String(text ?? "");
  if (!src.trim() || !activePipe?.tokenizer) {
    return {
      count: 0,
      truncated: false,
      nanCount: 0,
      tokens: [],
      summary: summarizeSentencePieceTokens([], src),
    };
  }
  const enc = activePipe.tokenizer(src, { truncation: false });
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nanCount = 0;
  const cleanIds = rawIds.map((v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return v;
  });
  const count = cleanIds.length;
  const previewIds = maxPreview > 0 ? cleanIds.slice(0, maxPreview) : [];

  let pieces = [];
  if (previewIds.length > 0) {
    try {
      if (typeof activePipe.tokenizer.model?.convert_ids_to_tokens === "function") {
        pieces = activePipe.tokenizer.model.convert_ids_to_tokens(previewIds);
      } else if (typeof activePipe.tokenizer.convert_ids_to_tokens === "function") {
        pieces = activePipe.tokenizer.convert_ids_to_tokens(previewIds);
      }
    } catch {
      pieces = [];
    }
  }

  const tokens = previewIds.map((id, idx) => {
    let piece = pieces[idx];
    if (piece == null) {
      try {
        piece = activePipe.tokenizer.decode([id], { skip_special_tokens: false });
      } catch {
        piece = `#${id}`;
      }
    }
    return { id, piece: String(piece) };
  });

  const summary = summarizeSentencePieceTokens(tokens, src);
  return {
    count,
    truncated: count > MODEL_MAX_LENGTH,
    nanCount,
    tokens,
    summary,
  };
}

/** Run a single MarianMT EN→TR translation pass with NaN & truncation accounting. */
async function runSingleTranslation(text, opts, myLoadEpoch, myDisposeEpoch, onStream = null) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const rawSrc = String(text ?? "").trim();
  if (!rawSrc) {
    return {
      source: "",
      translation: "",
      inTokens: 0,
      outTokens: 0,
      ms: 0,
      inputTruncated: false,
      outputTruncated: false,
      truncated: false,
      nanCount: 0,
      tokens: [],
      tokenSummary: summarizeSentencePieceTokens([], ""),
    };
  }

  const beams = clampNumBeams(opts?.numBeams);
  const maxNewTokens = clampMaxNewTokens(opts?.maxNewTokens);
  const repetitionPenalty = clampRepetitionPenalty(opts?.repetitionPenalty);
  const tokInfo = inspectTokens(pipe, rawSrc, opts?.includeTokens ? 96 : 0);

  const tokenTimes = [];
  const genOpts = {
    num_beams: beams,
    max_new_tokens: maxNewTokens,
    ...(repetitionPenalty > 1 ? { repetition_penalty: repetitionPenalty } : {}),
  };

  if (beams === 1 && typeof onStream === "function" && TextStreamerCtor) {
    let partial = "";
    genOpts.streamer = new TextStreamerCtor(pipe.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
        partial += chunk;
        onStream(partial);
      },
      token_callback_function: () => {
        tokenTimes.push(performance.now());
      },
    });
  }

  const t0 = performance.now();
  const out = await pipe(rawSrc, genOpts);
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const translation = String(out?.[0]?.translation_text ?? "").trim();
  const outTokInfo = inspectTokens(pipe, translation, 0);
  const outTokens = tokenTimes.length > 0 ? tokenTimes.length : outTokInfo.count;
  const outputTruncated = outTokens >= maxNewTokens ||
    (outTokens >= Math.max(1, maxNewTokens - 3) && !/[.!?…]$/.test(translation));

  let nanCount = tokInfo.nanCount + outTokInfo.nanCount;
  if (!Number.isFinite(ms)) nanCount += 1;
  if (!Number.isFinite(tokInfo.count) || !Number.isFinite(outTokens)) nanCount += 1;

  return {
    source: rawSrc,
    translation,
    inTokens: tokInfo.count,
    outTokens,
    ms,
    inputTruncated: tokInfo.truncated,
    outputTruncated,
    truncated: tokInfo.truncated || outputTruncated,
    nanCount,
    tokens: opts?.includeTokens ? tokInfo.tokens : [],
    tokenSummary: tokInfo.summary,
  };
}

async function handleTranslate(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const text = String(payload?.text ?? "").trim();
  if (!text) throw new Error("Please enter English text to translate into Turkish.");

  const beams = clampNumBeams(payload?.numBeams);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const repetitionPenalty = clampRepetitionPenalty(payload?.repetitionPenalty);
  const shouldSplit = payload?.splitSentences !== false;
  const includeTokens = payload?.includeTokens !== false;

  const chunks = shouldSplit ? splitEnglishSentences(text, { maxChars: 260 }) : [text];
  const tAll0 = performance.now();
  const segments = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let anyInputTruncated = false;
  let anyOutputTruncated = false;
  let nanCount = 0;

  if (chunks.length === 1) {
    const res = await runSingleTranslation(
      chunks[0],
      { numBeams: beams, maxNewTokens, repetitionPenalty, includeTokens },
      myLoadEpoch,
      reqDisposeEpoch,
      (partial) => post({ type: "stream", id, text: partial }),
    );
    segments.push(res);
    totalInTokens = res.inTokens;
    totalOutTokens = res.outTokens;
    anyInputTruncated = res.inputTruncated;
    anyOutputTruncated = res.outputTruncated;
    nanCount += res.nanCount;
  } else {
    for (let i = 0; i < chunks.length; i++) {
      assertEpoch(myLoadEpoch, reqDisposeEpoch);
      if (cancelledBatchIds.has(id)) {
        cancelledBatchIds.delete(id);
        throw makeCancelledError();
      }
      const res = await runSingleTranslation(
        chunks[i],
        { numBeams: beams, maxNewTokens, repetitionPenalty, includeTokens: false },
        myLoadEpoch,
        reqDisposeEpoch,
        null,
      );
      segments.push(res);
      totalInTokens += res.inTokens;
      totalOutTokens += res.outTokens;
      if (res.inputTruncated) anyInputTruncated = true;
      if (res.outputTruncated) anyOutputTruncated = true;
      nanCount += res.nanCount;
      post({
        type: "batchProgress",
        id,
        step: i + 1,
        total: chunks.length,
        partialTranslation: segments.map((s) => s.translation).join(" "),
      });
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  const fullTok = includeTokens ? inspectTokens(pipe, text, 96) : {
    count: totalInTokens,
    truncated: anyInputTruncated,
    nanCount: 0,
    tokens: [],
    summary: summarizeSentencePieceTokens([], text),
  };
  const totalMs = Math.round((performance.now() - tAll0) * 10) / 10;
  const translation = segments.map((s) => s.translation).filter(Boolean).join(" ");
  const metrics = computeTranslationMetrics({
    source: text,
    translation,
    inTokens: totalInTokens,
    outTokens: totalOutTokens,
    ms: totalMs,
  });

  post({
    type: "result",
    mode: "translate",
    id,
    translation,
    segments: segments.map((s) => ({
      source: s.source,
      translation: s.translation,
      inTokens: s.inTokens,
      outTokens: s.outTokens,
      ms: s.ms,
      inputTruncated: s.inputTruncated,
      outputTruncated: s.outputTruncated,
      truncated: s.truncated,
    })),
    tokens: fullTok.tokens,
    tokenSummary: fullTok.summary,
    inTokens: totalInTokens,
    outTokens: totalOutTokens,
    inputTruncated: anyInputTruncated,
    outputTruncated: anyOutputTruncated,
    truncated: anyInputTruncated || anyOutputTruncated,
    nanCount: nanCount + fullTok.nanCount,
    beams,
    maxNewTokens,
    repetitionPenalty,
    ms: totalMs,
    metrics,
    device: DEVICE,
  });
}

async function handleCompareBeams(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const text = String(payload?.text ?? "").trim();
  if (!text) throw new Error("Please enter English text to compare Beam 1 vs Beam 2 vs Beam 4.");

  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const repetitionPenalty = clampRepetitionPenalty(payload?.repetitionPenalty);
  const beamWidths = [1, 2, 4];
  const runs = [];
  let baseTokens = [];
  let baseSummary = null;
  let baseInTokens = 0;
  let baseTruncated = false;
  let totalNan = 0;

  for (let i = 0; i < beamWidths.length; i++) {
    const numBeams = beamWidths[i];
    const res = await runSingleTranslation(
      text,
      { numBeams, maxNewTokens, repetitionPenalty, includeTokens: i === 0 },
      myLoadEpoch,
      reqDisposeEpoch,
      null,
    );
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (i === 0) {
      baseTokens = res.tokens;
      baseSummary = res.tokenSummary;
      baseInTokens = res.inTokens;
      baseTruncated = res.truncated;
    }
    totalNan += res.nanCount;
    runs.push({
      numBeams,
      translation: res.translation,
      outTokens: res.outTokens,
      outputTruncated: res.outputTruncated,
      ms: res.ms,
      metrics: computeTranslationMetrics({
        source: text,
        translation: res.translation,
        inTokens: res.inTokens,
        outTokens: res.outTokens,
        ms: res.ms,
      }),
    });
  }

  post({
    type: "result",
    mode: "compareBeams",
    id,
    source: text,
    maxNewTokens,
    repetitionPenalty,
    tokens: baseTokens,
    tokenSummary: baseSummary,
    inTokens: baseInTokens,
    truncated: baseTruncated,
    runs,
    nanCount: totalNan,
    device: DEVICE,
  });
}

async function handleAblatePairs(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const textA = String(payload?.textA ?? "").trim();
  const textB = String(payload?.textB ?? "").trim();
  if (!textA || !textB) throw new Error("Both Arm A and Arm B inputs are required for ablation.");

  const beams = clampNumBeams(payload?.numBeams);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const repetitionPenalty = clampRepetitionPenalty(payload?.repetitionPenalty);

  const resA = await runSingleTranslation(
    textA,
    { numBeams: beams, maxNewTokens, repetitionPenalty, includeTokens: true },
    myLoadEpoch,
    reqDisposeEpoch,
    null,
  );
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const resB = await runSingleTranslation(
    textB,
    { numBeams: beams, maxNewTokens, repetitionPenalty, includeTokens: true },
    myLoadEpoch,
    reqDisposeEpoch,
    null,
  );
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  post({
    type: "result",
    mode: "ablatePairs",
    id,
    beams,
    maxNewTokens,
    repetitionPenalty,
    armA: {
      source: textA,
      translation: resA.translation,
      inTokens: resA.inTokens,
      outTokens: resA.outTokens,
      ms: resA.ms,
      tokens: resA.tokens,
      tokenSummary: resA.tokenSummary,
      metrics: computeTranslationMetrics({
        source: textA,
        translation: resA.translation,
        inTokens: resA.inTokens,
        outTokens: resA.outTokens,
        ms: resA.ms,
      }),
    },
    armB: {
      source: textB,
      translation: resB.translation,
      inTokens: resB.inTokens,
      outTokens: resB.outTokens,
      ms: resB.ms,
      tokens: resB.tokens,
      tokenSummary: resB.tokenSummary,
      metrics: computeTranslationMetrics({
        source: textB,
        translation: resB.translation,
        inTokens: resB.inTokens,
        outTokens: resB.outTokens,
        ms: resB.ms,
      }),
    },
    tokenDelta: resB.inTokens - resA.inTokens,
    nanCount: resA.nanCount + resB.nanCount,
    device: DEVICE,
  });
}

async function handleTranslateBatch(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const items = Array.isArray(payload?.items) ? payload.items : [];
  if (items.length === 0) throw new Error("Batch input has zero items to translate.");

  const beams = clampNumBeams(payload?.numBeams);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const repetitionPenalty = clampRepetitionPenalty(payload?.repetitionPenalty);
  const t0 = performance.now();

  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < items.length; i++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (cancelledBatchIds.has(id) || activeBatchJobId !== id) {
      cancelled = true;
      break;
    }
    const text = String(items[i] ?? "").trim();
    const res = await runSingleTranslation(
      text,
      { numBeams: beams, maxNewTokens, repetitionPenalty, includeTokens: false },
      myLoadEpoch,
      reqDisposeEpoch,
      null,
    );
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (cancelledBatchIds.has(id) || activeBatchJobId !== id) {
      cancelled = true;
      break;
    }

    totalInTokens += res.inTokens;
    totalOutTokens += res.outTokens;
    nanCount += res.nanCount;
    const entry = {
      index: i,
      source: res.source,
      translation: res.translation,
      inTokens: res.inTokens,
      outTokens: res.outTokens,
      ms: res.ms,
      truncated: res.truncated,
    };
    results.push(entry);

    post({
      type: "batchProgress",
      id,
      step: i + 1,
      total: items.length,
      entry,
    });
    await new Promise((r) => setTimeout(r, 0));
  }

  cancelledBatchIds.delete(id);
  const totalMs = Math.round((performance.now() - t0) * 10) / 10;
  if (!Number.isFinite(totalMs)) nanCount += 1;

  post({
    type: "result",
    mode: "translateBatch",
    id,
    results,
    completed: results.length,
    total: items.length,
    totalInTokens,
    totalOutTokens,
    nanCount,
    totalMs,
    beams,
    cancelled,
    device: DEVICE,
  });
}

async function disposeLoaded() {
  const oldPipe = pipe;
  pipe = null;
  loadPromise = null;
  if (oldPipe) {
    try {
      await oldPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal errors during teardown.
    }
    try {
      await oldPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors during teardown.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "cancel") {
      if (id != null) cancelledBatchIds.add(id);
      if (id == null || activeBatchJobId === id) activeBatchJobId = 0;
      return;
    }
    if (type === "dispose") {
      // Single synchronous epoch bump here ONLY — never double-bumped inside disposeLoaded().
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchJobId = 0;
      await enqueueOp(() => disposeLoaded());
      return;
    }
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        await ensureLoaded(reqDisposeEpoch);
        post({
          type: "ready",
          device: DEVICE,
          dtype: WASM_DTYPE,
          sizeMB: MODEL_SIZE_MB,
          vocabSize: MODEL_VOCAB_SIZE,
          maxLength: MODEL_MAX_LENGTH,
          encoderBytes: ENCODER_BYTES,
          decoderBytes: DECODER_BYTES,
          totalBytes: MODEL_TOTAL_BYTES,
        });
      });
      return;
    }
    if (type === "translate") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleTranslate(id, e.data.payload, reqDisposeEpoch));
      return;
    }
    if (type === "compareBeams") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleCompareBeams(id, e.data.payload, reqDisposeEpoch));
      return;
    }
    if (type === "ablatePairs") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleAblatePairs(id, e.data.payload, reqDisposeEpoch));
      return;
    }
    if (type === "translateBatch") {
      const reqDisposeEpoch = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleTranslateBatch(id, e.data.payload, reqDisposeEpoch));
      return;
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
