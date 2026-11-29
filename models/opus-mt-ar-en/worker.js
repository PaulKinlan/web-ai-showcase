// OPUS-MT Arabic→English (Helsinki-NLP/opus-mt-ar-en → Xenova/opus-mt-ar-en) Web Worker.
// Runs MarianMT 6+6 encoder-decoder neural translation strictly off the main thread via
// shared ../../lib/webai.js (@huggingface/transformers@3.7.5 on CPU WebAssembly, q8:
// encoder_model_quantized.onnx 51.79 MB + decoder_model_merged_quantized.onnx 59.09 MB = 110.88 MB).
//
// Strict lifecycle guarantees:
//   - Synchronous reqDisposeEpoch capture BEFORE enqueueOp() on every worker request.
//   - Single synchronous disposeEpoch++ and loadEpoch++ bump in the "dispose" message handler
//     (never double-bumped inside disposeLoaded()).
//   - Strictly FIFO-serialized opQueue for all ONNX Runtime WASM operations.
//   - cancelledByEpoch suppression so intentional Release from memory emits zero spurious errors.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  clampMaxNewTokens,
  clampNumBeams,
  computeTranslationMetrics,
  DECODER_BYTES,
  ENCODER_BYTES,
  MODEL_MAX_LENGTH,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  splitArabicSentences,
  stripTashkeel,
  summarizeSentencePieceTokens,
} from "./opus-ar-core.mjs";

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
        await new Promise((r) => setTimeout(r, 700 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

/** Coalesced pipeline loader using literal "Xenova/opus-mt-ar-en" (q8 WASM via lib/webai.js). */
async function ensureLoaded(reqDispose) {
  if (reqDispose !== disposeEpoch) throw makeCancelledError();
  if (pipe) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = reqDispose;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      mod.env.allowLocalModels = false;
      pipelineFn = mod.pipeline;
      TextStreamerCtor = mod.TextStreamer;

      const created = await pipelineFn("translation", "Xenova/opus-mt-ar-en", {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => {
          if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
          post({ type: "progress", p });
        },
      });

      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created?.dispose?.();
        } catch {
          // Ignore teardown errors on cancelled load.
        }
        throw makeCancelledError();
      }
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
  if (reqDispose !== disposeEpoch || !pipe) throw makeCancelledError();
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
  const previewIds = cleanIds.slice(0, maxPreview);

  let pieces = [];
  try {
    if (typeof activePipe.tokenizer.model?.convert_ids_to_tokens === "function") {
      pieces = activePipe.tokenizer.model.convert_ids_to_tokens(previewIds);
    } else if (typeof activePipe.tokenizer.convert_ids_to_tokens === "function") {
      pieces = activePipe.tokenizer.convert_ids_to_tokens(previewIds);
    }
  } catch {
    pieces = [];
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

/** Run a single MarianMT encoder-decoder translation pass with real NaN accounting & optional streaming. */
async function runSingleTranslation(text, opts, myLoadEpoch, myDisposeEpoch, onStream = null) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const src = String(text ?? "").trim();
  if (!src) {
    return {
      source: "",
      translation: "",
      inTokens: 0,
      outTokens: 0,
      ms: 0,
      truncated: false,
      nanCount: 0,
      tokens: [],
      tokenSummary: summarizeSentencePieceTokens([], ""),
    };
  }

  const beams = clampNumBeams(opts?.numBeams);
  const maxNewTokens = clampMaxNewTokens(opts?.maxNewTokens);
  const tokInfo = inspectTokens(pipe, src, opts?.includeTokens ? 96 : 0);

  const tokenTimes = [];
  const genOpts = {
    num_beams: beams,
    max_new_tokens: maxNewTokens,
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
  const out = await pipe(src, genOpts);
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const translation = String(out?.[0]?.translation_text ?? "").trim();
  const outTokInfo = inspectTokens(pipe, translation, 0);
  const outTokens = tokenTimes.length > 0 ? tokenTimes.length : outTokInfo.count;

  let nanCount = tokInfo.nanCount + outTokInfo.nanCount;
  if (!Number.isFinite(ms)) nanCount += 1;
  if (!Number.isFinite(tokInfo.count) || !Number.isFinite(outTokens)) nanCount += 1;

  return {
    source: src,
    translation,
    inTokens: tokInfo.count,
    outTokens,
    ms,
    truncated: tokInfo.truncated,
    nanCount,
    tokens: opts?.includeTokens ? tokInfo.tokens : [],
    tokenSummary: tokInfo.summary,
  };
}

async function handleTranslate(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const text = String(payload?.text ?? "").trim();
  if (!text) throw new Error("Please enter Arabic text to translate.");

  const beams = clampNumBeams(payload?.numBeams);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const shouldSplit = payload?.splitSentences !== false;
  const includeTokens = payload?.includeTokens !== false;

  const chunks = shouldSplit ? splitArabicSentences(text, { maxChars: 240 }) : [text];
  const tAll0 = performance.now();
  const segments = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let anyTruncated = false;
  let nanCount = 0;

  if (chunks.length === 1) {
    const res = await runSingleTranslation(
      chunks[0],
      { numBeams: beams, maxNewTokens, includeTokens },
      myLoadEpoch,
      reqDispose,
      (partial) => post({ type: "stream", id, text: partial }),
    );
    segments.push(res);
    totalInTokens = res.inTokens;
    totalOutTokens = res.outTokens;
    anyTruncated = res.truncated;
    nanCount += res.nanCount;
  } else {
    for (let i = 0; i < chunks.length; i++) {
      assertEpoch(myLoadEpoch, reqDispose);
      if (cancelledBatchIds.has(id)) {
        cancelledBatchIds.delete(id);
        throw makeCancelledError();
      }
      const res = await runSingleTranslation(
        chunks[i],
        { numBeams: beams, maxNewTokens, includeTokens: false },
        myLoadEpoch,
        reqDispose,
        null,
      );
      segments.push(res);
      totalInTokens += res.inTokens;
      totalOutTokens += res.outTokens;
      if (res.truncated) anyTruncated = true;
      nanCount += res.nanCount;
      post({
        type: "batchProgress",
        id,
        step: i + 1,
        total: chunks.length,
        partialTranslation: segments.map((s) => s.translation).join(" "),
      });
    }
  }

  const fullTok = includeTokens ? inspectTokens(pipe, text, 96) : {
    count: totalInTokens,
    truncated: anyTruncated,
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
    segments: segments.map(({ source, translation: t, inTokens, outTokens, ms, truncated }) => ({
      source,
      translation: t,
      inTokens,
      outTokens,
      ms,
      truncated,
    })),
    tokens: fullTok.tokens,
    tokenSummary: fullTok.summary,
    inTokens: totalInTokens,
    outTokens: totalOutTokens,
    truncated: anyTruncated,
    nanCount: nanCount + fullTok.nanCount,
    beams,
    maxNewTokens,
    ms: totalMs,
    metrics,
    device: "wasm",
  });
}

async function handleCompareBeams(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const text = String(payload?.text ?? "").trim();
  if (!text) throw new Error("Please enter Arabic text to compare Beam 1 vs Beam 2 vs Beam 4.");

  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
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
      { numBeams, maxNewTokens, includeTokens: i === 0 },
      myLoadEpoch,
      reqDispose,
      null,
    );
    assertEpoch(myLoadEpoch, reqDispose);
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
    tokens: baseTokens,
    tokenSummary: baseSummary,
    inTokens: baseInTokens,
    truncated: baseTruncated,
    runs,
    nanCount: totalNan,
    device: "wasm",
  });
}

async function handleAblateTashkeel(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const vocalizedText = String(payload?.text ?? "").trim();
  if (!vocalizedText) throw new Error("Please enter vocalized Arabic text for Tashkeel ablation.");

  const strippedText = stripTashkeel(vocalizedText);
  const beams = clampNumBeams(payload?.numBeams);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);

  const vocRes = await runSingleTranslation(
    vocalizedText,
    { numBeams: beams, maxNewTokens, includeTokens: true },
    myLoadEpoch,
    reqDispose,
    null,
  );
  assertEpoch(myLoadEpoch, reqDispose);

  const stripRes = await runSingleTranslation(
    strippedText,
    { numBeams: beams, maxNewTokens, includeTokens: true },
    myLoadEpoch,
    reqDispose,
    null,
  );
  assertEpoch(myLoadEpoch, reqDispose);

  post({
    type: "result",
    mode: "ablateTashkeel",
    id,
    beams,
    vocalized: {
      source: vocalizedText,
      translation: vocRes.translation,
      inTokens: vocRes.inTokens,
      outTokens: vocRes.outTokens,
      ms: vocRes.ms,
      tokens: vocRes.tokens,
      tokenSummary: vocRes.tokenSummary,
      metrics: computeTranslationMetrics({
        source: vocalizedText,
        translation: vocRes.translation,
        inTokens: vocRes.inTokens,
        outTokens: vocRes.outTokens,
        ms: vocRes.ms,
      }),
    },
    stripped: {
      source: strippedText,
      translation: stripRes.translation,
      inTokens: stripRes.inTokens,
      outTokens: stripRes.outTokens,
      ms: stripRes.ms,
      tokens: stripRes.tokens,
      tokenSummary: stripRes.tokenSummary,
      metrics: computeTranslationMetrics({
        source: strippedText,
        translation: stripRes.translation,
        inTokens: stripRes.inTokens,
        outTokens: stripRes.outTokens,
        ms: stripRes.ms,
      }),
    },
    tokenDelta: vocRes.inTokens - stripRes.inTokens,
    nanCount: vocRes.nanCount + stripRes.nanCount,
    device: "wasm",
  });
}

async function handleTranslateBatch(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const items = Array.isArray(payload?.items) ? payload.items : [];
  if (items.length === 0) throw new Error("Batch input has zero items to translate.");

  const beams = clampNumBeams(payload?.numBeams);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const t0 = performance.now();

  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < items.length; i++) {
    assertEpoch(myLoadEpoch, reqDispose);
    if (cancelledBatchIds.has(id) || activeBatchJobId !== id) {
      cancelled = true;
      break;
    }
    const text = String(items[i] ?? "").trim();
    const res = await runSingleTranslation(
      text,
      { numBeams: beams, maxNewTokens, includeTokens: false },
      myLoadEpoch,
      reqDispose,
      null,
    );
    assertEpoch(myLoadEpoch, reqDispose);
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
    device: "wasm",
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
      // Single synchronous epoch bump here — never double-bumped inside disposeLoaded().
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchJobId = 0;
      await enqueueOp(() => disposeLoaded());
      return;
    }
    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(async () => {
        await ensureLoaded(reqDispose);
        post({
          type: "ready",
          device: "wasm",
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
      const reqDispose = disposeEpoch;
      await enqueueOp(() => handleTranslate(id, e.data.payload, reqDispose));
      return;
    }
    if (type === "compareBeams") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => handleCompareBeams(id, e.data.payload, reqDispose));
      return;
    }
    if (type === "ablateTashkeel") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => handleAblateTashkeel(id, e.data.payload, reqDispose));
      return;
    }
    if (type === "translateBatch") {
      const reqDispose = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleTranslateBatch(id, e.data.payload, reqDispose));
      return;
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
