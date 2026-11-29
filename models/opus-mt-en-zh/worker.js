// OPUS-MT English→Chinese (Helsinki-NLP/opus-mt-en-zh → Xenova/opus-mt-en-zh) Web Worker.
// Runs MarianMT encoder-decoder neural machine translation strictly off the main thread via
// shared ../../lib/webai.js (@huggingface/transformers@3.7.5 on CPU WebAssembly, q8:
// encoder 52.90 MB + decoder_model_merged 60.21 MB = 113.11 MB, Apache-2.0).
//
// Strict lifecycle guarantees:
//   - Separate loadEpoch and disposeEpoch counters prevent stale loads/runs after Release from
//     memory from leaking pipelines or posting spurious errors (cancelledByEpoch suppression).
//   - Single synchronous disposeEpoch += 1 inside type === "dispose" only.
//   - Synchronous pre-enqueueOp disposeEpoch capture + post-ensureLoaded() loadEpoch capture.
//   - Strictly FIFO-serialized opQueue for all Transformers.js WASM operations.
//   - Genuine pipe.dispose?.() teardown on Release from memory.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  classifyPieceClass,
  computeSubwordFertility,
  computeTranslationMetrics,
  DECODER_BYTES,
  ENCODER_BYTES,
  MODEL_MAX_LENGTH,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  splitEnglishSentences,
} from "./opus-en-zh-core.mjs";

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

/** Coalesced pipeline loader using literal "Xenova/opus-mt-en-zh" (q8 WASM, transformers.js@3.7.5). */
async function ensureLoaded() {
  if (pipe) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      mod.env.allowLocalModels = false;
      pipelineFn = mod.pipeline;
      TextStreamerCtor = mod.TextStreamer;

      const created = await pipelineFn("translation", "Xenova/opus-mt-en-zh", {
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
}

/** Extract real MarianTokenizer SentencePiece token IDs, subword pieces, and class tags. */
export function inspectTokens(activePipe, text, maxPreview = 96) {
  const src = String(text ?? "");
  if (!src.trim() || !activePipe?.tokenizer) {
    return { count: 0, truncated: false, nanIds: 0, tokens: [] };
  }
  const enc = activePipe.tokenizer(src, { truncation: false });
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  const count = rawIds.length;
  let nanIds = 0;
  for (const id of rawIds) {
    if (!Number.isFinite(id)) nanIds++;
  }
  const previewIds = rawIds.slice(0, maxPreview);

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
    const pieceStr = String(piece);
    return {
      id,
      piece: pieceStr,
      kind: classifyPieceClass(pieceStr),
    };
  });

  return {
    count,
    truncated: count > MODEL_MAX_LENGTH,
    nanIds,
    tokens,
  };
}

/** Run a single MarianMT encoder-decoder translation pass with optional streaming for greedy mode. */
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
    };
  }

  const beams = Math.max(1, Math.min(4, Math.floor(Number(opts?.numBeams) || 1)));
  const maxNewTokens = Math.max(16, Math.min(512, Math.floor(Number(opts?.maxNewTokens) || 256)));
  const tokInfo = inspectTokens(pipe, src, opts?.includeTokens ? 128 : 0);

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
  const nanCount = tokInfo.nanIds +
    outTokInfo.nanIds +
    (Number.isFinite(ms) && Number.isFinite(tokInfo.count) && Number.isFinite(outTokens) ? 0 : 1);

  return {
    source: src,
    translation,
    inTokens: tokInfo.count,
    outTokens,
    ms,
    truncated: tokInfo.truncated,
    nanCount,
    tokens: opts?.includeTokens ? tokInfo.tokens : [],
  };
}

async function handleTranslate(id, payload, myDisposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!pipe) throw makeCancelledError();

  const text = String(payload?.text ?? "").trim();
  if (!text) throw new Error("Please enter English text to translate.");

  const beams = Math.max(1, Math.min(4, Math.floor(Number(payload?.numBeams) || 1)));
  const maxNewTokens = Math.max(
    16,
    Math.min(512, Math.floor(Number(payload?.maxNewTokens) || 256)),
  );
  const shouldSplit = payload?.splitSentences !== false;
  const includeTokens = payload?.includeTokens !== false;

  const chunks = shouldSplit ? splitEnglishSentences(text, { maxChars: 280 }) : [text];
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
      myDisposeEpoch,
      (partial) => post({ type: "stream", id, text: partial }),
    );
    segments.push(res);
    totalInTokens = res.inTokens;
    totalOutTokens = res.outTokens;
    anyTruncated = res.truncated;
    nanCount += res.nanCount;
  } else {
    for (let i = 0; i < chunks.length; i++) {
      if (i > 0) await new Promise((r) => setTimeout(r, 0));
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      if (cancelledBatchIds.has(id)) {
        cancelledBatchIds.delete(id);
        throw makeCancelledError();
      }
      const res = await runSingleTranslation(
        chunks[i],
        { numBeams: beams, maxNewTokens, includeTokens: false },
        myLoadEpoch,
        myDisposeEpoch,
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
        partialTranslation: segments.map((s) => s.translation).filter(Boolean).join(" "),
      });
    }
  }

  const fullTok = includeTokens
    ? inspectTokens(pipe, text, 128)
    : { count: totalInTokens, truncated: anyTruncated, nanIds: 0, tokens: [] };
  nanCount += fullTok.nanIds || 0;
  const fertility = computeSubwordFertility(text, fullTok.tokens);
  const totalMs = Math.round((performance.now() - tAll0) * 10) / 10;
  const translation = segments.map((s) => s.translation).filter(Boolean).join("");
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
    fertility,
    inTokens: totalInTokens,
    outTokens: totalOutTokens,
    truncated: anyTruncated,
    nanCount,
    beams,
    maxNewTokens,
    ms: totalMs,
    metrics,
    device: "wasm",
  });
}

async function handleCompareBeams3(id, payload, myDisposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!pipe) throw makeCancelledError();

  const text = String(payload?.text ?? "").trim();
  if (!text) throw new Error("Please enter English text to compare Beam 1 vs Beam 2 vs Beam 4.");

  const maxNewTokens = Math.max(
    32,
    Math.min(512, Math.floor(Number(payload?.maxNewTokens) || 192)),
  );
  const beamWidths = [1, 2, 4];
  const runs = [];
  let baseTokens = [];
  let baseInTokens = 0;
  let baseTruncated = false;
  let totalNan = 0;

  for (let i = 0; i < beamWidths.length; i++) {
    const numBeams = beamWidths[i];
    const res = await runSingleTranslation(
      text,
      { numBeams, maxNewTokens, includeTokens: i === 0 },
      myLoadEpoch,
      myDisposeEpoch,
      null,
    );
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    if (i === 0) {
      baseTokens = res.tokens;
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

  const fertility = computeSubwordFertility(text, baseTokens);
  post({
    type: "result",
    mode: "compareBeams3",
    id,
    source: text,
    maxNewTokens,
    tokens: baseTokens,
    fertility,
    inTokens: baseInTokens,
    truncated: baseTruncated,
    runs,
    nanCount: totalNan,
    device: "wasm",
  });
}

async function handleTranslateBatch(id, payload, myDisposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!pipe) throw makeCancelledError();

  const items = Array.isArray(payload?.items) ? payload.items : [];
  if (items.length === 0) throw new Error("Batch input has zero items to translate.");

  const beams = Math.max(1, Math.min(4, Math.floor(Number(payload?.numBeams) || 1)));
  const maxNewTokens = Math.max(
    32,
    Math.min(512, Math.floor(Number(payload?.maxNewTokens) || 256)),
  );
  const t0 = performance.now();

  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < items.length; i++) {
    // Yield a macrotask between items so incoming cancel/dispose messages are processed promptly.
    await new Promise((r) => setTimeout(r, 0));
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    if (cancelledBatchIds.has(id) || activeBatchJobId !== id) {
      cancelled = true;
      break;
    }
    const text = String(items[i] ?? "").trim();
    const res = await runSingleTranslation(
      text,
      { numBeams: beams, maxNewTokens, includeTokens: false },
      myLoadEpoch,
      myDisposeEpoch,
      null,
    );
    // Yield a macrotask after inference so mid-batch Cancel arrives before item commit.
    await new Promise((r) => setTimeout(r, 0));
    assertEpoch(myLoadEpoch, myDisposeEpoch);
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

async function handleDispose() {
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
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchJobId = 0;
      await enqueueOp(() => handleDispose());
      return;
    }
    if (type === "load") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded();
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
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
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleTranslate(id, e.data.payload, myDisposeEpoch));
      return;
    }
    if (type === "compareBeams3") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleCompareBeams3(id, e.data.payload, myDisposeEpoch));
      return;
    }
    if (type === "translateBatch") {
      const myDisposeEpoch = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleTranslateBatch(id, e.data.payload, myDisposeEpoch));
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
