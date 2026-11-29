// DistilBART XSum 12-6 Web Worker — off-main-thread extreme 1-sentence abstractive summarization
// via shared ../../lib/webai.js (Transformers.js 3.7.5, WASM q8, 362.32 MB).
//
// Upstream: sshleifer/distilbart-xsum-12-6 (Apache-2.0, 12 encoder / 6 decoder BartForConditionalGeneration)
// Artifact: Xenova/distilbart-xsum-12-6 (encoder_model_quantized.onnx 205.10 MB +
//           decoder_model_merged_quantized.onnx 155.10 MB + tokenizer.json 2.11 MB = 362.32 MB)
// Pipeline: pipeline("summarization", "Xenova/distilbart-xsum-12-6", { device: "wasm", dtype: "q8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  computeAbstractivenessMetrics,
  computeCompressionMetrics,
  computeRougeOverlap,
  DEFAULT_GENERATION_CONFIG,
  detectPotentialHallucinations,
  extractLeadSentence,
  MAX_POSITION_EMBEDDINGS,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./xsum-core.mjs";

let pipe = null;
let tokenizer = null;
let TextStreamer = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, summarize, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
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

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single synchronous bump happens in message handler).
async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  tokenizer = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore teardown errors on release.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("DistilBART XSum load cancelled by dispose before start");
  }

  if (pipe) {
    const myLoadEpoch = loadEpoch;
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("DistilBART XSum load invalidated by newer epoch");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced DistilBART XSum load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, TextStreamer: TS, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("DistilBART XSum load cancelled before pipeline init");
    }

    // Literal quoted model ID at pipeline call site.
    const loadedPipe = await pipeline(
      "summarization",
      "Xenova/distilbart-xsum-12-6",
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
      throw makeCancelError("DistilBART XSum load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    tokenizer = loadedPipe.tokenizer;
    TextStreamer = TS;
    device = "wasm";
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("DistilBART XSum load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function countTokens(text) {
  if (!tokenizer) return 0;
  try {
    const enc = tokenizer(String(text ?? ""), { truncation: false });
    const ids = enc?.input_ids;
    return ids?.dims ? Number(ids.dims.at(-1) ?? 0) : Number(ids?.data?.length ?? ids?.length ?? 0);
  } catch {
    return 0;
  }
}

async function runSummarize({ id, text, opts = {}, reqDisposeEpoch = disposeEpoch }) {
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

  const src = String(text ?? "").trim();
  if (!src) {
    throw new Error("Input article text is empty.");
  }

  const inTokens = countTokens(src);
  const truncated = inTokens > MAX_POSITION_EMBEDDINGS;

  const maxLength = Math.max(
    8,
    Math.min(128, Math.round(Number(opts.maxLength ?? DEFAULT_GENERATION_CONFIG.max_length))),
  );
  const minLength = Math.max(
    1,
    Math.min(
      maxLength - 1,
      Math.round(Number(opts.minLength ?? DEFAULT_GENERATION_CONFIG.min_length)),
    ),
  );
  const numBeams = Math.max(1, Math.min(6, Math.round(Number(opts.numBeams ?? 1))));
  const lengthPenalty = Math.max(
    0.1,
    Math.min(2.0, Number(opts.lengthPenalty ?? DEFAULT_GENERATION_CONFIG.length_penalty)),
  );
  const noRepeatNgramSize = Math.max(
    0,
    Math.min(
      5,
      Math.round(Number(opts.noRepeatNgramSize ?? DEFAULT_GENERATION_CONFIG.no_repeat_ngram_size)),
    ),
  );

  const times = [];
  const gen = {
    max_new_tokens: maxLength,
    min_new_tokens: minLength,
    num_beams: numBeams,
    length_penalty: lengthPenalty,
    no_repeat_ngram_size: noRepeatNgramSize,
    early_stopping: true,
  };

  if (numBeams === 1 && TextStreamer && tokenizer) {
    let partial = "";
    gen.streamer = new TextStreamer(tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (tok) => {
        if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) return;
        partial += tok;
        post({ type: "stream", id, text: partial.trimStart() });
      },
      token_callback_function: () => {
        times.push(performance.now());
      },
    });
  }

  const t0 = performance.now();
  const out = await pipe(src, gen);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Summarization result discarded after dispose or reload");
  }
  const ms = Math.max(1, Math.round(performance.now() - t0));

  const summary = String(out?.[0]?.summary_text ?? "").trim();
  const intervals = times.map((t, i) => (i ? Math.round(t - times[i - 1]) : 0)).slice(1);
  const outTokens = times.length || countTokens(summary);

  const compression = computeCompressionMetrics(src, summary, inTokens, outTokens);
  const abstractiveness = computeAbstractivenessMetrics(src, summary);
  const rouge = computeRougeOverlap(src, summary);
  const leadSentence = extractLeadSentence(src);
  const rougeVsLead = computeRougeOverlap(leadSentence, summary);
  const hallucinations = detectPotentialHallucinations(src, summary);

  post({
    type: "result",
    id,
    text: src,
    summary,
    leadSentence,
    inTokens,
    outTokens,
    truncated,
    intervals,
    beams: numBeams,
    lengthPenalty,
    minLength,
    maxLength,
    compression,
    abstractiveness,
    rouge,
    rougeVsLead,
    hallucinations,
    ms,
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Single synchronous epoch increment inside type === "dispose" only.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "summarize") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        runSummarize({
          id,
          text: data.text,
          opts: data.opts || {},
          reqDisposeEpoch,
        })
      );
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
