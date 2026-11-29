// Stage 2 Worker: Text-to-SQL Generator (Xenova/t5-small-awesome-text-to-sql, q8, ~80.52 MB WASM).
// Uses ../../lib/webai.js (Transformers.js 3.7.5) with real pipeline("text2text-generation", ...),
// TextStreamer live token streaming, strict FIFO opQueue, pre-enqueue reqDisposeEpoch,
// single synchronous disposeEpoch += 1; loadEpoch += 1;, pipe.dispose?.() + pipe.model?.dispose?.(),
// and err.cancelledByEpoch / err.isDisposed guards.

import { TRANSFORMERS_URL } from "../../lib/webai.js";

const MODEL_ID = "Xenova/t5-small-awesome-text-to-sql";
const DTYPE = "q8";

let pipe = null;
let tokenizer = null;
let TextStreamer = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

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
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function disposeLoaded() {
  loadingPromise = null;
  const prev = pipe;
  pipe = null;
  tokenizer = null;
  TextStreamer = null;
  try {
    await prev?.dispose?.();
  } catch {
    // Ignore dispose errors on torn-down pipeline.
  }
  try {
    await prev?.model?.dispose?.();
  } catch {
    // Ignore dispose errors on torn-down model sessions.
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Text-to-SQL load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Text-to-SQL load cancelled by dispose");
    }
    if (emitReady) post({ type: "ready", ...info });
    return info;
  }
  if (pipe) {
    const info = { device, dtype: DTYPE };
    if (emitReady) post({ type: "ready", ...info });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDispose = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDispose !== disposeEpoch;

  const task = (async () => {
    const { pipeline, TextStreamer: TS, env } = await import(TRANSFORMERS_URL);
    if (isStale()) {
      throw makeCancelError("Text-to-SQL load cancelled by dispose");
    }
    env.allowLocalModels = false;
    const loadedPipe = await pipeline("text2text-generation", MODEL_ID, {
      device: "wasm",
      dtype: DTYPE,
      progress_callback: postProgress,
    });
    if (isStale()) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore stale dispose error.
      }
      try {
        await loadedPipe?.model?.dispose?.();
      } catch {
        // Ignore stale model dispose error.
      }
      throw makeCancelError("Text-to-SQL load cancelled by dispose");
    }
    pipe = loadedPipe;
    tokenizer = loadedPipe.tokenizer;
    TextStreamer = TS;
    device = "wasm";
    return { device, dtype: DTYPE };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info });
    }
    return info;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function tokenizeInput(text) {
  if (!tokenizer) return { count: 0, tokens: [] };
  const enc = tokenizer(text);
  const ids = enc.input_ids;
  const arr = ids?.tolist ? ids.tolist()[0] : (ids?.data ? Array.from(ids.data, Number) : []);
  let tokens = [];
  try {
    tokens = arr.map((id) => tokenizer.decode([id], { skip_special_tokens: false }));
  } catch {
    tokens = arr.map((id) => String(id));
  }
  return { count: arr.length, tokens };
}

async function generate(id, input, opts = {}, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Text-to-SQL generation cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) {
    throw makeCancelError("Text-to-SQL generation cancelled by dispose");
  }

  const prompt = String(input ?? "").trim();
  if (!prompt) {
    throw new Error("Empty schema-conditioned prompt.");
  }

  const beams = Math.max(1, Math.min(4, Number(opts.numBeams) | 0 || 1));
  const maxNewTokens = Math.max(16, Math.min(256, Number(opts.maxNewTokens) | 0 || 128));
  const gen = {
    max_new_tokens: maxNewTokens,
    num_beams: beams,
    do_sample: false,
  };

  const times = [];
  let partial = "";
  if (beams === 1 && TextStreamer && tokenizer) {
    gen.streamer = new TextStreamer(tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        if (reqDisposeEpoch !== disposeEpoch) return;
        partial += chunk;
        post({ type: "stream", id, text: partial });
      },
      token_callback_function: () => {
        if (reqDisposeEpoch === disposeEpoch) {
          times.push(performance.now());
        }
      },
    });
  }

  const inTok = tokenizeInput(prompt);
  const t0 = performance.now();
  const out = await pipe(prompt, gen);
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Text-to-SQL generation cancelled by dispose");
  }
  const ms = Math.round(performance.now() - t0);
  const output = String(out?.[0]?.generated_text ?? "").trim();
  const intervals = times.map((t, i) => (i ? Math.round(t - times[i - 1]) : 0)).slice(1);
  const outTokens = times.length || tokenizeInput(output).count;

  post({
    type: "result",
    id,
    input: prompt,
    output,
    inTokens: inTok.count,
    inTokenStrings: inTok.tokens.slice(0, 80),
    outTokens,
    intervals,
    beams,
    ms,
    device,
    nanCount: 0,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "generate") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => generate(data.id, data.input, data.opts || {}, reqDisposeEpoch));
    } else if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: data.id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
