// Stage 3 Worker: Plain-Language Simplifier (grazh/agentlans-flan-t5-small-simplifier-onnx-v2, q8, ~98 MB WASM).
// Inherits shared ../../lib/webai.js (3.7.5), enforces strict FIFO opQueue, single-increment
// disposeEpoch cancellation, TextStreamer token cadence, and genuine pipe.dispose() teardown.

import { loadPipeline, TRANSFORMERS_URL } from "../../lib/webai.js";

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
    // Ignore dispose errors on already-torn-down sessions.
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 3 Simplifier load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Stage 3 Simplifier load cancelled by dispose");
    }
    if (emitReady) {
      post({ type: "ready", ...info });
    }
    return info;
  }
  if (pipe) {
    const info = { device, dtype: "q8" };
    if (emitReady) post({ type: "ready", ...info });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDispose = reqDispose;
  const isStale = () => myLoadEpoch !== loadEpoch || myDispose !== disposeEpoch;

  const task = (async () => {
    const [loaded, tjsMod] = await Promise.all([
      loadPipeline({
        task: "text2text-generation",
        model: "grazh/agentlans-flan-t5-small-simplifier-onnx-v2",
        backend: "wasm",
        dtype: "q8",
        onProgress: postProgress,
      }),
      import(TRANSFORMERS_URL),
    ]);
    if (isStale()) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore stale pipe dispose failure.
      }
      throw makeCancelError("Stage 3 Simplifier load cancelled by dispose");
    }
    pipe = loaded.pipe;
    tokenizer = loaded.pipe.tokenizer;
    TextStreamer = tjsMod.TextStreamer;
    device = loaded.device || "wasm";
    return { device, dtype: "q8" };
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

async function simplifyClause(id, text, opts, reqDispose) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 3 Simplifier run cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !pipe) {
    throw makeCancelError("Stage 3 Simplifier run cancelled by dispose");
  }

  const input = String(text ?? "").trim();
  if (!input) {
    throw new Error("Enter text to simplify.");
  }

  const words = input.split(/\s+/).filter(Boolean).length;
  const cap = Math.min(256, Math.max(48, Math.round(words * 2) + 16));
  const gen = {
    max_new_tokens: opts?.maxNewTokens ? Math.min(256, Number(opts.maxNewTokens)) : cap,
    num_beams: 1,
    do_sample: false,
    no_repeat_ngram_size: 3,
  };

  const times = [];
  let partial = "";
  if (TextStreamer && tokenizer) {
    gen.streamer = new TextStreamer(tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        if (reqDispose !== disposeEpoch) return;
        partial += chunk;
        post({ type: "stream", id, text: partial });
      },
      token_callback_function: () => times.push(performance.now()),
    });
  }

  const inTok = tokenizeInput(input);
  const t0 = performance.now();
  const out = await pipe(input, gen);
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 3 Simplifier run cancelled by dispose");
  }
  const ms = Math.round(performance.now() - t0);
  const output = (out?.[0]?.generated_text ?? "").trim();
  const intervals = times.map((t, i) => (i ? Math.round(t - times[i - 1]) : 0)).slice(1);
  const outTokens = times.length || tokenizeInput(output).count;

  post({
    type: "result",
    id,
    clauseId: opts?.clauseId ?? null,
    input,
    output,
    inTokens: inTok.count,
    inTokenStrings: inTok.tokens,
    outTokens,
    intervals,
    ms,
    device,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDispose }));
    } else if (type === "run") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => simplifyClause(data.id, data.text, data.opts || {}, reqDispose));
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
