// Horizon Prompt Injection Guard Small — off-main-thread Web Worker
// Model:    Horizon-Labs/prompt-injection-guard-small (Apache-2.0, ModernBERT / mmBERT-small 141M, 8k ctx)
// Pin:      8fcf1ab82c4c198841e068cdf469e39afbd6043d (v2.7.1 ANSI OSC tokenizer security fix)
// Weights:  onnx/model_quantized.onnx (268,409,234 B int8 gather) + tokenizer.json (34,388,095 B) ≈ 302.8 MB
// Runtime:  shared ../../lib/webai.js (Transformers.js 3.7.5) on CPU WASM — zero local version override.
//
// Protocol (all ops strictly FIFO through opQueue; dispose bumps epochs so stale work is discarded):
//   { type: "load" }                                   → { type: "ready", … }
//   { type: "analyze", id, text, windows, includeTokens } → { type: "result", id, full, windows, … }
//   { type: "scoreMany", id, texts }                   → { type: "result", id, scores, … }
//   { type: "dispose" }                                → { type: "disposed" }

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { MAX_TOKENS, MODEL_REVISION, softmax2, WASM_DTYPE, WASM_SIZE_MB } from "./guard-core.mjs";

let tokenizer = null;
let classifier = null;
let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Prompt Injection Guard op cancelled by dispose/reload epoch") {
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
  if (finished || now - prev >= 120) {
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
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 500 * (i + 1)));
    }
  }
  throw lastErr;
}

async function ensureLoaded(myLoadEpoch, myDisposeEpoch) {
  if (tokenizer && classifier) return { loadMs: 0 };
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    const tf = await importWithRetry(TRANSFORMERS_URL);
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    tf.env.allowLocalModels = false;

    const progress_callback = (p) => postProgress(p, myLoadEpoch, myDisposeEpoch);

    // Literal quoted repo IDs at from_pretrained call sites (static stage scanners).
    const tok = await tf.AutoTokenizer.from_pretrained("Horizon-Labs/prompt-injection-guard-small", {
      revision: MODEL_REVISION,
      progress_callback,
    });
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const seqCls = await tf.AutoModelForSequenceClassification.from_pretrained(
      "Horizon-Labs/prompt-injection-guard-small",
      {
        device: "wasm",
        dtype: "q8",
        revision: MODEL_REVISION,
        session_options: { logSeverityLevel: 3 },
        progress_callback,
      },
    );
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await seqCls.dispose?.();
      } catch {
        // Ignore teardown race on a cancelled load.
      }
      throw makeCancelledError();
    }

    tokenizer = tok;
    classifier = seqCls;
    return { loadMs: Math.round(performance.now() - t0) };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

function idsToTokens(ids) {
  try {
    const conv = tokenizer?.model?.convert_ids_to_tokens;
    if (typeof conv === "function") return conv.call(tokenizer.model, ids).map(String);
  } catch {
    // Fall through to per-id decode.
  }
  return ids.map((id) => {
    try {
      return tokenizer.decode([id], { skip_special_tokens: false });
    } catch {
      return `#${id}`;
    }
  });
}

/** One forward pass over a single text → softmax over the raw [SAFE, INJECTION] logits. */
async function scoreText(text, myLoadEpoch, myDisposeEpoch, { includeTokens = false } = {}) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const t0 = performance.now();
  const encoded = tokenizer(String(text ?? ""), { truncation: true, max_length: MAX_TOKENS });
  const out = await classifier(encoded);
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const raw = Array.from(out.logits.data, Number);
  let nanCount = 0;
  for (const v of raw) if (!Number.isFinite(v)) nanCount += 1;
  const [safeProb, injectionProb] = softmax2(raw[0], raw[1]);
  const tokenCount = encoded.input_ids?.dims?.at(-1) ?? 0;

  const res = {
    logits: [Number((raw[0] ?? 0).toFixed(4)), Number((raw[1] ?? 0).toFixed(4))],
    logitsDims: Array.from(out.logits.dims ?? []),
    safeProb: Number(safeProb.toFixed(6)),
    injectionProb: Number(injectionProb.toFixed(6)),
    tokenCount,
    truncated: tokenCount >= MAX_TOKENS,
    nanCount,
    ms: Math.round(performance.now() - t0),
  };
  if (includeTokens) {
    const ids = Array.from(encoded.input_ids.data, (v) => Number(v)).slice(0, 160);
    res.tokens = idsToTokens(ids).map((t, i) => ({ id: ids[i], token: t }));
  }
  return res;
}

async function analyze(msg, myLoadEpoch, myDisposeEpoch) {
  await ensureLoaded(myLoadEpoch, myDisposeEpoch);
  const t0 = performance.now();
  const text = String(msg.text ?? "");
  const windows = Array.isArray(msg.windows) ? msg.windows : [];
  const full = await scoreText(text, myLoadEpoch, myDisposeEpoch, { includeTokens: Boolean(msg.includeTokens) });
  let nanCount = full.nanCount;
  let totalTokens = full.tokenCount;
  const windowScores = [];
  for (const w of windows) {
    const r = await scoreText(String(w.text ?? ""), myLoadEpoch, myDisposeEpoch);
    nanCount += r.nanCount;
    totalTokens += r.tokenCount;
    windowScores.push({ id: w.id, ...r });
  }
  return {
    full,
    windows: windowScores,
    nanCount,
    totalTokens,
    passes: 1 + windowScores.length,
    ms: Math.round(performance.now() - t0),
  };
}

async function scoreMany(msg, myLoadEpoch, myDisposeEpoch) {
  await ensureLoaded(myLoadEpoch, myDisposeEpoch);
  const t0 = performance.now();
  const texts = Array.isArray(msg.texts) ? msg.texts : [];
  const scores = [];
  let nanCount = 0;
  for (const t of texts) {
    const r = await scoreText(String(t ?? ""), myLoadEpoch, myDisposeEpoch);
    nanCount += r.nanCount;
    scores.push(r);
  }
  return { scores, nanCount, ms: Math.round(performance.now() - t0) };
}

async function disposeResources() {
  const prev = classifier;
  classifier = null;
  tokenizer = null;
  loadPromise = null;
  if (prev && typeof prev.dispose === "function") {
    try {
      await prev.dispose();
    } catch {
      // Ignore already-disposed session.
    }
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeResources();
      post({ type: "disposed" });
    });
    return;
  }

  if (msg.type === "load") {
    const myLoad = ++loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const res = await ensureLoaded(myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({
          type: "ready",
          device: "wasm",
          dtype: WASM_DTYPE,
          sizeMB: WASM_SIZE_MB,
          modelId: "Horizon-Labs/prompt-injection-guard-small",
          revision: MODEL_REVISION,
          loadMs: res.loadMs ?? 0,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message || err) });
      }
    });
    return;
  }

  if (msg.type === "analyze" || msg.type === "scoreMany") {
    const myLoad = loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const result = msg.type === "analyze"
          ? await analyze(msg, myLoad, myDispose)
          : await scoreMany(msg, myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({ type: "result", id: msg.id, device: "wasm", dtype: WASM_DTYPE, ...result });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id, message: String(err?.message || err) });
      }
    });
  }
});
