// Stage 3 Worker: MobileBERT-MNLI Social-Engineering Tactic Breakdown.
// Model: Xenova/mobilebert-uncased-mnli (text-classification, int8, ~25 MB WASM).
// Tokenizes (premise, hypothesis) pairs via pipe.tokenizer({ text_pair }) and evaluates raw 3-way
// MNLI logits [contradiction, neutral, entailment] for each social-engineering tactic.

import { loadPipeline } from "../../lib/webai.js";
import { mapMnliLogitsToTacticScore } from "./trust-core.mjs";

let pipe = null;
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
  try {
    await prev?.dispose?.();
  } catch {
    // Ignore dispose errors on already-torn-down sessions.
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 3 load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Stage 3 load cancelled by dispose");
    }
    if (emitReady) {
      post({ type: "ready", ...info });
    }
    return info;
  }
  if (pipe) {
    const info = { device, dtype: "int8" };
    if (emitReady) post({ type: "ready", ...info });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDispose = reqDispose;
  const isStale = () => myLoadEpoch !== loadEpoch || myDispose !== disposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "text-classification",
      model: "Xenova/mobilebert-uncased-mnli",
      backend: "wasm",
      dtype: "int8",
      onProgress: postProgress,
    });
    if (isStale()) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore stale pipe dispose failure.
      }
      throw makeCancelError("Stage 3 load cancelled by dispose");
    }
    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return { device, dtype: "int8" };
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

function resolveClassNames(model) {
  const id2label = model?.config?.id2label || {
    0: "contradiction",
    1: "neutral",
    2: "entailment",
  };
  return Object.keys(id2label)
    .map(Number)
    .sort((a, b) => a - b)
    .map((k) => String(id2label[k] || ""));
}

async function scoreTactics(id, premise, tactics, reqDispose) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 3 NLI cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !pipe) {
    throw makeCancelError("Stage 3 NLI cancelled by dispose");
  }

  const t0 = performance.now();
  const tok = pipe.tokenizer;
  const model = pipe.model;
  const classNames = resolveClassNames(model);
  const text = String(premise || "").slice(0, 1800);
  const list = Array.isArray(tactics) ? tactics : [];

  const results = [];
  let nanTotal = 0;

  for (const tactic of list) {
    if (reqDispose !== disposeEpoch) {
      throw makeCancelError("Stage 3 NLI cancelled by dispose");
    }
    const enc = tok(text, {
      text_pair: String(tactic.hypothesis || tactic.label || ""),
      padding: true,
      truncation: true,
    });
    const out = await model(enc);
    if (reqDispose !== disposeEpoch) {
      throw makeCancelError("Stage 3 NLI cancelled by dispose");
    }
    const logits = Array.from(out.logits.data, Number);
    const mapped = mapMnliLogitsToTacticScore(logits, classNames);
    nanTotal += mapped.nanCount;
    results.push({
      id: tactic.id,
      label: tactic.label,
      shortLabel: tactic.shortLabel || tactic.label,
      mitigation: tactic.mitigation || "",
      logits,
      ...mapped,
    });
  }

  post({
    type: "result",
    id,
    classNames,
    tactics: results,
    nanCount: nanTotal,
    ms: Math.round(performance.now() - t0),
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
    } else if (type === "tactics") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => scoreTactics(data.id, data.premise, data.tactics, reqDispose));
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
