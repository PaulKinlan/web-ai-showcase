// Stage 2 Worker: mBERT 201-Language FLORES-200 Detector for Mixed-Script & Locale Impersonation Audit.
// Model: onnx-community/language_detection-ONNX (text-classification, q8, ~28 MB WASM).

import { loadPipeline } from "../../lib/webai.js";

const N_LABELS = 201;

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
    throw makeCancelError("Stage 2 load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Stage 2 load cancelled by dispose");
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
    const loaded = await loadPipeline({
      task: "text-classification",
      model: "onnx-community/language_detection-ONNX",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });
    if (isStale()) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore stale pipe dispose failure.
      }
      throw makeCancelError("Stage 2 load cancelled by dispose");
    }
    pipe = loaded.pipe;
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

function sanitizeScores(out) {
  let nanCount = 0;
  const scores = (Array.isArray(out) ? out : [out]).map((r) => {
    const score = Number(r?.score ?? 0);
    if (!Number.isFinite(score)) {
      nanCount += 1;
      return { label: String(r?.label || "unknown"), score: 0 };
    }
    return { label: String(r?.label || "unknown"), score };
  });
  return { scores, nanCount };
}

async function classify(id, text, clauses, reqDispose) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 2 classify cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !pipe) {
    throw makeCancelError("Stage 2 classify cancelled by dispose");
  }
  const t0 = performance.now();
  const out = await pipe(String(text || ""), { top_k: N_LABELS });
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 2 classify cancelled by dispose");
  }
  const mainRes = sanitizeScores(out);
  let nanCount = mainRes.nanCount;

  const clauseLanguages = [];
  const clauseInputs = Array.isArray(clauses) ? clauses.slice(0, 12) : [];
  for (const c of clauseInputs) {
    if (reqDispose !== disposeEpoch) {
      throw makeCancelError("Stage 2 clause scan cancelled by dispose");
    }
    const cText = String(c?.text || "").trim();
    if (!cText) continue;
    const cOut = await pipe(cText, { top_k: 3 });
    const cRes = sanitizeScores(cOut);
    nanCount += cRes.nanCount;
    const top = cRes.scores[0] || { label: "unknown", score: 0 };
    clauseLanguages.push({
      id: c.id,
      clauseNumber: c.clauseNumber,
      label: top.label,
      score: top.score,
      alternatives: cRes.scores.slice(1, 3),
    });
  }

  post({
    type: "result",
    id,
    scores: mainRes.scores.slice(0, 8),
    clauseLanguages,
    nanCount,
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
    } else if (type === "run") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => classify(data.id, data.text, data.clauses, reqDispose));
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
