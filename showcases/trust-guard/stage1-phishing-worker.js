// Stage 1 Worker: DistilBERT Phishing Email / URL Detector + Word-Occlusion Log-Odds Saliency.
// Model: onnx-community/phishing-email-detection-distilbert_v2.4.1-ONNX (text-classification, q8, ~64 MB WASM).
// Emits 4 logits {0: legitimate_email, 1: phishing, 2: legitimate_url, 3: phishing_url_alt}.

import { loadPipeline } from "../../lib/webai.js";

const MAX_OCCLUSION_WORDS = 48;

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
    throw makeCancelError("Stage 1 load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Stage 1 load cancelled by dispose");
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
      model: "onnx-community/phishing-email-detection-distilbert_v2.4.1-ONNX",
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
      throw makeCancelError("Stage 1 load cancelled by dispose");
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

function classProbs(row) {
  const arr = Array.isArray(row) ? row : [row];
  let nanCount = 0;
  const get = (i) => {
    const raw = arr.find((r) => r.label === `LABEL_${i}`)?.score ?? 0;
    const val = Number(raw);
    if (!Number.isFinite(val)) {
      nanCount += 1;
      return 0;
    }
    return val;
  };
  const legitEmail = get(0);
  const phish = get(1);
  const legitUrl = get(2);
  const phishUrl = get(3);
  return { legitEmail, phish, legitUrl, phishUrl, nanCount };
}

function logit(p) {
  const c = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
  return Math.log(c / (1 - c));
}

function buildVerdict(row) {
  const p = classProbs(row);
  const threat = Math.min(1, Math.max(0, p.phish + p.phishUrl));
  return {
    threat,
    safe: 1 - threat,
    label: threat >= 0.5 ? "PHISHING" : "LEGITIMATE",
    nanCount: p.nanCount,
    classes: [
      ["phishing", p.phish],
      ["phishing url", p.phishUrl],
      ["legitimate email", p.legitEmail],
      ["legitimate url", p.legitUrl],
    ],
  };
}

async function classify(id, text, reqDispose) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 1 classify cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !pipe) {
    throw makeCancelError("Stage 1 classify cancelled by dispose");
  }
  const t0 = performance.now();
  const out = await pipe(String(text || ""), { top_k: 4 });
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 1 classify cancelled by dispose");
  }
  const v = buildVerdict(out);
  post({
    type: "result",
    id,
    ...v,
    ms: Math.round(performance.now() - t0),
    device,
  });
}

function tokenizeWords(text) {
  return String(text || "").split(/(\s+)/).filter((t) => t.trim().length > 0);
}

async function attribute(id, text, reqDispose) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 1 attribution cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !pipe) {
    throw makeCancelError("Stage 1 attribution cancelled by dispose");
  }
  const t0 = performance.now();
  const allWords = tokenizeWords(text);
  const words = allWords.slice(0, MAX_OCCLUSION_WORDS);
  if (!words.length) {
    post({
      type: "attr",
      id,
      words: [],
      attributions: [],
      threat: 0.5,
      label: "LEGITIMATE",
      nanCount: 0,
      ms: 0,
      device,
    });
    return;
  }

  const baseText = words.join(" ");
  const variants = [baseText, ...words.map((_, i) => words.filter((_, j) => j !== i).join(" "))];
  const out = await pipe(variants, { top_k: 4 });
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Stage 1 attribution cancelled by dispose");
  }

  const baseVerdict = buildVerdict(out[0]);
  const fullLogit = logit(baseVerdict.threat);
  let nanCount = baseVerdict.nanCount;
  const attributions = words.map((_, i) => {
    const v = buildVerdict(out[i + 1]);
    nanCount += v.nanCount;
    return fullLogit - logit(v.threat);
  });

  post({
    type: "attr",
    id,
    words,
    attributions,
    truncated: allWords.length > MAX_OCCLUSION_WORDS,
    totalWords: allWords.length,
    threat: baseVerdict.threat,
    label: baseVerdict.label,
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
      await enqueueOp(() => classify(data.id, data.text, reqDispose));
    } else if (type === "attribute") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => attribute(data.id, data.text, reqDispose));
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
