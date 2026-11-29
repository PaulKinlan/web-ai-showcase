// Stage 2 Web Worker for distilbert-ner/multi-model — entity-conditioned zero-shot NLI.
//
// Model:  Xenova/nli-deberta-v3-xsmall (MIT, DeBERTa-v3-xsmall fine-tuned on SNLI + MultiNLI)
//         onnx/model_quantized.onnx (87,246,587 B, int8 "q8"), CPU WASM via shared ../../lib/webai.js.
//         Same model id + dtype as models/zero-shot-text/, so the browser cache is shared, never duplicated.
// API:    pipeline("zero-shot-classification", "Xenova/nli-deberta-v3-xsmall", { device: "wasm", dtype: "q8" })
//         called with a per-entity hypothesis_template such as "In this sentence, Marie Curie is {}." — the
//         pipeline scores premise (the entity's sentence) vs each hypothesis and softmaxes the entailment
//         logits across candidate labels (multi_label: false).
//
// Concurrency: strict FIFO opQueue + loadEpoch / disposeEpoch, mirroring ./worker.js.

import { TRANSFORMERS_URL } from "../../lib/webai.js";

let pipe = null;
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
  return err;
}

function post(msg) {
  self.postMessage(msg);
}

let lastProgress = 0;
function postProgress(p) {
  const now = performance.now();
  if (!p || p.status !== "progress" || (p.total && p.loaded >= p.total) || now - lastProgress >= 150) {
    lastProgress = now;
    post({ type: "progress", p });
  }
}

async function disposeLoaded() {
  const prev = pipe;
  pipe = null;
  loadingPromise = null;
  if (prev) {
    try {
      await prev.dispose?.();
    } catch {
      // Ignore disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError("Stage 2 load cancelled before start");
  if (pipe) {
    if (emitReady) post({ type: "ready", device: "wasm", id2label: pipe.model?.config?.id2label ?? null });
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelError("Stage 2 load cancelled while awaiting");
    if (emitReady) post({ type: "ready", device: "wasm", id2label: pipe.model?.config?.id2label ?? null });
    return existing;
  }
  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Stage 2 load cancelled before pipeline init");
    }
    const loaded = await pipeline("zero-shot-classification", "Xenova/nli-deberta-v3-xsmall", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loaded?.dispose?.();
      } catch {
        // Ignore.
      }
      throw makeCancelError("Stage 2 load cancelled by dispose or newer load");
    }
    pipe = loaded;
    return loaded;
  })();
  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({ type: "ready", device: "wasm", id2label: pipe.model?.config?.id2label ?? null });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function classify(data, reqDisposeEpoch = disposeEpoch) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelError("Classify cancelled before start");
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Classify cancelled by dispose or reload");
  }
  const labels = (Array.isArray(data.labels) ? data.labels : []).map((l) => String(l).trim()).filter(Boolean);
  if (!labels.length) throw new Error("Stage 2 needs at least one candidate label.");
  const template = String(data.template || "This example is {}.");
  if (!template.includes("{}")) throw new Error("Stage 2 hypothesis template must contain {}.");
  const t0 = performance.now();
  const out = await pipe(String(data.text ?? ""), labels, {
    hypothesis_template: template,
    multi_label: Boolean(data.multiLabel),
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }
  const scores = Array.from(out.scores ?? [], Number);
  const nanCount = scores.filter((s) => !Number.isFinite(s)).length;
  post({
    type: "result",
    id: data.id,
    labels: Array.from(out.labels ?? []),
    scores: scores.map((s) => (Number.isFinite(s) ? s : 0)),
    nanCount,
    template,
    ms: Math.round(performance.now() - t0),
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  try {
    if (data.type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(() => disposeLoaded());
      return;
    }
    if (data.type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (data.type === "classify") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => classify(data, reqDisposeEpoch));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id, message: String(err?.message ?? err) });
  }
});
