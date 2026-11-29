// BART-large-MNLI zero-shot text classification worker — inference off the main thread.
// Primary: Xenova/bart-large-mnli (task: zero-shot-classification), WASM, q4f16 (model_q4f16.onnx ~309 MB).
// Secondary contrast/cascade: Xenova/nli-deberta-v3-xsmall (task: zero-shot-classification), WASM, q8 (~70 MB).
//
// DTYPE NOTE: we ship q4f16 for BART, NOT the usual q8. Measured in-browser, the q8 (int8) build of
// bart-large-mnli is badly degraded — it returns near-uniform scores and frequently picks the wrong
// label (e.g. "the phone overheats" -> "billing problem"). q4f16 (4-bit weights + fp16 compute)
// restores full discrimination (e.g. -> "hardware fault") at a SMALLER download than q8, and still
// runs on WASM. This is the smallest dtype that genuinely works for this model.
//
// Lifecycle: per-stage FIFO opQueues, synchronous reqDisposeEpoch capture before enqueueOp, single
// synchronous disposeEpoch += 1 inside type === "dispose" only, post-await epoch guards,
// cancelledByEpoch / isDisposed tagging, and pipe.dispose?.() teardown on Release / Clear.

import { loadPipeline } from "/web-ai-showcase/lib/webai.js";

const HYPOTHESIS_TEMPLATE = "This example is {}.";

let bart = null; // { pipe, device }
let bartLoadingPromise = null;
let bartLoadEpoch = 0;
let bartDisposeEpoch = 0;
let bartQueue = Promise.resolve();

let deberta = null; // { pipe, device }
let debertaLoadingPromise = null;
let debertaLoadEpoch = 0;
let debertaDisposeEpoch = 0;
let debertaQueue = Promise.resolve();

function enqueueBartOp(fn) {
  const next = bartQueue.then(fn, fn);
  bartQueue = next.catch(() => {});
  return next;
}

function enqueueDebertaOp(fn) {
  const next = debertaQueue.then(fn, fn);
  debertaQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message = "Operation cancelled by dispose or newer load") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function post(msg) {
  self.postMessage(msg);
}

const lastProgressAt = new Map();
function makeThrottledProgress(type, channelKey) {
  return (p) => {
    if (!p || p.status !== "progress") {
      post({ type, p });
      return;
    }
    const key = `${channelKey}::${String(p.file || p.name || "")}`;
    const now = performance.now();
    const prev = lastProgressAt.get(key) || 0;
    const finished = p.total && p.loaded >= p.total;
    if (finished || now - prev >= 120) {
      lastProgressAt.set(key, now);
      post({ type, p });
    }
  };
}

const postBartProgress = makeThrottledProgress("progress", "bart");
const postDebertaProgress = makeThrottledProgress("cmpProgress", "deberta");

// Note: disposeBart/disposeDeberta MUST NOT increment disposeEpoch (single bump lives in message handler).
async function disposeBartLoaded() {
  const prev = bart;
  bart = null;
  bartLoadingPromise = null;
  if (prev?.pipe) {
    try {
      await prev.pipe.dispose?.();
    } catch {
      // Ignore disposal errors during teardown.
    }
  }
}

async function disposeDebertaLoaded() {
  const prev = deberta;
  deberta = null;
  debertaLoadingPromise = null;
  if (prev?.pipe) {
    try {
      await prev.pipe.dispose?.();
    } catch {
      // Ignore disposal errors during teardown.
    }
  }
}

async function ensureBart({ emitReady = true, reqDisposeEpoch = bartDisposeEpoch } = {}) {
  if (reqDisposeEpoch !== bartDisposeEpoch) {
    throw makeCancelError("BART load cancelled before start by dispose");
  }
  if (bart) {
    if (emitReady) post({ type: "ready", device: bart.device });
    return bart;
  }
  if (bartLoadingPromise) {
    const existing = await bartLoadingPromise;
    if (reqDisposeEpoch !== bartDisposeEpoch || !bart) {
      throw makeCancelError("Coalesced BART load cancelled by dispose");
    }
    if (emitReady) post({ type: "ready", device: existing.device });
    return existing;
  }

  const myLoadEpoch = ++bartLoadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "zero-shot-classification",
      model: "Xenova/bart-large-mnli",
      backend: "wasm",
      dtype: "q4f16",
      onProgress: postBartProgress,
    });
    if (myLoadEpoch !== bartLoadEpoch || myDisposeEpoch !== bartDisposeEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("BART load cancelled by dispose or newer load");
    }
    bart = loaded;
    return loaded;
  })();

  bartLoadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === bartLoadEpoch && myDisposeEpoch === bartDisposeEpoch) {
      post({ type: "ready", device: resolved.device });
    }
    return resolved;
  } finally {
    if (bartLoadingPromise === task) bartLoadingPromise = null;
  }
}

async function ensureDeberta({ emitReady = true, reqDisposeEpoch = debertaDisposeEpoch } = {}) {
  if (reqDisposeEpoch !== debertaDisposeEpoch) {
    throw makeCancelError("DeBERTa load cancelled before start by dispose");
  }
  if (deberta) {
    if (emitReady) post({ type: "cmpReady", device: deberta.device });
    return deberta;
  }
  if (debertaLoadingPromise) {
    const existing = await debertaLoadingPromise;
    if (reqDisposeEpoch !== debertaDisposeEpoch || !deberta) {
      throw makeCancelError("Coalesced DeBERTa load cancelled by dispose");
    }
    if (emitReady) post({ type: "cmpReady", device: existing.device });
    return existing;
  }

  const myLoadEpoch = ++debertaLoadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const loaded = await loadPipeline({
      task: "zero-shot-classification",
      model: "Xenova/nli-deberta-v3-xsmall",
      backend: "wasm",
      dtype: "q8",
      onProgress: postDebertaProgress,
    });
    if (myLoadEpoch !== debertaLoadEpoch || myDisposeEpoch !== debertaDisposeEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("DeBERTa load cancelled by dispose or newer load");
    }
    deberta = loaded;
    return loaded;
  })();

  debertaLoadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === debertaLoadEpoch && myDisposeEpoch === debertaDisposeEpoch) {
      post({ type: "cmpReady", device: resolved.device });
    }
    return resolved;
  } finally {
    if (debertaLoadingPromise === task) debertaLoadingPromise = null;
  }
}

function softmax(arr) {
  const max = Math.max(...arr);
  const exp = arr.map((x) => Math.exp(x - max));
  const sum = exp.reduce((a, b) => a + b, 0) || 1;
  return exp.map((x) => x / sum);
}

// Class names in id order, e.g. ["contradiction","neutral","entailment"].
function classNamesOf(pipe) {
  const id2label = pipe.model.config.id2label ||
    { 0: "contradiction", 1: "neutral", 2: "entailment" };
  return Object.keys(id2label).sort((a, b) => a - b).map((k) => id2label[k]);
}

// Raw 3-way NLI logits for (text, "This example is {label}.") using a shared model instance.
async function nliLogits(pipe, text, label) {
  const tok = pipe.tokenizer;
  const model = pipe.model;
  const hypothesis = HYPOTHESIS_TEMPLATE.replace("{}", label);
  const enc = tok(text, { text_pair: hypothesis, padding: true, truncation: true });
  let out = null;
  try {
    out = await model(enc);
    return Array.from(out.logits.data, Number);
  } finally {
    try {
      out?.logits?.dispose?.();
    } catch { /* best effort */ }
    if (enc && typeof enc === "object") {
      for (const v of Object.values(enc)) {
        try {
          v?.dispose?.();
        } catch { /* best effort */ }
      }
    }
  }
}

async function rank(pipe, text, labels, multiLabel) {
  const out = await pipe(text, labels, {
    hypothesis_template: HYPOTHESIS_TEMPLATE,
    multi_label: !!multiLabel,
  });
  return out.labels.map((label, i) => ({ label, score: out.scores[i] }));
}

async function classify(id, text, labels, multiLabel, reqDisposeEpoch = bartDisposeEpoch) {
  const myDisposeEpoch = reqDisposeEpoch;
  const loaded = await ensureBart({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  if (myDisposeEpoch !== bartDisposeEpoch || !bart) {
    throw makeCancelError("BART classification cancelled by dispose");
  }
  const t0 = performance.now();
  const scored = await rank(loaded.pipe, text, labels, multiLabel);
  if (myDisposeEpoch !== bartDisposeEpoch || !bart) {
    throw makeCancelError("BART classification cancelled by dispose");
  }

  // See-inside: the raw NLI 3-way distribution for each label, so you can watch entailment win/lose.
  const classNames = classNamesOf(loaded.pipe);
  const nli = [];
  for (const { label } of scored) {
    if (myDisposeEpoch !== bartDisposeEpoch || !bart) {
      throw makeCancelError("BART NLI inspection cancelled by dispose");
    }
    const logits = await nliLogits(loaded.pipe, text, label);
    nli.push({ label, logits, probs: softmax(logits) });
  }
  if (myDisposeEpoch !== bartDisposeEpoch || !bart) {
    throw makeCancelError("BART classification cancelled by dispose");
  }

  post({
    type: "result",
    id,
    text,
    multiLabel: !!multiLabel,
    scored,
    nli,
    classNames,
    ms: Math.round(performance.now() - t0),
    device: loaded.device,
  });
}

// Run the SAME text + labels through BOTH backbones for a side-by-side contrast.
async function compare(
  id,
  text,
  labels,
  multiLabel,
  reqBartEpoch = bartDisposeEpoch,
  reqDebEpoch = debertaDisposeEpoch,
) {
  const loadedBart = await ensureBart({ emitReady: false, reqDisposeEpoch: reqBartEpoch });
  if (reqBartEpoch !== bartDisposeEpoch || !bart) {
    throw makeCancelError("Comparison cancelled by BART dispose");
  }
  const loadedDeb = await ensureDeberta({ emitReady: false, reqDisposeEpoch: reqDebEpoch });
  if (reqDebEpoch !== debertaDisposeEpoch || !deberta) {
    throw makeCancelError("Comparison cancelled by DeBERTa dispose");
  }

  const tB = performance.now();
  const bartScored = await rank(loadedBart.pipe, text, labels, multiLabel);
  const msBart = Math.round(performance.now() - tB);
  if (reqBartEpoch !== bartDisposeEpoch || !bart) {
    throw makeCancelError("Comparison cancelled by BART dispose");
  }

  const tD = performance.now();
  const debScored = await rank(loadedDeb.pipe, text, labels, multiLabel);
  const msDeb = Math.round(performance.now() - tD);
  if (reqDebEpoch !== debertaDisposeEpoch || !deberta) {
    throw makeCancelError("Comparison cancelled by DeBERTa dispose");
  }

  post({
    type: "cmpResult",
    id,
    text,
    multiLabel: !!multiLabel,
    bart: {
      scored: bartScored,
      ms: msBart,
      device: loadedBart.device,
      params: "406M",
      model: "Xenova/bart-large-mnli",
    },
    deberta: {
      scored: debScored,
      ms: msDeb,
      device: loadedDeb.device,
      params: "22M",
      model: "Xenova/nli-deberta-v3-xsmall",
    },
  });
}

// Classify with a chosen backbone only ("bart" | "deberta").
async function classifyWith(id, which, text, labels, multiLabel, reqDisposeEpoch) {
  let loaded;
  if (which === "deberta") {
    loaded = await ensureDeberta({ emitReady: false, reqDisposeEpoch });
    if (reqDisposeEpoch !== debertaDisposeEpoch || !deberta) {
      throw makeCancelError("DeBERTa classification cancelled by dispose");
    }
  } else {
    loaded = await ensureBart({ emitReady: false, reqDisposeEpoch });
    if (reqDisposeEpoch !== bartDisposeEpoch || !bart) {
      throw makeCancelError("BART classification cancelled by dispose");
    }
  }
  const t0 = performance.now();
  const scored = await rank(loaded.pipe, text, labels, multiLabel);
  if (which === "deberta" && (reqDisposeEpoch !== debertaDisposeEpoch || !deberta)) {
    throw makeCancelError("DeBERTa classification cancelled by dispose");
  }
  if (which !== "deberta" && (reqDisposeEpoch !== bartDisposeEpoch || !bart)) {
    throw makeCancelError("BART classification cancelled by dispose");
  }
  post({
    type: "result",
    id,
    which,
    text,
    multiLabel: !!multiLabel,
    scored,
    ms: Math.round(performance.now() - t0),
    device: loaded.device,
  });
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  const { type } = msg;

  if (type === "dispose") {
    const which = msg.which || "all";
    const clearBart = which === "all" || which === "bart";
    const clearDeb = which === "all" || which === "deberta";
    // Single synchronous epoch bump per disposed stage.
    if (clearBart) bartDisposeEpoch += 1;
    if (clearDeb) debertaDisposeEpoch += 1;
    const tasks = [];
    if (clearBart) tasks.push(enqueueBartOp(() => disposeBartLoaded()));
    if (clearDeb) tasks.push(enqueueDebertaOp(() => disposeDebertaLoaded()));
    void Promise.all(tasks).then(() => {
      post({ type: "disposed", which });
    });
    return;
  }

  const handleError = (err) => {
    post({
      type: "error",
      id: msg.id,
      message: String(err?.message ?? err),
      isDisposed: Boolean(err?.isDisposed),
      cancelledByEpoch: Boolean(err?.cancelledByEpoch),
    });
  };

  if (type === "load") {
    const reqEpoch = bartDisposeEpoch;
    void enqueueBartOp(() => ensureBart({ emitReady: true, reqDisposeEpoch: reqEpoch })).catch(
      handleError,
    );
  } else if (type === "loadCompare") {
    const reqEpoch = debertaDisposeEpoch;
    void enqueueDebertaOp(() => ensureDeberta({ emitReady: true, reqDisposeEpoch: reqEpoch }))
      .catch(
        handleError,
      );
  } else if (type === "run") {
    const reqEpoch = bartDisposeEpoch;
    void enqueueBartOp(() => classify(msg.id, msg.text, msg.labels, msg.multiLabel, reqEpoch))
      .catch(handleError);
  } else if (type === "runWith") {
    if (msg.which === "deberta") {
      const reqEpoch = debertaDisposeEpoch;
      void enqueueDebertaOp(() =>
        classifyWith(msg.id, "deberta", msg.text, msg.labels, msg.multiLabel, reqEpoch)
      ).catch(handleError);
    } else {
      const reqEpoch = bartDisposeEpoch;
      void enqueueBartOp(() =>
        classifyWith(msg.id, "bart", msg.text, msg.labels, msg.multiLabel, reqEpoch)
      ).catch(handleError);
    }
  } else if (type === "compare") {
    const reqBartEpoch = bartDisposeEpoch;
    const reqDebEpoch = debertaDisposeEpoch;
    void enqueueBartOp(() =>
      enqueueDebertaOp(() =>
        compare(msg.id, msg.text, msg.labels, msg.multiLabel, reqBartEpoch, reqDebEpoch)
      )
    ).catch(handleError);
  }
});
