// Wardrobe & Outfit Stylist Stage 2 Dedicated Web Worker — Marqo-FashionSigLIP (Apache-2.0)
//
// Model:   Marqo/marqo-fashionSigLIP (Apache-2.0, ViT-B-16 SigLIP fine-tuned for fashion retrieval)
// Runtime: Local escape-hatch pin to @huggingface/transformers@4.3.2 (scoped strictly to this worker).
//          Stage 0 live Chrome probing proved 3.7.5 CPU WASM fails session creation on ConvInteger(10)
//          in vision_model_int8.onnx and 3.7.5 WebGPU q4f16 collapses all image cosines to degenerate
//          negative values + 4 ORT warnings, whereas 4.3.2 passes cleanly with 0 console errors and
//          0 NaN on BOTH Apple Metal WebGPU (q4f16, ~165.0 MB, ~23-29 ms/image) AND CPU WASM
//          (--disable-gpu, int8, ~207.5 MB, ~713-748 ms/image).
//
// Caches L2-normalized 768-dim style-tag text embeddings once per prompt set so every outfit
// recolor re-scores via SiglipVisionModel alone for instant before-vs-after style shift deltas.

import {
  countNonFinite,
  softmaxScaled,
} from "./wardrobe-core.mjs";

const TRANSFORMERS_V4_URL =
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let tjsMod = null;
let tokenizer = null;
let processor = null;
let textModel = null;
let visionModel = null;
let activeDevice = "wasm";
let activeDtype = "int8";

let cachedPromptKey = "";
let cachedTextNorms = null;
let cachedTextMs = 0;

let loadPromise = null;
let loadEpoch = 0;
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
function emitProgress(p) {
  if (!p) return;
  if (p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 140) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function selectBackend() {
  if (typeof navigator !== "undefined" && "gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        return { device: "webgpu", dtype: "q4f16" };
      }
    } catch { /* fall back cleanly to CPU WASM */ }
  }
  return { device: "wasm", dtype: "int8" };
}

async function releaseCurrent() {
  const oldText = textModel;
  const oldVision = visionModel;
  textModel = null;
  visionModel = null;
  tokenizer = null;
  processor = null;
  cachedPromptKey = "";
  cachedTextNorms = null;
  cachedTextMs = 0;
  try {
    await oldText?.dispose?.();
  } catch { /* ignore */ }
  try {
    await oldVision?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (textModel && visionModel && tokenizer && processor) {
    if (emitReady) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: activeDtype,
        modelId: "Marqo/marqo-fashionSigLIP",
      });
    }
    return { textModel, visionModel, tokenizer, processor };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && textModel && visionModel) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: activeDtype,
        modelId: "Marqo/marqo-fashionSigLIP",
      });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const { device, dtype } = await selectBackend();
    const mod = await import(TRANSFORMERS_V4_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("FashionSigLIP load cancelled by dispose");
    }

    mod.env.allowLocalModels = false;
    if (mod.env.backends?.onnx) {
      mod.env.backends.onnx.logSeverityLevel = 3;
    }

    const cb = (p) => {
      if (myEpoch === loadEpoch) emitProgress(p);
    };

    // Keep literal model ID at every from_pretrained call site for portfolio audit hygiene
    const loadedTokenizer = await mod.AutoTokenizer.from_pretrained("Marqo/marqo-fashionSigLIP", {
      progress_callback: cb,
    });
    if (myEpoch !== loadEpoch) throw makeCancelError("FashionSigLIP load cancelled by dispose");

    const loadedProcessor = await mod.AutoProcessor.from_pretrained("Marqo/marqo-fashionSigLIP", {
      progress_callback: cb,
    });
    if (myEpoch !== loadEpoch) throw makeCancelError("FashionSigLIP load cancelled by dispose");

    const loadedText = await mod.SiglipTextModel.from_pretrained("Marqo/marqo-fashionSigLIP", {
      device,
      dtype,
      progress_callback: cb,
    });
    if (myEpoch !== loadEpoch) {
      try { await loadedText?.dispose?.(); } catch { /* ignore */ }
      throw makeCancelError("FashionSigLIP load cancelled by dispose");
    }

    const loadedVision = await mod.SiglipVisionModel.from_pretrained("Marqo/marqo-fashionSigLIP", {
      device,
      dtype,
      progress_callback: cb,
    });
    if (myEpoch !== loadEpoch) {
      try { await loadedText?.dispose?.(); } catch { /* ignore */ }
      try { await loadedVision?.dispose?.(); } catch { /* ignore */ }
      throw makeCancelError("FashionSigLIP load cancelled by dispose");
    }

    tjsMod = mod;
    tokenizer = loadedTokenizer;
    processor = loadedProcessor;
    textModel = loadedText;
    visionModel = loadedVision;
    activeDevice = device;
    activeDtype = dtype;
    cachedPromptKey = "";
    cachedTextNorms = null;

    const initMs = Math.round(performance.now() - t0);
    if (emitReady) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: activeDtype,
        initMs,
        modelId: "Marqo/marqo-fashionSigLIP",
      });
    }
    return { textModel, visionModel, tokenizer, processor };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

async function encodeImageScores(rgbaBuffer, width, height, tags, textNorms) {
  const t0 = performance.now();
  const rgba = new Uint8ClampedArray(rgbaBuffer);
  const raw = new tjsMod.RawImage(rgba, width, height, 4);
  const imageInputs = await processor(raw);
  const { image_embeds } = await visionModel(imageInputs);
  const imgMs = Math.round(performance.now() - t0);
  const nanCount = countNonFinite(image_embeds.data);
  const normImg = image_embeds.normalize().tolist()[0];
  const cosines = textNorms.map((te) => tjsMod.dot(normImg, te));
  const probs = softmaxScaled(cosines, 100.0);

  const scores = tags.map((tag, i) => ({
    id: tag.id,
    label: tag.label,
    cosine: +cosines[i].toFixed(4),
    probPct: +(probs[i] * 100).toFixed(2),
  }));
  return { scores, imgMs, nanCount, dims: image_embeds.dims };
}

async function runStyleScoring({ id, tags, beforeBuffer, afterBuffer, width, height }) {
  const myEpoch = loadEpoch;
  await ensureLoaded({ emitReady: false });
  if (myEpoch !== loadEpoch) {
    throw makeCancelError("FashionSigLIP scoring cancelled by dispose");
  }

  let totalNans = 0;
  const prompts = tags.map((t) => t.prompt);
  const promptKey = prompts.join("\u001f");

  if (!cachedTextNorms || cachedPromptKey !== promptKey) {
    const tText = performance.now();
    const textInputs = tokenizer(prompts, { padding: "max_length", truncation: true });
    const { text_embeds } = await textModel(textInputs);
    cachedTextMs = Math.round(performance.now() - tText);
    totalNans += countNonFinite(text_embeds.data);
    cachedTextNorms = text_embeds.normalize().tolist();
    cachedPromptKey = promptKey;
  }

  if (myEpoch !== loadEpoch) {
    throw makeCancelError("FashionSigLIP scoring cancelled by dispose");
  }

  let beforeResult = null;
  if (beforeBuffer) {
    beforeResult = await encodeImageScores(beforeBuffer, width, height, tags, cachedTextNorms);
    totalNans += beforeResult.nanCount;
  }

  if (myEpoch !== loadEpoch) {
    throw makeCancelError("FashionSigLIP scoring cancelled by dispose");
  }

  let afterResult = null;
  if (afterBuffer) {
    afterResult = await encodeImageScores(afterBuffer, width, height, tags, cachedTextNorms);
    totalNans += afterResult.nanCount;
  }

  post({
    type: "scored",
    id,
    beforeScores: beforeResult?.scores || null,
    afterScores: afterResult?.scores || null,
    textMs: cachedTextMs,
    beforeVisionMs: beforeResult?.imgMs ?? null,
    afterVisionMs: afterResult?.imgMs ?? null,
    visionDims: afterResult?.dims || beforeResult?.dims || [1, 768],
    nanCount: totalNans,
    device: activeDevice,
    dtype: activeDtype,
  });
}

self.addEventListener("message", (ev) => {
  const data = ev.data || {};
  const { type, id } = data;

  if (type === "dispose") {
    loadEpoch += 1;
    enqueueOp(async () => {
      await releaseCurrent();
      post({ type: "disposed", id });
    });
    return;
  }

  enqueueOp(async () => {
    try {
      if (type === "load") {
        await ensureLoaded({ emitReady: true });
      } else if (type === "score") {
        await runStyleScoring(data);
      }
    } catch (err) {
      if (err?.cancelledByEpoch || err?.isDisposed) return;
      post({
        type: "error",
        id,
        message: String(err?.message ?? err),
      });
    }
  });
});

import "../../lib/cos-worker-bridge.mjs";
