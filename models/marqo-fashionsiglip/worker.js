// Dedicated module Web Worker for Marqo/marqo-fashionSigLIP (Apache-2.0, ViT-B/16 SigLIP fashion fine-tune).
//
// Runtime: LOCAL escape-hatch pin to @huggingface/transformers@4.3.2 — scoped strictly to this worker;
// the shared lib/webai.js pin stays at 3.7.5. Stage 0 live Chrome probing (reports/w28-wardrobe-lab-wiring.json)
// proved 3.7.5 cannot run this export: CPU int8 fails session creation (no ConvInteger(10) kernel for
// '/trunk/patch_embed/proj/Conv_quant') and WebGPU q4f16 collapses every image onto the same tag with
// ORT EP warnings. 4.3.2 runs BOTH WebGPU q4f16 (~165.0 MB) and universal CPU WASM int8 (~207.5 MB).
//
// Protocol (FIFO, one op at a time):
//   {type:"load", device, dtype}            → progress… → {type:"ready", device, dtype, initMs}
//   {type:"score", id, prompts, images[]}   → {type:"scored", id, results[], textMs, …}
//   {type:"dispose"}                        → {type:"disposed"} (sessions released via .dispose())
// Text embeddings are L2-normalised once per canonical prompt and cached, so re-scoring an image only
// runs SiglipVisionModel. Image embeddings are returned (transferred) for cosine-delta analysis.

const TRANSFORMERS_V4_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const REVISION = "c56244cc94f92419e8369fa71efdaf403b124ce8";
const CONTEXT_LENGTH = 64;
const TEXT_BATCH = 16;

let tjs = null;
let tokenizer = null;
let processor = null;
let textModel = null;
let visionModel = null;
let activeDevice = "wasm";
let activeDtype = "int8";
let loadPromise = null;
let loadEpoch = 0;
let opQueue = Promise.resolve();
const textCache = new Map();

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

function post(msg, transfer) {
  if (transfer && transfer.length) self.postMessage(msg, transfer);
  else self.postMessage(msg);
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
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

function canonicalize(text) {
  return String(text ?? "")
    .normalize("NFKC")
    .replace(/_/g, " ")
    .replace(/[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/g, "")
    .toLowerCase()
    .replace(/\s+/g, " ")
    .trim();
}

function countNonFinite(arr) {
  let n = 0;
  for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) n += 1;
  return n;
}

function normalizeRow(data, offset, dim) {
  let s = 0;
  for (let i = 0; i < dim; i++) s += data[offset + i] * data[offset + i];
  const inv = s > 0 ? 1 / Math.sqrt(s) : 0;
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) out[i] = data[offset + i] * inv;
  return out;
}

async function releaseCurrent() {
  const oldText = textModel;
  const oldVision = visionModel;
  textModel = null;
  visionModel = null;
  tokenizer = null;
  processor = null;
  textCache.clear();
  try {
    await oldText?.dispose?.();
  } catch { /* ignore */ }
  try {
    await oldVision?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ device = "wasm", dtype = "int8", emitReady = true } = {}) {
  if (textModel && visionModel && tokenizer && processor) {
    if (emitReady) post({ type: "ready", device: activeDevice, dtype: activeDtype, initMs: 0, warm: true });
    return;
  }
  if (loadPromise) {
    await loadPromise;
    if (emitReady) post({ type: "ready", device: activeDevice, dtype: activeDtype, initMs: 0, warm: true });
    return;
  }
  const safeDevice = device === "webgpu" ? "webgpu" : "wasm";
  const safeDtype = safeDevice === "webgpu" ? "q4f16" : "int8";
  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_V4_URL);
    if (myEpoch !== loadEpoch) throw makeCancelError("FashionSigLIP load cancelled");
    mod.env.allowLocalModels = false;
    if (mod.env.backends?.onnx) mod.env.backends.onnx.logSeverityLevel = 3;
    const cb = (p) => {
      if (myEpoch === loadEpoch) emitProgress(p);
    };

    // Literal model id at every from_pretrained call site (portfolio audit hygiene).
    const tok = await mod.AutoTokenizer.from_pretrained("Marqo/marqo-fashionSigLIP", {
      revision: REVISION,
      progress_callback: cb,
    });
    if (myEpoch !== loadEpoch) throw makeCancelError("FashionSigLIP load cancelled");
    const proc = await mod.AutoProcessor.from_pretrained("Marqo/marqo-fashionSigLIP", {
      revision: REVISION,
      progress_callback: cb,
    });
    if (myEpoch !== loadEpoch) throw makeCancelError("FashionSigLIP load cancelled");
    const txt = await mod.SiglipTextModel.from_pretrained("Marqo/marqo-fashionSigLIP", {
      revision: REVISION,
      device: safeDevice,
      dtype: safeDtype,
      progress_callback: cb,
    });
    if (myEpoch !== loadEpoch) {
      try { await txt?.dispose?.(); } catch { /* ignore */ }
      throw makeCancelError("FashionSigLIP load cancelled");
    }
    const vis = await mod.SiglipVisionModel.from_pretrained("Marqo/marqo-fashionSigLIP", {
      revision: REVISION,
      device: safeDevice,
      dtype: safeDtype,
      progress_callback: cb,
    });
    if (myEpoch !== loadEpoch) {
      try { await txt?.dispose?.(); } catch { /* ignore */ }
      try { await vis?.dispose?.(); } catch { /* ignore */ }
      throw makeCancelError("FashionSigLIP load cancelled");
    }
    tjs = mod;
    tokenizer = tok;
    processor = proc;
    textModel = txt;
    visionModel = vis;
    activeDevice = safeDevice;
    activeDtype = safeDtype;
    textCache.clear();
    if (emitReady) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: activeDtype,
        initMs: Math.round(performance.now() - t0),
        warm: false,
      });
    }
  })();
  loadPromise = task;
  try {
    await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

async function embedMissingPrompts(canon) {
  const missing = [...new Set(canon.filter((p) => !textCache.has(p)))];
  let textMs = 0;
  let nanCount = 0;
  let inputDims = null;
  let textDims = null;
  for (let i = 0; i < missing.length; i += TEXT_BATCH) {
    const batch = missing.slice(i, i + TEXT_BATCH);
    const t0 = performance.now();
    const inputs = tokenizer(batch, { padding: "max_length", truncation: true, max_length: CONTEXT_LENGTH });
    inputDims = inputs.input_ids?.dims ? [...inputs.input_ids.dims] : null;
    const out = await textModel(inputs);
    const emb = out.text_embeds;
    if (!emb?.data || !emb.dims) throw new Error("SiglipTextModel returned no text_embeds tensor.");
    textDims = [...emb.dims];
    const dim = emb.dims[emb.dims.length - 1];
    const data = emb.data;
    nanCount += countNonFinite(data);
    for (let b = 0; b < batch.length; b++) textCache.set(batch[b], normalizeRow(data, b * dim, dim));
    textMs += performance.now() - t0;
    try { emb.dispose?.(); } catch { /* ignore */ }
  }
  return { textMs: Math.round(textMs), nanCount, encoded: missing.length, inputDims, textDims };
}

async function runScore({ id, prompts, images }) {
  const myEpoch = loadEpoch;
  await ensureLoaded({ emitReady: false });
  if (myEpoch !== loadEpoch) throw makeCancelError("FashionSigLIP scoring cancelled");
  if (!Array.isArray(prompts) || prompts.length === 0) throw new Error("Supply at least one text probe.");
  const canon = prompts.map((p) => canonicalize(p));
  if (canon.some((p) => !p)) throw new Error("A text probe canonicalised to an empty string.");
  const textInfo = await embedMissingPrompts(canon);
  if (myEpoch !== loadEpoch) throw makeCancelError("FashionSigLIP scoring cancelled");
  const textNorms = canon.map((p) => textCache.get(p));

  const results = [];
  const transfer = [];
  let visionDims = null;
  let pixelDims = null;
  for (const img of images || []) {
    const t0 = performance.now();
    const raw = new tjs.RawImage(new Uint8ClampedArray(img.rgbaBuffer), img.width, img.height, 4);
    const inputs = await processor(raw);
    pixelDims = inputs.pixel_values?.dims ? [...inputs.pixel_values.dims] : null;
    const out = await visionModel(inputs);
    if (myEpoch !== loadEpoch) throw makeCancelError("FashionSigLIP scoring cancelled");
    const emb = out.image_embeds;
    if (!emb?.data || !emb.dims) throw new Error("SiglipVisionModel returned no image_embeds tensor.");
    visionDims = [...emb.dims];
    const dim = emb.dims[emb.dims.length - 1];
    const rawNan = countNonFinite(emb.data);
    const norm = normalizeRow(emb.data, 0, dim);
    const cosines = textNorms.map((t) => {
      let s = 0;
      for (let k = 0; k < dim; k++) s += norm[k] * t[k];
      return s;
    });
    try { emb.dispose?.(); } catch { /* ignore */ }
    try { inputs.pixel_values?.dispose?.(); } catch { /* ignore */ }
    results.push({
      cosines,
      embedding: norm,
      visionMs: Math.round(performance.now() - t0),
      nanCount: rawNan + countNonFinite(cosines),
    });
    transfer.push(norm.buffer);
  }

  post(
    {
      type: "scored",
      id,
      results,
      textMs: textInfo.textMs,
      textEncoded: textInfo.encoded,
      textCached: canon.length - textInfo.encoded,
      inputDims: textInfo.inputDims,
      textDims: textInfo.textDims,
      visionDims,
      pixelDims,
      nanCount: textInfo.nanCount + results.reduce((s, r) => s + r.nanCount, 0),
      device: activeDevice,
      dtype: activeDtype,
    },
    transfer,
  );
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
        await ensureLoaded({ device: data.device, dtype: data.dtype, emitReady: true });
      } else if (type === "score") {
        await runScore(data);
      }
    } catch (err) {
      if (err?.cancelledByEpoch || err?.isDisposed) return;
      post({ type: "error", id, message: String(err?.message ?? err) });
    }
  });
});
