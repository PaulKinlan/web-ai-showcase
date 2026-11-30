// MobileCLIP-S0 Web Worker for /showcases/photo-vault/ — ALL inference off the main thread.
// Model: Xenova/mobileclip_s0 (vision fp16 + text q8, ~66 MB total) via shared Transformers.js 3.7.5.
// Uses relative ../../lib/webai.js so it resolves identically on /showcases/photo-vault/ and vault.webai.show.

import { TRANSFORMERS_URL } from "../../lib/webai.js";

const VISION_DTYPE = "fp16";
const TEXT_DTYPE = "q8";
const CONTEXT_LENGTH = 77;
const SIZE_MB = 66;

let mod = null;
let tokenizer = null;
let processor = null;
let visionModel = null;
let textModel = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, embed, dispose).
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

function post(msg, transfer = undefined) {
  if (transfer && transfer.length) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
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
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

function l2NormalizeFloat32(arr) {
  const out = new Float32Array(arr.length);
  let sumSq = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = Number(arr[i]) || 0;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq) || 1;
  for (let i = 0; i < arr.length; i++) {
    out[i] = (Number(arr[i]) || 0) / norm;
  }
  return out;
}

async function releaseLoadedModels() {
  const prevVision = visionModel;
  const prevText = textModel;
  visionModel = null;
  textModel = null;
  tokenizer = null;
  processor = null;
  try {
    await prevVision?.dispose?.();
  } catch { /* ignore */ }
  try {
    await prevText?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  disposeEpoch += 1;
  loadEpoch += 1;
  loadingPromise = null;
  await releaseLoadedModels();
}

async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("MobileCLIP-S0 load cancelled by dispose");
  }

  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && visionModel && textModel && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }

  if (visionModel && textModel && processor && tokenizer) {
    const info = {
      device: "wasm",
      visionDtype: VISION_DTYPE,
      textDtype: TEXT_DTYPE,
      sizeMB: SIZE_MB,
    };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (isStale()) throw makeCancelError("MobileCLIP-S0 load cancelled by dispose");

    const {
      AutoProcessor,
      AutoTokenizer,
      CLIPTextModelWithProjection,
      CLIPVisionModelWithProjection,
      env,
    } = mod;
    env.allowLocalModels = false;

    const loadedTokenizer = await AutoTokenizer.from_pretrained("Xenova/mobileclip_s0", {
      progress_callback: postProgress,
    });
    if (isStale()) throw makeCancelError("MobileCLIP-S0 load cancelled by dispose");

    const loadedProcessor = await AutoProcessor.from_pretrained("Xenova/mobileclip_s0", {
      progress_callback: postProgress,
    });
    if (isStale()) throw makeCancelError("MobileCLIP-S0 load cancelled by dispose");

    const loadedVision = await CLIPVisionModelWithProjection.from_pretrained(
      "Xenova/mobileclip_s0",
      {
        dtype: VISION_DTYPE,
        device: "wasm",
        progress_callback: postProgress,
      },
    );
    if (isStale()) {
      try {
        await loadedVision?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("MobileCLIP-S0 load cancelled by dispose");
    }

    const loadedText = await CLIPTextModelWithProjection.from_pretrained("Xenova/mobileclip_s0", {
      dtype: TEXT_DTYPE,
      device: "wasm",
      progress_callback: postProgress,
    });
    if (isStale()) {
      try {
        await loadedVision?.dispose?.();
      } catch { /* ignore */ }
      try {
        await loadedText?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("MobileCLIP-S0 load cancelled by dispose");
    }

    tokenizer = loadedTokenizer;
    processor = loadedProcessor;
    visionModel = loadedVision;
    textModel = loadedText;
    return { device: "wasm", visionDtype: VISION_DTYPE, textDtype: TEXT_DTYPE, sizeMB: SIZE_MB };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function embedImage(
  { id, rgb = null, width = 0, height = 0, image = null },
  reqDisposeEpoch,
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("MobileCLIP-S0 image embed cancelled by dispose");
  }
  if (!visionModel || !processor) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("MobileCLIP-S0 image embed cancelled by dispose");
  }

  const { RawImage } = mod;
  let rawImg;
  if (rgb && width > 0 && height > 0) {
    const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb);
    if (pixels.length !== width * height * 3) {
      throw new Error(`Invalid RGB buffer length (${pixels.length} !== ${width * height * 3}).`);
    }
    rawImg = new RawImage(pixels, width, height, 3);
  } else if (image) {
    rawImg = await RawImage.read(image);
  } else {
    throw new Error("embed-image requires a white-flattened RGB buffer or valid image URL.");
  }

  const imageInputs = await processor(rawImg);
  const t0 = performance.now();
  const { image_embeds } = await visionModel(imageInputs);
  const visionMs = Math.round(performance.now() - t0);

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("MobileCLIP-S0 image embed cancelled by dispose");
  }

  const dim = image_embeds.dims[image_embeds.dims.length - 1];
  const embedding = l2NormalizeFloat32(image_embeds.data);
  post(
    {
      type: "image-embed",
      id,
      embedding,
      dim,
      visionMs,
      device: "wasm",
    },
    [embedding.buffer],
  );
}

async function embedText({ id, queries = [] }, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("MobileCLIP-S0 text embed cancelled by dispose");
  }
  const cleanQueries = (Array.isArray(queries) ? queries : [queries])
    .map((q) => String(q ?? "").trim())
    .filter(Boolean);
  if (!cleanQueries.length) {
    throw new Error("embed-text requires at least one non-empty query string.");
  }

  if (!textModel || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("MobileCLIP-S0 text embed cancelled by dispose");
  }

  const textInputs = tokenizer(cleanQueries, {
    padding: "max_length",
    max_length: CONTEXT_LENGTH,
    truncation: true,
  });
  const t0 = performance.now();
  const { text_embeds } = await textModel(textInputs);
  const textMs = Math.round(performance.now() - t0);

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("MobileCLIP-S0 text embed cancelled by dispose");
  }

  const dim = text_embeds.dims[text_embeds.dims.length - 1];
  const raw = text_embeds.data;
  const embeddings = new Float32Array(cleanQueries.length * dim);
  for (let i = 0; i < cleanQueries.length; i++) {
    const slice = l2NormalizeFloat32(raw.subarray(i * dim, (i + 1) * dim));
    embeddings.set(slice, i * dim);
  }

  post(
    {
      type: "text-embed",
      id,
      queries: cleanQueries,
      embeddings,
      dim,
      textMs,
      device: "wasm",
    },
    [embeddings.buffer],
  );
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({ emitReady: true, loadId: data.loadId ?? null, reqDisposeEpoch })
      );
    } else if (type === "embed-image") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => embedImage(data, reqDisposeEpoch));
    } else if (type === "embed-text") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => embedText(data, reqDisposeEpoch));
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
      loadId: data.loadId ?? null,
      message: String(err?.message ?? err),
    });
  }
});
