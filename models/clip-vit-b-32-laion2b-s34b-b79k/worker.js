// OpenCLIP LAION-2B ViT-B/32 Web Worker — off-main-thread 152.71 MB zero-shot image classification.
//
// Upstream: laion/CLIP-ViT-B-32-laion2B-s34B-b79K (MIT)
// ONNX:     onnx-community/CLIP-ViT-B-32-laion2B-s34B-b79K-ONNX
// Arch:     CLIPModel (12-layer ViT-B/32 7x7=49 patches + 12-layer text tower -> 512-d projection)
// Runtime:  Local pin @huggingface/transformers@4.3.0 in this worker ONLY (shared 3.7.5 WASM fails
//           ORT session creation on ConvInteger(10) '/vision_model/embeddings/patch_embedding/Conv_quant').
// Backend:  CPU WASM q8 (onnx/model_quantized.onnx, 152.71 MB).

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";
import {
  applyPromptTemplate,
  CONTEXT_LENGTH,
  cosineSimilarity,
  countNonFiniteValues,
  DEVICE,
  DTYPE,
  PROJECTION_DIM,
  Q8_SIZE_MB,
  softmax,
} from "./clip-b32-laion2b-core.mjs";

let mod = null;
let importTransformers = () => import(TRANSFORMERS_URL);
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, classify, dispose).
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

async function releasePipeInstance(instance) {
  if (!instance) return;
  try {
    await instance.dispose?.();
  } catch { /* ignore */ }
  try {
    await instance.model?.dispose?.();
  } catch { /* ignore */ }
}

async function releaseCurrentPipe() {
  const old = pipe;
  pipe = null;
  await releasePipeInstance(old);
}

async function disposeLoaded() {
  loadingPromise = null;
  await releaseCurrentPipe();
}

export async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("CLIP-ViT-B/32 LAION-2B load cancelled by dispose");
  }

  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && pipe && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }

  if (pipe) {
    const info = { device: DEVICE, dtype: DTYPE, sizeMB: Q8_SIZE_MB };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  // Assign epochs and loadingPromise synchronously BEFORE any await.
  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (isStale()) {
      throw makeCancelError("CLIP-ViT-B/32 LAION-2B load cancelled by dispose or newer load");
    }
    if (!mod) {
      mod = await importTransformers();
    }
    if (isStale()) {
      throw makeCancelError("CLIP-ViT-B/32 LAION-2B load cancelled by dispose or newer load");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline(
      "zero-shot-image-classification",
      "onnx-community/CLIP-ViT-B-32-laion2B-s34B-b79K-ONNX",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (isStale()) {
      await releasePipeInstance(loaded);
      throw makeCancelError("CLIP-ViT-B/32 LAION-2B load cancelled by dispose or newer load");
    }

    pipe = loaded;
    return { device: DEVICE, dtype: DTYPE, sizeMB: Q8_SIZE_MB };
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

export async function classifyImage(
  {
    id,
    rgb = null,
    width = 0,
    height = 0,
    image = null,
    labels = [],
    template = "a photo of {}",
  },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("CLIP-ViT-B/32 LAION-2B classify cancelled by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("CLIP-ViT-B/32 LAION-2B classify cancelled by dispose or reload");
  }

  const cleanLabels = Array.isArray(labels)
    ? labels.map((l) => String(l ?? "").trim()).filter(Boolean)
    : [];
  if (!cleanLabels.length) {
    throw new Error("Provide at least one non-empty candidate label.");
  }

  const { RawImage } = mod;
  let input;
  if (rgb && width > 0 && height > 0) {
    const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb);
    if (pixels.length !== width * height * 3) {
      throw new Error(`Invalid RGB buffer length (${pixels.length} !== ${width * height * 3}).`);
    }
    input = new RawImage(pixels, width, height, 3);
  } else if (image) {
    input = await RawImage.read(image);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("CLIP-ViT-B/32 LAION-2B classify cancelled by dispose or reload");
    }
  } else {
    throw new Error("classifyImage requires a white-flattened RGB buffer or valid image URL.");
  }

  const prompts = cleanLabels.map((l) => applyPromptTemplate(l, template));
  const t0 = performance.now();

  let logits = null;
  let scores = null;
  let cosines = null;
  let textEmbeds = null;
  let embedNanCount = 0;
  let nanCount = 0;
  let imageEmbedDim = PROJECTION_DIM;
  let tokenLength = 0;

  if (pipe.processor && pipe.tokenizer && pipe.model) {
    const imageInputs = await pipe.processor(input);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("CLIP-ViT-B/32 LAION-2B classify cancelled by dispose or reload");
    }
    const textInputs = pipe.tokenizer(prompts, {
      padding: true,
      max_length: CONTEXT_LENGTH,
      truncation: true,
    });
    const inputDims = textInputs?.input_ids?.dims;
    if (Array.isArray(inputDims) && inputDims.length >= 2) {
      tokenLength = Number(inputDims[inputDims.length - 1]) || 0;
    }

    const rawOut = await pipe.model({ ...textInputs, ...imageInputs });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("CLIP-ViT-B/32 LAION-2B classify cancelled by dispose or reload");
    }

    const rawLogits = rawOut?.logits_per_image?.data
      ? Array.from(rawOut.logits_per_image.data, Number)
      : null;
    if (rawLogits && rawLogits.length === cleanLabels.length) {
      logits = rawLogits;
      scores = softmax(rawLogits);
    }

    const imgData = rawOut?.image_embeds?.data
      ? Array.from(rawOut.image_embeds.data, Number)
      : null;
    const txtData = rawOut?.text_embeds?.data ? Array.from(rawOut.text_embeds.data, Number) : null;
    const imgDims = rawOut?.image_embeds?.dims;
    if (Array.isArray(imgDims) && imgDims.length >= 1) {
      imageEmbedDim = Number(imgDims[imgDims.length - 1]) || PROJECTION_DIM;
    }
    if (imgData && txtData && imgData.length >= imageEmbedDim) {
      embedNanCount += countNonFiniteValues(imgData);
      embedNanCount += countNonFiniteValues(txtData);
      const imgVec = imgData.slice(0, imageEmbedDim);
      cosines = cleanLabels.map((_, i) => {
        const tVec = txtData.slice(i * imageEmbedDim, (i + 1) * imageEmbedDim);
        return cosineSimilarity(imgVec, tVec);
      });
      if (txtData.length >= cleanLabels.length * imageEmbedDim) {
        textEmbeds = txtData.slice(0, cleanLabels.length * imageEmbedDim);
      }
    }
  }

  if (!scores) {
    const tpl = template && template !== "{}" && template !== "raw" ? template : "{}";
    const out = await pipe(input, cleanLabels, { hypothesis_template: tpl });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("CLIP-ViT-B/32 LAION-2B classify cancelled by dispose or reload");
    }
    const byLabel = new Map();
    for (const item of Array.isArray(out) ? out : []) {
      const s = Number(item?.score);
      if (!Number.isFinite(s)) embedNanCount += 1;
      byLabel.set(String(item?.label ?? ""), Number.isFinite(s) ? s : 0);
    }
    scores = cleanLabels.map((l) => byLabel.get(l) ?? 0);
  }

  nanCount = embedNanCount + countNonFiniteValues(logits) + countNonFiniteValues(cosines);

  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    labels: cleanLabels,
    prompts,
    logits,
    scores,
    cosines,
    textEmbeds,
    embedNanCount,
    nanCount,
    imageEmbedDim,
    tokenLength,
    ms,
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: Q8_SIZE_MB,
    width: width || input?.width || 0,
    height: height || input?.height || 0,
  });
}

export function setImporterForTest(fn) {
  importTransformers = typeof fn === "function" ? fn : () => import(TRANSFORMERS_URL);
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", async (e) => {
    const data = e.data || {};
    const { type, id = null, loadId = null } = data;
    try {
      if (type === "dispose") {
        disposeEpoch += 1;
        loadEpoch += 1;
        await enqueueOp(() => disposeLoaded());
        post({ type: "disposed", id });
      } else if (type === "load") {
        const reqDisposeEpoch = disposeEpoch;
        await enqueueOp(() => ensureLoaded({ emitReady: true, loadId, reqDisposeEpoch }));
      } else if (type === "classify") {
        const reqDisposeEpoch = disposeEpoch;
        await enqueueOp(() => classifyImage(data, reqDisposeEpoch));
      }
    } catch (err) {
      if (err?.cancelledByEpoch) return;
      post({ type: "error", id, loadId, message: String(err?.message ?? err) });
    }
  });
}

import "../../lib/cos-worker-bridge.mjs";
