// CLIP ViT-Large/14 Web Worker — off-main-thread 432.09 MB q8 WASM zero-shot classification.
//
// Upstream: openai/clip-vit-large-patch14 (MIT)
// ONNX:     Xenova/clip-vit-large-patch14
// Arch:     CLIPModel (24-layer ViT-L/14 vision 1024-d / 14x14px patches + 12-layer text -> 768-d)
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js (3.7.5 — zero local override)
// Backend:  CPU WASM q8 (432.09 MB) default; optional q4 (400.74 MB) / q4f16 (297.84 MB).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  applyPromptTemplate,
  buildPairwiseCosineMatrix,
  CONTEXT_LENGTH,
  cosineSimilarity,
  countNonFiniteValues,
  DEVICE,
  DTYPE,
  getDtypeOption,
  PROJECTION_DIM,
  softmax,
} from "./clip-large-core.mjs";

let mod = null;
let importTransformers = () => import(TRANSFORMERS_URL);
let pipe = null;
let activeDtype = null;
let loadingPromise = null;
let loadingDtype = null;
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
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function disposePipelineInstance(instance) {
  try {
    await instance?.dispose?.();
  } catch { /* ignore */ }
  try {
    await instance?.model?.dispose?.();
  } catch { /* ignore */ }
}

async function releaseCurrentPipe() {
  const old = pipe;
  pipe = null;
  activeDtype = null;
  await disposePipelineInstance(old);
}

async function disposeLoaded() {
  loadingPromise = null;
  loadingDtype = null;
  await releaseCurrentPipe();
}

export async function ensureLoaded(
  requestedDtype = DTYPE,
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("CLIP ViT-Large/14 load cancelled by dispose");
  }
  const dtypeOpt = getDtypeOption(requestedDtype);
  const targetDtype = dtypeOpt.id;

  // Coalesce identical concurrent load requests before any await.
  if (loadingPromise && loadingDtype === targetDtype) {
    const info = await loadingPromise;
    if (emitReady && pipe && activeDtype === targetDtype && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }

  // Fast reuse when the exact requested dtype is already resident.
  if (pipe && activeDtype === targetDtype) {
    const info = {
      device: DEVICE,
      dtype: targetDtype,
      sizeMB: dtypeOpt.sizeMB,
    };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  // Assign epochs and loadingPromise synchronously BEFORE any await.
  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  loadingDtype = targetDtype;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (pipe) {
      await releaseCurrentPipe();
    }
    if (isStale()) {
      throw makeCancelError("CLIP ViT-Large/14 load cancelled by dispose or newer load");
    }

    if (!mod) {
      mod = await importTransformers();
    }
    if (isStale()) {
      throw makeCancelError("CLIP ViT-Large/14 load cancelled by dispose or newer load");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline(
      "zero-shot-image-classification",
      "Xenova/clip-vit-large-patch14",
      {
        device: "wasm",
        dtype: targetDtype,
        progress_callback: postProgress,
      },
    );

    if (isStale()) {
      await disposePipelineInstance(loaded);
      throw makeCancelError("CLIP ViT-Large/14 load cancelled by dispose or newer load");
    }

    pipe = loaded;
    activeDtype = targetDtype;
    return {
      device: DEVICE,
      dtype: targetDtype,
      sizeMB: dtypeOpt.sizeMB,
    };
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
      loadingDtype = null;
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
    dtype = null,
  },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("CLIP ViT-Large/14 classify cancelled by dispose");
  }
  const targetDtype = dtype || activeDtype || DTYPE;
  if (!pipe || activeDtype !== targetDtype) {
    await ensureLoaded(targetDtype, { emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("CLIP ViT-Large/14 classify cancelled by dispose or reload");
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
      throw makeCancelError("CLIP ViT-Large/14 classify cancelled by dispose or reload");
    }
  } else {
    throw new Error("classifyImage requires a white-flattened RGB buffer or valid image URL.");
  }

  const prompts = cleanLabels.map((l) => applyPromptTemplate(l, template));
  const t0 = performance.now();

  let logits = null;
  let scores = null;
  let cosines = null;
  let pairwiseMatrix = null;
  let embedNanCount = 0;
  let nanCount = 0;
  let imageEmbedDim = PROJECTION_DIM;
  let tokenLength = 0;

  if (pipe.processor && pipe.tokenizer && pipe.model) {
    const imageInputs = await pipe.processor(input);
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("CLIP ViT-Large/14 classify cancelled by dispose or reload");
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
      throw makeCancelError("CLIP ViT-Large/14 classify cancelled by dispose or reload");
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
      const textVecs = cleanLabels.map((_, i) =>
        txtData.slice(i * imageEmbedDim, (i + 1) * imageEmbedDim)
      );
      cosines = textVecs.map((tVec) => cosineSimilarity(imgVec, tVec));
      pairwiseMatrix = buildPairwiseCosineMatrix(textVecs, cleanLabels);
    }
  }

  if (!scores) {
    const tpl = template && template !== "{}" && template !== "raw" ? template : "{}";
    const out = await pipe(input, cleanLabels, { hypothesis_template: tpl });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("CLIP ViT-Large/14 classify cancelled by dispose or reload");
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
  const opt = getDtypeOption(activeDtype || DTYPE);
  post({
    type: "result",
    id,
    labels: cleanLabels,
    prompts,
    logits,
    scores,
    cosines,
    pairwiseMatrix,
    embedNanCount,
    nanCount,
    imageEmbedDim,
    tokenLength,
    ms,
    device: DEVICE,
    dtype: opt.id,
    sizeMB: opt.sizeMB,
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
        const reqDtype = getDtypeOption(data.dtype || DTYPE).id;
        if (loadingPromise && loadingDtype !== reqDtype) loadEpoch += 1;
        const reqDisposeEpoch = disposeEpoch;
        await enqueueOp(() => ensureLoaded(reqDtype, { emitReady: true, loadId, reqDisposeEpoch }));
      } else if (type === "classify") {
        const reqDisposeEpoch = disposeEpoch;
        await enqueueOp(() => classifyImage(data, reqDisposeEpoch));
      }
    } catch (err) {
      if (err?.cancelledByEpoch || err?.isDisposed) return;
      post({ type: "error", id, loadId, message: String(err?.message ?? err) });
    }
  });
}
