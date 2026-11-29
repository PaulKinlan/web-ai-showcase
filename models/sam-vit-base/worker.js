// SAM ViT-Base Web Worker — off-main-thread 106.0 MB q8 Segment Anything point-prompted segmentation.
//
// Upstream: facebook/sam-vit-base (Apache-2.0, Meta AI)
// ONNX:     Xenova/sam-vit-base (onnx/vision_encoder_quantized.onnx 101.09 MB +
//           onnx/prompt_encoder_mask_decoder_quantized.onnx 4.90 MB + configs = 105.99 MB q8 WASM)
// Arch:     SamModel — 12-layer ViT-B/16 image encoder + sparse prompt encoder + 2-way mask decoder
//           predicting 3 ambiguity-aware masks (Sub-part / Part / Whole) + IoU scores.
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js (3.7.5, zero local version override).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  clampNormPoint,
  DEFAULT_MASK_RGB,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  Q8_SIZE_MB,
  validateImageDimensions,
} from "./sam-base-core.mjs";

let mod = null;
let model = null;
let processor = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Cached two-stage vision encoder output for the active image (reused across every click!).
let cache = null; // { imageKey, embeddings, imageInputs, originalSize, reshapedSize, embeddingDims }

// Strictly FIFO serialization of all ONNX Runtime operations (load, embed, segment, dispose).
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

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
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

function safeDisposeTensorMap(obj) {
  if (!obj || typeof obj !== "object") return;
  for (const val of Object.values(obj)) {
    try {
      val?.dispose?.();
    } catch { /* ignore */ }
  }
}

function disposeCache() {
  const old = cache;
  cache = null;
  if (!old) return;
  safeDisposeTensorMap(old.embeddings);
  safeDisposeTensorMap(old.imageInputs);
}

async function releaseCurrentModel() {
  disposeCache();
  const oldModel = model;
  model = null;
  processor = null;
  try {
    await oldModel?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  loadingPromise = null;
  await releaseCurrentModel();
}

function closeBitmaps(list) {
  for (const bm of list || []) {
    try {
      bm?.close?.();
    } catch { /* ignore */ }
  }
}

/**
 * Bake one translucent-fill + crisp 1px opaque-edge RGBA overlay ImageBitmap off the main thread
 * via OffscreenCanvas so interactive redraws & candidate mask switches cost one drawImage() call.
 */
function buildOverlayBitmap(plane, width, height, rgb = DEFAULT_MASK_RGB, fillAlpha = 0.46) {
  const img = new ImageData(width, height);
  const d = img.data;
  const r = Number(rgb?.[0] ?? DEFAULT_MASK_RGB[0]);
  const g = Number(rgb?.[1] ?? DEFAULT_MASK_RGB[1]);
  const b = Number(rgb?.[2] ?? DEFAULT_MASK_RGB[2]);
  const fa = Math.round(fillAlpha * 255);
  const total = width * height;

  for (let i = 0; i < total; i++) {
    if (plane[i]) {
      const j = i * 4;
      d[j] = r;
      d[j + 1] = g;
      d[j + 2] = b;
      d[j + 3] = fa;
    }
  }
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const i = rowOff + x;
      if (!plane[i]) continue;
      const boundary = x === 0 ||
        y === 0 ||
        x === width - 1 ||
        y === height - 1 ||
        !plane[i - 1] ||
        !plane[i + 1] ||
        !plane[i - width] ||
        !plane[i + width];
      if (boundary) {
        const j = i * 4;
        d[j] = r;
        d[j + 1] = g;
        d[j + 2] = b;
        d[j + 3] = 255;
      }
    }
  }

  const oc = new OffscreenCanvas(width, height);
  const ctx = oc.getContext("2d");
  ctx.putImageData(img, 0, 0);
  return oc.transferToImageBitmap();
}

async function ensureLoaded({ emitReady = true, loadId = null, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("SAM ViT-Base load cancelled by dispose");
  }
  const info = { device: DEVICE, dtype: DTYPE, sizeMB: Q8_SIZE_MB };

  if (loadingPromise) {
    const resInfo = await loadingPromise;
    if (emitReady && model && processor && reqDispose === disposeEpoch) {
      post({ type: "ready", ...resInfo, loadId });
    }
    return resInfo;
  }

  if (model && processor) {
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) throw makeCancelError("SAM ViT-Base load cancelled by dispose or newer load");

    const { SamModel, AutoProcessor, env } = mod;
    env.allowLocalModels = false;

    const loadedModel = await SamModel.from_pretrained("Xenova/sam-vit-base", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });
    if (isStale()) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("SAM ViT-Base load cancelled by dispose or newer load");
    }

    const loadedProcessor = await AutoProcessor.from_pretrained("Xenova/sam-vit-base", {
      progress_callback: postProgress,
    });
    if (isStale()) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("SAM ViT-Base load cancelled by dispose or newer load");
    }

    model = loadedModel;
    processor = loadedProcessor;
    return info;
  })();

  loadingPromise = task;
  try {
    const result = await task;
    if (emitReady && !isStale()) post({ type: "ready", ...result, loadId });
    return result;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

/** Stage 1: Compute and cache ViT-B/16 image embeddings once per image. */
async function embedImage(
  { id, imageKey = "", rgba = null, width = 0, height = 0 },
  reqDispose = disposeEpoch,
) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("SAM ViT-Base embed cancelled by dispose");
  }
  if (!model || !processor) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !processor) {
    throw makeCancelError("SAM ViT-Base embed cancelled by dispose or reload");
  }

  if (imageKey && cache && cache.imageKey === imageKey) {
    post({
      type: "embedded",
      id,
      imageKey,
      originalSize: cache.originalSize,
      reshapedSize: cache.reshapedSize,
      embeddingDims: cache.embeddingDims,
      ms: 0,
      cached: true,
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: Q8_SIZE_MB,
    });
    return;
  }

  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  if (!rgba || rgba.length !== check.width * check.height * 4) {
    throw new Error(
      `Invalid RGBA buffer length (${rgba?.length ?? 0} !== ${check.width * check.height * 4}).`,
    );
  }

  const t0 = performance.now();
  const rgb = flattenRgbaToWhiteRgb(rgba, check.width, check.height);
  const rawImg = new mod.RawImage(rgb, check.width, check.height, 3);
  const imageInputs = await processor(rawImg);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    safeDisposeTensorMap(imageInputs);
    throw makeCancelError("SAM ViT-Base embed cancelled by dispose or reload");
  }

  const embeddings = await model.get_image_embeddings(imageInputs);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    safeDisposeTensorMap(embeddings);
    safeDisposeTensorMap(imageInputs);
    throw makeCancelError("SAM ViT-Base embed cancelled by dispose or reload");
  }

  const embedMs = performance.now() - t0;
  const originalSize = Array.from(imageInputs.original_sizes?.[0] || [check.height, check.width]);
  const reshapedSize = Array.from(imageInputs.reshaped_input_sizes?.[0] || originalSize);
  const embTensor = embeddings.image_embeddings || Object.values(embeddings)[0] || null;
  const embeddingDims = Array.isArray(embTensor?.dims) ? [...embTensor.dims] : [1, 256, 64, 64];

  disposeCache();
  cache = {
    imageKey: imageKey || `img-${id}`,
    embeddings,
    imageInputs,
    originalSize,
    reshapedSize,
    embeddingDims,
  };

  post({
    type: "embedded",
    id,
    imageKey: cache.imageKey,
    originalSize,
    reshapedSize,
    embeddingDims,
    ms: Math.round(embedMs),
    cached: false,
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: Q8_SIZE_MB,
  });
}

/** Stage 2: Decode all 3 ambiguity masks from cached image embeddings + positive/negative points. */
async function segmentPrompt(
  { id, points = [], overlayRgb = DEFAULT_MASK_RGB },
  reqDispose = disposeEpoch,
) {
  const myDisposeEpoch = reqDispose;
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("SAM ViT-Base segment cancelled by dispose or reload");
  }
  if (!model || !processor) {
    throw new Error("SAM ViT-Base model is not loaded yet.");
  }
  if (!cache) {
    throw new Error("Image embeddings are not cached yet — encode an image before segmenting.");
  }
  const cleanPoints = (Array.isArray(points) ? points : []).map(clampNormPoint);
  if (!cleanPoints.length) {
    throw new Error("At least one foreground or background prompt point is required.");
  }

  const t0 = performance.now();
  const [rH, rW] = cache.reshapedSize;
  const flatPoints = [];
  const flatLabels = [];
  for (const p of cleanPoints) {
    flatPoints.push(p.x * rW, p.y * rH);
    flatLabels.push(BigInt(p.label));
  }

  const input_points = new mod.Tensor("float32", flatPoints, [1, 1, cleanPoints.length, 2]);
  const input_labels = new mod.Tensor("int64", flatLabels, [1, 1, cleanPoints.length]);

  let outputs = null;
  let masks = null;
  const overlays = [];

  try {
    outputs = await model({
      ...cache.embeddings,
      input_points,
      input_labels,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("SAM ViT-Base segment cancelled by dispose or reload");
    }

    masks = await processor.post_process_masks(
      outputs.pred_masks,
      cache.imageInputs.original_sizes,
      cache.imageInputs.reshaped_input_sizes,
    );
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("SAM ViT-Base segment cancelled by dispose or reload");
    }

    const maskTensor = masks[0]; // dims [1, numMasks, H, W], bool/uint8
    const [, numMasks, H, W] = maskTensor.dims;
    const rawScores = Array.from(outputs.iou_scores.data || []);
    let nanCount = 0;
    const scores = [];
    for (let m = 0; m < numMasks; m++) {
      const s = Number(rawScores[m]);
      if (!Number.isFinite(s)) {
        nanCount += 1;
        scores.push(0);
      } else {
        scores.push(s);
      }
    }

    const src = maskTensor.data;
    const planeLen = H * W;
    const planes = [];
    const areas = [];
    for (let m = 0; m < numMasks; m++) {
      const plane = new Uint8Array(planeLen);
      const off = m * planeLen;
      let area = 0;
      for (let i = 0; i < planeLen; i++) {
        if (src[off + i]) {
          plane[i] = 1;
          area += 1;
        }
      }
      planes.push(plane);
      areas.push(area);
    }

    let bestIndex = 0;
    for (let m = 1; m < numMasks; m++) {
      if (scores[m] > scores[bestIndex]) bestIndex = m;
    }

    const decodeMs = performance.now() - t0;

    // Bake all 3 translucent-fill + crisp-edge overlays off the main thread.
    for (let m = 0; m < numMasks; m++) {
      overlays.push(buildOverlayBitmap(planes[m], W, H, overlayRgb));
    }

    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      closeBitmaps(overlays);
      throw makeCancelError("SAM ViT-Base segment cancelled by dispose or reload");
    }

    post(
      {
        type: "result",
        id,
        width: W,
        height: H,
        masks: planes,
        overlays,
        areas,
        scores,
        bestIndex,
        numMasks,
        nanCount,
        points: cleanPoints,
        ms: Math.round(decodeMs),
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: Q8_SIZE_MB,
      },
      [...planes.map((p) => p.buffer), ...overlays],
    );
  } catch (err) {
    closeBitmaps(overlays);
    throw err;
  } finally {
    try {
      input_points?.dispose?.();
    } catch { /* ignore */ }
    try {
      input_labels?.dispose?.();
    } catch { /* ignore */ }
    safeDisposeTensorMap(outputs);
    if (Array.isArray(masks)) {
      for (const t of masks) {
        try {
          t?.dispose?.();
        } catch { /* ignore */ }
      }
    }
  }
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({ emitReady: true, loadId: data.loadId ?? null, reqDispose })
      );
    } else if (type === "embed") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => embedImage(data, reqDispose));
    } else if (type === "segment") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => segmentPrompt(data, reqDispose));
    } else if (type === "dispose") {
      // Single synchronous disposeEpoch increment inside type === "dispose" only.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: data.id ?? null,
      loadId: data.loadId ?? null,
      message: String(err?.message || err),
    });
  }
});
