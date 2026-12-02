// Meta EdgeTAM Web Worker — off-main-thread promptable object segmentation
// (mobile RepViT vision encoder + 2D Spatial Perceiver + lightweight prompt/mask decoder).
//
// Upstream: facebook/EdgeTAM (Apache-2.0, HF port yonigozlan/EdgeTAM-hf)
// ONNX:     onnx-community/EdgeTAM-ONNX
// Arch:     EdgeTamModel + AutoProcessor (1024x1024 input, 3 ambiguity masks + IoU scores)
// Runtime:  @huggingface/transformers@4.3.0 local worker pin (EdgeTamModel absent in 3.7.5)
// Backend:  Auto WebGPU fp16 (20.59 MB) when GPU available; CPU WASM fp16 encoder + fp32 decoder
//           (31.08 MB) fallback. NEVER uses q8/int8 (proven degenerate: IoU 0.0057 / 0% mask).

import {
  DEFAULT_MASK_RGB,
  normalizeBoxPrompt,
  normalizePointPrompts,
  selectBackendConfig,
} from "./edgetam-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let mod = null;
let processor = null;
let model = null;
let activeConfig = null;
let activeRequestedBackend = null;
let lastGpu = null;
let loadingPromise = null;
let loadingBackend = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Per-image vision-encoder cache so every subsequent click/box prompt decodes in ~145 ms.
let cache = null; // { imageKey, embeddings, imageInputs, originalSize, reshapedSize, embeddingLevels }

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

async function probeGPU() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { hasWebGPU: false, detail: "navigator.gpu unavailable" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { hasWebGPU: false, detail: "No WebGPU adapter returned" };
    }
    return { hasWebGPU: true, detail: "WebGPU adapter available" };
  } catch (err) {
    return { hasWebGPU: false, detail: String(err?.message || err) };
  }
}

function clearEmbeddingCache() {
  const prev = cache;
  cache = null;
  if (!prev) return;
  try {
    for (const val of Object.values(prev.embeddings || {})) {
      val?.dispose?.();
    }
  } catch { /* ignore */ }
}

async function releaseCurrentModelOnly() {
  clearEmbeddingCache();
  const prevModel = model;
  model = null;
  processor = null;
  activeConfig = null;
  activeRequestedBackend = null;
  try {
    await prevModel?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  disposeEpoch += 1;
  loadEpoch += 1;
  loadingPromise = null;
  loadingBackend = null;
  await releaseCurrentModelOnly();
}

/**
 * Bake a translucent colored fill + 1px crisp opaque contour into an OffscreenCanvas
 * ImageBitmap off the main thread so candidate switching stays instant.
 */
function buildOverlayBitmap(plane, w, h, rgb = DEFAULT_MASK_RGB, fillAlpha = 0.48) {
  if (typeof OffscreenCanvas === "undefined" || typeof ImageData === "undefined") {
    return null;
  }
  const img = new ImageData(w, h);
  const d = img.data;
  const r = rgb?.[0] ?? DEFAULT_MASK_RGB[0];
  const g = rgb?.[1] ?? DEFAULT_MASK_RGB[1];
  const b = rgb?.[2] ?? DEFAULT_MASK_RGB[2];
  const fa = Math.round(Math.max(0.05, Math.min(1, fillAlpha)) * 255);

  for (let i = 0; i < w * h; i++) {
    if (plane[i]) {
      const j = i * 4;
      d[j] = r;
      d[j + 1] = g;
      d[j + 2] = b;
      d[j + 3] = fa;
    }
  }

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const i = rowOff + x;
      if (!plane[i]) continue;
      const isBorder =
        x === 0 ||
        y === 0 ||
        x === w - 1 ||
        y === h - 1 ||
        !plane[i - 1] ||
        !plane[i + 1] ||
        !plane[i - w] ||
        !plane[i + w];
      if (isBorder) {
        const j = i * 4;
        d[j] = r;
        d[j + 1] = g;
        d[j + 2] = b;
        d[j + 3] = 255;
      }
    }
  }

  const oc = new OffscreenCanvas(w, h);
  oc.getContext("2d").putImageData(img, 0, 0);
  return oc.transferToImageBitmap();
}

async function ensureLoaded(preferredBackend = "auto", { emitReady = true, loadId = null } = {}) {
  const reqBackend = String(preferredBackend || "auto").toLowerCase();

  // Synchronous coalescing before any await (including probeGPU).
  if (loadingPromise && loadingBackend === reqBackend) {
    const res = await loadingPromise;
    if (emitReady && model && processor && activeConfig) {
      post({ type: "ready", ...activeConfig, gpu: res.gpu, loadId });
    }
    return activeConfig;
  }

  // Fast synchronous reuse when the requested backend is already resident.
  if (
    model &&
    processor &&
    activeConfig &&
    (reqBackend === activeRequestedBackend ||
      (reqBackend === "wasm" && activeConfig.device === "wasm") ||
      (reqBackend === "webgpu" && activeConfig.device === "webgpu"))
  ) {
    if (emitReady) post({ type: "ready", ...activeConfig, gpu: lastGpu, loadId });
    return activeConfig;
  }

  // Assign epochs, loadingBackend, and loadingPromise synchronously BEFORE any await.
  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = disposeEpoch;
  loadingBackend = reqBackend;

  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    const gpu = await probeGPU();
    if (isStale()) {
      throw makeCancelError("EdgeTAM load cancelled by dispose or newer load");
    }

    const target = selectBackendConfig({
      preferredBackend: reqBackend,
      hasWebGPU: gpu.hasWebGPU,
    });
    if (target.unsupported) {
      throw new Error(
        `WebGPU fp16 requested, but ${gpu.detail}. Switch backend to Auto or CPU WASM (fp16+fp32).`,
      );
    }

    // Reuse resident model cleanly when Auto resolves to the already-loaded device.
    if (model && processor && activeConfig && activeConfig.device === target.device) {
      activeRequestedBackend = reqBackend;
      lastGpu = gpu;
      return { config: activeConfig, gpu };
    }

    if (model || processor) {
      await releaseCurrentModelOnly();
    }
    if (isStale()) {
      throw makeCancelError("EdgeTAM load cancelled by dispose or newer load");
    }

    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (isStale()) {
      throw makeCancelError("EdgeTAM load cancelled by dispose or newer load");
    }

    const { EdgeTamModel, AutoModel, Sam2Processor, AutoProcessor, env } = mod;
    const ModelClass = EdgeTamModel || AutoModel;
    const ProcessorClass = AutoProcessor || Sam2Processor;
    if (!ModelClass) {
      throw new Error(
        "This Transformers.js build does not expose EdgeTamModel. Version 4.3.0 is required.",
      );
    }
    env.allowLocalModels = false;

    const loadedProcessor = await ProcessorClass.from_pretrained("onnx-community/EdgeTAM-ONNX", {
      progress_callback: postProgress,
    });
    if (isStale()) {
      throw makeCancelError("EdgeTAM load cancelled by dispose or newer load");
    }

    let chosen = target;
    let loadedModel;
    try {
      loadedModel = await ModelClass.from_pretrained("onnx-community/EdgeTAM-ONNX", {
        device: chosen.device,
        dtype: chosen.dtype,
        progress_callback: postProgress,
      });
    } catch (err) {
      if (isStale()) {
        throw makeCancelError("EdgeTAM load cancelled by dispose or newer load");
      }
      if (chosen.device === "webgpu" && reqBackend === "auto") {
        post({
          type: "progress",
          p: {
            status: "initiate",
            file: "WebGPU fp16 init failed — switching to CPU WASM fp16+fp32…",
          },
        });
        chosen = {
          ...selectBackendConfig({ preferredBackend: "wasm" }),
          reason: `webgpu-load-failed: ${String(err?.message || err).slice(0, 120)}`,
        };
        loadedModel = await ModelClass.from_pretrained("onnx-community/EdgeTAM-ONNX", {
          device: chosen.device,
          dtype: chosen.dtype,
          progress_callback: postProgress,
        });
      } else {
        throw err;
      }
    }

    if (isStale()) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("EdgeTAM load cancelled by dispose or newer load");
    }

    processor = loadedProcessor;
    model = loadedModel;
    activeConfig = chosen;
    activeRequestedBackend = reqBackend;
    lastGpu = gpu;
    return { config: chosen, gpu };
  })();

  loadingPromise = task;
  try {
    const res = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...res.config, gpu: res.gpu, loadId });
    }
    return res.config;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
      loadingBackend = null;
    }
  }
}

async function embedImage({
  id,
  imageKey = null,
  rgb = null,
  width = 0,
  height = 0,
  imageUrl = null,
}) {
  const myDisposeEpoch = disposeEpoch;
  if (!model || !processor || !activeConfig) {
    await ensureLoaded("auto", { emitReady: false });
  }
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("EdgeTAM embed cancelled by dispose");
  }

  // Instant reuse when the exact same imageKey is already embedded on this session.
  if (imageKey && cache && cache.imageKey === imageKey) {
    post({
      type: "embedded",
      id,
      imageKey,
      cached: true,
      originalSize: cache.originalSize,
      reshapedSize: cache.reshapedSize,
      embeddingLevels: cache.embeddingLevels,
      ms: 0,
      device: activeConfig.device,
      dtype: activeConfig.dtype,
      dtypeLabel: activeConfig.dtypeLabel,
      sizeMB: activeConfig.sizeMB,
    });
    return;
  }

  const { RawImage } = mod;
  const t0 = performance.now();

  let image;
  if (rgb && width > 0 && height > 0) {
    const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb);
    if (pixels.length !== width * height * 3) {
      throw new Error(`Invalid RGB buffer length (${pixels.length} !== ${width * height * 3}).`);
    }
    image = new RawImage(pixels, width, height, 3);
  } else if (imageUrl) {
    image = await RawImage.read(imageUrl);
  } else {
    throw new Error("embedImage requires a white-flattened RGB buffer or valid imageUrl.");
  }

  const imageInputs = await processor(image);
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("EdgeTAM embed cancelled by dispose");
  }

  const embeddings = await model.get_image_embeddings(imageInputs);
  if (myDisposeEpoch !== disposeEpoch) {
    try {
      for (const val of Object.values(embeddings || {})) val?.dispose?.();
    } catch { /* ignore */ }
    throw makeCancelError("EdgeTAM embed cancelled by dispose");
  }

  clearEmbeddingCache();
  const originalSize = Array.from(imageInputs.original_sizes?.[0] || [image.height, image.width]);
  const reshapedSize = Array.from(imageInputs.reshaped_input_sizes?.[0] || [1024, 1024]);
  const embKeys = Object.keys(embeddings || {}).filter((k) => k.startsWith("image_embeddings"));
  cache = {
    imageKey: imageKey || `img-${id}`,
    embeddings,
    imageInputs,
    originalSize,
    reshapedSize,
    embeddingLevels: embKeys.length,
  };

  post({
    type: "embedded",
    id,
    imageKey: cache.imageKey,
    cached: false,
    originalSize,
    reshapedSize,
    embeddingLevels: cache.embeddingLevels,
    ms: Math.round(performance.now() - t0),
    device: activeConfig.device,
    dtype: activeConfig.dtype,
    dtypeLabel: activeConfig.dtypeLabel,
    sizeMB: activeConfig.sizeMB,
  });
}

async function segmentPrompts({
  id,
  points = [],
  box = null,
  colorRgb = DEFAULT_MASK_RGB,
  includeOverlays = true,
}) {
  const myDisposeEpoch = disposeEpoch;
  if (!model || !processor || !activeConfig) {
    throw new Error("EdgeTAM is not initialised yet.");
  }
  if (!cache) {
    throw new Error("Call embed() on an image before running segment().");
  }

  const cleanPoints = normalizePointPrompts(points);
  const cleanBox = normalizeBoxPrompt(box, { minSpan: 0.005 });
  if (!cleanPoints.length && !cleanBox) {
    throw new Error("Provide at least one foreground/background point or bounding box prompt.");
  }

  const { Tensor } = mod;
  const t0 = performance.now();
  const [rH, rW] = cache.reshapedSize;

  const args = { ...cache.embeddings };
  if (cleanPoints.length) {
    const flatPoints = [];
    const flatLabels = [];
    for (const p of cleanPoints) {
      flatPoints.push(p.x * rW, p.y * rH);
      flatLabels.push(BigInt(p.label));
    }
    args.input_points = new Tensor("float32", flatPoints, [1, 1, cleanPoints.length, 2]);
    args.input_labels = new Tensor("int64", flatLabels, [1, 1, cleanPoints.length]);
  }
  if (cleanBox) {
    args.input_boxes = new Tensor(
      "float32",
      [cleanBox[0] * rW, cleanBox[1] * rH, cleanBox[2] * rW, cleanBox[3] * rH],
      [1, 1, 4],
    );
  }

  const outputs = await model(args);
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("EdgeTAM segment cancelled by dispose");
  }

  const masks = await processor.post_process_masks(
    outputs.pred_masks,
    cache.imageInputs.original_sizes,
    cache.imageInputs.reshaped_input_sizes,
  );
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("EdgeTAM segment cancelled by dispose");
  }

  const maskTensor = masks[0]; // dims [1, numMasks, H, W], bool/uint8
  const [, numMasks, H, W] = maskTensor.dims;
  const scores = Array.from(outputs.iou_scores?.data || [], (v) => Number(v));
  const objScore = outputs.object_score_logits?.data
    ? Number(outputs.object_score_logits.data[0])
    : null;

  const src = maskTensor.data;
  const planes = [];
  const areas = [];
  const stride = H * W;
  for (let m = 0; m < numMasks; m++) {
    const plane = new Uint8Array(stride);
    const off = m * stride;
    let area = 0;
    for (let i = 0; i < stride; i++) {
      if (src[off + i]) {
        plane[i] = 1;
        area += 1;
      }
    }
    planes.push(plane);
    areas.push(area);
  }

  let bestIndex = 0;
  for (let i = 1; i < numMasks; i++) {
    if ((scores[i] ?? -Infinity) > (scores[bestIndex] ?? -Infinity)) {
      bestIndex = i;
    }
  }

  const overlays = includeOverlays
    ? planes.map((p) => buildOverlayBitmap(p, W, H, colorRgb))
    : [];
  const transfers = [
    ...planes.map((p) => p.buffer),
    ...overlays.filter(Boolean),
  ];

  post(
    {
      type: "result",
      id,
      imageKey: cache.imageKey,
      width: W,
      height: H,
      masks: planes,
      overlays,
      areas,
      scores,
      objScore,
      bestIndex,
      numMasks,
      points: cleanPoints,
      box: cleanBox,
      ms: Math.round(performance.now() - t0),
      device: activeConfig.device,
      dtype: activeConfig.dtype,
      dtypeLabel: activeConfig.dtypeLabel,
      sizeMB: activeConfig.sizeMB,
    },
    transfers,
  );
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "probe") {
      const gpu = await probeGPU();
      const recommended = selectBackendConfig({
        preferredBackend: "auto",
        hasWebGPU: gpu.hasWebGPU,
      });
      post({ type: "probe-result", gpu, recommended });
    } else if (type === "load") {
      const reqBackend = String(data.backend || "auto").toLowerCase();
      // Synchronously invalidate any in-flight load targeting a DIFFERENT backend before enqueuing.
      if (loadingPromise && loadingBackend !== reqBackend) {
        loadEpoch += 1;
      }
      await enqueueOp(() =>
        ensureLoaded(reqBackend, { emitReady: true, loadId: data.loadId ?? null }),
      );
    } else if (type === "embed") {
      await enqueueOp(() => embedImage(data));
    } else if (type === "segment") {
      await enqueueOp(() => segmentPrompts(data));
    } else if (type === "dispose") {
      // Immediately invalidate any in-flight load or inference before enqueuing genuine disposal.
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

import "../../lib/cos-worker-bridge.mjs";
