// SAM 3 Tracker Web Worker — off-main-thread promptable image segmentation & multi-frame
// embedding cache (onnx-community/sam3-tracker-ONNX, upstream facebook/sam3).
//
// Runtime: Local Transformers.js 4.3.2 override — Sam3TrackerModel (model_type: sam3_tracker)
//          is absent from the shared 3.7.5 pin in ../../lib/webai.js and from 4.3.0.
// Graphs:  vision_encoder (3-level FPN image_embeddings.0/1/2) + prompt_encoder_mask_decoder
//          (pred_masks [1,1,3,288,288], iou_scores [1,1,3], object_score_logits [1,1]).
//          This ONNX export omits the PyTorch-only temporal memory bank; multi-frame tracking
//          combines SAM 3's per-frame vision encoder + mask decoder with optical motion prompt
//          propagation and LRU-cached 3-level FPN embeddings for <40 ms interactive re-prompting.
// Backends:
//   - Metal WebGPU q4f16 (302.3 MB) when navigator.gpu adapter supports shader-f16
//   - WebGPU q4          (378.8 MB) when adapter lacks shader-f16
//   - CPU WASM q4        (378.8 MB) universal fallback or explicit CPU mode

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MAX_CACHED_FRAMES = 12;

let mod = null;
let loadedSam3 = null;
let loadedProcessor = null;
let activeDevice = "webgpu";
let activeDtype = "q4f16";
let activePreferredDevice = "auto";
let activeSizeMB = 302.3;
let activeHasWebGPU = false;
let activeShaderF16 = false;
let activeSessions = {};
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// LRU cache of encoded frames: frameKey -> { embeddings, embeddingShapes, original_sizes, reshaped_input_sizes, width, height }
const frameCache = new Map();

// Strictly FIFO serialization of all ONNX Runtime operations (load, encode, segment, dispose).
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
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function detectDeviceAndDtype(preferredDevice = "auto") {
  if (preferredDevice === "wasm") {
    return {
      device: "wasm",
      dtype: "q4",
      sizeMB: 378.8,
      hasWebGPU: false,
      shaderF16: false,
    };
  }
  try {
    if (typeof navigator !== "undefined" && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        const shaderF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
        return {
          device: "webgpu",
          dtype: shaderF16 ? "q4f16" : "q4",
          sizeMB: shaderF16 ? 302.3 : 378.8,
          hasWebGPU: true,
          shaderF16,
        };
      }
    }
  } catch {
    // Fall through cleanly.
  }
  if (preferredDevice === "webgpu") {
    throw new Error(
      "WebGPU was explicitly requested, but no usable GPU adapter is available in this browser. Switch backend to Auto or CPU WASM (q4, 378.8 MB).",
    );
  }
  return {
    device: "wasm",
    dtype: "q4",
    sizeMB: 378.8,
    hasWebGPU: false,
    shaderF16: false,
  };
}

function describeLoadError(err, dev) {
  const raw = String(err?.message ?? err);
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Ran out of memory while loading SAM 3 Tracker (${dev.toUpperCase()}). Close other heavy tabs and retry. (Original: ${raw})`,
    );
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter/i.test(raw)) {
    return new Error(
      `No usable ${dev.toUpperCase()} adapter available in this browser. (Original: ${raw})`,
    );
  }
  return err instanceof Error ? err : new Error(raw);
}

function disposeFrameCache() {
  for (const entry of frameCache.values()) {
    for (const tensor of Object.values(entry.embeddings || {})) {
      try {
        tensor?.dispose?.();
      } catch { /* ignore */ }
    }
  }
  frameCache.clear();
}

async function releaseCurrentModel() {
  disposeFrameCache();
  const oldSam3 = loadedSam3;
  loadedSam3 = null;
  loadedProcessor = null;
  activeSessions = {};
  try {
    await oldSam3?.dispose?.();
  } catch { /* ignore */ }
}

function buildReadyInfo(loadMs = 0) {
  return {
    device: activeDevice,
    dtype: activeDtype,
    dtypeLabel: `${activeDtype} (${activeDevice.toUpperCase()})`,
    preferredDevice: activePreferredDevice,
    sizeMB: activeSizeMB,
    hasWebGPU: activeHasWebGPU,
    shaderF16: activeShaderF16,
    sessions: activeSessions,
    loadMs,
  };
}

async function ensureLoaded(
  { preferredDevice = "auto", emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("SAM 3 Tracker load cancelled by dispose");
  }

  const requested = preferredDevice === "webgpu" || preferredDevice === "wasm" ? preferredDevice : "auto";

  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && loadedSam3 && loadedProcessor && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }

  if (loadedSam3 && loadedProcessor && activePreferredDevice === requested) {
    const info = buildReadyInfo(0);
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  if (loadedSam3) {
    await releaseCurrentModel();
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    const { device, dtype, sizeMB, hasWebGPU, shaderF16 } = await detectDeviceAndDtype(requested);
    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (isStale()) {
      throw makeCancelError("SAM 3 Tracker load cancelled by dispose or reload");
    }

    const { Sam3TrackerModel, AutoProcessor, env } = mod;
    if (!Sam3TrackerModel) {
      throw new Error("Transformers.js 4.3.2 build did not expose Sam3TrackerModel.");
    }
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logLevel = "error";
    }

    let nextSam3;
    let nextProcessor;
    try {
      [nextSam3, nextProcessor] = await Promise.all([
        Sam3TrackerModel.from_pretrained("onnx-community/sam3-tracker-ONNX", {
          device,
          dtype,
          session_options: { logSeverityLevel: 3 },
          progress_callback: postProgress,
        }),
        AutoProcessor.from_pretrained("onnx-community/sam3-tracker-ONNX", {
          progress_callback: postProgress,
        }),
      ]);
    } catch (err) {
      throw describeLoadError(err, device);
    }

    if (isStale()) {
      try {
        await nextSam3?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("SAM 3 Tracker load cancelled by dispose or reload");
    }

    const sessions = {};
    for (const [key, sess] of Object.entries(nextSam3.sessions || {})) {
      sessions[key] = {
        inputNames: sess.inputNames || [],
        outputNames: sess.outputNames || [],
      };
    }

    loadedSam3 = nextSam3;
    loadedProcessor = nextProcessor;
    activeDevice = device;
    activeDtype = dtype;
    activePreferredDevice = requested;
    activeSizeMB = sizeMB;
    activeHasWebGPU = hasWebGPU;
    activeShaderF16 = shaderF16;
    activeSessions = sessions;

    const loadMs = Math.round(performance.now() - t0);
    return buildReadyInfo(loadMs);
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

async function encodeFrame(id, frameKey, rgbaBuffer, width, height, reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("SAM 3 encode cancelled by dispose");
  }
  await ensureLoaded({ preferredDevice: activePreferredDevice, emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !loadedSam3 || !loadedProcessor) {
    throw makeCancelError("SAM 3 encode cancelled by dispose or reload");
  }

  if (frameCache.has(frameKey)) {
    const existing = frameCache.get(frameKey);
    frameCache.delete(frameKey);
    frameCache.set(frameKey, existing);
    post({
      type: "encoded",
      id,
      frameKey,
      cached: true,
      width: existing.width,
      height: existing.height,
      embeddingLevels: Object.keys(existing.embeddings).length,
      embeddingShapes: existing.embeddingShapes,
      reshapedInputSizes: existing.reshaped_input_sizes?.[0] || [1008, 1008],
      ms: 0,
      device: activeDevice,
      dtype: activeDtype,
    });
    return;
  }

  const t0 = performance.now();
  const { RawImage } = mod;
  const rgba = new Uint8ClampedArray(rgbaBuffer);
  const rawImg = new RawImage(rgba, width, height, 4).rgb();
  const imageInputs = await loadedProcessor(rawImg);
  const embeddings = await loadedSam3.get_image_embeddings({
    pixel_values: imageInputs.pixel_values,
  });

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    for (const tensor of Object.values(embeddings || {})) {
      try {
        tensor?.dispose?.();
      } catch { /* ignore */ }
    }
    throw makeCancelError("SAM 3 encode cancelled by dispose or reload");
  }

  if (frameCache.size >= MAX_CACHED_FRAMES) {
    const oldestKey = frameCache.keys().next().value;
    const oldest = frameCache.get(oldestKey);
    frameCache.delete(oldestKey);
    for (const tensor of Object.values(oldest?.embeddings || {})) {
      try {
        tensor?.dispose?.();
      } catch { /* ignore */ }
    }
  }

  const embeddingShapes = {};
  for (const [k, tensor] of Object.entries(embeddings || {})) {
    embeddingShapes[k] = Array.isArray(tensor?.dims) ? [...tensor.dims] : [];
  }

  frameCache.set(frameKey, {
    embeddings,
    embeddingShapes,
    original_sizes: imageInputs.original_sizes,
    reshaped_input_sizes: imageInputs.reshaped_input_sizes,
    width,
    height,
  });

  post({
    type: "encoded",
    id,
    frameKey,
    cached: false,
    width,
    height,
    embeddingLevels: Object.keys(embeddings).length,
    embeddingShapes,
    reshapedInputSizes: imageInputs.reshaped_input_sizes?.[0] || [1008, 1008],
    ms: Math.round(performance.now() - t0),
    device: activeDevice,
    dtype: activeDtype,
  });
}

// Show-code target for models/sam3-tracker-onnx/index.html (vm.Script balanced standalone function).
async function segmentFrame(id, frameKey, points, box, reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("SAM 3 segment cancelled by dispose");
  }
  await ensureLoaded({ preferredDevice: activePreferredDevice, emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !loadedSam3 || !loadedProcessor) {
    throw makeCancelError("SAM 3 segment cancelled by dispose or reload");
  }

  const entry = frameCache.get(frameKey);
  if (!entry) {
    throw new Error(`Frame "${frameKey}" is not encoded yet. Encode the frame before prompting.`);
  }

  const t0 = performance.now();
  const { Tensor } = mod;
  const [rH, rW] = entry.reshaped_input_sizes[0];
  const args = { ...entry.embeddings };

  const validPoints = Array.isArray(points)
    ? points.filter((p) => Number.isFinite(p?.x) && Number.isFinite(p?.y))
    : [];
  const hasBox = Array.isArray(box) && box.length === 4 && box.every((v) => Number.isFinite(v));

  if (validPoints.length === 0 && !hasBox) {
    throw new Error("Provide at least one foreground/background point or bounding box.");
  }

  if (validPoints.length > 0) {
    const flatPts = new Float32Array(validPoints.length * 2);
    const flatLbls = new BigInt64Array(validPoints.length);
    for (let i = 0; i < validPoints.length; i++) {
      flatPts[i * 2] = validPoints[i].x * rW;
      flatPts[i * 2 + 1] = validPoints[i].y * rH;
      flatLbls[i] = BigInt(validPoints[i].label ?? 1);
    }
    args.input_points = new Tensor("float32", flatPts, [1, 1, validPoints.length, 2]);
    args.input_labels = new Tensor("int64", flatLbls, [1, 1, validPoints.length]);
  }

  if (hasBox) {
    const boxVals = new Float32Array([
      box[0] * rW,
      box[1] * rH,
      box[2] * rW,
      box[3] * rH,
    ]);
    args.input_boxes = new Tensor("float32", boxVals, [1, 1, 4]);
  }

  const outputs = await loadedSam3(args);
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("SAM 3 segment cancelled by dispose or reload");
  }

  let nanCount = 0;
  const predData = outputs.pred_masks?.data;
  if (predData) {
    for (let i = 0; i < predData.length; i++) {
      if (!Number.isFinite(predData[i])) nanCount += 1;
    }
  }
  const scores = Array.from(outputs.iou_scores.data, (v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return Number(v);
  });
  const objScore = outputs.object_score_logits?.data?.length
    ? Number(outputs.object_score_logits.data[0])
    : null;
  if (objScore != null && !Number.isFinite(objScore)) nanCount += 1;

  const predMaskDims = Array.isArray(outputs.pred_masks?.dims)
    ? [...outputs.pred_masks.dims]
    : [1, 1, 3, 288, 288];

  const masks = await loadedProcessor.post_process_masks(
    outputs.pred_masks,
    entry.original_sizes,
    entry.reshaped_input_sizes,
  );
  const maskTensor = masks[0]; // dims [1, numMasks, H, W]
  const [, numMasks, H, W] = maskTensor.dims;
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
        plane[i] = 255;
        area += 1;
      }
    }
    planes.push(plane);
    areas.push(area);
  }

  let bestIndex = 0;
  for (let i = 1; i < scores.length; i++) {
    if (scores[i] > scores[bestIndex]) bestIndex = i;
  }

  post(
    {
      type: "segmented",
      id,
      frameKey,
      width: W,
      height: H,
      masks: planes,
      areas,
      scores,
      objScore,
      bestIndex,
      numMasks,
      predMaskDims,
      embeddingShapes: entry.embeddingShapes,
      nanCount,
      ms: Math.round(performance.now() - t0),
      device: activeDevice,
      dtype: activeDtype,
    },
    planes.map((p) => p.buffer),
  );
}

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    loadingPromise = null;
    enqueueOp(async () => {
      await releaseCurrentModel();
      post({ type: "disposed", id: msg.id });
    });
    return;
  }

  if (msg.type === "clear-frames") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      if (reqDisposeEpoch !== disposeEpoch) return;
      disposeFrameCache();
      post({ type: "frames-cleared", id: msg.id });
    });
    return;
  }

  const reqDisposeEpoch = disposeEpoch;
  enqueueOp(async () => {
    try {
      if (msg.type === "load") {
        await ensureLoaded({
          preferredDevice: msg.preferredDevice || "auto",
          emitReady: true,
          loadId: msg.loadId ?? null,
          reqDisposeEpoch,
        });
      } else if (msg.type === "encode") {
        await encodeFrame(msg.id, msg.frameKey, msg.rgba, msg.width, msg.height, reqDisposeEpoch);
      } else if (msg.type === "segment") {
        await segmentFrame(msg.id, msg.frameKey, msg.points, msg.box, reqDisposeEpoch);
      }
    } catch (err) {
      if (err?.cancelledByEpoch) return;
      post({
        type: "error",
        id: msg.id ?? null,
        loadId: msg.loadId ?? null,
        message: err?.message || String(err),
      });
    }
  });
});
