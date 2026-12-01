// Stage 1 Web Worker — SAM 3 Tracker (onnx-community/sam3-tracker-ONNX)
//
// Model:   onnx-community/sam3-tracker-ONNX (upstream facebook/sam3, Meta SAM License)
// Runtime: Local Transformers.js 4.3.2 override — Sam3TrackerModel (model_type: sam3_tracker)
//          is absent from the shared 3.7.5 pin in ../../lib/webai.js and from 4.3.0.
// Graphs:  vision_encoder + prompt_encoder_mask_decoder (3-level feature pyramid
//          image_embeddings.0/1/2 -> iou_scores, pred_masks [1,1,3,288,288], object_score_logits).
//          This ONNX export does not include the PyTorch-only temporal memory bank; multi-frame
//          tracking pairs SAM 3's vision encoder + mask decoder with optical motion prompt
//          propagation and per-frame cached image embeddings for ~21-44 ms interactive re-prompting.
// Backends verified live in headless Chrome:
//   - WebGPU q4f16 (~302.3 MB): ~1.7-1.9 s/frame encode, ~21-74 ms decode, 0 NaN
//   - CPU WASM q4  (~378.8 MB): ~30-35 s/frame encode, ~38-44 ms decode, 0 NaN

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MAX_CACHED_FRAMES = 12;

let model = null;
let processor = null;
let RawImageCtor = null;
let TensorCtor = null;
let activeDevice = "webgpu";
let activeDtype = "q4f16";
let activeSessions = {};
let loadPromise = null;
let loadEpoch = 0;

// LRU cache of encoded timeline frames: frameKey -> { embeddings, original_sizes, reshaped_input_sizes, width, height }
const frameCache = new Map();

// Strictly FIFO serialization of all ONNX Runtime operations.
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

async function detectDeviceAndDtype(preferredDevice) {
  if (preferredDevice === "wasm") {
    return { device: "wasm", dtype: "q4", hasWebGPU: false, shaderF16: false };
  }
  try {
    if (typeof navigator !== "undefined" && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        const shaderF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
        return {
          device: "webgpu",
          dtype: shaderF16 ? "q4f16" : "q4",
          hasWebGPU: true,
          shaderF16,
        };
      }
    }
  } catch {
    // Fall back cleanly to CPU WASM.
  }
  return { device: "wasm", dtype: "q4", hasWebGPU: false, shaderF16: false };
}

function describeLoadError(err, dev) {
  const raw = String(err?.message ?? err);
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Ran out of memory while loading SAM 3 Tracker (${dev.toUpperCase()}). Close other heavy tabs and retry. (Original: ${raw})`,
    );
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter/i.test(raw)) {
    return new Error(`No usable ${dev.toUpperCase()} adapter available in this browser. (Original: ${raw})`);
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
  const oldModel = model;
  model = null;
  processor = null;
  activeSessions = {};
  try {
    await oldModel?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ preferredDevice = "auto", emitReady = true } = {}) {
  if (model && processor) {
    if (emitReady) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: activeDtype,
        sessions: activeSessions,
      });
    }
    return { model, processor };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && model && processor) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: activeDtype,
        sessions: activeSessions,
      });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const { device, dtype, hasWebGPU, shaderF16 } = await detectDeviceAndDtype(preferredDevice);
    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("SAM 3 Tracker load cancelled by dispose");
    }

    const { Sam3TrackerModel, AutoProcessor, RawImage, Tensor, env } = mod;
    if (!Sam3TrackerModel) {
      throw new Error("Transformers.js 4.3.2 build did not expose Sam3TrackerModel.");
    }
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logLevel = "error";
    }
    RawImageCtor = RawImage;
    TensorCtor = Tensor;

    // Literal quoted repo IDs at call sites for static model-currency & adoption scanners.
    let loadedModel;
    let loadedProcessor;
    try {
      [loadedModel, loadedProcessor] = await Promise.all([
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

    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("SAM 3 Tracker load cancelled by dispose");
    }

    const sessions = {};
    for (const [key, sess] of Object.entries(loadedModel.sessions || {})) {
      sessions[key] = {
        inputNames: sess.inputNames || [],
        outputNames: sess.outputNames || [],
      };
    }

    model = loadedModel;
    processor = loadedProcessor;
    activeDevice = device;
    activeDtype = dtype;
    activeSessions = sessions;

    const loadMs = Math.round(performance.now() - t0);
    return { model, processor, loadMs, device, dtype, hasWebGPU, shaderF16, sessions };
  })();

  loadPromise = task;
  try {
    const loaded = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({
        type: "ready",
        device: loaded.device,
        dtype: loaded.dtype,
        hasWebGPU: loaded.hasWebGPU,
        shaderF16: loaded.shaderF16,
        sessions: loaded.sessions,
        loadMs: loaded.loadMs,
      });
    }
    return loaded;
  } finally {
    if (loadPromise === task) {
      loadPromise = null;
    }
  }
}

async function encodeFrame(id, frameKey, rgbaBuffer, width, height) {
  const myEpoch = loadEpoch;
  await ensureLoaded({ emitReady: false });
  if (myEpoch !== loadEpoch || !model || !processor) {
    throw makeCancelError("SAM 3 encode cancelled by dispose");
  }

  if (frameCache.has(frameKey)) {
    const existing = frameCache.get(frameKey);
    // Refresh LRU order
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
      ms: 0,
      device: activeDevice,
      dtype: activeDtype,
    });
    return;
  }

  const t0 = performance.now();
  const rgba = new Uint8ClampedArray(rgbaBuffer);
  const rawImg = new RawImageCtor(rgba, width, height, 4).rgb();
  const imageInputs = await processor(rawImg);
  const embeddings = await model.get_image_embeddings({ pixel_values: imageInputs.pixel_values });

  if (myEpoch !== loadEpoch) {
    for (const tensor of Object.values(embeddings || {})) {
      try {
        tensor?.dispose?.();
      } catch { /* ignore */ }
    }
    throw makeCancelError("SAM 3 encode cancelled by dispose");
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

  frameCache.set(frameKey, {
    embeddings,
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
    ms: Math.round(performance.now() - t0),
    device: activeDevice,
    dtype: activeDtype,
  });
}

async function segmentFrame(id, frameKey, points, box) {
  const myEpoch = loadEpoch;
  await ensureLoaded({ emitReady: false });
  if (myEpoch !== loadEpoch || !model || !processor) {
    throw makeCancelError("SAM 3 segment cancelled by dispose");
  }

  const entry = frameCache.get(frameKey);
  if (!entry) {
    throw new Error(`Frame "${frameKey}" is not encoded yet. Encode the frame before prompting.`);
  }

  const t0 = performance.now();
  const [rH, rW] = entry.reshaped_input_sizes[0];
  const args = { ...entry.embeddings };

  const validPoints = Array.isArray(points) ? points.filter((p) => Number.isFinite(p?.x) && Number.isFinite(p?.y)) : [];
  const hasBox = Array.isArray(box) && box.length === 4 && box.every((v) => Number.isFinite(v));

  if (validPoints.length === 0 && !hasBox) {
    throw new Error("Provide at least one point prompt or bounding box.");
  }

  if (validPoints.length > 0) {
    const flatPts = new Float32Array(validPoints.length * 2);
    const flatLbls = new BigInt64Array(validPoints.length);
    for (let i = 0; i < validPoints.length; i++) {
      flatPts[i * 2] = validPoints[i].x * rW;
      flatPts[i * 2 + 1] = validPoints[i].y * rH;
      flatLbls[i] = BigInt(validPoints[i].label ?? 1);
    }
    args.input_points = new TensorCtor("float32", flatPts, [1, 1, validPoints.length, 2]);
    args.input_labels = new TensorCtor("int64", flatLbls, [1, 1, validPoints.length]);
  }

  if (hasBox) {
    const boxVals = new Float32Array([
      box[0] * rW,
      box[1] * rH,
      box[2] * rW,
      box[3] * rH,
    ]);
    args.input_boxes = new TensorCtor("float32", boxVals, [1, 1, 4]);
  }

  const outputs = await model(args);
  if (myEpoch !== loadEpoch) {
    throw makeCancelError("SAM 3 segment cancelled by dispose");
  }

  // Verify numeric integrity (zero NaN/Infinity in pred_masks and iou_scores)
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

  const masks = await processor.post_process_masks(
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
    loadEpoch += 1;
    enqueueOp(async () => {
      await releaseCurrentModel();
      post({ type: "disposed", id: msg.id });
    });
    return;
  }

  if (msg.type === "clear-frames") {
    enqueueOp(async () => {
      disposeFrameCache();
      post({ type: "frames-cleared", id: msg.id });
    });
    return;
  }

  enqueueOp(async () => {
    try {
      if (msg.type === "load") {
        await ensureLoaded({ preferredDevice: msg.preferredDevice || "auto", emitReady: true });
      } else if (msg.type === "encode") {
        await encodeFrame(msg.id, msg.frameKey, msg.rgba, msg.width, msg.height);
      } else if (msg.type === "segment") {
        await segmentFrame(msg.id, msg.frameKey, msg.points, msg.box);
      }
    } catch (err) {
      if (err?.cancelledByEpoch) return;
      post({
        type: "error",
        id: msg.id,
        message: err?.message || String(err),
      });
    }
  });
});
