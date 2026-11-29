// Room & Scene Material Studio — Unified Off-Main-Thread 3-Model CPU WASM Worker.
//
// Stage 1: Xenova/segformer-b2-finetuned-ade-512-512 (28.94 MB q8 · NVIDIA Source Code License)
//          -> 150-class ADE20K semantic pixel masks (wall, floor, ceiling, curtain, bed, sofa, rug...)
// Stage 2: onnx-community/dfine_s_obj365-ONNX (11.33 MB q8 · Apache-2.0)
//          -> 365-class Objects365 instance guard boxes protecting furniture, lamps, art & decor
// Stage 3: onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX (24.28 MB q8 · MIT)
//          -> Before-vs-after zero-shot interior ambience scoring
//
// Runtime: Shared Transformers.js 3.7.5 pin via ../../lib/webai.js (zero local override).
// Backend: CPU WebAssembly (q8) across all 3 stages — ~64.55 MB total, zero WebGPU required.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  DFINE_SIZE_MB,
  MODEL_DEVICE,
  MODEL_DTYPE,
  normalizeAdeLabel,
  SEGFORMER_SIZE_MB,
  softmax,
  TINYCLIP_SIZE_MB,
} from "./room-math.js";

const STAGE_SIZE_MB = Object.freeze({
  segformer: SEGFORMER_SIZE_MB,
  dfine: DFINE_SIZE_MB,
  tinyclip: TINYCLIP_SIZE_MB,
});

let mod = null;
const pipes = { segformer: null, dfine: null, tinyclip: null };
const loadingPromises = { segformer: null, dfine: null, tinyclip: null };
const loadEpochs = { segformer: 0, dfine: 0, tinyclip: 0 };
const disposeEpochs = { segformer: 0, dfine: 0, tinyclip: 0 };

// Strict FIFO serialization of every ONNX Runtime Web operation (load, infer, dispose).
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

function post(msg, transfer) {
  if (transfer?.length) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

const lastProgressAt = new Map();
function makeProgressReporter(stage) {
  return (p) => {
    if (!p || p.status !== "progress") {
      post({ type: "progress", stage, p });
      return;
    }
    const key = `${stage}:${String(p.file || p.name || "")}`;
    const now = performance.now();
    const prev = lastProgressAt.get(key) || 0;
    const finished = p.total && p.loaded >= p.total;
    if (finished || now - prev >= 150) {
      lastProgressAt.set(key, now);
      post({ type: "progress", stage, p });
    }
  };
}

async function disposePipeInstance(instance) {
  if (!instance) return;
  try {
    await instance.dispose?.();
  } catch { /* ignore */ }
  try {
    await instance.model?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureStageLoaded(stage, reqDisposeEpoch = disposeEpochs[stage]) {
  if (!(stage in STAGE_SIZE_MB)) throw new Error(`Unknown worker stage: ${stage}`);
  if (reqDisposeEpoch !== disposeEpochs[stage]) {
    throw makeCancelError(`${stage} load cancelled before start`);
  }
  if (pipes[stage]) return pipes[stage];
  if (loadingPromises[stage]) return loadingPromises[stage];

  const myLoad = ++loadEpochs[stage];
  const myDispose = disposeEpochs[stage];
  const isStale = () => myLoad !== loadEpochs[stage] || myDispose !== disposeEpochs[stage];

  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) throw makeCancelError(`${stage} load cancelled by dispose`);
    mod.env.allowLocalModels = false;
    const opts = {
      device: MODEL_DEVICE,
      dtype: MODEL_DTYPE,
      progress_callback: makeProgressReporter(stage),
    };
    let loaded;
    if (stage === "segformer") {
      loaded = await mod.pipeline(
        "image-segmentation",
        "Xenova/segformer-b2-finetuned-ade-512-512",
        opts,
      );
    } else if (stage === "dfine") {
      loaded = await mod.pipeline(
        "object-detection",
        "onnx-community/dfine_s_obj365-ONNX",
        opts,
      );
    } else {
      loaded = await mod.pipeline(
        "zero-shot-image-classification",
        "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX",
        opts,
      );
    }
    if (isStale()) {
      await disposePipeInstance(loaded);
      throw makeCancelError(`${stage} load cancelled by dispose`);
    }
    pipes[stage] = loaded;
    return loaded;
  })();

  loadingPromises[stage] = task;
  try {
    return await task;
  } finally {
    if (loadingPromises[stage] === task) loadingPromises[stage] = null;
  }
}

function buildRawImage(rgb, width, height) {
  const { RawImage } = mod;
  const w = Math.trunc(Number(width));
  const h = Math.trunc(Number(height));
  if (!(w > 0 && h > 0)) {
    throw new Error(`Invalid image dimensions (${width}x${height}).`);
  }
  const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb);
  if (pixels.length !== w * h * 3) {
    throw new Error(`Invalid RGB buffer length (${pixels.length} !== ${w * h * 3}).`);
  }
  return new RawImage(pixels, w, h, 3);
}

function maskToAlpha(mask) {
  const w = mask.width;
  const h = mask.height;
  const ch = mask.channels ?? ((mask.data.length / (w * h)) | 0);
  if (ch === 1) {
    return mask.data instanceof Uint8Array ? mask.data : Uint8Array.from(mask.data);
  }
  const a = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) a[i] = mask.data[i * ch];
  return a;
}

async function runSegformer(data, reqDisposeEpoch) {
  const stage = "segformer";
  const pipe = await ensureStageLoaded(stage, reqDisposeEpoch);
  const myLoad = loadEpochs[stage];
  if (reqDisposeEpoch !== disposeEpochs[stage] || !pipe) {
    throw makeCancelError("SegFormer-B2 inference cancelled by dispose");
  }
  const input = buildRawImage(data.rgb, data.width, data.height);
  const t0 = performance.now();
  const output = await pipe(input);
  const ms = Math.round(performance.now() - t0);
  if (reqDisposeEpoch !== disposeEpochs[stage] || myLoad !== loadEpochs[stage]) {
    throw makeCancelError("SegFormer-B2 inference cancelled by dispose");
  }
  if (!Array.isArray(output) || output.length === 0) {
    throw new Error("SegFormer-B2 returned no segmentation masks.");
  }

  const w = output[0].mask.width;
  const h = output[0].mask.height;
  const n = w * h;
  const labelIds = new Uint8Array(n);
  labelIds.fill(255);
  const bestVal = new Uint8Array(n);
  const id2label = pipe.model?.config?.id2label || {};
  const labelToId = new Map();
  for (const [rawId, rawLabel] of Object.entries(id2label)) {
    labelToId.set(normalizeAdeLabel(rawLabel), Number(rawId));
  }

  let nanCount = 0;
  const classMeta = new Map();

  for (let ci = 0; ci < output.length; ci++) {
    const seg = output[ci];
    if (!seg?.mask?.data) {
      nanCount += 1;
      continue;
    }
    const label = normalizeAdeLabel(seg.label);
    const mappedId = labelToId.has(label) ? labelToId.get(label) : 150 + (ci % 100);
    const classId = Math.max(0, Math.min(254, mappedId));
    const alpha = maskToAlpha(seg.mask);
    for (let i = 0; i < n; i++) {
      const v = alpha[i];
      if (!Number.isFinite(v)) {
        nanCount += 1;
        continue;
      }
      if (v > bestVal[i]) {
        bestVal[i] = v;
        labelIds[i] = classId;
      }
    }
    if (!classMeta.has(classId)) {
      classMeta.set(classId, { id: classId, label });
    }
  }

  const counts = new Int32Array(256);
  for (let i = 0; i < n; i++) counts[labelIds[i]] += 1;

  const classes = [];
  for (const entry of classMeta.values()) {
    const pixels = counts[entry.id];
    if (pixels <= 0) continue;
    classes.push({
      id: entry.id,
      label: entry.label,
      pixels,
      coverage: pixels / n,
    });
  }
  classes.sort((a, b) => b.pixels - a.pixels || a.label.localeCompare(b.label));

  post(
    {
      type: "result",
      stage,
      id: data.id,
      width: w,
      height: h,
      labelIds: labelIds.buffer,
      classes,
      classCount: classes.length,
      nanCount,
      ms,
      device: MODEL_DEVICE,
      dtype: MODEL_DTYPE,
    },
    [labelIds.buffer],
  );
}

async function runDfine(data, reqDisposeEpoch) {
  const stage = "dfine";
  const pipe = await ensureStageLoaded(stage, reqDisposeEpoch);
  const myLoad = loadEpochs[stage];
  if (reqDisposeEpoch !== disposeEpochs[stage] || !pipe) {
    throw makeCancelError("D-FINE Small Obj365 inference cancelled by dispose");
  }
  const input = buildRawImage(data.rgb, data.width, data.height);
  const floor = Math.max(0.05, Math.min(0.95, Number(data.threshold) || 0.18));
  const t0 = performance.now();
  const output = await pipe(input, { threshold: floor, percentage: false });
  const ms = Math.round(performance.now() - t0);
  if (reqDisposeEpoch !== disposeEpochs[stage] || myLoad !== loadEpochs[stage]) {
    throw makeCancelError("D-FINE Small Obj365 inference cancelled by dispose");
  }

  let nanCount = 0;
  const detections = [];
  let idx = 0;
  for (const d of Array.isArray(output) ? output : []) {
    const score = Number(d?.score);
    const xmin = Number(d?.box?.xmin);
    const ymin = Number(d?.box?.ymin);
    const xmax = Number(d?.box?.xmax);
    const ymax = Number(d?.box?.ymax);
    if (![score, xmin, ymin, xmax, ymax].every(Number.isFinite)) {
      nanCount += 1;
      continue;
    }
    const label = String(d?.label ?? "").trim();
    if (!label || label.toLowerCase() === "none") continue;
    detections.push({
      id: `obj-${idx++}`,
      label,
      score,
      box: {
        xmin: Math.max(0, Math.min(data.width, xmin)),
        ymin: Math.max(0, Math.min(data.height, ymin)),
        xmax: Math.max(0, Math.min(data.width, xmax)),
        ymax: Math.max(0, Math.min(data.height, ymax)),
      },
    });
  }
  detections.sort((a, b) => b.score - a.score);

  post({
    type: "result",
    stage,
    id: data.id,
    detections,
    nanCount,
    ms,
    device: MODEL_DEVICE,
    dtype: MODEL_DTYPE,
  });
}

async function runTinyclip(data, reqDisposeEpoch) {
  const stage = "tinyclip";
  const pipe = await ensureStageLoaded(stage, reqDisposeEpoch);
  const myLoad = loadEpochs[stage];
  if (reqDisposeEpoch !== disposeEpochs[stage] || !pipe) {
    throw makeCancelError("TinyCLIP ambience scoring cancelled by dispose");
  }
  const labels = Array.isArray(data.labels)
    ? data.labels.map((l) => String(l ?? "").trim()).filter(Boolean)
    : [];
  if (!labels.length) throw new Error("TinyCLIP requires at least one ambience style query.");

  const input = buildRawImage(data.rgb, data.width, data.height);
  const prompts = labels.map((l) => `an interior photograph of a ${l}`);
  const t0 = performance.now();
  let scores = null;
  let nanCount = 0;

  if (pipe.processor && pipe.tokenizer && pipe.model) {
    const imageInputs = await pipe.processor(input);
    const textInputs = pipe.tokenizer(prompts, {
      padding: true,
      max_length: 77,
      truncation: true,
    });
    const rawOut = await pipe.model({ ...textInputs, ...imageInputs });
    const rawLogits = rawOut?.logits_per_image?.data
      ? Array.from(rawOut.logits_per_image.data, Number)
      : null;
    if (rawLogits && rawLogits.length === labels.length) {
      for (const v of rawLogits) {
        if (!Number.isFinite(v)) nanCount += 1;
      }
      const probs = softmax(rawLogits.map((v) => (Number.isFinite(v) ? v : 0)));
      scores = labels.map((label, i) => ({ label, score: probs[i] }));
    }
  }

  if (!scores) {
    const out = await pipe(input, labels, {
      hypothesis_template: "an interior photograph of a {}",
    });
    const byLabel = new Map();
    for (const item of Array.isArray(out) ? out : []) {
      const s = Number(item?.score);
      if (!Number.isFinite(s)) nanCount += 1;
      byLabel.set(String(item?.label ?? ""), Number.isFinite(s) ? s : 0);
    }
    scores = labels.map((label) => ({ label, score: byLabel.get(label) ?? 0 }));
  }

  const ms = Math.round(performance.now() - t0);
  if (reqDisposeEpoch !== disposeEpochs[stage] || myLoad !== loadEpochs[stage]) {
    throw makeCancelError("TinyCLIP ambience scoring cancelled by dispose");
  }

  post({
    type: "result",
    stage,
    id: data.id,
    slot: data.slot || "after",
    scores,
    nanCount,
    ms,
    device: MODEL_DEVICE,
    dtype: MODEL_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, stage } = data;
  try {
    if (type === "load-stage") {
      const reqDisposeEpoch = disposeEpochs[stage];
      await enqueueOp(() => ensureStageLoaded(stage, reqDisposeEpoch));
      if (reqDisposeEpoch !== disposeEpochs[stage]) return;
      post({
        type: "ready",
        stage,
        loadId: data.loadId ?? null,
        device: MODEL_DEVICE,
        dtype: MODEL_DTYPE,
        sizeMB: STAGE_SIZE_MB[stage] ?? 0,
      });
    } else if (type === "segment") {
      const reqDisposeEpoch = disposeEpochs.segformer;
      await enqueueOp(() => runSegformer(data, reqDisposeEpoch));
    } else if (type === "detect") {
      const reqDisposeEpoch = disposeEpochs.dfine;
      await enqueueOp(() => runDfine(data, reqDisposeEpoch));
    } else if (type === "score-ambience") {
      const reqDisposeEpoch = disposeEpochs.tinyclip;
      await enqueueOp(() => runTinyclip(data, reqDisposeEpoch));
    } else if (type === "dispose-stage") {
      if (!(stage in STAGE_SIZE_MB)) return;
      disposeEpochs[stage] += 1;
      loadEpochs[stage] += 1;
      loadingPromises[stage] = null;
      await enqueueOp(async () => {
        const old = pipes[stage];
        pipes[stage] = null;
        await disposePipeInstance(old);
        post({ type: "disposed", stage, id: data.id ?? null });
      });
    } else if (type === "dispose-all") {
      for (const s of Object.keys(STAGE_SIZE_MB)) {
        disposeEpochs[s] += 1;
        loadEpochs[s] += 1;
        loadingPromises[s] = null;
      }
      await enqueueOp(async () => {
        for (const s of Object.keys(STAGE_SIZE_MB)) {
          const old = pipes[s];
          pipes[s] = null;
          await disposePipeInstance(old);
        }
        post({ type: "disposed", stage: "all", id: data.id ?? null });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      stage: stage ?? null,
      id: data.id ?? null,
      loadId: data.loadId ?? null,
      message: String(err?.message || err),
    });
  }
});
