// Multi-Athlete Pose Worker — runs Xenova/RTMO-s (19.9 MB fp16, Apache-2.0) AND
// Xenova/movenet-multipose-lightning (19.0 MB fp32, Apache-2.0) strictly off the main thread
// via raw ONNX Runtime Web 1.21.0 (CPU WASM).
//
// Why raw ONNX Runtime Web 1.21.0 (already globally allowlisted):
//   Stage 0 live Chrome verification proved Transformers.js 3.7.5 has no registered `rtmo` or
//   `movenet` model class and falls back to quantized graphs whose ConvInteger(10) op is absent
//   from ORT-Web 1.21.0 WASM (`Conv_25_quant` / `Conv2D_quant`). Running the official Apache-2.0
//   ONNX exports directly via ORT-Web 1.21.0 WASM succeeds with 0 NaN:
//     • Xenova/RTMO-s onnx/model_fp16.onnx (19.87 MB): matches fp32 to 3 decimal places, ~500 ms/frame.
//     • Xenova/movenet-multipose-lightning onnx/model.onnx (19.05 MB fp32): ~32-38 ms/frame (~28 FPS).
//       (MoveNet fp16 collapses all 6 scores to 0 on WASM, so fp32 is used honestly.)

import {
  countNonFinite,
  MOVENET_INPUT_H,
  MOVENET_INPUT_W,
  RTMO_INPUT_SIZE,
  sortAndAssignAthletes,
} from "./coach-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "sports-coach-pose-onnx-cache";

const ENGINE_CONFIG = Object.freeze({
  rtmo: Object.freeze({
    modelId: "Xenova/RTMO-s",
    url: "https://huggingface.co/Xenova/RTMO-s/resolve/main/onnx/model_fp16.onnx",
    dtype: "fp16",
    sizeMB: 19.9,
  }),
  movenet: Object.freeze({
    modelId: "Xenova/movenet-multipose-lightning",
    url: "https://huggingface.co/Xenova/movenet-multipose-lightning/resolve/main/onnx/model.onnx",
    dtype: "fp32",
    sizeMB: 19.0,
  }),
});

let ort = null;
const sessions = { rtmo: null, movenet: null };
const loadEpochs = { rtmo: 0, movenet: 0 };
let opChain = Promise.resolve();

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
}

function enqueueOp(fn) {
  const next = opChain.then(fn, fn);
  opChain = next.catch(() => {});
  return next;
}

async function ensureOrt() {
  if (ort) return ort;
  ort = await import(ORT_URL);
  ort.env.wasm.wasmPaths = ORT_WASM;
  ort.env.wasm.numThreads = 1;
  return ort;
}

async function fetchCachedBytes(url, engine, onProgress) {
  const cache = await caches.open(CACHE_NAME);
  const hit = await cache.match(url);
  if (hit) {
    onProgress?.({ status: "progress", file: url, progress: 100 });
    return new Uint8Array(await hit.arrayBuffer());
  }
  onProgress?.({ status: "initiate", file: url });
  const resp = await fetch(url);
  if (!resp.ok || !resp.body) {
    throw new Error(`Model fetch failed (${resp.status}) for ${ENGINE_CONFIG[engine].modelId}`);
  }
  const total = Number(resp.headers.get("content-length")) || 0;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total > 0) {
      onProgress?.({
        status: "progress",
        file: url,
        loaded: received,
        total,
        progress: Math.min(99, (received / total) * 100),
      });
    }
  }
  const bytes = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    bytes.set(c, off);
    off += c.length;
  }
  await cache.put(
    url,
    new Response(bytes, {
      headers: {
        "content-length": String(received),
        "content-type": "application/octet-stream",
      },
    }),
  );
  onProgress?.({ status: "done", file: url, progress: 100 });
  return bytes;
}

async function ensureEngineLoaded(engine) {
  const cfg = ENGINE_CONFIG[engine];
  if (!cfg) throw new Error(`Unknown pose engine: ${engine}`);
  if (sessions[engine]) return sessions[engine];

  const myEpoch = loadEpochs[engine];
  const ortMod = await ensureOrt();
  const bytes = await fetchCachedBytes(cfg.url, engine, (p) => {
    post({ type: "progress", engine, p });
  });
  if (myEpoch !== loadEpochs[engine]) {
    throw new Error(`${cfg.modelId} load cancelled by dispose`);
  }

  const sess = await ortMod.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
  });
  if (myEpoch !== loadEpochs[engine]) {
    await sess.release?.();
    throw new Error(`${cfg.modelId} session cancelled by dispose`);
  }
  sessions[engine] = sess;
  return sess;
}

function resizeRgbaNearestBilinear(srcRgba, srcW, srcH, dstW, dstH, padX, padY, drawW, drawH, bgGray) {
  const out = new Uint8ClampedArray(dstW * dstH * 4);
  if (bgGray >= 0) {
    for (let i = 0; i < out.length; i += 4) {
      out[i] = bgGray;
      out[i + 1] = bgGray;
      out[i + 2] = bgGray;
      out[i + 3] = 255;
    }
  }
  const scaleX = srcW / drawW;
  const scaleY = srcH / drawH;
  for (let y = 0; y < drawH; y++) {
    const sy = Math.min(srcH - 1, (y + 0.5) * scaleY - 0.5);
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = sy - y0;
    const dstRow = (y + padY) * dstW;
    for (let x = 0; x < drawW; x++) {
      const sx = Math.min(srcW - 1, (x + 0.5) * scaleX - 0.5);
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = sx - x0;
      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;
      const d = (dstRow + x + padX) * 4;
      for (let c = 0; c < 3; c++) {
        const top = srcRgba[i00 + c] * (1 - wx) + srcRgba[i10 + c] * wx;
        const bot = srcRgba[i01 + c] * (1 - wx) + srcRgba[i11 + c] * wx;
        out[d + c] = Math.round(top * (1 - wy) + bot * wy);
      }
      out[d + 3] = 255;
    }
  }
  return out;
}

function preprocessRtmoInput(rgba, width, height) {
  const S = RTMO_INPUT_SIZE;
  const scale = Math.min(S / width, S / height);
  const drawW = Math.max(1, Math.round(width * scale));
  const drawH = Math.max(1, Math.round(height * scale));
  const letterboxed = resizeRgbaNearestBilinear(rgba, width, height, S, S, 0, 0, drawW, drawH, 114);
  const N = S * S;
  const chw = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    chw[i] = letterboxed[i * 4];
    chw[N + i] = letterboxed[i * 4 + 1];
    chw[2 * N + i] = letterboxed[i * 4 + 2];
  }
  return { chw, scale, dims: [1, 3, S, S] };
}

function preprocessMoveNetInput(rgba, width, height) {
  const mw = MOVENET_INPUT_W;
  const mh = MOVENET_INPUT_H;
  const resized = resizeRgbaNearestBilinear(rgba, width, height, mw, mh, 0, 0, mw, mh, -1);
  const N = mw * mh;
  const rgb = new Int32Array(3 * N);
  for (let i = 0; i < N; i++) {
    rgb[i * 3] = resized[i * 4];
    rgb[i * 3 + 1] = resized[i * 4 + 1];
    rgb[i * 3 + 2] = resized[i * 4 + 2];
  }
  return { rgb, dims: [1, mh, mw, 3] };
}

async function runPoseInference(payload) {
  const engine = payload.engine === "movenet" ? "movenet" : "rtmo";
  const sess = await ensureEngineLoaded(engine);
  const rgba = new Uint8ClampedArray(payload.rgba);
  const width = payload.width;
  const height = payload.height;
  const boxThreshold = Number.isFinite(payload.boxThreshold) ? payload.boxThreshold : engine === "rtmo" ? 0.3 : 0.22;
  const kptThreshold = Number.isFinite(payload.kptThreshold) ? payload.kptThreshold : 0.2;

  const t0 = performance.now();
  if (engine === "rtmo") {
    const { chw, scale, dims } = preprocessRtmoInput(rgba, width, height);
    const inputName = sess.inputNames[0];
    const out = await sess.run({ [inputName]: new ort.Tensor("float32", chw, dims) });
    const ms = Math.round(performance.now() - t0);
    const dets = out.dets || out[sess.outputNames[0]];
    const kpts = out.keypoints || out[sess.outputNames[1]];
    const nanCount = countNonFinite(dets.data) + countNonFinite(kpts.data);
    const num = dets.dims[1] || 0;
    const raw = [];
    for (let i = 0; i < num; i++) {
      const score = dets.data[i * 5 + 4];
      const bbox = [
        dets.data[i * 5] / scale,
        dets.data[i * 5 + 1] / scale,
        dets.data[i * 5 + 2] / scale,
        dets.data[i * 5 + 3] / scale,
      ];
      const kp = [];
      for (let k = 0; k < 17; k++) {
        const base = (i * 17 + k) * 3;
        kp.push({
          x: kpts.data[base] / scale,
          y: kpts.data[base + 1] / scale,
          score: kpts.data[base + 2],
        });
      }
      raw.push({ score, bbox, keypoints: kp });
    }
    const athletes = sortAndAssignAthletes(raw, {
      boxThreshold,
      kptThreshold,
      previousAthletes: payload.previousAthletes || null,
    });
    return {
      engine: "rtmo",
      modelId: "Xenova/RTMO-s",
      athletes,
      rawCount: num,
      ms,
      nanCount,
      inputDims: dims,
      outputDims: { dets: dets.dims, keypoints: kpts.dims },
    };
  }

  // MoveNet MultiPose Lightning (fp32, output_0 [1, 6, 56])
  const { rgb, dims } = preprocessMoveNetInput(rgba, width, height);
  const inputName = sess.inputNames[0];
  const res = await sess.run({ [inputName]: new ort.Tensor("int32", rgb, dims) });
  const ms = Math.round(performance.now() - t0);
  const out = res[sess.outputNames[0]];
  const nanCount = countNonFinite(out.data);
  const raw = [];
  for (let p = 0; p < 6; p++) {
    const b = p * 56;
    const kp = [];
    for (let k = 0; k < 17; k++) {
      kp.push({
        x: out.data[b + k * 3 + 1] * width,
        y: out.data[b + k * 3] * height,
        score: out.data[b + k * 3 + 2],
      });
    }
    const ymin = out.data[b + 51] * height;
    const xmin = out.data[b + 52] * width;
    const ymax = out.data[b + 53] * height;
    const xmax = out.data[b + 54] * width;
    raw.push({ score: out.data[b + 55], bbox: [xmin, ymin, xmax, ymax], keypoints: kp });
  }
  const athletes = sortAndAssignAthletes(raw, {
    boxThreshold,
    kptThreshold,
    previousAthletes: payload.previousAthletes || null,
  });
  return {
    engine: "movenet",
    modelId: "Xenova/movenet-multipose-lightning",
    athletes,
    rawCount: 6,
    ms,
    nanCount,
    inputDims: dims,
    outputDims: { output_0: out.dims },
  };
}

async function disposeEngine(engine) {
  const targets = engine && sessions[engine] !== undefined ? [engine] : ["rtmo", "movenet"];
  for (const key of targets) {
    loadEpochs[key] += 1;
    const sess = sessions[key];
    sessions[key] = null;
    if (sess) {
      try {
        await sess.release?.();
      } catch { /* ignore release error */ }
    }
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data || {};
  const { type, id, engine } = msg;

  if (type === "dispose") {
    void enqueueOp(async () => {
      await disposeEngine(engine);
      post({ type: "disposed", id, engine: engine || "all" });
    });
    return;
  }

  if (type === "load") {
    const target = engine === "movenet" ? "movenet" : "rtmo";
    void enqueueOp(async () => {
      try {
        await ensureEngineLoaded(target);
        if (target === "movenet") {
          post({
            type: "ready",
            id,
            engine: "movenet",
            device: "wasm",
            dtype: "fp32",
            modelId: "Xenova/movenet-multipose-lightning",
          });
        } else {
          post({
            type: "ready",
            id,
            engine: "rtmo",
            device: "wasm",
            dtype: "fp16",
            modelId: "Xenova/RTMO-s",
          });
        }
      } catch (err) {
        post({ type: "error", id, engine: target, message: String(err?.message || err) });
      }
    });
    return;
  }

  if (type === "pose") {
    void enqueueOp(async () => {
      try {
        const result = await runPoseInference(msg);
        post({ type: "pose", id, ...result });
      } catch (err) {
        post({ type: "error", id, engine: msg.engine, message: String(err?.message || err) });
      }
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
