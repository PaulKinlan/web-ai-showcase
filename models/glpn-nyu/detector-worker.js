// Dedicated Stage-1 module Web Worker for multi-model/ (RT-DETRv2 -> GLPN NYUv2 Object Distance Radar).
//
// Model: onnx-community/rtdetr_v2_r18vd-ONNX (task: object-detection, Apache-2.0, q8 WASM ~21 MB).
// Runtime: shared ../../lib/webai.js (Transformers.js 3.7.5 pin) + ../../lib/worker-protocol.js.
// Shares the browser's transformers-cache with models/rtdetr-v2-r18vd/ while supporting clean
// WorkerClient disposal and zero-copy RGBA image input for both bundled and uploaded photos.

import { loadPipeline, TRANSFORMERS_URL } from "../../lib/webai.js";
import { serveWorker } from "../../lib/worker-protocol.js";

const FLOOR_THRESHOLD = 0.05;

let pipe = null;
let RawImageCtor = null;
let activeDevice = "wasm";
let activeDtype = "q8";
let loadPromise = null;

const lastProgressAt = new Map();
function throttleProgress(onProgress, p) {
  if (!p || !onProgress) return;
  if (p.status !== "progress") {
    onProgress(p);
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 100) {
    lastProgressAt.set(key, now);
    onProgress(p);
  }
}

async function ensureLoaded(onProgress) {
  if (pipe && RawImageCtor) {
    return { device: activeDevice, dtype: activeDtype, initMs: 0, warm: true };
  }
  if (loadPromise) {
    await loadPromise;
    return { device: activeDevice, dtype: activeDtype, initMs: 0, warm: true };
  }
  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_URL);
    if (mod.env?.backends?.onnx) {
      mod.env.backends.onnx.logSeverityLevel = 3;
    }
    RawImageCtor = mod.RawImage;
    // Literal model id at loader call site (required by portfolio acceptance static checks).
    const loaded = await loadPipeline({
      task: "object-detection",
      model: "onnx-community/rtdetr_v2_r18vd-ONNX",
      backend: "wasm",
      dtype: "q8",
      onProgress: (p) => throttleProgress(onProgress, p),
    });
    pipe = loaded.pipe;
    activeDevice = loaded.device || "wasm";
    activeDtype = "q8";
    return {
      device: activeDevice,
      dtype: activeDtype,
      initMs: Math.round(performance.now() - t0),
      warm: false,
    };
  })();
  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

serveWorker({
  methods: {
    async load(_payload, { onProgress }) {
      const info = await ensureLoaded(onProgress);
      return { result: info };
    },

    async detect(payload, { signal, onProgress }) {
      if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
      await ensureLoaded(onProgress);
      if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

      const { rgbaBuffer, width, height } = payload;
      const raw = new RawImageCtor(new Uint8ClampedArray(rgbaBuffer), width, height, 4);
      const t0 = performance.now();
      const output = await pipe(raw, { threshold: FLOOR_THRESHOLD, percentage: false });
      const ms = Math.round(performance.now() - t0);
      if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

      const detections = (output || []).map((d) => ({
        label: String(d.label || "object"),
        score: Number(d.score),
        box: {
          xmin: Number(d.box?.xmin ?? 0),
          ymin: Number(d.box?.ymin ?? 0),
          xmax: Number(d.box?.xmax ?? 0),
          ymax: Number(d.box?.ymax ?? 0),
        },
      }));

      return {
        result: {
          detections,
          width,
          height,
          ms,
          device: activeDevice,
          dtype: activeDtype,
        },
      };
    },
  },

  async onDispose() {
    const oldPipe = pipe;
    pipe = null;
    RawImageCtor = null;
    loadPromise = null;
    try {
      await oldPipe?.dispose?.();
    } catch { /* ignore */ }
  },
});
