// Roboflow RF-DETR Nano Web Worker — off-main-thread DINOv2 + deformable DETR object detection.
//
// Upstream: roboflow/rf-detr (Apache-2.0)
// ONNX:     onnx-community/rfdetr_nano-ONNX
// Runtime:  shared @huggingface/transformers pin via ../../lib/webai.js (3.7.5 built-in RFDetrForObjectDetection)
// Backend:  Pinned to CPU WASM q8 (onnx/model_quantized.onnx, 28.83 MB).
//           WebGPU fp16 (54.36 MB) is deliberately NOT used because fp16 overflow/underflow in
//           DINOv2 / deformable-attention box logits silently yields [] (zero detections).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { DETECTION_FLOOR, DEVICE, DTYPE, ONNX_REPO } from "./rfdetr-core.mjs";

let pipe = null;
let loadPromise = null;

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

async function ensureLoaded() {
  if (pipe) return pipe;
  if (!loadPromise) {
    loadPromise = (async () => {
      const { pipeline, env } = await import(TRANSFORMERS_URL);
      env.allowLocalModels = false;
      const loaded = await pipeline("object-detection", ONNX_REPO, {
        device: DEVICE,
        dtype: DTYPE,
        progress_callback: postProgress,
      });
      pipe = loaded;
      return loaded;
    })().catch((err) => {
      loadPromise = null;
      pipe = null;
      throw err;
    });
  }
  return loadPromise;
}

// Run one RF-DETR Nano forward pass at a low confidence floor (default 0.15) in pixel coordinates
// so the page caches every candidate box and filters threshold/class changes instantaneously.
async function detectImage({ id, image, threshold = DETECTION_FLOOR }) {
  const detector = await ensureLoaded();
  const floor = Number.isFinite(Number(threshold))
    ? Math.max(0.05, Math.min(0.95, Number(threshold)))
    : DETECTION_FLOOR;
  const t0 = performance.now();
  const output = await detector(image, { threshold: floor, percentage: false });
  const detections = (Array.isArray(output) ? output : []).map((d) => ({
    label: String(d?.label ?? "unknown"),
    score: Number(d?.score) || 0,
    box: {
      xmin: Number(d?.box?.xmin) || 0,
      ymin: Number(d?.box?.ymin) || 0,
      xmax: Number(d?.box?.xmax) || 0,
      ymax: Number(d?.box?.ymax) || 0,
    },
  }));
  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    detections,
    ms,
    device: DEVICE,
    dtype: DTYPE,
    floor,
  });
}

// Serialize every WASM ONNX Runtime operation (detect + dispose) strictly FIFO.
let opQueue = Promise.resolve();

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "load") {
      await ensureLoaded();
      // Always emit ready even when already loaded so coalesced or retried callers never stall.
      post({ type: "ready", device: DEVICE, dtype: DTYPE });
    } else if (type === "detect") {
      await enqueueOp(() =>
        detectImage({
          id,
          image: data.image,
          threshold: data.threshold ?? DETECTION_FLOOR,
        }),
      );
    } else if (type === "dispose") {
      await enqueueOp(async () => {
        const old = pipe;
        pipe = null;
        loadPromise = null;
        try {
          await old?.dispose?.();
        } catch { /* ignore */ }
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
