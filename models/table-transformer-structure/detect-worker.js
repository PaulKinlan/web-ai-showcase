// Stage-1 Table Transformer DETECTION worker for the multi-model document pipeline.
// Model: Xenova/table-transformer-detection (task: object-detection), WASM, q8. ~30 MB.
//
// Locates every "table" or "table rotated" bounding box on a full document page so the page can crop
// each detected table and hand it to Stage 2 (table-transformer-structure-recognition-v1.1-all).

import { loadPipeline } from "/web-ai-showcase/lib/webai.js";

const MODEL_ID = "Xenova/table-transformer-detection";
const FLOOR = 0.3;

let pipe = null;
let device = "wasm";

function post(msg) {
  self.postMessage(msg);
}

async function ensureLoaded() {
  if (pipe) {
    post({ type: "ready", device, modelId: MODEL_ID });
    return;
  }
  const loaded = await loadPipeline({
    task: "object-detection",
    model: MODEL_ID,
    backend: "wasm",
    dtype: "q8",
    onProgress: (p) => post({ type: "progress", p }),
  });
  pipe = loaded.pipe;
  device = loaded.device;
  post({ type: "ready", device, modelId: MODEL_ID });
}

async function run(id, imageURL, threshold = FLOOR) {
  await ensureLoaded();
  const floor = Math.min(FLOOR, Number(threshold) || FLOOR);
  const t0 = performance.now();
  const output = await pipe(imageURL, { threshold: floor, percentage: false });
  const detections = output.map((d) => ({
    label: d.label,
    score: d.score,
    box: {
      xmin: d.box.xmin,
      ymin: d.box.ymin,
      xmax: d.box.xmax,
      ymax: d.box.ymax,
    },
  }));
  const ms = Math.round(performance.now() - t0);
  post({ type: "result", id, detections, ms, device, floor, modelId: MODEL_ID });
}

async function disposeModel(id) {
  try {
    if (pipe && typeof pipe.dispose === "function") {
      await pipe.dispose();
    }
  } finally {
    pipe = null;
    post({ type: "disposed", id });
  }
}

self.addEventListener("message", async (e) => {
  const { type } = e.data || {};
  try {
    if (type === "load") await ensureLoaded();
    else if (type === "run") await run(e.data.id, e.data.image, e.data.threshold);
    else if (type === "dispose") await disposeModel(e.data.id);
  } catch (err) {
    post({ type: "error", id: e.data?.id, message: String(err?.message ?? err) });
  }
});
