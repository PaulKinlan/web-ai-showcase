// Table Transformer STRUCTURE RECOGNITION v1.1-all worker — runs all inference off the main thread.
// Model: Xenova/table-transformer-structure-recognition-v1.1-all (task: object-detection), WASM, q8. 30.3 MB.
//
// Upgraded v1.1-all checkpoint trained jointly on PubTables-1M and FinTabNet.c (Smock et al., 2023).
// Given a cropped table image, DETR (ResNet-18 + 6+6 pre-norm encoder/decoder, 125 object queries)
// predicts six structural classes:
//   table · table column · table row · table column header · table projected row header · table spanning cell
// Runs once at a low score floor (0.25) with pixel coordinates (percentage: false) so the UI threshold
// slider and class filters update instantaneously without re-running inference.

import { loadPipeline } from "/web-ai-showcase/lib/webai.js";

const MODEL_ID = "Xenova/table-transformer-structure-recognition-v1.1-all";
const FLOOR = 0.25;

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
  const parts = output.map((d) => ({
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
  post({ type: "result", id, parts, ms, device, floor, modelId: MODEL_ID });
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
