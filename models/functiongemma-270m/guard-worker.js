// Stage-1 Prompt Safety Guard worker for FunctionGemma multi-model demo.
// Runs Xenova/mobilebert-uncased-mnli (int8, ~27.2 MB, WASM) via the shared Transformers.js pin
// (lib/webai.js — 3.7.5) in its own Web Worker so screening never blocks the main thread.

import { loadPipeline } from "/web-ai-showcase/lib/webai.js";

const MODEL_ID = "Xenova/mobilebert-uncased-mnli";
const DTYPE = "int8";

let classifier = null;
let device = "wasm";

function post(msg) {
  self.postMessage(msg);
}

async function ensureLoaded() {
  if (classifier) return;
  const loaded = await loadPipeline({
    task: "zero-shot-classification",
    model: MODEL_ID,
    backend: "wasm",
    dtype: DTYPE,
    onProgress: (p) => post({ type: "progress", p }),
  });
  classifier = loaded.pipe;
  device = loaded.device;
  post({ type: "ready", device, dtype: DTYPE });
}

async function screen(id, text, labels) {
  await ensureLoaded();
  const t0 = performance.now();
  const out = await classifier(text, labels, {
    hypothesis_template: "This user message is {}.",
    multi_label: false,
  });
  const ms = Math.round(performance.now() - t0);
  const scores = (out.labels || []).map((label, idx) => ({
    label,
    score: out.scores?.[idx] ?? 0,
  }));
  post({ type: "screen-result", id, scores, ms, device, dtype: DTYPE });
}

async function disposeModel(id) {
  if (classifier) {
    const current = classifier;
    classifier = null;
    try {
      await current.dispose?.();
    } catch {
      // ignore
    }
  }
  post({ type: "disposed", id });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "load") {
      await ensureLoaded();
    } else if (type === "screen") {
      await screen(id, e.data.text, e.data.labels);
    } else if (type === "dispose") {
      await disposeModel(id);
    }
  } catch (err) {
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
