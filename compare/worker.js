// Model Arena worker — runs ONE model per isolated Web Worker off the main thread.
// Side A and Side B each spawn their own instance of this worker so two models can download,
// initialize, infer, and release memory independently without blocking the UI.

import { loadPipeline } from "../lib/webai.js";

let pipe = null;
let device = "wasm";
let loadedConfig = null;

function post(msg) {
  self.postMessage(msg);
}

function l2norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  return Math.sqrt(sum);
}

function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

async function handleLoad(id, config) {
  if (pipe && loadedConfig?.model === config.model && loadedConfig?.task === config.task && loadedConfig?.dtype === config.dtype) {
    post({ type: "ready", id, device });
    return;
  }
  if (pipe) {
    try {
      await pipe.dispose?.();
    } catch { /* ignore dispose errors when swapping */ }
    pipe = null;
  }

  const loaded = await loadPipeline({
    task: config.task,
    model: config.model,
    backend: config.backend || "wasm",
    dtype: config.dtype || "q8",
    onProgress: (p) => post({ type: "progress", p }),
  });
  pipe = loaded.pipe;
  device = loaded.device;
  loadedConfig = config;
  post({ type: "ready", id, device });
}

async function runEmbeddings(id, payload) {
  const { query, candidates, pooling = "mean" } = payload;
  const texts = [query, ...candidates];
  const t0 = performance.now();
  const out = await pipe(texts, { pooling, normalize: false });
  const dim = out.dims[out.dims.length - 1];
  const flat = Array.from(out.data);

  const unitVectors = [];
  const norms = [];
  for (let i = 0; i < texts.length; i++) {
    const raw = flat.slice(i * dim, (i + 1) * dim);
    const n = l2norm(raw);
    norms.push(n);
    unitVectors.push(raw.map((v) => v / (n || 1)));
  }

  const queryVec = unitVectors[0];
  const scores = candidates.map((text, idx) => ({
    index: idx,
    label: `Passage ${idx + 1}`,
    text,
    score: dot(queryVec, unitVectors[idx + 1]),
    norm: norms[idx + 1],
  }));
  const ranked = [...scores].sort((a, b) => b.score - a.score);
  const ms = Math.round(performance.now() - t0);

  post({
    type: "result",
    id,
    mode: "embeddings",
    scores: ranked,
    byIndex: scores,
    topLabel: ranked[0]?.label || "",
    topScore: ranked[0]?.score ?? 0,
    queryNorm: norms[0],
    dim,
    pooling,
    ms,
    device,
  });
}

async function runSentiment(id, payload) {
  const { text, topK = 5 } = payload;
  const t0 = performance.now();
  const raw = await pipe(text, { top_k: topK });
  const arr = Array.isArray(raw) ? raw : [raw];
  const scores = arr
    .map((r) => ({ label: String(r.label), score: Number(r.score) }))
    .sort((a, b) => b.score - a.score);
  const ms = Math.round(performance.now() - t0);

  post({
    type: "result",
    id,
    mode: "sentiment",
    scores,
    topLabel: scores[0]?.label || "",
    topScore: scores[0]?.score ?? 0,
    ms,
    device,
  });
}

async function runZeroShot(id, payload) {
  const { text, labels, multiLabel = false } = payload;
  const t0 = performance.now();
  const out = await pipe(text, labels, {
    hypothesis_template: "This example is {}.",
    multi_label: Boolean(multiLabel),
  });
  const scores = out.labels.map((label, i) => ({
    label: String(label),
    score: Number(out.scores[i]),
  }));
  const ms = Math.round(performance.now() - t0);

  post({
    type: "result",
    id,
    mode: "zero-shot",
    scores,
    multiLabel: Boolean(multiLabel),
    topLabel: scores[0]?.label || "",
    topScore: scores[0]?.score ?? 0,
    ms,
    device,
  });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "load") {
      await handleLoad(id, e.data.config);
    } else if (type === "run") {
      if (!pipe) throw new Error("Model is not initialised yet.");
      const { mode, payload } = e.data;
      if (mode === "embeddings") await runEmbeddings(id, payload);
      else if (mode === "sentiment") await runSentiment(id, payload);
      else if (mode === "zero-shot") await runZeroShot(id, payload);
      else throw new Error(`Unsupported comparison mode: ${mode}`);
    } else if (type === "dispose") {
      if (pipe) {
        try {
          await pipe.dispose?.();
        } catch { /* ignore */ }
        pipe = null;
        loadedConfig = null;
      }
      post({ type: "disposed", id });
    }
  } catch (err) {
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
