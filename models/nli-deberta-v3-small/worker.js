// DeBERTa-v3-Small Zero-Shot NLI Web Worker — runs all tokenization, zero-shot classification,
// raw 3-way NLI premise/hypothesis scoring, mode/template comparisons, and bulk CSV queue tagging
// strictly off the main thread on CPU WebAssembly (q8).
//
// Upstream model: cross-encoder/nli-deberta-v3-small (Apache-2.0)
// Browser ONNX:   Xenova/nli-deberta-v3-small (onnx/model_quantized.onnx, 172.44 MB q8)
// Runtime:        Shared @huggingface/transformers@3.7.5 via /web-ai-showcase/lib/webai.js

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";
import {
  DEFAULT_HYPOTHESIS_TEMPLATE,
  extractNliTriple,
  formatHypothesis,
  normalizeNliClassNames,
} from "./nli-core.mjs";

let pipe = null;
let loadPromise = null;
let device = "wasm";
let cachedClassNames = ["contradiction", "entailment", "neutral"];

// Separate loadEpoch and disposeEpoch counters prevent stale loads/runs after Release from memory
// from leaking orphan pipelines or posting spurious errors (cancelledByEpoch suppression).
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all pipeline / tokenizer / model operations.
let opQueue = Promise.resolve();
let activeBatchJobId = 0;
const cancelledBatchIds = new Set();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError() {
  const err = new Error("Operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 700 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

async function ensureLoaded(reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (pipe) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = reqDisposeEpoch;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      const { pipeline, env } = mod;
      env.allowLocalModels = false;

      const createdPipe = await pipeline("zero-shot-classification", "Xenova/nli-deberta-v3-small", {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
            post({ type: "progress", p });
          }
        },
      });

      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await createdPipe.dispose?.();
        } catch {
          // Ignore teardown error on cancelled load.
        }
        throw makeCancelledError();
      }

      pipe = createdPipe;
      device = "wasm";
      cachedClassNames = normalizeNliClassNames(pipe?.model?.config?.id2label);
    })();
    loadPromise.catch(() => {
      loadPromise = null;
    });
  }
  await loadPromise;
  if (reqDisposeEpoch !== disposeEpoch || !pipe) {
    throw makeCancelledError();
  }
}

/**
 * Evaluate raw 3-way NLI logits for a single (premise, hypothesis) pair via the loaded
 * tokenizer + model, mapping `config.json` `id2label` dynamically (never hardcoded order).
 */
async function evaluateRawNli(premise, hypothesis) {
  const tok = pipe.tokenizer;
  const model = pipe.model;
  const enc = tok(premise, { text_pair: hypothesis, padding: true, truncation: true });
  const out = await model(enc);
  const rawLogits = Array.from(out.logits.data, Number);
  const classNames = normalizeNliClassNames(model?.config?.id2label || cachedClassNames);
  return extractNliTriple(rawLogits, classNames);
}

async function handleClassify(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const text = String(payload?.text || "").trim();
  const labels = Array.isArray(payload?.labels) ? payload.labels.filter(Boolean) : [];
  const multiLabel = Boolean(payload?.multiLabel);
  const hypothesisTemplate = String(payload?.hypothesisTemplate || DEFAULT_HYPOTHESIS_TEMPLATE);
  const includeRawNli = payload?.includeRawNli !== false;

  if (!text) throw new Error("Input text is empty.");
  if (!labels.length) throw new Error("Provide at least one candidate label.");

  const t0 = performance.now();
  const out = await pipe(text, labels, {
    multi_label: multiLabel,
    hypothesis_template: hypothesisTemplate,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const pipeMs = Math.round((performance.now() - t0) * 10) / 10;

  let nanCount = 0;
  const scored = (out.labels || []).map((label, idx) => {
    const score = Number(out.scores?.[idx]);
    if (!Number.isFinite(score)) nanCount++;
    return { label, score: Number.isFinite(score) ? score : 0 };
  });

  const nli = [];
  const tNli = performance.now();
  if (includeRawNli) {
    for (const item of scored) {
      assertEpoch(myLoadEpoch, reqDisposeEpoch);
      const hypothesis = formatHypothesis(hypothesisTemplate, item.label);
      const triple = await evaluateRawNli(text, hypothesis);
      assertEpoch(myLoadEpoch, reqDisposeEpoch);
      nanCount += triple.nanCount;
      nli.push({
        label: item.label,
        hypothesis,
        ...triple,
      });
    }
  }
  const nliMs = Math.round((performance.now() - tNli) * 10) / 10;
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    mode: "classify",
    id,
    text,
    labels,
    multiLabel,
    hypothesisTemplate,
    scored,
    nli,
    classNames: cachedClassNames,
    nanCount,
    pipeMs,
    nliMs,
    ms,
    device,
  });
}

async function handleCompareModes(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const text = String(payload?.text || "").trim();
  const labels = Array.isArray(payload?.labels) ? payload.labels.filter(Boolean) : [];
  const hypothesisTemplate = String(payload?.hypothesisTemplate || DEFAULT_HYPOTHESIS_TEMPLATE);
  if (!text) throw new Error("Input text is empty.");
  if (!labels.length) throw new Error("Provide at least one candidate label.");

  const t0 = performance.now();
  const singleOut = await pipe(text, labels, {
    multi_label: false,
    hypothesis_template: hypothesisTemplate,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const singleMs = Math.round((performance.now() - t0) * 10) / 10;

  const t1 = performance.now();
  const multiOut = await pipe(text, labels, {
    multi_label: true,
    hypothesis_template: hypothesisTemplate,
  });
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const multiMs = Math.round((performance.now() - t1) * 10) / 10;

  let nanCount = 0;
  const single = (singleOut.labels || []).map((label, idx) => {
    const score = Number(singleOut.scores?.[idx]);
    if (!Number.isFinite(score)) nanCount++;
    return { label, score: Number.isFinite(score) ? score : 0 };
  });
  const multi = (multiOut.labels || []).map((label, idx) => {
    const score = Number(multiOut.scores?.[idx]);
    if (!Number.isFinite(score)) nanCount++;
    return { label, score: Number.isFinite(score) ? score : 0 };
  });

  const nli = [];
  for (const label of labels) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const hypothesis = formatHypothesis(hypothesisTemplate, label);
    const triple = await evaluateRawNli(text, hypothesis);
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    nanCount += triple.nanCount;
    nli.push({ label, hypothesis, ...triple });
  }

  const ms = Math.round((performance.now() - t0) * 10) / 10;
  post({
    type: "result",
    mode: "compareModes",
    id,
    text,
    labels,
    hypothesisTemplate,
    single,
    multi,
    nli,
    classNames: cachedClassNames,
    nanCount,
    singleMs,
    multiMs,
    ms,
    device,
  });
}

async function handleCompareTemplates(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const text = String(payload?.text || "").trim();
  const labels = Array.isArray(payload?.labels) ? payload.labels.filter(Boolean) : [];
  const multiLabel = Boolean(payload?.multiLabel);
  const templates = Array.isArray(payload?.templates) ? payload.templates.filter(Boolean) : [];
  if (!text) throw new Error("Input text is empty.");
  if (!labels.length) throw new Error("Provide at least one candidate label.");
  if (!templates.length) throw new Error("Provide at least one hypothesis template.");

  const t0 = performance.now();
  const runs = [];
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < templates.length; i++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }
    const tpl = templates[i];
    const tStep = performance.now();
    const out = await pipe(text, labels, {
      multi_label: multiLabel,
      hypothesis_template: tpl,
    });
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const stepMs = Math.round((performance.now() - tStep) * 10) / 10;
    const scored = (out.labels || []).map((label, idx) => {
      const score = Number(out.scores?.[idx]);
      if (!Number.isFinite(score)) nanCount++;
      return { label, score: Number.isFinite(score) ? score : 0 };
    });
    runs.push({ template: tpl, scored, ms: stepMs });
    post({
      type: "batchProgress",
      id,
      step: i + 1,
      total: templates.length,
      label: tpl,
    });
  }

  cancelledBatchIds.delete(id);
  if (activeBatchJobId === id) activeBatchJobId = 0;
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    mode: "compareTemplates",
    id,
    text,
    labels,
    multiLabel,
    runs,
    classNames: cachedClassNames,
    nanCount,
    cancelled,
    ms,
    device,
  });
}

async function handleScoreNliPairs(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const pairs = Array.isArray(payload?.pairs) ? payload.pairs : [];
  if (!pairs.length) throw new Error("Provide at least one premise-hypothesis pair.");

  const t0 = performance.now();
  const results = [];
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < pairs.length; i++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }
    const p = pairs[i];
    const tStep = performance.now();
    const triple = await evaluateRawNli(String(p.premise || ""), String(p.hypothesis || ""));
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const stepMs = Math.round((performance.now() - tStep) * 10) / 10;
    nanCount += triple.nanCount;
    results.push({
      id: p.id || `pair-${i + 1}`,
      category: p.category || "Custom",
      title: p.title || `Pair ${i + 1}`,
      expected: p.expected || "",
      premise: String(p.premise || ""),
      hypothesis: String(p.hypothesis || ""),
      note: p.note || "",
      ms: stepMs,
      ...triple,
    });
    post({
      type: "batchProgress",
      id,
      step: i + 1,
      total: pairs.length,
      label: p.title || p.id || `Pair ${i + 1}`,
    });
  }

  cancelledBatchIds.delete(id);
  if (activeBatchJobId === id) activeBatchJobId = 0;
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    mode: "scoreNliPairs",
    id,
    results,
    classNames: cachedClassNames,
    nanCount,
    cancelled,
    ms,
    device,
  });
}

async function handleBulkClassify(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const rows = Array.isArray(payload?.rows) ? payload.rows : [];
  const labels = Array.isArray(payload?.labels) ? payload.labels.filter(Boolean) : [];
  const multiLabel = Boolean(payload?.multiLabel);
  const hypothesisTemplate = String(payload?.hypothesisTemplate || DEFAULT_HYPOTHESIS_TEMPLATE);
  if (!rows.length) throw new Error("No queue rows to classify.");
  if (!labels.length) throw new Error("Provide at least one candidate tag.");

  const t0 = performance.now();
  const items = [];
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < rows.length; i++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }
    const row = rows[i];
    const tStep = performance.now();
    const out = await pipe(String(row.text || ""), labels, {
      multi_label: multiLabel,
      hypothesis_template: hypothesisTemplate,
    });
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const stepMs = Math.round((performance.now() - tStep) * 10) / 10;
    const scored = (out.labels || []).map((label, idx) => {
      const score = Number(out.scores?.[idx]);
      if (!Number.isFinite(score)) nanCount++;
      return { label, score: Number.isFinite(score) ? score : 0 };
    });
    items.push({
      id: row.id,
      text: row.text,
      expectedTag: row.expectedTag || "",
      scored,
      ms: stepMs,
    });
    post({
      type: "batchProgress",
      id,
      step: i + 1,
      total: rows.length,
      label: row.id || `Row ${i + 1}`,
    });
  }

  cancelledBatchIds.delete(id);
  if (activeBatchJobId === id) activeBatchJobId = 0;
  const ms = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    mode: "bulkClassify",
    id,
    items,
    labels,
    multiLabel,
    hypothesisTemplate,
    classNames: cachedClassNames,
    nanCount,
    cancelled,
    ms,
    device,
  });
}

async function handleDispose() {
  const old = pipe;
  pipe = null;
  loadPromise = null;
  if (old) {
    try {
      await old.dispose?.();
    } catch {
      // Ignore pipeline dispose errors during teardown.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "cancel") {
      if (id != null) cancelledBatchIds.add(id);
      if (id == null || activeBatchJobId === id) activeBatchJobId = 0;
      return;
    }
    if (type === "dispose") {
      disposeEpoch++;
      loadEpoch++;
      activeBatchJobId = 0;
      await enqueueOp(() => handleDispose());
      return;
    }
    if (type === "load") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded(myDisposeEpoch);
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device,
          classNames: cachedClassNames,
          modelId: "Xenova/nli-deberta-v3-small",
          dtype: "q8",
        });
      });
      return;
    }
    if (type === "classify") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleClassify(id, e.data.payload, myDisposeEpoch));
      return;
    }
    if (type === "compareModes") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleCompareModes(id, e.data.payload, myDisposeEpoch));
      return;
    }
    if (type === "compareTemplates") {
      const myDisposeEpoch = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleCompareTemplates(id, e.data.payload, myDisposeEpoch));
      return;
    }
    if (type === "scoreNliPairs") {
      const myDisposeEpoch = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleScoreNliPairs(id, e.data.payload, myDisposeEpoch));
      return;
    }
    if (type === "bulkClassify") {
      const myDisposeEpoch = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleBulkClassify(id, e.data.payload, myDisposeEpoch));
      return;
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
