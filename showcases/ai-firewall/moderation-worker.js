// Local AI Safety & Privacy Firewall — Stage 2 Content Moderation Web Worker
// Model:   zgpu-ai/zlm-v1-moderation-edge (CodeML OpenRAIL-M 0.1, DeBERTa-base 138.6M, multitask-v6)
// Pin:     5bc79ed61e7db2ee84b2053a60932db329ae202c (weights + postprocess.json isotonic curves)
// Weight:  onnx/model_quantized.onnx (185.34 MB) + tokenizer.json (1.51 MB) + postprocess.json (21 KB) = ~186.9 MB
// Runtime: Shared Transformers.js 3.7.5 (../../lib/webai.js) on CPU WASM — runs on every browser.
// Decoding: Unpadded single-text 192-token window keeping closing [SEP], sigmoid -> hierarchy clamp ->
//           piecewise-linear isotonic calibration -> hierarchy clamp -> threshold + parent reconciliation.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  applyZlmModerationPostprocess,
  ZLM_MAX_TOKENS,
  ZLM_POSTPROCESS_URL,
  ZLM_REVISION,
  ZLM_SIZE_MB,
} from "./firewall-core.mjs";

let tokenizer = null;
let model = null;
let TensorCtor = null;
let postConfig = null;
let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Content Moderation worker cancelled by dispose/reload epoch") {
  const err = new Error(message);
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

const lastProgressAt = new Map();
function postProgress(p, myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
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

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 500 * (i + 1)));
    }
  }
  throw lastErr;
}

async function fetchPostprocessCached() {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open("transformers-cache");
      const cached = await cache.match(ZLM_POSTPROCESS_URL);
      if (cached && cached.ok) return await cached.json();
      const res = await fetch(ZLM_POSTPROCESS_URL);
      if (!res.ok) throw new Error(`postprocess.json HTTP ${res.status}`);
      await cache.put(ZLM_POSTPROCESS_URL, res.clone());
      return await res.json();
    } catch {
      // Fall through to direct fetch when Cache Storage is unavailable
    }
  }
  const res = await fetch(ZLM_POSTPROCESS_URL);
  if (!res.ok) throw new Error(`postprocess.json HTTP ${res.status}`);
  return await res.json();
}

async function ensureLoaded(myLoadEpoch, myDisposeEpoch) {
  if (tokenizer && model && TensorCtor && postConfig) {
    return { tokenizer, model, Tensor: TensorCtor, postConfig, loadMs: 0 };
  }
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    const [tf, cfg] = await Promise.all([
      importWithRetry(TRANSFORMERS_URL),
      fetchPostprocessCached(),
    ]);
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    tf.env.allowLocalModels = false;

    const progress_callback = (p) => postProgress(p, myLoadEpoch, myDisposeEpoch);

    // Literal quoted repo IDs at from_pretrained call sites for static stage scanners.
    const tok = await tf.AutoTokenizer.from_pretrained(
      "zgpu-ai/zlm-v1-moderation-edge",
      {
        revision: ZLM_REVISION,
        progress_callback,
      },
    );
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const mdl = await tf.AutoModelForSequenceClassification.from_pretrained(
      "zgpu-ai/zlm-v1-moderation-edge",
      {
        device: "wasm",
        dtype: "q8",
        revision: ZLM_REVISION,
        session_options: { logSeverityLevel: 3 },
        progress_callback,
      },
    );
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await mdl.dispose?.();
      } catch {
        // Ignore teardown race
      }
      throw makeCancelledError();
    }

    tokenizer = tok;
    model = mdl;
    TensorCtor = tf.Tensor;
    postConfig = cfg;
    const loadMs = Math.round(performance.now() - t0);
    return { tokenizer, model, Tensor: TensorCtor, postConfig, loadMs };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

function encodeUnpadded(text, maxLength = ZLM_MAX_TOKENS) {
  let ids = Array.from(tokenizer(text).input_ids.data, Number);
  if (ids.length > maxLength) {
    // Keep closing [SEP] per zgpu-ai/zlm-v1-moderation-edge model card
    ids = [...ids.slice(0, maxLength - 1), ids[ids.length - 1]];
  }
  const toInt64 = (arr) =>
    new TensorCtor("int64", BigInt64Array.from(arr, BigInt), [1, arr.length]);
  return {
    input_ids: toInt64(ids),
    attention_mask: toInt64(ids.map(() => 1)),
    tokenCount: ids.length,
  };
}

async function scoreSingleText(text, myLoadEpoch, myDisposeEpoch) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const enc = encodeUnpadded(text, ZLM_MAX_TOKENS);
  const out = await model({
    input_ids: enc.input_ids,
    attention_mask: enc.attention_mask,
  });
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const raw = Array.from(out.logits.data, Number);
  let nanCount = 0;
  for (const v of raw) {
    if (!Number.isFinite(v)) nanCount += 1;
  }
  const calibrated = applyZlmModerationPostprocess(raw, postConfig);
  return {
    ...calibrated,
    tokenCount: enc.tokenCount,
    nanCount,
  };
}

async function analyzePayload(text, segments, myLoadEpoch, myDisposeEpoch) {
  await ensureLoaded(myLoadEpoch, myDisposeEpoch);
  const t0 = performance.now();
  let nanCount = 0;
  let totalTokens = 0;

  const fullScore = await scoreSingleText(text, myLoadEpoch, myDisposeEpoch);
  nanCount += fullScore.nanCount;
  totalTokens += fullScore.tokenCount;

  const segmentResults = [];
  for (const seg of segments) {
    const res = await scoreSingleText(seg.text, myLoadEpoch, myDisposeEpoch);
    nanCount += res.nanCount;
    totalTokens += res.tokenCount;
    segmentResults.push({
      id: seg.id,
      start: seg.start,
      end: seg.end,
      text: seg.text,
      unsafeScore: res.unsafeScore,
      flagged: res.flagged,
      activeCategories: res.activeCategories,
      categoryScores: res.categoryScores,
      tokenCount: res.tokenCount,
    });
  }

  // Merge worst-case calibrated category scores across full payload + individual segments
  const mergedCategoryScores = { ...fullScore.categoryScores };
  let effectiveUnsafeScore = fullScore.unsafeScore;
  for (const s of segmentResults) {
    if (s.unsafeScore > effectiveUnsafeScore) effectiveUnsafeScore = s.unsafeScore;
    for (const [cat, score] of Object.entries(s.categoryScores)) {
      if (score > (mergedCategoryScores[cat] ?? 0)) {
        mergedCategoryScores[cat] = score;
      }
    }
  }

  return {
    full: fullScore,
    segments: segmentResults,
    effectiveUnsafeScore: Number(effectiveUnsafeScore.toFixed(4)),
    mergedCategoryScores,
    defaultBinaryThreshold: postConfig.thresholds.binary,
    categoryThresholds: postConfig.thresholds,
    hierarchy: postConfig.hierarchy,
    postVersion: postConfig.version,
    totalTokens,
    nanCount,
    ms: Math.round(performance.now() - t0),
    device: "wasm",
    dtype: "q8",
    modelId: "zgpu-ai/zlm-v1-moderation-edge",
    revision: ZLM_REVISION,
  };
}

async function disposeResources() {
  const prevModel = model;
  model = null;
  tokenizer = null;
  TensorCtor = null;
  loadPromise = null;
  if (prevModel && typeof prevModel.dispose === "function") {
    try {
      await prevModel.dispose();
    } catch {
      // Ignore already-disposed session
    }
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeResources();
      post({ type: "disposed" });
    });
    return;
  }

  if (msg.type === "load") {
    const myLoad = ++loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const res = await ensureLoaded(myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({
          type: "ready",
          device: "wasm",
          dtype: "q8",
          sizeMB: ZLM_SIZE_MB,
          postVersion: res.postConfig?.version || "multitask-v6",
          modelId: "zgpu-ai/zlm-v1-moderation-edge",
          revision: ZLM_REVISION,
          loadMs: res.loadMs ?? 0,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id, message: String(err?.message || err) });
      }
    });
    return;
  }

  if (msg.type === "analyze") {
    const myLoad = loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const result = await analyzePayload(
          String(msg.text || ""),
          Array.isArray(msg.segments) ? msg.segments : [],
          myLoad,
          myDispose,
        );
        assertEpoch(myLoad, myDispose);
        post({ type: "result", id: msg.id, ...result });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id, message: String(err?.message || err) });
      }
    });
  }
});
