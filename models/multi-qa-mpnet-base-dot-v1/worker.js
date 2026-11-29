// multi-qa-mpnet-base-dot-v1 Web Worker — off-main-thread 768-d QA dot-product embeddings via
// shared ../../lib/webai.js (shared Transformers.js 3.7.5 pin, CPU WASM q8, 110.80 MB total download).
//
// Upstream: sentence-transformers/multi-qa-mpnet-base-dot-v1 (Apache-2.0, MPNetForMaskedLM 12L/768-d)
// ONNX:     Xenova/multi-qa-mpnet-base-dot-v1 (onnx/model_quantized.onnx, 110,086,121 B + 710,944 B tokenizer + 957 B configs)
// Task:     sentence-similarity via pipeline("feature-extraction", "Xenova/multi-qa-mpnet-base-dot-v1", { device: "wasm", dtype: "q8" })
// Pooling:  1_Pooling/config.json -> pooling_mode_cls_token: true, pooling_mode_mean_tokens: false, normalize: false (dot-product)
//
// Lifecycle guarantees:
// - Strict FIFO opQueue serialization across load / embed / dispose.
// - Synchronous reqDispose capture before enqueueOp on every load/embed message.
// - Single synchronous disposeEpoch advance inside type === "dispose" only.
// - err.cancelledByEpoch / err.isDisposed suppression + genuine pipe.dispose?.() teardown.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  analyzeTokenBudget,
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_POSITION_EMBEDDINGS,
  MAX_SEQ_LENGTH,
  NORMALIZE,
  POOLING,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./multi-qa-mpnet-core.mjs";

let pipe = null;
let loadPromise = null;
let device = "wasm";
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelledError(reason = "Operation cancelled by dispose or newer load") {
  const err = new Error(reason);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - (lastProgressAt.get(key) || 0) >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

/** Coalesced Transformers.js feature-extraction pipeline loader with epoch-safe disposal. */
async function ensureLoaded(reqDispose) {
  if (reqDispose !== disposeEpoch) throw makeCancelledError();
  if (pipe) return pipe;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = reqDispose;
    loadPromise = (async () => {
      const { pipeline, env } = await import(TRANSFORMERS_URL);
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        throw makeCancelledError();
      }
      env.allowLocalModels = false;
      const loaded = await pipeline("feature-extraction", "Xenova/multi-qa-mpnet-base-dot-v1", {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) postProgress(p);
        },
      });
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await loaded.dispose?.();
        } catch {
          // Ignore teardown error on cancelled load.
        }
        throw makeCancelledError();
      }
      pipe = loaded;
      device = "wasm";
      return pipe;
    })().catch((err) => {
      loadPromise = null;
      throw err;
    });
  }
  const resolved = await loadPromise;
  if (reqDispose !== disposeEpoch || !pipe) throw makeCancelledError();
  return resolved;
}

function vocabToken(tokenizer, id) {
  const vocab = tokenizer?.model?.vocab;
  if (Array.isArray(vocab) && vocab[id] != null) return String(vocab[id]);
  if (typeof tokenizer?.model?.convert_ids_to_tokens === "function") {
    const res = tokenizer.model.convert_ids_to_tokens([id]);
    if (res && res[0] != null) return String(res[0]);
  }
  try {
    return tokenizer.decode([id], { skip_special_tokens: false });
  } catch {
    return String(id);
  }
}

/**
 * Exact MPNet WordPiece token accounting + optional token-budget truncation (up to 512 content tokens).
 */
function prepareTexts(texts, maxTokens, inspectTokens) {
  const tokenizer = pipe.tokenizer;
  const limit = Number.isFinite(Number(maxTokens)) && Number(maxTokens) >= 8
    ? Math.min(MAX_SEQ_LENGTH, Math.floor(Number(maxTokens)))
    : MAX_SEQ_LENGTH;

  const prepared = [];
  const tokenCounts = [];
  const usedTokenCounts = [];
  const overLimitFlags = [];
  const tokens = [];

  for (const str of texts) {
    const enc = tokenizer(str, { truncation: false, padding: false });
    const ids = Array.from(enc.input_ids?.data || [], Number);
    tokenCounts.push(ids.length);
    overLimitFlags.push(ids.length > MAX_SEQ_LENGTH);
    usedTokenCounts.push(Math.min(ids.length, limit));

    if (ids.length > limit && limit < MAX_SEQ_LENGTH) {
      const keep = ids.slice(1, Math.max(1, limit - 1));
      prepared.push(tokenizer.decode(keep, { skip_special_tokens: true }).trim() || str);
    } else {
      prepared.push(str);
    }

    if (inspectTokens) {
      const capped = ids.slice(0, Math.min(ids.length, 600));
      tokens.push(capped.map((id) => ({ id, t: vocabToken(tokenizer, id) })));
    }
  }

  return {
    prepared,
    tokenCounts,
    usedTokenCounts,
    overLimitFlags,
    tokens,
    limit,
  };
}

/** Off-main-thread 768-d embedding pass defaulting to canonical CLS pooling + normalize:false. */
async function runEmbed({
  id,
  texts = [],
  pooling = POOLING,
  normalize = NORMALIZE,
  maxTokens = MAX_SEQ_LENGTH,
  inspectTokens = false,
  reqDispose,
}) {
  if (reqDispose !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelledError();
  }

  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  if (!list.length) {
    throw new Error("Provide at least one non-empty text to embed.");
  }

  const poolMode = pooling === "mean" ? "mean" : "cls";
  const doNormalize = Boolean(normalize);
  const t0 = performance.now();
  const prep = prepareTexts(list, maxTokens, inspectTokens);

  const out = await pipe(prep.prepared, { pooling: poolMode, normalize: doNormalize });
  if (reqDispose !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelledError();
  }

  const dim = out.dims[out.dims.length - 1] || EMBEDDING_DIM;
  const embeddings = [];
  const norms = [];
  for (let i = 0; i < list.length; i++) {
    const vec = Array.from(out.data.subarray(i * dim, (i + 1) * dim));
    embeddings.push(vec);
    norms.push(l2Norm(vec));
  }

  const ms = Math.round((performance.now() - t0) * 10) / 10;
  const tokenBudget = analyzeTokenBudget(prep.tokenCounts);

  post({
    type: "result",
    id,
    texts: list,
    embeddings,
    norms,
    nanCount: countNonFinite(...embeddings),
    tokenCounts: prep.tokenCounts,
    usedTokenCounts: prep.usedTokenCounts,
    overLimitFlags: prep.overLimitFlags,
    tokenBudget,
    tokens: prep.tokens,
    maxTokens: prep.limit,
    pooling: poolMode,
    normalized: doNormalize,
    dim,
    ms,
    device,
    dtype: WASM_DTYPE,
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
      // Ignore disposal errors on teardown.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(() => handleDispose());
    } else if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(async () => {
        if (reqDispose !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded(reqDispose);
        if (reqDispose !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device,
          dtype: WASM_DTYPE,
          sizeMB: WASM_SIZE_MB,
          pooling: POOLING,
          normalize: NORMALIZE,
          dim: EMBEDDING_DIM,
          maxTokens: MAX_SEQ_LENGTH,
          maxPositionEmbeddings: MAX_POSITION_EMBEDDINGS,
        });
      });
    } else if (type === "embed") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => runEmbed({ ...data, reqDispose }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
