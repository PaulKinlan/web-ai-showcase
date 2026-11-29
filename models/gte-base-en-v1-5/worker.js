// Alibaba-NLP/gte-base-en-v1.5 Web Worker — off-main-thread 8K-context 768-d embeddings
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 146.54 MB).
//
// Upstream / ONNX: Alibaba-NLP/gte-base-en-v1.5 (Apache-2.0, ~137M params, GteModel, RoPE 8,192)
// File loaded:     onnx/model_quantized.onnx (146,540,971 bytes = 146.54 MB decimal)
// Pooling:         1_Pooling/config.json -> pooling_mode_cls_token: true -> pooling: "cls",
//                  normalize: true -> [N, 768] L2-normalized float32 vectors.

import { loadPipeline } from "../../lib/webai.js";
import {
  countNonFinite,
  EMBEDDING_DIM,
  l2Norm,
  MAX_CONTEXT_TOKENS,
  POOLING,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./gte-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, embed, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message = "Operation cancelled by dispose or newer load") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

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

async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Load cancelled before start by dispose");
  }

  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxContextTokens: MAX_CONTEXT_TOKENS,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxContextTokens: MAX_CONTEXT_TOKENS,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    // Literal quoted model ID at loadPipeline call site (statically extractable stage contract).
    const loaded = await loadPipeline({
      task: "feature-extraction",
      model: "Alibaba-NLP/gte-base-en-v1.5",
      backend: "wasm",
      dtype: "q8",
      onProgress: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loaded.pipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    if (loaded.pipe?.tokenizer) {
      loaded.pipe.tokenizer.model_max_length = MAX_CONTEXT_TOKENS;
    }

    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return pipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        pooling: POOLING,
        dim: EMBEDDING_DIM,
        maxContextTokens: MAX_CONTEXT_TOKENS,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

/**
 * Inspect exact WordPiece token counts via pipe.tokenizer so every route reports
 * real token lengths and truncation status against the active maxLength ceiling.
 */
function inspectTokenCounts(texts, maxLength = MAX_CONTEXT_TOKENS) {
  const tokenizer = pipe?.tokenizer;
  const tokenCounts = [];
  const truncatedFlags = [];

  for (const raw of texts) {
    const str = String(raw ?? "");
    if (!tokenizer) {
      tokenCounts.push(0);
      truncatedFlags.push(false);
      continue;
    }
    try {
      const encoded = tokenizer(str, { truncation: false, padding: false });
      const count = encoded?.input_ids?.data?.length ?? 0;
      tokenCounts.push(count);
      truncatedFlags.push(count > maxLength);
    } catch {
      tokenCounts.push(0);
      truncatedFlags.push(false);
    }
  }

  return { tokenCounts, truncatedFlags };
}

/**
 * Run Alibaba-NLP/gte-base-en-v1.5 feature-extraction with CLS pooling + L2 norm.
 * Captures synchronous reqDispose before enqueueOp and myLoadEpoch after ensureLoaded().
 */
async function embed({
  id,
  texts = [],
  maxLength = MAX_CONTEXT_TOKENS,
  pooling = POOLING,
  reqDispose = disposeEpoch,
}) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Embed cancelled before load by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }

  const effectivePooling = pooling === "mean" ? "mean" : "cls";
  const effectiveMaxLength = Math.max(
    16,
    Math.min(
      MAX_CONTEXT_TOKENS,
      Number.isFinite(Number(maxLength)) ? Math.floor(Number(maxLength)) : MAX_CONTEXT_TOKENS,
    ),
  );

  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  if (list.length === 0) {
    post({
      type: "result",
      id,
      texts: [],
      embeddings: [],
      postNorms: [],
      tokenCounts: [],
      truncatedFlags: [],
      nanCount: 0,
      dim: EMBEDDING_DIM,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
      pooling: effectivePooling,
      maxLength: effectiveMaxLength,
    });
    return;
  }

  const t0 = performance.now();
  const { tokenCounts, truncatedFlags } = inspectTokenCounts(list, effectiveMaxLength);

  // Set tokenizer.model_max_length explicitly (tokenizer_config.json sets max_length=512 /
  // model_max_length=32768 while config.json max_position_embeddings is 8192).
  if (pipe.tokenizer) {
    pipe.tokenizer.model_max_length = effectiveMaxLength;
  }

  // Alibaba-NLP/gte-base-en-v1.5 contract (1_Pooling/config.json): cls pooling + L2 norm -> [N, 768].
  const out = await pipe(list, {
    pooling: effectivePooling,
    normalize: true,
  });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Embed result discarded after dispose or reload");
  }

  const dim = out.dims[out.dims.length - 1] || EMBEDDING_DIM;
  const flat = out.data;
  const embeddings = [];
  const postNorms = [];
  let nanCount = 0;

  for (let i = 0; i < list.length; i++) {
    const vec = Array.from(flat.subarray(i * dim, (i + 1) * dim));
    nanCount += countNonFinite(vec);
    embeddings.push(vec);
    postNorms.push(l2Norm(vec));
  }

  const ms = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "result",
    id,
    texts: list,
    embeddings,
    postNorms,
    tokenCounts,
    truncatedFlags,
    nanCount,
    dim,
    ms,
    device,
    dtype: WASM_DTYPE,
    pooling: effectivePooling,
    maxLength: effectiveMaxLength,
  });
}

self.addEventListener("message", (e) => {
  const msg = e.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "load") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await ensureLoaded({ emitReady: true, reqDispose });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "embed") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await embed({
          id: msg.id,
          texts: msg.texts,
          maxLength: msg.maxLength,
          pooling: msg.pooling,
          reqDispose,
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeLoaded();
      post({ type: "disposed" });
    });
  }
});
