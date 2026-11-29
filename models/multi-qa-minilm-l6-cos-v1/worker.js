// Multi-QA MiniLM-L6-cos-v1 Web Worker — off-main-thread 384-d question/answer embeddings.
//
// Upstream: sentence-transformers/multi-qa-MiniLM-L6-cos-v1 (Apache-2.0, 215M QA pairs)
// ONNX:     Xenova/multi-qa-MiniLM-L6-cos-v1 (onnx/model_quantized.onnx, 22.97 MB q8, WASM)
// Pooling:  mean pooling over the attention mask + L2 normalisation (the model card's contract),
//           so cosine similarity == dot product for every vector this worker returns.
// Runtime:  shared Transformers.js 3.7.5 via TRANSFORMERS_URL from lib/webai.js (no local pin).
//
// Lifecycle guarantees:
// - Separate loadEpoch / disposeEpoch counters; cancelled work is tagged cancelledByEpoch and never
//   surfaces as a page error after Release from memory.
// - Strict FIFO opQueue serialisation of load / embed / dispose on the single ONNX session.
// - pipe.dispose?.() on Release (Cache Storage weights stay; transformers.js owns its cache).

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";
import { countNonFinite, EMBEDDING_DIM, l2Norm, MAX_TOKENS, POOLING, WASM_DTYPE, WASM_SIZE_MB } from "./qa-embed-core.mjs";

let pipe = null;
let loadPromise = null;
let device = "wasm";
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError() {
  const err = new Error("Operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  return err;
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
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

/** Coalesced Transformers.js feature-extraction loader with epoch-safe cleanup. */
async function ensureLoaded() {
  if (pipe) return pipe;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      const { pipeline, env } = await import(TRANSFORMERS_URL);
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
      env.allowLocalModels = false;
      const loaded = await pipeline("feature-extraction", "Xenova/multi-qa-MiniLM-L6-cos-v1", {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) postProgress(p);
        },
      });
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await loaded.dispose?.();
        } catch { /* ignore */ }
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
  return loadPromise;
}

function vocabToken(tokenizer, id) {
  const vocab = tokenizer?.model?.vocab;
  if (Array.isArray(vocab) && vocab[id] != null) return String(vocab[id]);
  try {
    return tokenizer.decode([id], { skip_special_tokens: false });
  } catch {
    return String(id);
  }
}

/**
 * Exact WordPiece accounting per text. When `maxTokens` < 512 the text is cut to that budget by
 * decoding the kept content ids (so the truncation inspector embeds exactly what fits); otherwise
 * the pipeline's own 512-token truncation applies.
 */
function prepareTexts(texts, maxTokens, inspectTokens) {
  const tokenizer = pipe.tokenizer;
  const limit = Number.isFinite(maxTokens) && maxTokens >= 8 ? Math.min(MAX_TOKENS, Math.floor(maxTokens)) : MAX_TOKENS;
  const prepared = [];
  const tokenCounts = [];
  const usedTokenCounts = [];
  const truncatedFlags = [];
  const tokens = [];
  for (const str of texts) {
    const enc = tokenizer(str, { truncation: false, padding: false });
    const ids = Array.from(enc.input_ids?.data || [], Number);
    tokenCounts.push(ids.length);
    const truncated = ids.length > limit;
    truncatedFlags.push(truncated);
    usedTokenCounts.push(Math.min(ids.length, limit));
    if (truncated && limit < MAX_TOKENS) {
      const keep = ids.slice(1, limit - 1);
      prepared.push(tokenizer.decode(keep, { skip_special_tokens: true }).trim() || str);
    } else {
      prepared.push(str);
    }
    if (inspectTokens) {
      tokens.push(ids.slice(0, Math.min(ids.length, 600)).map((id) => ({ id, t: vocabToken(tokenizer, id) })));
    }
  }
  return { prepared, tokenCounts, usedTokenCounts, truncatedFlags, tokens, limit };
}

async function runEmbed({ id, texts = [], maxTokens = null, normalize = true, inspectTokens = false, reqDisposeEpoch }) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();

  const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [];
  if (!list.length) throw new Error("Nothing to embed — provide at least one non-empty text.");

  const t0 = performance.now();
  const prep = prepareTexts(list, maxTokens, inspectTokens);
  // Model-card contract: mean pooling over real tokens + L2 normalisation.
  const out = await pipe(prep.prepared, { pooling: "mean", normalize: normalize !== false });
  if (myLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();

  const dim = out.dims[out.dims.length - 1] || EMBEDDING_DIM;
  const embeddings = [];
  const norms = [];
  for (let i = 0; i < list.length; i++) {
    const vec = Array.from(out.data.subarray(i * dim, (i + 1) * dim));
    embeddings.push(vec);
    norms.push(l2Norm(vec));
  }
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  post({
    type: "result",
    id,
    texts: list,
    embeddings,
    norms,
    nanCount: countNonFinite(...embeddings),
    tokenCounts: prep.tokenCounts,
    usedTokenCounts: prep.usedTokenCounts,
    truncatedFlags: prep.truncatedFlags,
    tokens: prep.tokens,
    maxTokens: prep.limit,
    normalized: normalize !== false,
    dim,
    ms,
    device,
    dtype: WASM_DTYPE,
    pooling: POOLING,
  });
}

async function handleDispose() {
  const old = pipe;
  pipe = null;
  loadPromise = null;
  if (old) {
    try {
      await old.dispose?.();
    } catch { /* ignore */ }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Advance both epochs synchronously so in-flight load/embed abort before teardown.
      disposeEpoch++;
      loadEpoch++;
      await enqueueOp(() => handleDispose());
    } else if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded();
        if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({ type: "ready", device, dtype: WASM_DTYPE, sizeMB: WASM_SIZE_MB, pooling: POOLING, dim: EMBEDDING_DIM, maxTokens: MAX_TOKENS });
      });
    } else if (type === "embed") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => runEmbed({ ...data, reqDisposeEpoch }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
