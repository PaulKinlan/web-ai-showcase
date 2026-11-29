// Stage 2 Cross-Lingual Semantic Fidelity Web Worker for /models/opus-mt-en-romance/multi-model/
// Off-main-thread feature extraction via shared ../../lib/webai.js
// (Transformers.js 3.7.5, CPU WASM q8, 118 MB).
//
// Upstream: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0)
// ONNX:     Xenova/paraphrase-multilingual-MiniLM-L12-v2
// API:      pipeline("feature-extraction", "Xenova/paraphrase-multilingual-MiniLM-L12-v2", { device: "wasm", dtype: "q8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  cosineSimilarity,
  l2Normalize,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
} from "./romance-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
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
      // Ignore disposal errors during teardown.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors during teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Embed model load cancelled by dispose before start");
  }
  if (pipe) {
    if (emitReady) post({ type: "ready", device, dtype: STAGE2_DTYPE, sizeMB: STAGE2_SIZE_MB, dim: STAGE2_DIM });
    return pipe;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Embed model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) post({ type: "ready", device, dtype: STAGE2_DTYPE, sizeMB: STAGE2_SIZE_MB, dim: STAGE2_DIM });
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Embed model load cancelled before pipeline init");
    }

    const loadedPipe = await pipeline("feature-extraction", "Xenova/paraphrase-multilingual-MiniLM-L12-v2", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Embed model load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({ type: "ready", device, dtype: STAGE2_DTYPE, sizeMB: STAGE2_SIZE_MB, dim: STAGE2_DIM });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function scoreFidelity({ id, sourceText, items = [], reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Fidelity audit cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Fidelity audit cancelled by dispose or reload");
  }

  const cleanSource = String(sourceText ?? "").trim();
  const validItems = (Array.isArray(items) ? items : []).map((it) => ({
    code: String(it?.code ?? ""),
    name: String(it?.name ?? ""),
    translation: String(it?.translation ?? "").trim(),
  }));

  const texts = [cleanSource, ...validItems.map((it) => it.translation)];
  const t0 = performance.now();
  const out = await pipe(texts, { pooling: "mean", normalize: false });
  const ms = Math.max(1, Math.round(performance.now() - t0));

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Fidelity result discarded after dispose or reload");
  }

  const dims = out?.dims || [];
  const dim = Number(dims[dims.length - 1]) || STAGE2_DIM;
  const flat = Array.from(out?.data || [], Number);

  let nanCount = 0;
  const vectors = [];
  const rawNorms = [];
  for (let i = 0; i < texts.length; i++) {
    const slice = flat.slice(i * dim, (i + 1) * dim).map((v) => {
      if (!Number.isFinite(v)) {
        nanCount += 1;
        return 0;
      }
      return v;
    });
    let sumSq = 0;
    for (const v of slice) sumSq += v * v;
    rawNorms.push(Math.round(Math.sqrt(sumSq) * 1000) / 1000);
    vectors.push(l2Normalize(slice));
  }

  const srcVec = vectors[0] || [];
  const scores = validItems.map((it, idx) => {
    const tgtVec = vectors[idx + 1] || [];
    const cosine = cosineSimilarity(srcVec, tgtVec);
    return {
      code: it.code,
      name: it.name,
      translation: it.translation,
      cosine,
      rawNorm: rawNorms[idx + 1] ?? 0,
      vector: tgtVec,
    };
  });

  post({
    type: "fidelityResult",
    id,
    dim,
    sourceNorm: rawNorms[0] ?? 0,
    scores,
    nanCount,
    ms,
    device,
    dtype: STAGE2_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "scoreFidelity") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        scoreFidelity({
          id,
          sourceText: data.sourceText,
          items: data.items,
          reqDisposeEpoch,
        }),
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id,
      message: String(err?.message ?? err),
    });
  }
});
