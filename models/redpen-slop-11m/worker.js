// Redpen Slop 11M Web Worker — off-main-thread AI-slop phrase & token probability inference.
//
// Model:   dempfi/redpen-slop-11m (11.1M 4-layer uncased BERT, 44.52 MB fp32 ONNX / 45.23 MB total, CC-BY-NC-4.0)
// Runtime: Shared Transformers.js 3.7.5 pin via ../../lib/webai.js (CPU WASM, zero local override)
// I/O:     Feeds one sentence per forward pass (<= 128 tokens per model card), computes per-token
//          [clean, slop] logits & softmax probabilities with 0 NaN checks, and aligns WordPiece tokens.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  alignWordPieceTokens,
  DEVICE,
  DTYPE,
  MAX_TOKENS,
  REVISION,
  SIZE_MB,
  splitSentencesWithOffsets,
  VERIFIED_TOTAL_BYTES,
} from "./redpen-core.mjs";

let tokenizer = null;
let model = null;
let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Redpen worker operation cancelled by dispose/reload epoch") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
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

async function disposeResources() {
  const mdl = model;
  model = null;
  tokenizer = null;
  loadPromise = null;
  if (mdl && typeof mdl.dispose === "function") {
    try {
      await mdl.dispose();
    } catch {
      // Ignore already-disposed session
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("Load cancelled by dispose before start");
  }
  if (tokenizer && model) {
    if (emitReady) {
      post({
        type: "ready",
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        verifiedBytes: VERIFIED_TOTAL_BYTES,
        revision: REVISION,
        loadMs: 0,
      });
    }
    return { tok: tokenizer, session: model, loadMs: 0 };
  }
  if (loadPromise) {
    const existing = await loadPromise;
    if (reqDisposeEpoch !== disposeEpoch || !tokenizer || !model) {
      throw makeCancelledError("Coalesced load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        verifiedBytes: VERIFIED_TOTAL_BYTES,
        revision: REVISION,
        loadMs: existing.loadMs ?? 0,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    const tf = await importWithRetry(TRANSFORMERS_URL);
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    tf.env.allowLocalModels = false;

    const progress_callback = (p) => {
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
      postProgress(p);
    };

    // Literal quoted model IDs for static currency and stage-adoption scanners.
    const tok = await tf.AutoTokenizer.from_pretrained("dempfi/redpen-slop-11m", {
      revision: REVISION,
      progress_callback,
    });
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const mdl = await tf.AutoModelForTokenClassification.from_pretrained("dempfi/redpen-slop-11m", {
      device: "wasm",
      dtype: "fp32",
      revision: REVISION,
      progress_callback,
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await mdl.dispose?.();
      } catch {
        // Ignore teardown race
      }
      throw makeCancelledError("Load cancelled by dispose or newer load");
    }

    tokenizer = tok;
    model = mdl;
    const loadMs = Math.round(performance.now() - t0);
    return { tok, session: mdl, loadMs };
  })();

  loadPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !model || !tokenizer) {
      throw makeCancelledError("Load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: SIZE_MB,
        verifiedBytes: VERIFIED_TOTAL_BYTES,
        revision: REVISION,
        loadMs: resolved.loadMs ?? 0,
      });
    }
    return resolved;
  } finally {
    if (loadPromise === task) {
      loadPromise = null;
    }
  }
}

async function analyzeText({ id, text, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("Analysis cancelled by dispose before start");
  }
  if (!tokenizer || !model) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const sourceText = String(text ?? "");
  const sentences = splitSentencesWithOffsets(sourceText);
  const t0 = performance.now();
  const vocab = tokenizer.model?.vocab || [];

  let nanCount = 0;
  let totalTokensScored = 0;
  let subwordSplits = 0;
  let truncatedSentences = 0;
  const analyzedSentences = [];
  const rawFrames = [];

  for (const sent of sentences) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    const encoded = tokenizer(sent.text, {
      return_tensors: "pt",
      truncation: true,
      max_length: MAX_TOKENS,
    });
    const out = await model(encoded);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const logits = out.logits;
    const [, seqLen, numLabels] = logits.dims;
    const data = logits.data;
    const inputIds = Array.from(encoded.input_ids.data, (v) => Number(v));
    if (seqLen >= MAX_TOKENS) truncatedSentences += 1;

    const rawTokens = [];
    let maxSlopProb = 0;

    for (let i = 0; i < seqLen; i++) {
      const l0 = Number(data[i * numLabels]);
      const l1 = Number(data[i * numLabels + 1]);
      if (!Number.isFinite(l0) || !Number.isFinite(l1)) {
        nanCount += 1;
        continue;
      }
      const m = Math.max(l0, l1);
      const e0 = Math.exp(l0 - m);
      const e1 = Math.exp(l1 - m);
      const pSlop = e1 / (e0 + e1);
      const tok = vocab[inputIds[i]] ?? tokenizer.decode([inputIds[i]], { skip_special_tokens: false });
      if (tok !== "[CLS]" && tok !== "[SEP]" && tok !== "[PAD]") {
        const isSubword = tok.startsWith("##");
        if (isSubword) subwordSplits += 1;
        if (pSlop > maxSlopProb) maxSlopProb = pSlop;
        const margin = Number((l1 - l0).toFixed(4));
        rawTokens.push({
          tok,
          pSlop,
          l0: Number(l0.toFixed(4)),
          l1: Number(l1.toFixed(4)),
          margin,
        });
        rawFrames.push({
          sentenceId: sent.id,
          index: totalTokensScored,
          tokenId: inputIds[i],
          token: tok,
          isSubword,
          l0: Number(l0.toFixed(4)),
          l1: Number(l1.toFixed(4)),
          margin,
          pSlop: Number(pSlop.toFixed(4)),
        });
        totalTokensScored += 1;
      }
    }

    const aligned = alignWordPieceTokens(sent.text, rawTokens, sent.start);
    analyzedSentences.push({
      id: sent.id,
      paragraphIndex: sent.paragraphIndex,
      start: sent.start,
      end: sent.end,
      text: sent.text,
      maxSlopProb: Number(maxSlopProb.toFixed(4)),
      tokens: aligned,
    });
  }

  const inferMs = Math.max(1, Math.round(performance.now() - t0));

  post({
    type: "result",
    id,
    text: sourceText,
    sentences: analyzedSentences,
    rawFrames,
    totalTokensScored,
    subwordSplits,
    truncatedSentences,
    nanCount,
    inferMs,
    device: DEVICE,
    dtype: DTYPE,
    revision: REVISION,
  });
}

self.addEventListener("message", async (event) => {
  const msg = event.data || {};
  const { type, id } = msg;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeResources();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "analyze") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => analyzeText({ id, text: msg.text, reqDisposeEpoch }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message || err),
    });
  }
});
