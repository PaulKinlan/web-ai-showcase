// Redpen Desk — Stage 1 AI-Slop Token-Classification Web Worker
// Model:   dempfi/redpen-slop-11m (11.1M BERT 4-layer token classifier, 44.52 MB fp32, CC-BY-NC-4.0)
// Runtime: Shared Transformers.js 3.7.5 (../../lib/webai.js) on CPU WASM
// Runs strictly off the main thread with FIFO op queuing, epoch-safe disposal, and 0 NaN checks.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  alignWordPieceTokens,
  REDPEN_MAX_TOKENS,
  REDPEN_MODEL_ID,
  REDPEN_REVISION,
  splitSentencesWithOffsets,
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

function makeCancelledError() {
  const err = new Error("Redpen worker operation cancelled by dispose/reload epoch");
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
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 600 * (i + 1)));
    }
  }
  throw lastErr;
}

async function ensureLoaded(myLoadEpoch, myDisposeEpoch) {
  if (tokenizer && model) return { tokenizer, model };
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    const tf = await importWithRetry(TRANSFORMERS_URL);
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    tf.env.allowLocalModels = false;

    const progress_callback = (p) => {
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
      post({ type: "progress", p });
    };

    const tok = await tf.AutoTokenizer.from_pretrained("dempfi/redpen-slop-11m", {
      revision: REDPEN_REVISION,
      progress_callback,
    });
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const mdl = await tf.AutoModelForTokenClassification.from_pretrained("dempfi/redpen-slop-11m", {
      device: "wasm",
      dtype: "fp32",
      revision: REDPEN_REVISION,
      progress_callback,
    });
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
    const loadMs = Math.round(performance.now() - t0);
    return { tokenizer, model, loadMs };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

async function analyzeManuscript(text, myLoadEpoch, myDisposeEpoch) {
  await ensureLoaded(myLoadEpoch, myDisposeEpoch);
  const sentences = splitSentencesWithOffsets(text);
  const t0 = performance.now();
  const vocab = tokenizer.model?.vocab || [];
  let nanCount = 0;
  let totalTokensScored = 0;
  const analyzedSentences = [];

  for (const sent of sentences) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    const encoded = tokenizer(sent.text, {
      return_tensors: "pt",
      truncation: true,
      max_length: REDPEN_MAX_TOKENS,
    });
    const out = await model(encoded);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const logits = out.logits;
    const [, seqLen, numLabels] = logits.dims;
    const data = logits.data;
    const inputIds = Array.from(encoded.input_ids.data, (v) => Number(v));

    const rawTokens = [];
    let maxSlopProb = 0;
    for (let i = 0; i < seqLen; i++) {
      const l0 = data[i * numLabels];
      const l1 = data[i * numLabels + 1];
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
        if (pSlop > maxSlopProb) maxSlopProb = pSlop;
        rawTokens.push({ tok, pSlop });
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

  return {
    sentences: analyzedSentences,
    totalTokensScored,
    nanCount,
    ms: Math.round(performance.now() - t0),
    modelId: "dempfi/redpen-slop-11m",
    revision: REDPEN_REVISION,
  };
}

async function disposeResources() {
  disposeEpoch += 1;
  loadEpoch += 1;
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

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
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
          modelId: "dempfi/redpen-slop-11m",
          revision: REDPEN_REVISION,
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
        const result = await analyzeManuscript(String(msg.text || ""), myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({ type: "result", id: msg.id, ...result });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id, message: String(err?.message || err) });
      }
    });
  }
});
