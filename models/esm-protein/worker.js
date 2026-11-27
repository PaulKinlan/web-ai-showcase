// Protein language model worker — runs ESM-2 (a masked language model for PROTEINS) off the main thread.
// Instead of words, its "language" is amino acids: given a protein sequence, it predicts which residue
// belongs at a position, having learned the grammar of real proteins from millions of sequences. This is
// the family behind protein structure/variant-effect models (ESMFold, ESM-1v).
//
// Model: Xenova/esm2_t6_8M_UR50D — the tiny (8M-param) ESM-2 from Meta, task fill-mask, WASM, q8 (~8 MB).
// The weights are MIT (base facebook/esm2_t6_8M_UR50D). DISTINCT from the built natural-language fill-mask
// demos (BERT etc.): this is a different MODALITY — biology, not text.
//
// WHY THE LOW-LEVEL PATH (not the fill-mask pipeline): the ESM tokenizer here doesn't expose mask_token
// where transformers.js's FillMaskPipeline looks, so the pipeline throws "Mask token (null) not found". We
// run AutoModelForMaskedLM directly, place the mask ourselves, and softmax the logits at that position.
// Nothing leaves the tab.

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";

const MODEL_ID = "Xenova/esm2_t6_8M_UR50D";
const AMINO = "ACDEFGHIKLMNPQRSTVWY"; // the 20 standard amino acids
const AMINO_LIST = AMINO.split("");

let tokenizer = null;
let model = null;
let maskId = null;
let aaIds = null;
let loadPromise = null;
let inferChain = Promise.resolve();
let activeJobId = 0;

function post(msg) {
  self.postMessage(msg);
}

function logSoftmax(arr) {
  const max = Math.max(...arr);
  const shifted = arr.map((v) => v - max);
  const logZ = Math.log(shifted.reduce((sum, v) => sum + Math.exp(v), 0));
  const logProbs = shifted.map((v) => v - logZ);
  const probs = logProbs.map((lp) => Math.exp(lp));
  return { probs, logProbs };
}

async function ensureLoaded() {
  if (model) return;
  if (!loadPromise) {
    loadPromise = (async () => {
      const mod = await import(TRANSFORMERS_URL);
      const { AutoTokenizer, AutoModelForMaskedLM, env } = mod;
      env.allowLocalModels = false;
      tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, {
        progress_callback: (p) => post({ type: "progress", p }),
      });
      model = await AutoModelForMaskedLM.from_pretrained(MODEL_ID, {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => post({ type: "progress", p }),
      });
      maskId = tokenizer.mask_token_id ?? tokenizer.model?.tokens_to_ids?.get("<mask>") ?? 32;
      aaIds = Object.fromEntries(
        AMINO_LIST.map((aa) => [
          aa,
          tokenizer.model?.tokens_to_ids?.get(aa) ?? Number(tokenizer.encode(aa)[1]),
        ]),
      );
    })().catch((err) => {
      loadPromise = null;
      tokenizer = null;
      model = null;
      maskId = null;
      aaIds = null;
      throw err;
    });
  }
  await loadPromise;
}

// Run ESM-2 with residue `pos` masked → normalized 20-AA probs and logProbs at the mask position.
async function maskedLogits(seq, pos, { insertMask = false } = {}) {
  const chars = seq.split("");
  if (insertMask) {
    chars.splice(pos, 0, "<mask>");
  } else {
    chars[pos] = "<mask>";
  }
  const enc = await tokenizer(chars.join(""));
  const ids = Array.from(enc.input_ids.data, Number);
  const mpos = ids.indexOf(maskId);
  if (mpos < 0) throw new Error("Mask token was not found in tokenized protein sequence");
  const { logits } = await model(enc);
  const V = logits.dims[2];
  const offset = mpos * V;
  const aaLogits = AMINO_LIST.map((aa) => Number(logits.data[offset + aaIds[aa]]));
  const { probs: pVec, logProbs: lpVec } = logSoftmax(aaLogits);
  const probs = {};
  const logProbs = {};
  for (let i = 0; i < AMINO_LIST.length; i++) {
    probs[AMINO_LIST[i]] = pVec[i];
    logProbs[AMINO_LIST[i]] = lpVec[i];
  }
  return { probs, logProbs, V };
}

// Predict the amino acid at a masked position → top-k [{aa, prob}] + full 20-AA probs/logProbs.
async function predict(id, seq, pos, topK, insertMask = false) {
  await ensureLoaded();
  const t0 = performance.now();
  const { probs, logProbs } = await maskedLogits(seq, pos, { insertMask });
  const scored = AMINO_LIST.map((aa) => ({
    aa,
    prob: probs[aa] || 0,
    logProb: logProbs[aa],
  }));
  scored.sort((a, b) => b.prob - a.prob);
  post({
    type: "predict",
    id,
    pos,
    truth: insertMask ? null : (seq[pos] ?? null),
    top: scored.slice(0, topK || 6),
    probs,
    logProbs,
    device: "wasm",
    ms: Math.round(performance.now() - t0),
  });
}

// Conservation scan: mask each position in turn → probability the model assigns to the TRUE residue.
// Aborts cleanly between residues if superseded by a newer inference request.
async function scan(id, seq, jobId) {
  await ensureLoaded();
  const t0 = performance.now();
  const conf = new Array(seq.length);
  for (let i = 0; i < seq.length; i++) {
    if (jobId !== activeJobId) {
      post({ type: "error", id, message: "Scan superseded by newer request", superseded: true });
      return;
    }
    const { probs } = await maskedLogits(seq, i);
    conf[i] = probs[seq[i]] || 0;
    if (i % 4 === 0 || i === seq.length - 1) {
      post({ type: "scanProgress", id, done: i + 1, total: seq.length, pos: i });
    }
  }
  post({ type: "scan", id, conf, device: "wasm", ms: Math.round(performance.now() - t0) });
}

// Windowed DMS / full-distribution scan: mask each position in [start, end) → full 20-AA rows.
// Aborts cleanly between residues if superseded by a newer inference request.
async function scanMatrix(id, seq, start = 0, end = seq.length, jobId) {
  await ensureLoaded();
  const t0 = performance.now();
  const s = Math.max(0, Math.min(seq.length, Math.floor(start)));
  const e = Math.max(s, Math.min(seq.length, Math.floor(end)));
  const total = e - s;
  const rows = [];
  for (let i = s; i < e; i++) {
    if (jobId !== activeJobId) {
      post({ type: "error", id, message: "DMS scan superseded by newer request", superseded: true });
      return;
    }
    const { probs, logProbs } = await maskedLogits(seq, i);
    rows.push({ pos: i, wt: seq[i], probs, logProbs });
    post({ type: "scanProgress", id, done: i - s + 1, total, pos: i });
  }
  post({
    type: "scanMatrix",
    id,
    start: s,
    end: e,
    rows,
    device: "wasm",
    ms: Math.round(performance.now() - t0),
  });
}

function enqueueInference(id, fn) {
  const run = async () => {
    try {
      await fn();
    } catch (err) {
      post({ type: "error", id, message: String(err?.message ?? err) });
    }
  };
  inferChain = inferChain.then(run, run);
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  if (type === "load") {
    try {
      await ensureLoaded();
      post({ type: "ready", device: "wasm" });
    } catch (err) {
      post({ type: "error", id: data.id, message: String(err?.message ?? err) });
    }
    return;
  }

  // Synchronously bump activeJobId so any in-flight multi-position scan aborts between residues,
  // and serialize all ONNX model() calls through inferChain so Session.run never overlaps.
  const jobId = ++activeJobId;
  if (type === "predict") {
    enqueueInference(data.id, () =>
      predict(data.id, data.seq, data.pos, data.topK, Boolean(data.insertMask))
    );
  } else if (type === "scan") {
    enqueueInference(data.id, () => scan(data.id, data.seq, jobId));
  } else if (type === "scanMatrix") {
    enqueueInference(data.id, () => scanMatrix(data.id, data.seq, data.start, data.end, jobId));
  }
});
