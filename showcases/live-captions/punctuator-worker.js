// Stage 2 Web Worker: 88-Language Punctuation & Truecasing
// Model: Horizon-Labs/multilingual-punctuation-truecase-small (ModernBertForTokenClassification, Apache-2.0)
// Runs strictly off the main thread via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8).
//
// Emits raw softmax probabilities across all 18 <mark>|<case> labels per word end plus top-3 raw
// logit margins so the main UI can interactively sweep Horizon-Labs boundary beta without rerunning.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  CJK_RE,
  countNonFinite,
  normalizeAsrToRawStream,
  PUNCTUATOR_SIZE_MB,
} from "./live-captions-core.mjs";

let tokenizer = null;
let model = null;
let id2label = null;
let device = "wasm";
let loadingPromise = null;
let opQueue = Promise.resolve();

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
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
  const done = p.total && p.loaded >= p.total;
  if (done || now - prev >= 140) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function ensureLoaded() {
  if (tokenizer && model) {
    post({ type: "ready", device, dtype: "q8", sizeMB: PUNCTUATOR_SIZE_MB });
    return;
  }
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const { AutoTokenizer, AutoModelForTokenClassification, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    // Literal quoted modelId at call sites (statically extractable stage contract)
    const tok = await AutoTokenizer.from_pretrained(
      "Horizon-Labs/multilingual-punctuation-truecase-small",
      { progress_callback: postProgress },
    );
    const mdl = await AutoModelForTokenClassification.from_pretrained(
      "Horizon-Labs/multilingual-punctuation-truecase-small",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    tokenizer = tok;
    model = mdl;
    id2label = mdl.config?.id2label || {};
    device = "wasm";
    post({ type: "ready", device, dtype: "q8", sizeMB: PUNCTUATOR_SIZE_MB });
  })();

  try {
    await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

function mapTokenEndOffsets(text, ids) {
  const ends = new Int32Array(ids.length);
  let pos = 0;
  for (let i = 0; i < ids.length; i++) {
    const piece = tokenizer.decode([ids[i]], { skip_special_tokens: true }).replace(/^ /, "");
    if (!piece) {
      ends[i] = -1;
      continue;
    }
    const found = text.indexOf(piece, pos);
    if (found < 0) {
      ends[i] = -1;
      continue;
    }
    pos = found + piece.length;
    ends[i] = pos;
  }
  return ends;
}

async function scoreChunk(chunkText) {
  const enc = await tokenizer(chunkText, { truncation: true, max_length: 512 });
  const ids = Array.from(enc.input_ids.data, Number);
  const ends = mapTokenEndOffsets(chunkText, ids);
  const { logits } = await model(enc);
  const [, seqLen, numClasses] = logits.dims;
  const data = logits.data;
  const nanCount = countNonFinite(data);

  let minLogit = Infinity;
  let maxLogit = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (Number.isFinite(v)) {
      if (v < minLogit) minLogit = v;
      if (v > maxLogit) maxLogit = v;
    }
  }

  const byEnd = new Map();
  for (let i = 0; i < seqLen; i++) {
    const endOff = ends[i];
    if (endOff < 0) continue;

    let mx = -Infinity;
    for (let c = 0; c < numClasses; c++) {
      const v = data[i * numClasses + c];
      if (v > mx) mx = v;
    }
    const probs = new Float32Array(numClasses);
    let sumExp = 0;
    for (let c = 0; c < numClasses; c++) {
      const e = Math.exp(data[i * numClasses + c] - mx);
      probs[c] = e;
      sumExp += e;
    }
    for (let c = 0; c < numClasses; c++) {
      probs[c] = sumExp > 0 ? probs[c] / sumExp : 0;
    }

    // Collect top-3 classes + top-2 raw logit margin for live inspection
    const ranked = [];
    for (let c = 0; c < numClasses; c++) {
      ranked.push({
        idx: c,
        label: String(id2label[c] ?? id2label[String(c)] ?? "0|lower"),
        logit: Number(data[i * numClasses + c].toFixed(2)),
        prob: Number(probs[c].toFixed(3)),
      });
    }
    ranked.sort((a, b) => b.logit - a.logit);
    const margin = Number((ranked[0].logit - (ranked[1]?.logit ?? 0)).toFixed(2));
    byEnd.set(endOff, { probs, margin, top3: ranked.slice(0, 3) });
  }

  const wordEnds = [...byEnd.keys()]
    .sort((a, b) => a - b)
    .filter((e) => e === chunkText.length || chunkText[e] === " " || CJK_RE.test(chunkText[e - 1]));

  const entries = [];
  let prev = 0;
  for (const e of wordEnds) {
    const s0 = Math.max(prev, chunkText.lastIndexOf(" ", e - 1) + 1);
    const rawWord = chunkText.slice(s0, e);
    const rec = byEnd.get(e);
    entries.push({
      start: s0,
      end: e,
      rawWord,
      probs: Array.from(rec.probs),
      margin: rec.margin,
      top3: rec.top3,
    });
    prev = e;
  }

  return {
    entries,
    nanCount,
    minLogit: Number.isFinite(minLogit) ? Number(minLogit.toFixed(2)) : 0,
    maxLogit: Number.isFinite(maxLogit) ? Number(maxLogit.toFixed(2)) : 0,
    tokenCount: seqLen,
  };
}

async function punctuateText(id, inputText) {
  await ensureLoaded();
  const normalized = normalizeAsrToRawStream(inputText);
  if (!normalized) {
    post({
      type: "result",
      id,
      normalizedText: "",
      wordEntries: [],
      id2label,
      inferMs: 0,
      nanCount: 0,
      minLogit: 0,
      maxLogit: 0,
      tokenCount: 0,
      device,
      dtype: "q8",
    });
    return;
  }

  const t0 = performance.now();
  const isCjkNoSpace = CJK_RE.test(normalized) && !normalized.includes(" ");
  const chunks = [];
  if (isCjkNoSpace) {
    for (let i = 0; i < normalized.length; i += 240) {
      chunks.push({ text: normalized.slice(i, i + 240), offset: i });
    }
  } else {
    const words = normalized.split(" ");
    let cursor = 0;
    for (let i = 0; i < words.length; i += 140) {
      const slice = words.slice(i, i + 140).join(" ");
      chunks.push({ text: slice, offset: cursor });
      cursor += slice.length + 1;
    }
  }

  const allEntries = [];
  let totalNans = 0;
  let globalMin = Infinity;
  let globalMax = -Infinity;
  let totalTokens = 0;

  for (const ch of chunks) {
    const scored = await scoreChunk(ch.text);
    totalNans += scored.nanCount;
    totalTokens += scored.tokenCount;
    if (scored.minLogit < globalMin) globalMin = scored.minLogit;
    if (scored.maxLogit > globalMax) globalMax = scored.maxLogit;
    for (const entry of scored.entries) {
      allEntries.push({
        start: ch.offset + entry.start,
        end: ch.offset + entry.end,
        rawWord: entry.rawWord,
        probs: entry.probs,
        margin: entry.margin,
        top3: entry.top3,
      });
    }
  }

  const inferMs = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "result",
    id,
    normalizedText: normalized,
    wordEntries: allEntries,
    id2label,
    inferMs,
    nanCount: totalNans,
    minLogit: Number.isFinite(globalMin) ? globalMin : 0,
    maxLogit: Number.isFinite(globalMax) ? globalMax : 0,
    tokenCount: totalTokens,
    device,
    dtype: "q8",
  });
}

async function disposeLoaded() {
  const prevModel = model;
  model = null;
  tokenizer = null;
  loadingPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore disposal errors
    }
  }
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  const { type, id } = msg;
  enqueueOp(async () => {
    try {
      if (type === "load") {
        await ensureLoaded();
      } else if (type === "punctuate") {
        await punctuateText(id, msg.text);
      } else if (type === "dispose") {
        await disposeLoaded();
      }
    } catch (err) {
      post({
        type: "error",
        id,
        message: String(err?.message || err),
      });
    }
  });
});
