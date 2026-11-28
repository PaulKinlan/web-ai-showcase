// Grapheme-to-phoneme (G2P) worker — inference off the main thread so inputs stay responsive.
//
// Model: CharsiuG2P multilingual byT5 (Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx, a faithful
// ONNX conversion of charsiu/g2p_multilingual_byT5_tiny_16_layers_100). The weights are MIT — CharsiuG2P
// is published under MIT (github.com/lingjzhu/CharsiuG2P); MIT permits redistribution, so the weights stay
// MIT wherever converted. Task: text2text-generation. Maps SPELLING -> SOUND (IPA phonemes) per word in
// 100 languages from a "<lang-code>: word" query.
//
// WHY A DEDICATED CLASS INSTEAD OF pipeline():
// byT5 is token-free — no learned vocabulary, so the repo ships no tokenizer.json and transformers.js has
// no ByT5Tokenizer. Because the tokenizer is a fixed byte map (UTF-8 byte + 3; see g2p-core.mjs), we run
// the REAL ONNX model via T5ForConditionalGeneration and feed raw byte IDs directly.
//
// Lifecycle guarantees:
//   - Literal repo ID "Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx" on shared lib/webai.js (WASM fp32).
//   - Strictly FIFO opQueue serialization across load, run, and dispose.
//   - Coalesced ensureLoaded() with separated loadEpoch & disposeEpoch invalidation and cancel suppression.
//   - Genuine dispose() calling model.dispose?.() and freeing ORT WASM session memory.

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";
import { formatG2pPrompt, idsToText, textToIds } from "./g2p-core.mjs";

const MODEL_ID = "Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx";

let model = null;
let Tensor = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of ONNX Runtime WASM operations (load, run, dispose).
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

async function disposeLoaded() {
  disposeEpoch += 1;
  loadEpoch += 1;
  loadingPromise = null;
  const prevModel = model;
  model = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch { /* ignore disposal errors */ }
  }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (model && Tensor) {
    if (emitReady) post({ type: "ready", device });
    return { model, device };
  }
  if (loadingPromise) {
    const res = await loadingPromise;
    if (emitReady && model) post({ type: "ready", device });
    return res;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const mod = await import(TRANSFORMERS_URL);
    const { T5ForConditionalGeneration, Tensor: T, env } = mod;
    env.allowLocalModels = false;
    const loadedModel = await T5ForConditionalGeneration.from_pretrained(MODEL_ID, {
      device: "wasm",
      dtype: "fp32",
      progress_callback: (p) => {
        if (myEpoch === loadEpoch) post({ type: "progress", p });
      },
    });
    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("G2P model load cancelled by dispose or newer load");
    }
    Tensor = T;
    model = loadedModel;
    device = "wasm";
    return { model, device };
  })();

  loadingPromise = task;
  try {
    const res = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({ type: "ready", device: res.device });
    }
    return res;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

/**
 * Phonemize a single word in `code` by encoding "<code >: word" into raw UTF-8 byT5 IDs
 * (byte + 3, add_special_tokens=False per upstream CharsiuG2P) and running
 * T5ForConditionalGeneration.generate().
 */
async function phonemizeWord(code, word, { numBeams = 1, maxNewTokens = 64 } = {}) {
  const prompt = formatG2pPrompt(code, word);
  const ids = textToIds(prompt);
  const n = ids.length;
  const beams = Math.max(1, Math.min(4, Math.round(Number(numBeams) || 1)));
  const maxTok = Math.max(8, Math.min(96, Math.round(Number(maxNewTokens) || 64)));
  const t0 = performance.now();
  const input_ids = new Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, n]);
  const attention_mask = new Tensor("int64", BigInt64Array.from(ids.map(() => 1n)), [1, n]);
  const output = await model.generate({
    input_ids,
    attention_mask,
    max_new_tokens: maxTok,
    num_beams: beams,
    do_sample: false,
  });
  const outIds = Array.from(output.data ?? output[0].data, Number);
  return {
    word,
    prompt,
    ipa: idsToText(outIds).trim(),
    inputIds: ids,
    outputIds: outIds,
    ms: Math.round(performance.now() - t0),
  };
}

function cleanWordToken(raw, stripPunct) {
  if (!stripPunct) return raw;
  const cleaned = raw.replace(/^[\s"'“”‘’(\[{<.,!?;:—–-]+|[\s"'“”‘’)\]}>.,!?;:—–-]+$/g, "");
  return cleaned || raw;
}

async function run(id, code, text, opts = {}, reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("G2P inference cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false });
  if (reqDisposeEpoch !== disposeEpoch || !model) {
    throw makeCancelError("G2P inference cancelled by dispose");
  }

  const maxWords = Math.max(1, Math.min(32, Math.round(Number(opts?.maxWords) || 12)));
  const numBeams = Math.max(1, Math.min(4, Math.round(Number(opts?.numBeams) || 1)));
  const stripPunct = Boolean(opts?.stripPunct);
  const t0 = performance.now();
  const rawWords = String(text ?? "").trim().split(/\s+/).filter(Boolean).slice(0, maxWords);
  const out = [];

  for (const rawW of rawWords) {
    if (reqDisposeEpoch !== disposeEpoch || !model) {
      throw makeCancelError("G2P inference cancelled by dispose");
    }
    const targetWord = cleanWordToken(rawW, stripPunct);
    if (!targetWord) continue;
    const pred = await phonemizeWord(code, targetWord, { numBeams });
    if (reqDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("G2P inference cancelled by dispose");
    }
    out.push({
      word: rawW,
      cleanWord: targetWord,
      prompt: pred.prompt,
      ipa: pred.ipa,
      inputIds: pred.inputIds,
      outputIds: pred.outputIds,
      ms: pred.ms,
    });
  }

  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("G2P inference cancelled by dispose");
  }

  post({
    type: "result",
    id,
    code,
    numBeams,
    words: out,
    ipa: out.map((w) => w.ipa).join(" "),
    ms: Math.round(performance.now() - t0),
    device,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "run") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => run(id, data.code, data.text, data.opts, reqDisposeEpoch));
    } else if (type === "dispose") {
      // Synchronously invalidate any in-flight load/run before enqueuing final model disposal.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    // Suppress spurious error frames caused by intentional dispose/epoch cancellations.
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: id ?? null, message: String(err?.message ?? err) });
  }
});
