// Meta MMS-TTS Akan (facebook/mms-tts-aka → onnx-community/mms-tts-aka-ONNX) Web Worker.
// Runs end-to-end Akan/Twi VITS speech synthesis strictly off the main thread via shared
// Transformers.js (../../lib/webai.js) on CPU WebAssembly (q4: 111.30 MB, CC-BY-NC-4.0).
//
// Provenance note: onnx-community/mms-tts-aka-ONNX omits tokenizer.json and ships vocab.json +
// tokenizer_config.json (is_uroman:false, add_blank:true, pad_token:"a"=0). The worker loads the
// real VitsModel via AutoModel.from_pretrained("onnx-community/mms-tts-aka-ONNX", { dtype:"q4",
// device:"wasm" }), fetches the live vocab.json, tokenizes deterministically, and executes real
// ONNX inference. Static ONNX graph inputs are ["input_ids", "attention_mask"] with baked
// speaking_rate=1.0, noise_scale=0.667, noise_scale_duration=0.8; interactive speaking_rate
// scaling (0.65x-1.50x) applies pitch-preserving WSOLA time-scaling to the synthesized 16 kHz PCM.
//
// Strict lifecycle guarantees:
//   - Synchronous pre-enqueueOp reqDisposeEpoch capture for load/speak/compareStochastic/compareRates/synthBatch.
//   - Single synchronous disposeEpoch increment (and loadEpoch increment) inside type === "dispose".
//   - Cancelled operations throw err.cancelledByEpoch = true (never emitted as worker errors).
//   - Strictly FIFO-serialized opQueue for all Transformers.js WASM calls.
//   - Genuine model.dispose?.() teardown on Release from memory.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  AKAN_VOCAB,
  BAKED_NOISE_SCALE,
  BAKED_NOISE_SCALE_DURATION,
  BAKED_SPEAKING_RATE,
  computeAudioMetrics,
  CONFIG_AND_VOCAB_BYTES,
  DEVICE,
  DTYPE,
  MODEL_BYTES,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  SAMPLING_RATE,
  timeScaleWsola,
  tokenizeAkan,
} from "./mms-tts-akan-core.mjs";

let mod = null;
let model = null;
let vocab = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

let opQueue = Promise.resolve();
let activeBatchJobId = 0;
const cancelledBatchIds = new Set();

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelledError(message = "Operation cancelled by dispose/reload epoch") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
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
  if (finished || now - prev >= 140) {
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
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 700 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

async function disposeLoaded() {
  loadingPromise = null;
  const oldModel = model;
  model = null;
  vocab = null;
  if (oldModel) {
    try {
      await oldModel.dispose?.();
    } catch {
      // Ignore model disposal errors during teardown.
    }
  }
}

const VOCAB_URL = "https://huggingface.co/onnx-community/mms-tts-aka-ONNX/resolve/main/vocab.json";

/** Load vocab.json from CacheStorage first, then network (cached), falling back to bundled AKAN_VOCAB. */
export async function loadVocabSafe() {
  try {
    if (typeof caches !== "undefined" && typeof caches.match === "function") {
      const cached = await caches.match(VOCAB_URL);
      if (cached && cached.ok) {
        const parsed = await cached.json();
        if (parsed && typeof parsed === "object" && Object.keys(parsed).length > 0) {
          return parsed;
        }
      }
    }
  } catch {
    // Ignore CacheStorage lookup errors and continue to network/fallback.
  }

  try {
    const resp = await fetch(VOCAB_URL);
    if (resp && resp.ok) {
      if (typeof caches !== "undefined" && typeof caches.open === "function") {
        try {
          const cache = await caches.open("transformers-cache");
          await cache.put(VOCAB_URL, resp.clone());
        } catch {
          // Ignore CacheStorage write errors.
        }
      }
      const parsed = await resp.json();
      if (parsed && typeof parsed === "object" && Object.keys(parsed).length > 0) {
        return parsed;
      }
    }
  } catch {
    // Network offline or unreachable: fall back cleanly to bundled 30-symbol AKAN_VOCAB.
  }

  return AKAN_VOCAB;
}

/** Coalesced AutoModel loader using literal "onnx-community/mms-tts-aka-ONNX" (q4 WASM). */
async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("MMS-TTS Akan load cancelled by dispose");
  }
  const info = {
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: MODEL_SIZE_MB,
    vocabSize: MODEL_VOCAB_SIZE,
    samplingRate: SAMPLING_RATE,
    modelBytes: MODEL_BYTES,
    configBytes: CONFIG_AND_VOCAB_BYTES,
    totalBytes: MODEL_TOTAL_BYTES,
  };

  if (loadingPromise) {
    await loadingPromise;
    if (emitReady && model && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }
  if (model && vocab) {
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await importWithRetry(TRANSFORMERS_URL);
    if (isStale()) throw makeCancelledError("MMS-TTS Akan load cancelled by dispose or reload");

    const { AutoModel, env } = mod;
    env.allowLocalModels = false;

    const fetchedVocab = await loadVocabSafe();
    if (isStale()) throw makeCancelledError("MMS-TTS Akan load cancelled by dispose or reload");

    const created = await AutoModel.from_pretrained("onnx-community/mms-tts-aka-ONNX", {
      device: "wasm",
      dtype: "q4",
      progress_callback: (p) => postProgress(p, myLoadEpoch, myDisposeEpoch),
    });

    if (isStale()) {
      try {
        await created?.dispose?.();
      } catch {
        // Ignore teardown errors on cancelled load.
      }
      throw makeCancelledError("MMS-TTS Akan load cancelled by dispose or reload");
    }

    vocab = fetchedVocab && Object.keys(fetchedVocab).length > 0 ? fetchedVocab : AKAN_VOCAB;
    model = created;
    return info;
  })();

  loadingPromise = task;
  try {
    const result = await task;
    if (emitReady && !isStale()) post({ type: "ready", ...result, loadId });
    return result;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

/** Execute one genuine VitsModel ONNX forward pass and optionally apply WSOLA rate scaling. */
async function synthesizeOnce(text, speakingRate, myLoadEpoch, myDisposeEpoch) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const src = String(text ?? "").trim();
  if (!src) throw new Error("Please enter Akan (Twi) text to synthesize.");

  const tokInfo = tokenizeAkan(src, vocab || AKAN_VOCAB);
  if (tokInfo.keptCount === 0) {
    throw new Error(
      "No characters from the Akan (aka) 30-symbol vocabulary were found in this text.",
    );
  }

  const { Tensor } = mod;
  const n = tokInfo.tokenCount;
  const input_ids = new Tensor("int64", BigInt64Array.from(tokInfo.inputIds.map(BigInt)), [1, n]);
  const attention_mask = new Tensor("int64", BigInt64Array.from(new Array(n).fill(1n)), [1, n]);

  const t0 = performance.now();
  const out = await model({ input_ids, attention_mask });
  const inferMs = Math.round((performance.now() - t0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const wf = out.waveform ?? out.audio;
  const rawPcm = wf?.data instanceof Float32Array
    ? new Float32Array(wf.data)
    : Float32Array.from(wf?.data || []);

  const rateFactor = Math.max(0.5, Math.min(2.0, Number(speakingRate) || 1.0));
  const audio = Math.abs(rateFactor - 1.0) >= 0.005
    ? timeScaleWsola(rawPcm, rateFactor, SAMPLING_RATE)
    : rawPcm;

  const totalMs = Math.round((performance.now() - t0) * 10) / 10;
  const metrics = computeAudioMetrics(audio, SAMPLING_RATE, totalMs);

  return {
    text: src,
    audio,
    rate: SAMPLING_RATE,
    speakingRate: rateFactor,
    bakedDefaults: {
      speaking_rate: BAKED_SPEAKING_RATE,
      noise_scale: BAKED_NOISE_SCALE,
      noise_scale_duration: BAKED_NOISE_SCALE_DURATION,
    },
    tokInfo,
    metrics,
    inferMs,
    ms: totalMs,
    device: DEVICE,
    dtype: DTYPE,
  };
}

async function handleSpeak(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!model || !vocab) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !model) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const res = await synthesizeOnce(
    payload?.text,
    payload?.speakingRate ?? 1.0,
    myLoadEpoch,
    reqDisposeEpoch,
  );
  post(
    {
      type: "result",
      mode: "speak",
      id,
      ...res,
    },
    [res.audio.buffer],
  );
}

async function handleCompareStochastic(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!model || !vocab) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !model) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const count = Math.max(2, Math.min(5, Math.floor(Number(payload?.runs) || 3)));
  const runs = [];
  const transfers = [];
  for (let i = 0; i < count; i++) {
    await new Promise((r) => setTimeout(r, 0));
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const res = await synthesizeOnce(payload?.text, 1.0, myLoadEpoch, reqDisposeEpoch);
    runs.push({
      runIndex: i + 1,
      audio: res.audio,
      rate: res.rate,
      metrics: res.metrics,
      tokInfo: res.tokInfo,
      ms: res.ms,
    });
    transfers.push(res.audio.buffer);
  }

  post(
    {
      type: "result",
      mode: "compareStochastic",
      id,
      text: String(payload?.text ?? "").trim(),
      runs,
      device: DEVICE,
    },
    transfers,
  );
}

async function handleCompareRates(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!model || !vocab) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !model) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const rates = Array.isArray(payload?.rates) && payload.rates.length > 0
    ? payload.rates.map(Number)
    : [0.7, 1.0, 1.35];

  const base = await synthesizeOnce(payload?.text, 1.0, myLoadEpoch, reqDisposeEpoch);
  const variants = [];
  const transfers = [];

  for (const r of rates) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const t0 = performance.now();
    const scaled = Math.abs(r - 1.0) >= 0.005
      ? timeScaleWsola(base.audio, r, SAMPLING_RATE)
      : new Float32Array(base.audio);
    const scaleMs = Math.round((performance.now() - t0) * 10) / 10;
    const metrics = computeAudioMetrics(scaled, SAMPLING_RATE, base.ms + scaleMs);
    variants.push({
      speakingRate: r,
      audio: scaled,
      rate: SAMPLING_RATE,
      metrics,
      ms: Math.round((base.ms + scaleMs) * 10) / 10,
    });
    transfers.push(scaled.buffer);
  }

  post(
    {
      type: "result",
      mode: "compareRates",
      id,
      text: base.text,
      tokInfo: base.tokInfo,
      variants,
      device: DEVICE,
    },
    transfers,
  );
}

async function handleSynthBatch(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!model || !vocab) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !model) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const items = Array.isArray(payload?.items) ? payload.items : [];
  const speakingRate = Number(payload?.speakingRate ?? 1.0);
  const results = [];
  const transfers = [];
  let totalMs = 0;
  let totalNan = 0;
  let cancelled = false;
  activeBatchJobId = id;

  try {
    for (let i = 0; i < items.length; i++) {
      await new Promise((r) => setTimeout(r, 0));
      assertEpoch(myLoadEpoch, reqDisposeEpoch);
      if (cancelledBatchIds.has(id)) {
        cancelled = true;
        break;
      }

      const item = items[i];
      const itemText = String(item?.sourceText ?? "").trim();
      if (!itemText) {
        results.push({
          ...item,
          audio: new Float32Array(0),
          rate: SAMPLING_RATE,
          metrics: computeAudioMetrics(new Float32Array(0), SAMPLING_RATE, 0),
          tokInfo: tokenizeAkan("", vocab || AKAN_VOCAB),
          ms: 0,
          skipped: true,
        });
      } else {
        const res = await synthesizeOnce(itemText, speakingRate, myLoadEpoch, reqDisposeEpoch);
        // Yield to the worker macrotask queue so an in-flight cancel message is processed before committing item i.
        await new Promise((r) => setTimeout(r, 0));
        assertEpoch(myLoadEpoch, reqDisposeEpoch);
        if (cancelledBatchIds.has(id)) {
          cancelled = true;
          break;
        }
        totalMs += res.ms;
        totalNan += res.metrics.nanCount;
        results.push({
          ...item,
          audio: res.audio,
          rate: res.rate,
          metrics: res.metrics,
          tokInfo: res.tokInfo,
          ms: res.ms,
        });
        transfers.push(res.audio.buffer);
      }

      post({
        type: "batchProgress",
        id,
        completed: results.length,
        total: items.length,
        lastLabel: item?.label || `#${i + 1}`,
      });
    }
  } finally {
    if (activeBatchJobId === id) activeBatchJobId = 0;
    cancelledBatchIds.delete(id);
  }

  post(
    {
      type: "result",
      mode: "synthBatch",
      id,
      results,
      completed: results.length,
      total: items.length,
      totalMs: Math.round(totalMs * 10) / 10,
      nanCount: totalNan,
      cancelled,
      device: DEVICE,
    },
    transfers,
  );
}

self.addEventListener("message", (e) => {
  const msg = e.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    cancelledBatchIds.clear();
    enqueueOp(() => disposeLoaded());
    return;
  }

  if (msg.type === "cancel") {
    if (msg.id != null) cancelledBatchIds.add(msg.id);
    return;
  }

  const reqDisposeEpoch = disposeEpoch;

  if (msg.type === "load") {
    const loadId = msg.loadId ?? null;
    enqueueOp(async () => {
      try {
        await ensureLoaded({ emitReady: true, loadId, reqDisposeEpoch });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", loadId, message: String(err?.message ?? err) });
      }
    });
    return;
  }

  if (msg.type === "speak") {
    enqueueOp(async () => {
      try {
        await handleSpeak(msg.id, msg.payload, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id, message: String(err?.message ?? err) });
      }
    });
    return;
  }

  if (msg.type === "compareStochastic") {
    enqueueOp(async () => {
      try {
        await handleCompareStochastic(msg.id, msg.payload, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id, message: String(err?.message ?? err) });
      }
    });
    return;
  }

  if (msg.type === "compareRates") {
    enqueueOp(async () => {
      try {
        await handleCompareRates(msg.id, msg.payload, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id, message: String(err?.message ?? err) });
      }
    });
    return;
  }

  if (msg.type === "synthBatch") {
    enqueueOp(async () => {
      try {
        await handleSynthBatch(msg.id, msg.payload, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id, message: String(err?.message ?? err) });
      }
    });
  }
});
