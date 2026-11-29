// Meta MMS-TTS Maithili (facebook/mms-tts-mai -> naklitechie/mms-tts-mai-ONNX) Web Worker.
// Runs off the main thread under shared ../../lib/webai.js ( @huggingface/transformers@3.7.5 ).
//
// Grounded ONNX contract:
//   - naklitechie/mms-tts-mai-ONNX ships model.onnx (114.31 MB fp32) at repo root and omits
//     tokenizer.json, so AutoModel.from_pretrained("naklitechie/mms-tts-mai-ONNX", { model_file_name:
//     "model", subfolder: "", dtype: "fp32", device: "wasm" }) loads the real VitsModel directly.
//   - model.onnx accepts ["input_ids", "attention_mask"] and returns ["waveform", "spectrogram"]
//     (16,000 Hz mono PCM + [1, 192, frames] VITS latent flow frames).
//   - tokenizer_config.json specifies is_uroman: false, add_blank: true, normalize: true,
//     language: "mai", pad_token: "|", so tokenizeMaithili() reproduces VitsTokenizer exactly.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  analyzeWaveform,
  MAITHILI_VOCAB,
  SAMPLE_RATE,
  summarizeSpectrogram,
  timeScaleWsola,
  tokenizeMaithili,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./mms-mai-core.mjs";

let transformers = null;
let model = null;
let vocab = null;
const device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, speak, dispose).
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

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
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

async function fetchMaithiliVocab() {
  try {
    const resp = await fetch(
      "https://huggingface.co/naklitechie/mms-tts-mai-ONNX/resolve/main/vocab.json",
    );
    if (resp.ok) {
      return await resp.json();
    }
  } catch {
    // Offline cached fallback: MAITHILI_VOCAB is byte-identical to naklitechie/mms-tts-mai-ONNX/vocab.json.
  }
  return MAITHILI_VOCAB;
}

async function disposeLoaded() {
  const prevModel = model;
  model = null;
  vocab = null;
  loadingPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Load cancelled before start by dispose");
  }

  if (model && vocab) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        sampleRate: SAMPLE_RATE,
        vocabSize: Object.keys(vocab).length,
      });
    }
    return model;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDispose !== disposeEpoch || !model) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        sampleRate: SAMPLE_RATE,
        vocabSize: Object.keys(vocab || MAITHILI_VOCAB).length,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    if (!transformers) transformers = await import(TRANSFORMERS_URL);
    const { AutoModel, env } = transformers;
    env.allowLocalModels = false;

    const [loadedVocab, loadedModel] = await Promise.all([
      fetchMaithiliVocab(),
      AutoModel.from_pretrained("naklitechie/mms-tts-mai-ONNX", {
        model_file_name: "model",
        subfolder: "",
        dtype: "fp32",
        device: "wasm",
        progress_callback: postProgress,
      }),
    ]);

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    vocab = loadedVocab;
    model = loadedModel;
    return model;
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
        sampleRate: SAMPLE_RATE,
        vocabSize: Object.keys(vocab || MAITHILI_VOCAB).length,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function runSynthesis({ id, text = "", tempo = 1.0, reqDispose = disposeEpoch }) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Synthesis cancelled before load by dispose");
  }
  if (!model || !vocab) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Synthesis cancelled by dispose or reload");
  }

  const tok = tokenizeMaithili(text, vocab || MAITHILI_VOCAB);
  if (tok.inputIds.length <= 1 || tok.tokensWithoutBlank.length === 0) {
    const droppedPreview = tok.droppedChars.slice(0, 8).map((d) => `"${d.char}"`).join(", ");
    throw new Error(
      `No Maithili Devanagari characters recognised in input (dropped ${tok.droppedChars.length} OOV char(s)${
        droppedPreview ? `: ${droppedPreview}` : ""
      }). Enter Devanagari text (e.g. प्रणाम).`,
    );
  }

  const { Tensor } = transformers;
  const n = tok.inputIds.length;
  const t0 = performance.now();
  const input_ids = new Tensor("int64", BigInt64Array.from(tok.inputIds.map((v) => BigInt(v))), [
    1,
    n,
  ]);
  const attention_mask = new Tensor("int64", BigInt64Array.from(new Array(n).fill(1n)), [1, n]);
  const out = await model({ input_ids, attention_mask });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Synthesis result discarded after dispose or reload");
  }

  const wf = out.waveform ?? out.audio;
  const rawAudio = wf.data instanceof Float32Array
    ? Float32Array.from(wf.data)
    : Float32Array.from(wf.data);
  const clampedTempo = Math.max(0.65, Math.min(1.5, Number(tempo) || 1.0));
  const audio = Math.abs(clampedTempo - 1.0) >= 0.005
    ? timeScaleWsola(rawAudio, SAMPLE_RATE, clampedTempo)
    : rawAudio;

  const stats = analyzeWaveform(audio, SAMPLE_RATE);
  const rawStats = Math.abs(clampedTempo - 1.0) >= 0.005
    ? analyzeWaveform(rawAudio, SAMPLE_RATE)
    : stats;
  const specSummary = out.spectrogram
    ? summarizeSpectrogram(out.spectrogram.data, out.spectrogram.dims, 32, 120)
    : null;
  const ms = Math.max(1, Math.round(performance.now() - t0));

  const transfers = [audio.buffer];
  if (specSummary?.data?.buffer) transfers.push(specSummary.data.buffer);

  post(
    {
      type: "audio",
      id,
      audio,
      rate: SAMPLE_RATE,
      ms,
      samples: audio.length,
      rawSamples: rawAudio.length,
      rawDurationS: rawStats.durationS,
      durationS: stats.durationS,
      tempo: clampedTempo,
      peak: stats.peak,
      rms: stats.rms,
      zcr: stats.zcr,
      nanCount: stats.nanCount,
      nonZeroRatio: stats.nonZeroRatio,
      device,
      dtype: WASM_DTYPE,
      inputIds: n,
      tokensWithoutBlank: tok.tokensWithoutBlank.length,
      keptChars: tok.keptChars,
      droppedChars: tok.droppedChars,
      spectrogram: specSummary,
    },
    transfers,
  );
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
  } else if (msg.type === "speak") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await runSynthesis({
          id: msg.id,
          text: msg.text,
          tempo: msg.tempo,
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
