// laion/larger_clap_general Web Worker — off-main-thread zero-shot general audio
// classification + 512-d joint audio-text embeddings + 64-band log-mel spectrogram via
// shared ../../lib/webai.js (@huggingface/transformers@3.7.5 — CPU WASM q8, 207.05 MB first visit).
//
// Upstream / ONNX: laion/larger_clap_general -> Xenova/larger_clap_general
// License:         Apache-2.0 (HTSAT-large 1024-d audio + RoBERTa 768-d text -> 512-d projection)
// Artifact:        onnx/model_quantized.onnx (204,941,195 B) + 2,112,258 B tok/cfg = 207,053,453 B (207.05 MB)
// Audio contract:  48,000 Hz mono Float32Array -> 64-band log-mel (n_fft=1024, hop=480, 50-14000 Hz, <=10 s)

import { loadPipeline } from "../../lib/webai.js";
import {
  computeEffectiveLogitScale,
  countNonFinite,
  FEATURE_SIZE,
  FFT_WINDOW_SIZE,
  FREQUENCY_MAX,
  FREQUENCY_MIN,
  HOP_LENGTH,
  l2Norm,
  MAX_LENGTH_S,
  N_FFT,
  PROJECTION_DIM,
  SAMPLE_RATE,
  softmax,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./clap-general-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, classify, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message = "Operation cancelled by dispose or newer load") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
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
      // Ignore pipeline disposal errors on teardown.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore underlying model disposal errors on teardown.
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
        sampleRate: SAMPLE_RATE,
        projectionDim: PROJECTION_DIM,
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
        sampleRate: SAMPLE_RATE,
        projectionDim: PROJECTION_DIM,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;

  const task = (async () => {
    // Literal quoted model ID at loadPipeline call site (statically extractable stage contract).
    const loaded = await loadPipeline({
      task: "zero-shot-audio-classification",
      model: "Xenova/larger_clap_general",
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
      try {
        await loaded.pipe?.model?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return pipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        sampleRate: SAMPLE_RATE,
        projectionDim: PROJECTION_DIM,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

// ── 64-band Log-Mel Spectrogram (matches ClapFeatureExtractor: 48 kHz, 50-14000 Hz) ─

function hzToMel(hz) {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel) {
  return 700 * (10 ** (mel / 2595) - 1);
}

let cachedHann = null;
let cachedMelFb = null;

function getHannWindow() {
  if (cachedHann) return cachedHann;
  cachedHann = new Float32Array(FFT_WINDOW_SIZE);
  for (let i = 0; i < FFT_WINDOW_SIZE; i++) {
    cachedHann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FFT_WINDOW_SIZE - 1));
  }
  return cachedHann;
}

function getMelFilterbank() {
  if (cachedMelFb) return cachedMelFb;
  const nBins = N_FFT / 2 + 1;
  const melMin = hzToMel(FREQUENCY_MIN);
  const melMax = hzToMel(FREQUENCY_MAX);
  const pts = new Array(FEATURE_SIZE + 2);
  for (let i = 0; i < pts.length; i++) {
    const hz = melToHz(melMin + ((melMax - melMin) * i) / (FEATURE_SIZE + 1));
    pts[i] = Math.floor(((N_FFT + 1) * hz) / SAMPLE_RATE);
  }
  cachedMelFb = [];
  for (let m = 0; m < FEATURE_SIZE; m++) {
    const filt = new Float32Array(nBins);
    const l = pts[m];
    const c = pts[m + 1];
    const r = pts[m + 2];
    for (let k = l; k < c; k++) if (c > l) filt[k] = (k - l) / (c - l);
    for (let k = c; k < r; k++) if (r > c) filt[k] = (r - k) / (r - c);
    cachedMelFb.push(filt);
  }
  return cachedMelFb;
}

function radix2Fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const ar = re[i + k];
        const ai = im[i + k];
        const br = re[i + k + half] * cr - im[i + k + half] * ci;
        const bi = re[i + k + half] * ci + im[i + k + half] * cr;
        re[i + k] = ar + br;
        im[i + k] = ai + bi;
        re[i + k + half] = ar - br;
        im[i + k + half] = ai - bi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

function computeLogMel(pcm) {
  const w = getHannWindow();
  const fb = getMelFilterbank();
  const capSamples = Math.min(pcm.length, SAMPLE_RATE * MAX_LENGTH_S);
  const rawFrames = Math.max(1, Math.floor((capSamples - FFT_WINDOW_SIZE) / HOP_LENGTH) + 1);
  const stride = rawFrames > 500 ? Math.ceil(rawFrames / 500) : 1;
  const frames = Math.max(1, Math.ceil(rawFrames / stride));
  const out = new Float32Array(frames * FEATURE_SIZE);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const nBins = N_FFT / 2 + 1;
  const power = new Float64Array(nBins);
  let lo = Infinity;
  let hi = -Infinity;

  for (let f = 0; f < frames; f++) {
    re.fill(0);
    im.fill(0);
    const off = f * stride * HOP_LENGTH;
    for (let i = 0; i < FFT_WINDOW_SIZE; i++) {
      re[i] = (pcm[off + i] ?? 0) * w[i];
    }
    radix2Fft(re, im);
    for (let k = 0; k < nBins; k++) power[k] = re[k] * re[k] + im[k] * im[k];
    for (let m = 0; m < FEATURE_SIZE; m++) {
      const filt = fb[m];
      let e = 0;
      for (let k = 0; k < nBins; k++) e += filt[k] * power[k];
      const v = Math.log(Math.max(e, 1e-10));
      out[f * FEATURE_SIZE + m] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  return { data: out, frames, mels: FEATURE_SIZE, min: lo, max: hi };
}

function computeCosinesAndTextNorms(audioEmbed, textEmbedsData, dim, count) {
  const aNorm = l2Norm(audioEmbed);
  const cosines = new Array(count);
  const textNorms = new Array(count);
  for (let i = 0; i < count; i++) {
    let dot = 0;
    let tSq = 0;
    const base = i * dim;
    for (let d = 0; d < dim; d++) {
      const t = textEmbedsData[base + d];
      dot += audioEmbed[d] * t;
      tSq += t * t;
    }
    const tNorm = Math.sqrt(tSq);
    const denom = aNorm * tNorm;
    cosines[i] = denom > 0 ? dot / denom : 0;
    textNorms[i] = tNorm;
  }
  return { cosines, textNorms };
}

function inspectLabelTokenCounts(labels) {
  const tok = pipe?.tokenizer;
  if (!tok) return labels.map(() => null);
  return labels.map((label) => {
    try {
      const enc = tok(label, { truncation: true, padding: false });
      return enc?.input_ids?.data ? enc.input_ids.data.length : null;
    } catch {
      return null;
    }
  });
}

/**
 * Run Xenova/larger_clap_general zero-shot audio classification off the main thread.
 * Uses the pipeline's processor, tokenizer, and ClapModel in a single forward pass to return
 * probabilities, raw logits, unit-normalized cosines, 512-d audio/text embeddings, and 64-band log-mel.
 */
async function classifyAudio({
  id,
  audio,
  labels = [],
  includeSpectrogram = true,
  includeTextEmbeds = false,
  reqDispose = disposeEpoch,
}) {
  const myDisposeEpoch = reqDispose;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Classify cancelled before queue start by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDispose: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Classify cancelled by dispose or reload");
  }

  const pcm = audio instanceof Float32Array ? audio : Float32Array.from(audio || []);
  const cleanLabels = Array.isArray(labels)
    ? labels.map((l) => String(l ?? "").trim()).filter(Boolean)
    : [];
  if (pcm.length === 0) throw new Error("Audio buffer is empty.");
  if (cleanLabels.length === 0) throw new Error("Provide at least one candidate text label.");

  const t0 = performance.now();
  const tokenCounts = inspectLabelTokenCounts(cleanLabels);
  const audioInputs = await pipe.processor(pcm);
  const textInputs = pipe.tokenizer(cleanLabels, { padding: true, truncation: true });
  const output = await pipe.model({ ...textInputs, ...audioInputs });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }

  const logits = Array.from(output.logits_per_audio.data, Number);
  const probs = softmax(logits, 1.0);
  const audioDims = output.audio_embeds?.dims ?? null;
  const textDims = output.text_embeds?.dims ?? null;

  let audioEmbed = [];
  let textEmbeds = null;
  let textNorms = [];
  let cosines = [];
  if (output.audio_embeds?.data && output.text_embeds?.data && audioDims && textDims) {
    const dim = audioDims[audioDims.length - 1] || PROJECTION_DIM;
    audioEmbed = Array.from(output.audio_embeds.data.subarray(0, dim), Number);
    const res = computeCosinesAndTextNorms(
      audioEmbed,
      output.text_embeds.data,
      dim,
      cleanLabels.length,
    );
    cosines = res.cosines;
    textNorms = res.textNorms;
    if (includeTextEmbeds) {
      textEmbeds = [];
      for (let i = 0; i < cleanLabels.length; i++) {
        textEmbeds.push(
          Array.from(output.text_embeds.data.subarray(i * dim, (i + 1) * dim), Number),
        );
      }
    }
  } else {
    const fallbackScale = pipe.model?.config?.logit_scale_init_value ?? 14.285714285714285;
    cosines = logits.map((l) => l / fallbackScale);
    textNorms = cleanLabels.map(() => 0);
  }

  const effectiveLogitScale = computeEffectiveLogitScale(logits, cosines);
  const nanCount = countNonFinite(logits) +
    countNonFinite(probs) +
    countNonFinite(cosines) +
    countNonFinite(audioEmbed);
  const audioNorm = audioEmbed.length ? l2Norm(audioEmbed) : 0;

  const spectrogram = includeSpectrogram ? computeLogMel(pcm) : null;
  const ms = Math.max(1, Math.round(performance.now() - t0));

  const payload = {
    type: "result",
    id,
    labels: cleanLabels,
    probs,
    logits,
    cosines,
    tokenCounts,
    effectiveLogitScale,
    audioEmbed,
    audioNorm,
    textNorms,
    textEmbeds,
    audioDims,
    textDims,
    spectrogram,
    nanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    durationS: pcm.length / SAMPLE_RATE,
  };

  post(payload, spectrogram ? [spectrogram.data.buffer] : []);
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
        if (err?.cancelledByEpoch || err?.isDisposed) return;
        post({ type: "error", id: null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "classify") {
    const reqDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await classifyAudio({
          id: msg.id,
          audio: msg.audio,
          labels: msg.labels,
          includeSpectrogram: msg.includeSpectrogram !== false,
          includeTextEmbeds: Boolean(msg.includeTextEmbeds),
          reqDispose,
        });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.isDisposed) return;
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
