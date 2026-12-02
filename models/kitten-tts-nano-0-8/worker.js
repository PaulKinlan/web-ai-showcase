// KittenTTS Nano 0.8 worker — 15M-parameter StyleTTS 2 speech synthesis entirely on-device via raw
// ONNX Runtime Web and pure-WASM eSpeak-NG phonemization (off the main thread).
//
// Model:      KittenML/kitten-tts-nano-0.8-int8 (Apache-2.0, commit 84781d74e29ee25217551556398b42f80593a813)
// Files:      kitten_tts_nano_v0_8.onnx (24.37 MB) + voices.npz (3.28 MB) + config.json (0.001 MB) = 27.65 MB
// Runtime:    onnxruntime-web@1.21.0 (isolated raw-ORT worker pin; no transformers.js StyleTTS 2 class)
// Phonemizer: phonemizer@1.2.1 (Apache-2.0 pure-WASM eSpeak-NG en-us IPA with stress & punctuation)
// Output:     24000 Hz mono Float32Array PCM across 8 voices (Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki, Leo)
//             plus continuous 256-dim latent speaker-embedding interpolation.

import {
  blendStyleVectors,
  buildTokenIds,
  computeAudioStats,
  concatAudioClips,
  DEFAULT_SPEED_PRIORS,
  DEFAULT_VOICE_ALIASES,
  effectiveSpeedForVoice,
  encodeWav24k,
  MODEL_FILES,
  MODEL_REPO,
  normalizeTextForTts,
  parseNpz,
  resolveVoiceKey,
  SAMPLE_RATE,
  selectStyleVector,
  splitForPhonemizer,
  splitTextChunks,
  TRIM_TAIL_SAMPLES,
  trimWaveformTail,
  vectorCosineSimilarity,
  vectorL2Norm,
  voiceInfoFor,
} from "./kitten-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const PHONEMIZER_URL = "https://cdn.jsdelivr.net/npm/phonemizer@1.2.1/dist/phonemizer.js";
const CACHE_NAME = "kitten-tts-nano-cache";
const BASE_URL = `https://huggingface.co/${MODEL_REPO}/resolve/main`;

let ort = null;
let phonemizeFn = null;
let session = null;
let voices = null;
let config = null;
let outputName = null;
let loadingPromise = null;

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

/**
 * Fetch and cache a Hugging Face model asset inside Cache Storage under its real repo URL so
 * lib/model-cache.js auto-initialises on repeat visits and Clear cached model works cleanly.
 */
async function fetchCachedAsset(fileName, cache, contentType) {
  const url = `${BASE_URL}/${fileName}`;
  post({ type: "progress", p: { status: "initiate", name: MODEL_REPO, file: fileName } });

  const hit = await cache.match(url);
  if (hit) {
    const ab = await hit.arrayBuffer();
    post({
      type: "progress",
      p: { status: "progress", name: MODEL_REPO, file: fileName, loaded: ab.byteLength, total: ab.byteLength },
    });
    post({ type: "progress", p: { status: "done", name: MODEL_REPO, file: fileName } });
    return new Uint8Array(ab);
  }

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const net = await fetch(url);
      if (!net.ok || !net.body) {
        throw new Error(`HTTP ${net.status} downloading ${fileName}`);
      }
      const total = Number(net.headers.get("content-length")) || 0;
      const reader = net.body.getReader();
      const chunks = [];
      let received = 0;
      let lastReport = 0;

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        const now = performance.now();
        if (now - lastReport >= 60 || (total > 0 && received >= total)) {
          lastReport = now;
          post({
            type: "progress",
            p: { status: "progress", name: MODEL_REPO, file: fileName, loaded: received, total: total || received },
          });
        }
      }

      if (total > 0 && received < total) {
        throw new Error(`Truncated download for ${fileName} (${received}/${total} bytes)`);
      }

      const buf = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        buf.set(c, off);
        off += c.length;
      }

      await cache.put(
        url,
        new Response(buf, {
          headers: {
            "content-length": String(received),
            "content-type": contentType,
          },
        }),
      );

      post({
        type: "progress",
        p: { status: "progress", name: MODEL_REPO, file: fileName, loaded: received, total: received },
      });
      post({ type: "progress", p: { status: "done", name: MODEL_REPO, file: fileName } });
      return buf;
    } catch (err) {
      lastErr = err;
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 1200 * (attempt + 1)));
      }
    }
  }
  throw lastErr;
}

function postReady() {
  if (!session || !voices || !config) return;
  post({
    type: "ready",
    device: "wasm",
    inputNames: [...session.inputNames],
    outputNames: [...session.outputNames],
    voiceKeys: Object.keys(voices),
    speedPriors: config.speed_priors || DEFAULT_SPEED_PRIORS,
    voiceAliases: config.voice_aliases || DEFAULT_VOICE_ALIASES,
  });
}

async function ensureLoaded() {
  if (session && voices && config && phonemizeFn) return;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const [ortMod, phonMod] = await Promise.all([
      import(ORT_URL),
      import(PHONEMIZER_URL),
    ]);
    ort = ortMod;
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1; // Safe without COOP/COEP on static GitHub Pages hosts.

    if (typeof phonMod.phonemize !== "function") {
      throw new Error("phonemizer@1.2.1 did not export phonemize()");
    }
    phonemizeFn = phonMod.phonemize;

    const cache = await caches.open(CACHE_NAME);
    const configBytes = await fetchCachedAsset(MODEL_FILES.config, cache, "application/json");
    config = JSON.parse(new TextDecoder("utf-8").decode(configBytes));

    // Fetch voices.npz and kitten_tts_nano_v0_8.onnx in parallel so <model-download-status>
    // reports the full ~27.6 MB total immediately and avoids sequential CDN roundtrips.
    const [voicesBytes, onnxBytes] = await Promise.all([
      fetchCachedAsset(config.voices || MODEL_FILES.voices, cache, "application/octet-stream"),
      fetchCachedAsset(config.model_file || MODEL_FILES.onnx, cache, "application/octet-stream"),
    ]);
    voices = await parseNpz(voicesBytes);

    session = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
    });
    outputName = session.outputNames.includes("waveform")
      ? "waveform"
      : session.outputNames[0];
  })().finally(() => {
    loadingPromise = null;
  });

  return loadingPromise;
}

/**
 * Convert an English text chunk to eSpeak-NG en-us IPA while preserving prosodic punctuation
 * (`; : , . ! ? ¡ ¿ — …`) across clause boundaries.
 */
async function phonemizeChunk(chunk) {
  const parts = splitForPhonemizer(chunk);
  let ipa = "";
  for (const part of parts) {
    if (part.kind === "punct") {
      ipa += part.value;
    } else {
      const lines = await phonemizeFn(part.value, "en-us");
      const phrase = Array.isArray(lines) ? lines.join(" ").trim() : String(lines ?? "").trim();
      if (!phrase) continue;
      if (ipa && !ipa.endsWith(" ")) ipa += " ";
      ipa += phrase;
    }
  }
  return ipa.trim();
}

async function runOnnxChunk(tensorData, styleVec, effectiveSpeed) {
  const feeds = {
    input_ids: new ort.Tensor("int64", tensorData, [1, tensorData.length]),
    style: new ort.Tensor("float32", styleVec, [1, styleVec.length]),
    speed: new ort.Tensor("float32", new Float32Array([effectiveSpeed]), [1]),
  };
  const out = await session.run(feeds);
  const raw = out[outputName];
  const pcm = raw?.data instanceof Float32Array ? raw.data : new Float32Array(raw?.data || []);
  return trimWaveformTail(pcm, TRIM_TAIL_SAMPLES);
}

async function synthesize(id, rawText, opts = {}) {
  await ensureLoaded();
  const t0 = performance.now();

  const aliases = config?.voice_aliases || DEFAULT_VOICE_ALIASES;
  const priors = config?.speed_priors || DEFAULT_SPEED_PRIORS;
  const voiceKey = resolveVoiceKey(opts.voice || "Bella", aliases);
  const voiceMeta = voiceInfoFor(voiceKey);
  const voiceMatrix = voices[voiceKey];
  if (!voiceMatrix) {
    throw new Error(`Voice "${voiceKey}" not found in voices.npz`);
  }

  const doNormalize = opts.normalize !== false;
  const normalizedText = doNormalize ? normalizeTextForTts(rawText) : String(rawText ?? "").trim();
  const chunks = splitTextChunks(normalizedText);
  if (!chunks.length) {
    throw new Error("Enter some text to synthesize.");
  }

  const speedInfo = effectiveSpeedForVoice(opts.speed ?? 1.0, voiceKey, priors);
  const chunkClips = [];
  const chunkTrace = [];

  for (const chunk of chunks) {
    const ipa = await phonemizeChunk(chunk);
    const built = buildTokenIds(ipa);
    const { refId, rows, cols, style } = selectStyleVector(voiceMatrix, chunk.length);
    const pcmChunk = await runOnnxChunk(built.tensorData, style, speedInfo.effectiveSpeed);
    chunkClips.push(pcmChunk);
    chunkTrace.push({
      text: chunk,
      ipa,
      tokenizedIpa: built.tokenizedIpa,
      tokenIds: built.wrappedIds,
      tokenCount: built.wrappedIds.length,
      mapped: built.mapped,
      skipped: built.skipped,
      refId,
      voiceRows: rows,
      styleDim: cols,
      styleNorm: Math.round(vectorL2Norm(style) * 1000) / 1000,
      stylePreview: Array.from(style.subarray(0, 12), (v) => Math.round(v * 1000) / 1000),
      samples: pcmChunk.length,
    });
  }

  const pcm = chunkClips.length === 1 ? chunkClips[0] : concatAudioClips(chunkClips, SAMPLE_RATE, 0);
  const ms = Math.round(performance.now() - t0);
  const durSec = pcm.length / SAMPLE_RATE;
  const rtf = durSec > 0 ? Math.round(((ms / 1000) / durSec) * 100) / 100 : 0;
  const stats = computeAudioStats(pcm);
  const wav = encodeWav24k(pcm, SAMPLE_RATE);

  post(
    {
      type: "result",
      id,
      pcm,
      wav,
      rate: SAMPLE_RATE,
      durSec,
      ms,
      rtf,
      rms: stats.rms,
      peak: stats.peak,
      finite: stats.finite,
      device: "wasm",
      inspection: {
        original: String(rawText ?? ""),
        normalized: normalizedText,
        voiceAlias: voiceMeta.alias,
        voiceKey,
        requestedSpeed: speedInfo.requestedSpeed,
        speedPrior: speedInfo.speedPrior,
        effectiveSpeed: speedInfo.effectiveSpeed,
        ipaFull: chunkTrace.map((c) => c.ipa).join(" "),
        totalTokens: chunkTrace.reduce((acc, c) => acc + c.tokenCount, 0),
        chunks: chunkTrace,
      },
    },
    [pcm.buffer, wav],
  );
}

/**
 * Synthesize using a custom mathematical blend of 2 or 3 real 256-dim StyleTTS 2 speaker vectors
 * from `voices.npz` before running the ONNX graph.
 */
async function synthesizeBlend(id, rawText, opts = {}) {
  await ensureLoaded();
  const t0 = performance.now();

  const aliases = config?.voice_aliases || DEFAULT_VOICE_ALIASES;
  const priors = config?.speed_priors || DEFAULT_SPEED_PRIORS;
  const rawWeights = Array.isArray(opts.weights) && opts.weights.length
    ? opts.weights
    : [{ voice: "Bella", weight: 0.5 }, { voice: "Jasper", weight: 0.5 }];

  const doNormalize = opts.normalize !== false;
  const normalizedText = doNormalize ? normalizeTextForTts(rawText) : String(rawText ?? "").trim();
  const chunks = splitTextChunks(normalizedText);
  if (!chunks.length) {
    throw new Error("Enter some text to synthesize.");
  }

  let totalW = 0;
  const resolved = rawWeights.map((entry) => {
    const key = resolveVoiceKey(entry.voice, aliases);
    const meta = voiceInfoFor(key);
    const matrix = voices[key];
    if (!matrix) throw new Error(`Voice "${key}" not found in voices.npz`);
    const weight = Math.max(0, Number(entry.weight) || 0);
    totalW += weight;
    return { alias: meta.alias, key, matrix, weight, prior: Number(priors[key] ?? 0.8) };
  });
  if (totalW <= 0) resolved[0].weight = 1;
  const normSum = resolved.reduce((s, r) => s + r.weight, 0);
  for (const r of resolved) r.normWeight = r.weight / normSum;

  const blendedPrior = resolved.reduce((acc, r) => acc + r.prior * r.normWeight, 0);
  const reqSpeed = Math.max(0.5, Math.min(2.0, Number(opts.speed) || 1.0));
  const effectiveSpeed = Math.round(reqSpeed * blendedPrior * 10000) / 10000;

  const chunkClips = [];
  let firstBlendStats = null;
  const ipaParts = [];
  let totalTokens = 0;

  for (const chunk of chunks) {
    const ipa = await phonemizeChunk(chunk);
    ipaParts.push(ipa);
    const built = buildTokenIds(ipa);
    totalTokens += built.wrappedIds.length;

    const picked = resolved.map((r) => {
      const sel = selectStyleVector(r.matrix, chunk.length);
      return { ...r, refId: sel.refId, vector: sel.style };
    });
    const blended = blendStyleVectors(picked.map((p) => ({ vector: p.vector, weight: p.normWeight })));
    if (!firstBlendStats) {
      firstBlendStats = {
        refId: picked[0].refId,
        styleNorm: Math.round(vectorL2Norm(blended) * 1000) / 1000,
        stylePreview: Array.from(blended.subarray(0, 24), (v) => Math.round(v * 1000) / 1000),
        similarities: picked.map((p) => ({
          alias: p.alias,
          key: p.key,
          weight: Math.round(p.normWeight * 1000) / 1000,
          cosine: Math.round(vectorCosineSimilarity(blended, p.vector) * 1000) / 1000,
        })),
      };
    }

    const pcmChunk = await runOnnxChunk(built.tensorData, blended, effectiveSpeed);
    chunkClips.push(pcmChunk);
  }

  const pcm = chunkClips.length === 1 ? chunkClips[0] : concatAudioClips(chunkClips, SAMPLE_RATE, 0);
  const ms = Math.round(performance.now() - t0);
  const durSec = pcm.length / SAMPLE_RATE;
  const rtf = durSec > 0 ? Math.round(((ms / 1000) / durSec) * 100) / 100 : 0;
  const stats = computeAudioStats(pcm);
  const wav = encodeWav24k(pcm, SAMPLE_RATE);

  post(
    {
      type: "result",
      id,
      pcm,
      wav,
      rate: SAMPLE_RATE,
      durSec,
      ms,
      rtf,
      rms: stats.rms,
      peak: stats.peak,
      finite: stats.finite,
      device: "wasm",
      blend: {
        ...firstBlendStats,
        requestedSpeed: reqSpeed,
        blendedPrior: Math.round(blendedPrior * 1000) / 1000,
        effectiveSpeed,
        ipaFull: ipaParts.join(" "),
        totalTokens,
      },
    },
    [pcm.buffer, wav],
  );
}

async function disposeModel() {
  if (session) {
    try {
      await session.release?.();
    } catch {
      // Ignore ORT release errors on teardown.
    }
    session = null;
  }
  voices = null;
  config = null;
  outputName = null;
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "load") {
      await ensureLoaded();
      postReady();
    } else if (type === "synthesize") await synthesize(id, e.data.text, e.data.opts);
    else if (type === "synthesizeBlend") await synthesizeBlend(id, e.data.text, e.data.opts);
    else if (type === "dispose") await disposeModel();
  } catch (err) {
    console.error("[kitten-tts-nano-0-8 worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
