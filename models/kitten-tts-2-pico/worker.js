// Kitten TTS 2 Pico Web Worker — off-main-thread 24 kHz neural text-to-speech via
// isolated ONNX Runtime Web 1.21.0 CPU WASM + bundled Misaki US G2P dictionary.
//
// Model:   KittenML/kitten-tts-2-pico (Apache-2.0, commit a5632deac7d92f6178db814d933eba746a97f2dc)
// Files:   kitten_tts_2_pico_en.onnx (7.95 MB int8; int4 rejected by ORT 1.21.0 due to duplicate
//          node name /GatherSliceToSplitFusion/) + voices_en.npz (2.09 MB)
//          + g2p/cmu_misaki_us.json (3.42 MB) + vocab.json (1.3 KB) = 13.46 MB decimal.
// Cache:   Stores assets under their real Hugging Face URLs in Cache Storage so
//          lib/model-cache.js + createModelLoader auto-initialise on return visits.

import {
  clamp,
  computeAudioStats,
  DEFAULT_SPEED,
  getPicoVoice,
  HF_MODEL_ID,
  ipaToPicoTokenIds,
  MAX_SPEED,
  MIN_SPEED,
  MODEL_DTYPE,
  MODEL_FILES,
  MODEL_SIZE_MB,
  normalizeEnglishForPico,
  parseNpz,
  SAMPLE_RATE,
  selectStyleVector,
  splitTextForPico,
  textToMisakiIpa,
  TRIM_TAIL_SAMPLES,
  trimWaveformTail,
} from "./pico-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "kitten-tts-2-pico-cache";
const BASE_URL = "https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/main";

let ort = null;
let session = null;
let voices = null;
let vocab = null;
let cmuDict = null;
let outputName = "waveform";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strict FIFO serialization for all ORT load / synthesis / dispose calls.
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

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

const lastProgressAt = new Map();
function emitProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function fetchCachedAsset(filePath, cache, contentType, myLoadEpoch, myDisposeEpoch) {
  const url = `${BASE_URL}/${filePath}`;
  emitProgress({ status: "initiate", name: HF_MODEL_ID, file: filePath });

  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError(`Download cancelled for ${filePath}`);
  }

  const hit = cache ? await cache.match(url) : null;
  if (hit) {
    const ab = await hit.arrayBuffer();
    emitProgress({
      status: "progress",
      name: HF_MODEL_ID,
      file: filePath,
      loaded: ab.byteLength,
      total: ab.byteLength,
    });
    emitProgress({ status: "done", name: HF_MODEL_ID, file: filePath });
    return new Uint8Array(ab);
  }

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const net = await fetch(url);
      if (!net.ok || !net.body) {
        throw new Error(`HTTP ${net.status} downloading ${filePath}`);
      }
      const total = Number(net.headers.get("content-length")) || 0;
      const reader = net.body.getReader();
      const chunks = [];
      let received = 0;

      for (;;) {
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
          try {
            await reader.cancel();
          } catch {
            // Ignore stream cancellation errors.
          }
          throw makeCancelError(`Download aborted for ${filePath}`);
        }
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        emitProgress({
          status: "progress",
          name: HF_MODEL_ID,
          file: filePath,
          loaded: received,
          total: total || received,
        });
      }

      if (total > 0 && received < total) {
        throw new Error(`Truncated download for ${filePath} (${received}/${total} bytes)`);
      }

      const buf = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        buf.set(c, off);
        off += c.length;
      }

      if (cache) {
        try {
          await cache.put(
            url,
            new Response(buf, {
              headers: {
                "content-length": String(received),
                "content-type": contentType,
              },
            }),
          );
        } catch {
          // Cache Storage quota/privacy fallback: keep in-memory bytes usable.
        }
      }

      emitProgress({
        status: "progress",
        name: HF_MODEL_ID,
        file: filePath,
        loaded: received,
        total: received,
      });
      emitProgress({ status: "done", name: HF_MODEL_ID, file: filePath });
      return buf;
    } catch (err) {
      if (err?.cancelledByEpoch) throw err;
      lastErr = err;
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 900 * (attempt + 1)));
      }
    }
  }
  throw lastErr;
}

async function disposeLoaded() {
  const prev = session;
  session = null;
  voices = null;
  vocab = null;
  cmuDict = null;
  loadingPromise = null;
  if (prev) {
    try {
      await prev.release?.();
    } catch {
      // Ignore ORT cleanup errors during worker teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (session && voices && vocab && cmuDict) {
    if (emitReady) {
      post({
        type: "ready",
        device: "wasm",
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        voices: Object.keys(voices),
      });
    }
    return session;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !session) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) {
      post({
        type: "ready",
        device: "wasm",
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        voices: Object.keys(voices || {}),
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    ort = await import(ORT_URL);
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before cache fetch");
    }

    const cache = "caches" in self ? await caches.open(CACHE_NAME).catch(() => null) : null;
    const [vocabBytes, g2pBytes, voicesBytes, onnxBytes] = await Promise.all([
      fetchCachedAsset(MODEL_FILES.vocab, cache, "application/json", myLoadEpoch, myDisposeEpoch),
      fetchCachedAsset(MODEL_FILES.g2p, cache, "application/json", myLoadEpoch, myDisposeEpoch),
      fetchCachedAsset(
        MODEL_FILES.voices,
        cache,
        "application/octet-stream",
        myLoadEpoch,
        myDisposeEpoch,
      ),
      fetchCachedAsset(
        MODEL_FILES.onnx,
        cache,
        "application/octet-stream",
        myLoadEpoch,
        myDisposeEpoch,
      ),
    ]);

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before ORT session creation");
    }

    const td = new TextDecoder("utf-8");
    const parsedVocab = JSON.parse(td.decode(vocabBytes));
    const parsedG2p = JSON.parse(td.decode(g2pBytes));
    const parsedVoices = await parseNpz(voicesBytes);

    const created = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await created.release?.();
      } catch {
        // Ignore release errors on cancelled session.
      }
      throw makeCancelError("Model load cancelled after ORT session creation");
    }

    vocab = parsedVocab;
    cmuDict = parsedG2p;
    voices = parsedVoices;
    session = created;
    outputName = session.outputNames.includes("waveform") ? "waveform" : session.outputNames[0];
    return session;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({
        type: "ready",
        device: "wasm",
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        voices: Object.keys(voices || {}),
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function synthesize({
  id,
  text,
  voice = "eleanor",
  speed = DEFAULT_SPEED,
  normalize = true,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Synthesis cancelled by dispose before start");
  }
  if (!session || !voices || !vocab || !cmuDict) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !session) {
    throw makeCancelError("Synthesis cancelled by dispose or reload");
  }

  const rawText = String(text ?? "").trim();
  if (!rawText) {
    throw new Error("Enter English text to synthesize.");
  }

  const voiceMeta = getPicoVoice(voice);
  const voiceMatrix = voices[voiceMeta.key] || voices[Object.keys(voices)[0]];
  if (!voiceMatrix) {
    throw new Error(`Voice "${voiceMeta.key}" unavailable in voices_en.npz`);
  }

  const normalizedText = normalize ? normalizeEnglishForPico(rawText) : rawText;
  const chunks = splitTextForPico(normalizedText);
  if (!chunks.length || !/[A-Za-z]/.test(normalizedText)) {
    throw new Error("Enter at least one speakable English word (punctuation-only input cannot be synthesized).");
  }

  const clampedSpeed = clamp(speed, MIN_SPEED, MAX_SPEED);
  const t0 = performance.now();
  const clips = [];
  const ipaParts = [];
  const allOov = [];
  const allTrace = [];
  const chunkDetails = [];
  let totalTokens = 0;

  for (const chunk of chunks) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Synthesis cancelled mid-utterance by dispose");
    }
    const { ipa, oov, wordTrace } = textToMisakiIpa(chunk, cmuDict);
    ipaParts.push(ipa);
    for (const w of oov) allOov.push(w);
    for (const tr of wordTrace) allTrace.push(tr);

    const { ids, tensorData, skipped } = ipaToPicoTokenIds(ipa, vocab);
    if (ids.length <= 2) {
      throw new Error("Text produced zero mapped IPA phoneme tokens for Kitten TTS 2 Pico.");
    }
    totalTokens += ids.length;
    const { refId, rows, cols, style } = selectStyleVector(voiceMatrix, chunk.length);
    const feeds = {
      input_ids: new ort.Tensor("int64", tensorData, [1, tensorData.length]),
      style: new ort.Tensor("float32", style, [1, style.length]),
      speed: new ort.Tensor("float32", new Float32Array([clampedSpeed]), [1]),
    };
    const out = await session.run(feeds);
    const raw = out[outputName]?.data;
    const pcmChunk = raw instanceof Float32Array ? raw : new Float32Array(raw || []);
    const trimmed = trimWaveformTail(pcmChunk, TRIM_TAIL_SAMPLES);
    clips.push(trimmed);
    chunkDetails.push({
      text: chunk,
      ipa,
      tokenCount: ids.length,
      skippedCount: skipped.length,
      refId,
      styleRows: rows,
      styleDim: cols,
      samples: trimmed.length,
    });
  }

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Synthesis result discarded after dispose or reload");
  }

  let pcm;
  if (clips.length === 1) {
    pcm = clips[0];
  } else {
    const gap = Math.round(0.12 * SAMPLE_RATE);
    const totalLen = clips.reduce((acc, c, idx) => acc + c.length + (idx < clips.length - 1 ? gap : 0), 0);
    pcm = new Float32Array(totalLen);
    let off = 0;
    for (let i = 0; i < clips.length; i++) {
      pcm.set(clips[i], off);
      off += clips[i].length + (i < clips.length - 1 ? gap : 0);
    }
  }

  const ms = Math.max(1, Math.round(performance.now() - t0));
  const stats = computeAudioStats(pcm, SAMPLE_RATE);
  const durSec = stats.durationSec;
  const rtf = durSec > 0 ? Math.round(((ms / 1000) / durSec) * 1000) / 1000 : 0;

  if (!pcm.length || !stats.finite) {
    throw new Error(`Kitten TTS 2 Pico produced invalid PCM (${pcm.length} samples, ${stats.nanCount} NaN).`);
  }

  post(
    {
      type: "result",
      id,
      pcm,
      rate: SAMPLE_RATE,
      durSec,
      ms,
      rtf,
      rms: stats.rms,
      rmsDb: stats.rmsDb,
      peak: stats.peak,
      peakDb: stats.peakDb,
      clippedSamples: stats.clippedSamples,
      clippingPct: stats.clippingPct,
      zcr: stats.zcr,
      spectralCentroidHz: stats.spectralCentroidHz,
      nanCount: stats.nanCount,
      finite: stats.finite,
      voice: voiceMeta.key,
      voiceLabel: voiceMeta.label,
      speed: clampedSpeed,
      originalText: rawText,
      normalizedText,
      ipa: ipaParts.join(" "),
      tokenCount: totalTokens,
      oovWords: allOov,
      wordTrace: allTrace.slice(0, 64),
      chunks: chunkDetails,
      refId: chunkDetails[0]?.refId ?? 0,
      styleRows: chunkDetails[0]?.styleRows ?? 0,
      styleDim: chunkDetails[0]?.styleDim ?? 0,
      device: "wasm",
      dtype: MODEL_DTYPE,
    },
    [pcm.buffer],
  );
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
    } else if (type === "synthesize") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        synthesize({
          id,
          text: data.text,
          voice: data.voice,
          speed: data.speed,
          normalize: data.normalize !== false,
          reqDisposeEpoch,
        })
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

import "../../lib/cos-worker-bridge.mjs";
