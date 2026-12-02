// Voice Director Stage 2 worker — Instant CPU WASM draft table-read via Kitten TTS 2 Pico (int8).
//
// Model:   KittenML/kitten-tts-2-pico (Apache-2.0, commit a5632deac7d92f6178db814d933eba746a97f2dc)
// Files:   kitten_tts_2_pico_en.onnx (7.95 MB int8; int4 rejected by ORT 1.21.0 due to duplicate node
//          name /GatherSliceToSplitFusion/) + voices_en.npz (2.09 MB) + vocab.json + g2p/cmu_misaki_us.json (3.42 MB).
// Runtime: Isolated ONNX Runtime Web 1.21.0 WASM (zero WebGPU required, 24 kHz mono PCM output).

import {
  clamp,
  computeAudioStats,
  getPicoVoice,
  ipaToPicoTokenIds,
  normalizeEnglishForPico,
  parseNpz,
  PICO_G2P_FILE,
  PICO_ONNX_FILE,
  PICO_TRIM_TAIL_SAMPLES,
  PICO_VOCAB_FILE,
  PICO_VOICES_FILE,
  SAMPLE_RATE,
  selectStyleVector,
  splitTextForPico,
  textToMisakiIpa,
  trimWaveformTail,
} from "./director-core.mjs";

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

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function fetchCachedAsset(filePath, cache, contentType) {
  const url = `${BASE_URL}/${filePath}`;
  post({ type: "progress", p: { status: "initiate", name: "KittenML/kitten-tts-2-pico", file: filePath } });

  const hit = await cache.match(url);
  if (hit) {
    const ab = await hit.arrayBuffer();
    post({
      type: "progress",
      p: { status: "progress", name: "KittenML/kitten-tts-2-pico", file: filePath, loaded: ab.byteLength, total: ab.byteLength },
    });
    post({ type: "progress", p: { status: "done", name: "KittenML/kitten-tts-2-pico", file: filePath } });
    return new Uint8Array(ab);
  }

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const net = await fetch(url);
      if (!net.ok || !net.body) throw new Error(`HTTP ${net.status} fetching ${filePath}`);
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
            p: { status: "progress", name: "KittenML/kitten-tts-2-pico", file: filePath, loaded: received, total: total || received },
          });
        }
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

      await cache.put(
        url,
        new Response(buf, {
          headers: { "content-length": String(received), "content-type": contentType },
        }),
      );
      post({
        type: "progress",
        p: { status: "progress", name: "KittenML/kitten-tts-2-pico", file: filePath, loaded: received, total: received },
      });
      post({ type: "progress", p: { status: "done", name: "KittenML/kitten-tts-2-pico", file: filePath } });
      return buf;
    } catch (err) {
      lastErr = err;
      if (attempt < 2) await new Promise((r) => setTimeout(r, 900 * (attempt + 1)));
    }
  }
  throw lastErr;
}

async function ensureLoaded() {
  if (session && voices && vocab && cmuDict) return;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    ort = await import(ORT_URL);
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1;

    const cache = await caches.open(CACHE_NAME);
    const [vocabBytes, g2pBytes, voicesBytes, onnxBytes] = await Promise.all([
      fetchCachedAsset(PICO_VOCAB_FILE, cache, "application/json"),
      fetchCachedAsset(PICO_G2P_FILE, cache, "application/json"),
      fetchCachedAsset(PICO_VOICES_FILE, cache, "application/octet-stream"),
      fetchCachedAsset(PICO_ONNX_FILE, cache, "application/octet-stream"),
    ]);

    const td = new TextDecoder("utf-8");
    vocab = JSON.parse(td.decode(vocabBytes));
    cmuDict = JSON.parse(td.decode(g2pBytes));
    voices = await parseNpz(voicesBytes);

    session = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
    });
    outputName = session.outputNames.includes("waveform") ? "waveform" : session.outputNames[0];
  })().finally(() => {
    loadingPromise = null;
  });

  return loadingPromise;
}

async function synthesizeDraft(id, { text, voice = "eleanor", speed = 1.0 } = {}) {
  await ensureLoaded();
  const t0 = performance.now();
  const voiceMeta = getPicoVoice(voice);
  const voiceMatrix = voices[voiceMeta.key] || voices[Object.keys(voices)[0]];
  if (!voiceMatrix) throw new Error(`Voice "${voiceMeta.key}" unavailable in voices_en.npz`);

  const normalized = normalizeEnglishForPico(text);
  const chunks = splitTextForPico(normalized);
  if (!chunks.length) throw new Error("Enter spoken cue text (beyond stage tags) for draft read-through.");

  const clampedSpeed = clamp(speed, 0.7, 1.5);
  const clips = [];
  const ipaParts = [];
  let totalTokens = 0;

  for (const chunk of chunks) {
    const { ipa } = textToMisakiIpa(chunk, cmuDict);
    ipaParts.push(ipa);
    const { tensorData, ids } = ipaToPicoTokenIds(ipa, vocab);
    totalTokens += ids.length;
    const { style } = selectStyleVector(voiceMatrix, chunk.length);
    const feeds = {
      input_ids: new ort.Tensor("int64", tensorData, [1, tensorData.length]),
      style: new ort.Tensor("float32", style, [1, style.length]),
      speed: new ort.Tensor("float32", new Float32Array([clampedSpeed]), [1]),
    };
    const out = await session.run(feeds);
    const raw = out[outputName]?.data;
    const pcmChunk = raw instanceof Float32Array ? raw : new Float32Array(raw || []);
    clips.push(trimWaveformTail(pcmChunk, PICO_TRIM_TAIL_SAMPLES));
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

  const ms = Math.round(performance.now() - t0);
  const durSec = pcm.length / SAMPLE_RATE;
  const rtf = durSec > 0 ? Math.round(((ms / 1000) / durSec) * 100) / 100 : 0;
  const stats = computeAudioStats(pcm);

  if (!pcm.length || !stats.finite) {
    throw new Error(`Kitten TTS 2 Pico returned invalid audio (${pcm.length} samples, ${stats.nan} NaN).`);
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
      peak: stats.peak,
      nan: stats.nan,
      finite: stats.finite,
      voice: voiceMeta.key,
      ipa: ipaParts.join(" "),
      tokenCount: totalTokens,
      device: "wasm",
      dtype: "int8",
    },
    [pcm.buffer],
  );
}

async function disposeModel() {
  if (session) {
    try {
      await session.release?.();
    } catch {
      // Ignore ORT cleanup errors.
    }
    session = null;
  }
  voices = null;
  vocab = null;
  cmuDict = null;
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const d = e.data || {};
  try {
    if (d.type === "load") {
      await ensureLoaded();
      post({
        type: "ready",
        device: "wasm",
        dtype: "int8",
        voices: Object.keys(voices || {}),
      });
    } else if (d.type === "draft") {
      await synthesizeDraft(d.id, d);
    } else if (d.type === "dispose") {
      await disposeModel();
    }
  } catch (err) {
    post({ type: "error", id: d.id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
