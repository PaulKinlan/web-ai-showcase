// Unit, multilingual token-space, WAV codec, 80-bin Log-Mel & 30s padding stats,
// DSP perturbation (incl. hard clipping) & hallucination traps, Unicode WER diff,
// CSV formula-safety, sanitized SRT/VTT/MD/JSON exports, worker FIFO/epoch/dispose,
// mic recorder, NON_LITERAL_STAGE_PATTERNS, and static contract tests for models/whisper-base/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  ABLATION_LANG_CODES,
  addGaussianNoiseAtSnr,
  applyBandpassFilter,
  applyGainDb,
  applyHardClipping,
  ATTENTION_HEADS,
  buildWhisperPromptTokens,
  CHUNKING_PRESETS,
  COMBINED_SIZE_MB,
  computeAudioStats,
  computeFlatLatencyStats,
  computeLogMelPreview,
  computeWaveformBins,
  computeWerAndDiff,
  countNonFiniteSamples,
  D_MODEL,
  DECODER_LAYERS,
  encodeMonoWav,
  ENCODER_LAYERS,
  escapeCsvCell,
  estimatePaddingStats,
  formatCsvRows,
  formatJsonExport,
  formatMarkdown,
  formatSrt,
  formatVtt,
  generatePureTone,
  generateSilence,
  HF_MODEL_ID,
  LANGUAGE_OPTIONS,
  languageDisplayName,
  MODEL_DTYPE,
  MODEL_LICENSE,
  MODEL_PARAMS,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_TOTAL_MB,
  NLI_DTYPE,
  NLI_MODEL_ID,
  NLI_SIZE_BYTES,
  NLI_SIZE_MB,
  normalizeTimestampChunks,
  normalizeWordsForWer,
  parseWavToMono16k,
  PERTURBATION_PRESETS,
  PRESET_CLIPS,
  resampleLinear,
  resampleSpeed,
  ROUTER_PRESETS,
  SAMPLE_RATE,
  sanitizeExportText,
  sanitizePcm,
  SCALING_DURATIONS,
  sliceDurationSec,
  TASK_OPTIONS,
  UPSTREAM_HF_ID,
  VOCAB_SIZE,
  WHISPER_LANG_CODES_99,
  WHISPER_LANG_COUNT,
  WHISPER_MAX_FRAMES,
  WHISPER_MEL_BINS,
  WHISPER_NO_TIMESTAMPS_TOKEN_ID,
  WHISPER_SAMPLES_30S,
  WHISPER_SOT_TOKEN_ID,
  WHISPER_TASK_TOKENS,
  WHISPER_WINDOW_SEC,
} from "../models/whisper-base/whisper-base-core.mjs";
import {
  createMicRecorder,
  formatDisposeStatus,
  isDisposedError,
  parseCandidateLabels,
  WhisperBaseEngine,
  ZeroShotNliClient,
} from "../models/whisper-base/whisper-base.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "whisper-base");

// ── 1. Model Metadata & Multilingual Token Space ─────────────────────────────

test("model metadata constants match Hugging Face ?blobs=true and upstream model card", () => {
  assert.equal(HF_MODEL_ID, "Xenova/whisper-base");
  assert.equal(UPSTREAM_HF_ID, "openai/whisper-base");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(MODEL_SIZE_BYTES, 76_908_389);
  assert.equal(MODEL_SIZE_MB, 76.91);
  assert.equal(MODEL_TOTAL_BYTES, 79_677_901);
  assert.equal(MODEL_TOTAL_MB, 79.68);
  assert.equal(MODEL_PARAMS, "72.6M");
  assert.equal(ENCODER_LAYERS, 6);
  assert.equal(DECODER_LAYERS, 6);
  assert.equal(D_MODEL, 512);
  assert.equal(ATTENTION_HEADS, 8);
  assert.equal(VOCAB_SIZE, 51865);
  assert.equal(WHISPER_LANG_COUNT, 99);
  assert.equal(WHISPER_LANG_CODES_99.length, 99);
  assert.equal(WHISPER_SOT_TOKEN_ID, 50258);
  assert.deepEqual(WHISPER_TASK_TOKENS, { translate: 50358, transcribe: 50359 });
  assert.equal(WHISPER_NO_TIMESTAMPS_TOKEN_ID, 50363);
  assert.equal(SAMPLE_RATE, 16000);
  assert.equal(WHISPER_MEL_BINS, 80);
  assert.equal(WHISPER_WINDOW_SEC, 30);
  assert.equal(WHISPER_SAMPLES_30S, 480000);
  assert.equal(WHISPER_MAX_FRAMES, 3000);
  assert.equal(NLI_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(NLI_DTYPE, "q8");
  assert.equal(NLI_SIZE_BYTES, 87_246_587);
  assert.equal(NLI_SIZE_MB, 87.3);
  assert.equal(COMBINED_SIZE_MB, 164.2);
  assert.deepEqual(SCALING_DURATIONS, [2, 5, 8, 11]);
  assert.equal(CHUNKING_PRESETS.length, 4);
  assert.equal(LANGUAGE_OPTIONS.length, 13); // auto + 12 world languages
  assert.equal(TASK_OPTIONS.length, 2);
  assert.deepEqual(ABLATION_LANG_CODES, ["auto", "en", "fr", "es", "de", "ja"]);
  assert.ok(PRESET_CLIPS.length >= 8);
  assert.equal(PERTURBATION_PRESETS.length, 9);
  assert.ok(PERTURBATION_PRESETS.some((p) => p.kind === "clipping"));
  assert.ok(ROUTER_PRESETS.length >= 3);

  const frTranslate = buildWhisperPromptTokens({
    language: "fr",
    task: "translate",
    returnTimestamps: false,
  });
  assert.deepEqual(
    frTranslate.map((t) => [t.token, t.id]),
    [
      ["<|startoftranscript|>", 50258],
      ["<|fr|>", 50265],
      ["<|translate|>", 50358],
      ["<|notimestamps|>", 50363],
    ],
  );
  const enTranscribeTs = buildWhisperPromptTokens({
    language: "en",
    task: "transcribe",
    returnTimestamps: true,
  });
  assert.deepEqual(
    enTranscribeTs.map((t) => [t.token, t.id]),
    [
      ["<|startoftranscript|>", 50258],
      ["<|en|>", 50259],
      ["<|transcribe|>", 50359],
    ],
  );
  assert.equal(languageDisplayName("nl"), "Dutch");
});

// ── 2. Multi-Bit-Depth WAV Parser & PCM Utilities ─────────────────────────────

function buildCustomWav({
  sampleRate = 16000,
  channels = 1,
  bitsPerSample = 16,
  audioFormat = 1,
  samples = [],
  extraListChunk = false,
}) {
  const bytesPerSample = bitsPerSample / 8;
  const dataBytes = samples.length * bytesPerSample;
  const listBytes = extraListChunk ? 12 : 0;
  const totalBytes = 12 + 24 + listBytes + 8 + dataBytes;
  const buf = new ArrayBuffer(totalBytes);
  const dv = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, totalBytes - 8, true);
  writeStr(8, "WAVE");
  let off = 12;
  if (extraListChunk) {
    writeStr(off, "LIST");
    dv.setUint32(off + 4, 4, true);
    writeStr(off + 8, "INFO");
    off += 12;
  }
  writeStr(off, "fmt ");
  dv.setUint32(off + 4, 16, true);
  dv.setUint16(off + 8, audioFormat, true);
  dv.setUint16(off + 10, channels, true);
  dv.setUint32(off + 12, sampleRate, true);
  dv.setUint32(off + 16, sampleRate * channels * bytesPerSample, true);
  dv.setUint16(off + 20, channels * bytesPerSample, true);
  dv.setUint16(off + 22, bitsPerSample, true);
  off += 24;
  writeStr(off, "data");
  dv.setUint32(off + 4, dataBytes, true);
  off += 8;

  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    const p = off + i * bytesPerSample;
    if (audioFormat === 3 && bitsPerSample === 32) {
      dv.setFloat32(p, v, true);
    } else if (bitsPerSample === 8) {
      dv.setUint8(p, Math.max(0, Math.min(255, Math.round(v * 128 + 128))));
    } else if (bitsPerSample === 16) {
      dv.setInt16(p, Math.round(v * 32767), true);
    } else if (bitsPerSample === 24) {
      const iv = Math.round(v * 8388607);
      dv.setUint8(p, iv & 0xff);
      dv.setUint8(p + 1, (iv >> 8) & 0xff);
      dv.setUint8(p + 2, (iv >> 16) & 0xff);
    } else if (bitsPerSample === 32) {
      dv.setInt32(p, Math.round(v * 2147483647), true);
    }
  }
  return buf;
}

test("parseWavToMono16k decodes 8/16/24/32-bit PCM, 32-bit float, stereo downmix, resampling, and skips LIST chunks", () => {
  const tone = new Float32Array(1600);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  }
  const wav16 = encodeMonoWav(tone, SAMPLE_RATE);
  const dec16 = parseWavToMono16k(wav16);
  assert.equal(dec16.length, tone.length);
  assert.ok(Math.abs(dec16[100] - tone[100]) < 1e-3);

  const wav24 = buildCustomWav({
    sampleRate: 16000,
    channels: 2,
    bitsPerSample: 24,
    audioFormat: 1,
    samples: [0.6, -0.2, -0.4, 0.4],
    extraListChunk: true,
  });
  const dec24 = parseWavToMono16k(wav24);
  assert.equal(dec24.length, 2);
  assert.ok(Math.abs(dec24[0] - 0.2) < 1e-4);
  assert.ok(Math.abs(dec24[1]) < 1e-4);

  const wav32 = buildCustomWav({
    sampleRate: 32000,
    channels: 1,
    bitsPerSample: 32,
    audioFormat: 1,
    samples: new Array(320).fill(0.25),
  });
  const dec32 = parseWavToMono16k(wav32);
  assert.equal(dec32.length, 160);
  assert.ok(Math.abs(dec32[50] - 0.25) < 1e-5);

  const wavFloat = buildCustomWav({
    sampleRate: 16000,
    channels: 1,
    bitsPerSample: 32,
    audioFormat: 3,
    samples: [0.4, Number.NaN, -0.4],
  });
  const decFloat = parseWavToMono16k(wavFloat);
  assert.equal(decFloat.length, 3);
  assert.ok(Math.abs(decFloat[0] - 0.4) < 1e-5);
  assert.equal(decFloat[1], 0);

  assert.throws(
    () => resampleLinear(new Float32Array([0.1]), 0, 16000),
    /Invalid source sample rate/i,
  );
});

test("sanitizePcm, countNonFiniteSamples, computeAudioStats, and computeWaveformBins work accurately", () => {
  const dirty = new Float32Array([0.5, Number.NaN, -1.8, Number.POSITIVE_INFINITY, -0.25]);
  assert.equal(countNonFiniteSamples(dirty), 2);
  const stats = computeAudioStats(dirty, SAMPLE_RATE);
  assert.equal(stats.nonFiniteSamples, 2);
  assert.equal(stats.allFinite, false);
  const { pcm, nonFiniteCount } = sanitizePcm(dirty);
  assert.equal(nonFiniteCount, 2);
  assert.equal(pcm[1], 0);
  assert.equal(pcm[2], -1);
  assert.equal(pcm[3], 0);

  const bins = computeWaveformBins(pcm, 16);
  assert.equal(bins.peaks.length, 16);
  assert.ok(bins.maxPeak >= 0.99);
});

// ── 3. 80-Bin Log-Mel Spectrogram, 30s Padding & Timestamp Normalization ─────

test("computeLogMelPreview, estimatePaddingStats, computeFlatLatencyStats, and normalizeTimestampChunks", () => {
  const sig = new Float32Array(SAMPLE_RATE * 3);
  for (let i = 0; i < sig.length; i++) {
    sig[i] = 0.4 * Math.sin((2 * Math.PI * 1000 * i) / SAMPLE_RATE);
  }
  const mel = computeLogMelPreview(sig, { cols: 150, padTo30s: true });
  assert.equal(mel.bins, 80);
  assert.equal(mel.cols, 150);
  assert.equal(mel.paddedFrames, 3000);
  assert.equal(mel.activeFrames, 300);
  assert.equal(mel.activeCols, 15);
  assert.equal(mel.data.length, 150 * 80);
  assert.equal(countNonFiniteSamples(mel.data), 0);

  let activeSum = 0;
  let padSum = 0;
  for (let m = 0; m < 80; m++) {
    activeSum += mel.data[5 * 80 + m];
    padSum += mel.data[100 * 80 + m];
  }
  assert.ok(activeSum > padSum);

  const pad2 = estimatePaddingStats(2);
  assert.equal(pad2.paddedFrames, 3000);
  assert.equal(pad2.actualFrames, 200);
  assert.equal(pad2.padFrames, 2800);

  const flat = computeFlatLatencyStats([
    { durationSec: 2, ms: 1650 },
    { durationSec: 5, ms: 1700 },
    { durationSec: 8, ms: 1680 },
    { durationSec: 11, ms: 1720 },
  ]);
  assert.equal(flat.count, 4);
  assert.equal(flat.minMs, 1650);
  assert.equal(flat.maxMs, 1720);
  assert.equal(flat.spreadMs, 70);

  const norm = normalizeTimestampChunks([
    { text: " Bonjour monde ", timestamp: [0.0, 2.5] },
    { text: "Suite", timestamp: [2.5, null] },
    { text: "Clamped", timestamp: [15.0, 20.0] },
    { text: "Bad", timestamp: [Number.NaN, 5.0] },
  ], 11.0);
  assert.equal(norm.chunks.length, 4);
  assert.equal(norm.nanTimestamps, 1);
  assert.equal(norm.chunks[0].text, "Bonjour monde");
  assert.equal(norm.chunks[1].end, 11.0);
  assert.equal(norm.chunks[2].start, 11.0);
  assert.equal(norm.chunks[2].end, 11.0);
});

// ── 4. DSP Degradations (incl. Clipping), Traps & Unicode Levenshtein WER ───

test("DSP degradations (SNR +10/0 dB, bandpass, clipping, speed, -18 dB, traps) and Unicode Levenshtein WER", () => {
  const sr = SAMPLE_RATE;
  const sig = new Float32Array(sr);
  for (let i = 0; i < sr; i++) sig[i] = 0.25 * Math.sin((2 * Math.PI * 1000 * i) / sr);

  const noisy0 = addGaussianNoiseAtSnr(sig, 0, 42);
  let sigP = 0;
  let noiseP = 0;
  for (let i = 0; i < sr; i++) {
    sigP += sig[i] * sig[i];
    const d = noisy0[i] - sig[i];
    noiseP += d * d;
  }
  const snr0 = 10 * Math.log10(sigP / noiseP);
  assert.ok(Math.abs(snr0 - 0) < 0.6, `Expected ~0 dB SNR, got ${snr0.toFixed(2)}`);

  const clipped = applyHardClipping(sig, 12, 0.35);
  assert.equal(clipped.length, sig.length);
  assert.ok(computeAudioStats(clipped, sr).peak <= 0.35 + 1e-6);

  const quiet = applyGainDb(sig, -18);
  assert.ok(computeAudioStats(quiet, sr).peak < 0.04);

  const silence = generateSilence(4.0, sr);
  assert.equal(silence.length, 4 * sr);
  assert.equal(computeAudioStats(silence, sr).peak, 0);

  const tone = generatePureTone({ durationSec: 4.0, freqHz: 440, gainDb: -30 }, sr);
  assert.equal(tone.length, 4 * sr);
  assert.ok(computeAudioStats(tone, sr).peak > 0.02 && computeAudioStats(tone, sr).peak < 0.05);

  const hum = new Float32Array(sr);
  for (let i = 0; i < sr; i++) hum[i] = 0.5 * Math.sin((2 * Math.PI * 60 * i) / sr);
  assert.ok(computeAudioStats(applyBandpassFilter(hum, 300, 3400, sr), sr).rms < 0.04);

  assert.ok(resampleSpeed(sig, 0.85).length > sig.length);
  assert.ok(resampleSpeed(sig, 1.25).length < sig.length);
  assert.equal(sliceDurationSec(sig, 0.5, sr).length, sr / 2);

  const diff = computeWerAndDiff("the quick brown fox", "the fast brown cat jumps");
  assert.equal(diff.distance, 3);
  assert.equal(diff.wer, 0.75);
  assert.deepEqual(normalizeWordsForWer("C'est l'été!"), ["c'est", "l'été"]);
});

// ── 5. Formula-Safe CSV, Subtitles, Markdown & JSON Exports ──────────────────

test("escapeCsvCell, formatCsvRows (0-row headers), formatSrt([]), VTT/MD/JSON exports", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=cmd"), "'\t=cmd");

  assert.equal(formatCsvRows([], ["index", "clip", "transcript"]), "index,clip,transcript\r\n");
  assert.equal(formatSrt([]), "");

  assert.equal(sanitizeExportText("a --> b\u0007"), "a -> b");
  assert.equal(sanitizeExportText("a ---> b"), "a -> b");
  const srt = formatSrt([{ startSec: 0, endSec: 2.5, text: "Hello ---> world\n  \nSecond line" }]);
  assert.match(srt, /^1\n00:00:00,000 --> 00:00:02,500\nHello -> world\nSecond line\n$/);
  const srtCtrl = formatSrt([{ startSec: 0, endSec: 1.0, text: "\u0007\n  " }]);
  assert.match(srtCtrl, /\(no speech detected\)/);

  const vtt = formatVtt([{ startSec: 0, endSec: 2.5, text: "<v Eve> A ---> B & C\n\nLine 2" }]);
  assert.match(
    vtt,
    /^WEBVTT\n\n00:00:00\.000 --> 00:00:02\.500\n&lt;v Eve&gt; A -&gt; B &amp; C\nLine 2\n$/,
  );

  const md = formatMarkdown([{
    label: "Clip | 1\nNext",
    durationSec: 2.5,
    ms: 145,
    usedLanguage: "fr",
    task: "translate",
    text: "A | B\nC",
  }]);
  assert.match(md, /## 1\. Clip \\| 1 Next \(2\.50 s · 145 ms · fr · translate\)/);
  assert.match(md, /openai\/whisper-base/);

  const json = JSON.parse(formatJsonExport({ latencyMs: 145 }));
  assert.equal(json.upstreamModel, UPSTREAM_HF_ID);
  assert.equal(json.onnxModel, HF_MODEL_ID);
  assert.equal("model" in json, false);

  assert.deepEqual(parseCandidateLabels("billing, Billing, , outage "), ["billing", "outage"]);
});

// ── 6. Mocked Worker Clients: FIFO, Coalesced Load, Error Teardown & isDisposed

function createMockWorkerFactory() {
  const spawned = [];
  const factory = (url) => {
    const listeners = { message: [], error: [], messageerror: [] };
    const w = {
      url: String(url),
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        listeners[type]?.push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      terminate() {
        this.terminated = true;
      },
      emit(type, payload) {
        for (const fn of listeners[type] || []) fn(payload);
      },
    };
    spawned.push(w);
    return w;
  };
  return { spawned, factory };
}

test("WhisperBaseEngine & ZeroShotNliClient enforce coalesced load, strict FIFO, language/task/chunk forwarding, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new WhisperBaseEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "WASM failed" });
  await assert.rejects(l1, /WASM failed/);
  await assert.rejects(l2, /WASM failed/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 76.91 },
  });
  await l3;

  const t1 = engine.transcribe(new Float32Array(1600), {
    audioDur: 0.1,
    language: "fr",
    task: "translate",
    chunkLengthS: 15,
    strideLengthS: 3,
  });
  const t2 = engine.transcribe(new Float32Array(1600), { audioDur: 0.1 });
  assert.equal(spawned[1].posted.filter((m) => m.type === "transcribe").length, 1);

  const req1 = spawned[1].posted.find((m) => m.type === "transcribe");
  assert.equal(req1.language, "fr");
  assert.equal(req1.task, "translate");
  assert.equal(req1.chunkLengthS, 15);
  assert.equal(req1.strideLengthS, 3);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: req1.id,
      text: "Hello",
      chunks: [{ text: "Hello", start: 0, end: 0.1 }],
      ms: 145,
      audioSec: 0.1,
      speedup: 0.69,
      nanCount: 0,
      device: "wasm",
    },
  });
  assert.equal((await t1).text, "Hello");
  assert.equal(spawned[1].posted.filter((m) => m.type === "transcribe").length, 2);

  engine.dispose("Released");
  await assert.rejects(t2, (err) => isDisposedError(err));
  assert.equal(spawned[1].terminated, true);

  const s2 = createMockWorkerFactory();
  const nli = new ZeroShotNliClient({ workerFactory: s2.factory });
  const pl = nli.load();
  assert.match(s2.spawned[0].url, /models\/zero-shot-text\/worker\.js$/);
  s2.spawned[0].emit("message", {
    data: { type: "ready", device: "wasm" },
  });
  await pl;

  const r1 = nli.classify("My invoice failed", ["billing", "outage"]);
  const r2 = nli.classify("502 error", ["billing", "outage"]);
  assert.equal(s2.spawned[0].posted.filter((m) => m.type === "run").length, 1);
  nli.dispose("Stage 2 released");
  await assert.rejects(r1, (err) => err?.isDisposed === true);
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(s2.spawned[0].terminated, true);
});

// ── 7. Live Microphone Recorder Lifecycle & 0-Chunk Safety ────────────────────

test("createMicRecorder stops tracks on stop/error/abort, tracks stopping, and clears decoding before onFinish/onError", async () => {
  let tracksStopped = 0;
  let resolveGum = null;

  class FakeMediaRecorder {
    constructor() {
      this.state = "inactive";
      this.listeners = new Map();
    }
    addEventListener(ev, fn) {
      if (!this.listeners.has(ev)) this.listeners.set(ev, []);
      this.listeners.get(ev).push(fn);
    }
    emit(ev, payload) {
      for (const fn of this.listeners.get(ev) || []) fn(payload);
    }
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      this.emit("stop", {});
    }
  }

  const fakeMediaDevices = {
    getUserMedia: () =>
      new Promise((res) => {
        resolveGum = res;
      }),
  };

  const rec = createMicRecorder({
    maxDurationSec: 10,
    mediaDevices: fakeMediaDevices,
    MediaRecorderCtor: FakeMediaRecorder,
  });

  let finishArg = "unset";
  const startP = rec.start({
    onFinish: (pcm) => {
      finishArg = pcm;
    },
  });
  resolveGum({
    getTracks: () => [{
      stop: () => {
        tracksStopped += 1;
      },
    }],
  });
  assert.equal(await startP, true);
  const stopRes = await rec.stop();
  assert.equal(stopRes, null);
  assert.equal(finishArg, null);
  assert.equal(tracksStopped, 1);

  let decodeShouldFail = false;
  const fakeDecodedPcm = new Float32Array([0.1, -0.1, 0.2]);
  const chunkRec = createMicRecorder({
    maxDurationSec: 10,
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [{
          stop: () => {
            tracksStopped += 1;
          },
        }],
      }),
    },
    MediaRecorderCtor: class extends FakeMediaRecorder {
      stop() {
        this.emit("dataavailable", { data: new Blob(["abc"], { type: "audio/webm" }) });
        super.stop();
      }
    },
    decodeAudio: async () => {
      if (decodeShouldFail) throw new Error("Simulated decode failure");
      return fakeDecodedPcm;
    },
  });

  let pendingDuringFinish = null;
  await chunkRec.start({
    onFinish: () => {
      pendingDuringFinish = chunkRec.isPending;
    },
  });
  await chunkRec.stop();
  assert.equal(pendingDuringFinish, false);

  decodeShouldFail = true;
  let pendingDuringError = null;
  await chunkRec.start({
    onError: () => {
      pendingDuringError = chunkRec.isPending;
    },
  });
  await chunkRec.stop();
  assert.equal(pendingDuringError, false);

  let finishAsyncStop = null;
  const asyncStopRec = createMicRecorder({
    maxDurationSec: 10,
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [{
          stop: () => {
            tracksStopped += 1;
          },
        }],
      }),
    },
    MediaRecorderCtor: class extends FakeMediaRecorder {
      stop() {
        finishAsyncStop = () => {
          this.state = "inactive";
          this.emit("stop", {});
        };
      }
    },
  });
  await asyncStopRec.start({});
  const stopWait = asyncStopRec.stop();
  assert.equal(asyncStopRec.isPending, true);
  finishAsyncStop();
  await stopWait;
  assert.equal(asyncStopRec.isPending, false);

  assert.equal(formatDisposeStatus("Whisper-Base Multilingual", "Model load failed"), null);
  assert.match(
    formatDisposeStatus("Whisper-Base Multilingual", "Cache cleared"),
    /cached files cleared/i,
  );
});

// ── 8. Static Contracts, Pin Hygiene, NON_LITERAL_STAGE_PATTERNS & Schemas ────

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStrings(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
        } else {
          out += src[i] === "\n" ? "\n" : " ";
          i++;
        }
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

test("all 5 Whisper-Base Multilingual routes, worker, JS/CSS, Show the code, and metadata satisfy gate invariants", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const pinRe =
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /ted\.wav/i, `${rel} must never reference ted.wav`);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
    }
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid semver pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(
          m,
          null,
          `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`,
        );
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStrings(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(
            m,
            null,
            `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`,
          );
        }
      }
    }
  }

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"automatic-speech-recognition",\s*"Xenova\/whisper-base"/,
  );
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);

  const routes = [
    {
      rel: "models/whisper-base/index.html",
      canonical: "https://webai.show/models/whisper-base/",
    },
    {
      rel: "models/whisper-base/basics/index.html",
      canonical: "https://webai.show/models/whisper-base/basics/",
    },
    {
      rel: "models/whisper-base/practical/index.html",
      canonical: "https://webai.show/models/whisper-base/practical/",
    },
    {
      rel: "models/whisper-base/wild/index.html",
      canonical: "https://webai.show/models/whisper-base/wild/",
    },
    {
      rel: "models/whisper-base/multi-model/index.html",
      canonical: "https://webai.show/models/whisper-base/multi-model/",
    },
  ];

  let totalShowCode = 0;
  for (const { rel, canonical } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical mismatch`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"Xenova\/whisper-base"/);
    assert.match(html, /isDisposedError/);
    assert.match(html, /pagehide/);
    assert.doesNotMatch(
      html,
      /stopPropagation\(\)/,
      `${rel} must not block .mie-drop-overlay dismissal`,
    );

    const dir = path.dirname(routePath);
    for (
      const m of html.matchAll(
        /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)">\s*<summary>/g,
      )
    ) {
      totalShowCode += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(startLine >= 1 && endLine <= lines.length && startLine < endLine);
      assert.match(lines[startLine - 1], /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/);
      assert.equal(lines[endLine - 1], "}");
    }
  }
  assert.equal(totalShowCode, 12, "Expected 12 Show the code disclosures across all 5 routes");

  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /id="micBtn"/);
  assert.match(ovHtml, /id="langSelect"/);
  assert.match(ovHtml, /id="taskSelect"/);
  assert.match(ovHtml, /<input[^>]*id="fileInput"[^>]*accept="audio\/\*/);

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>\s*<div class="wb-stage-cards">/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /group:\s*false/);
  assert.match(mmHtml, /label:\s*"Stage 1 · Whisper-Base Multilingual"/);
  assert.match(mmHtml, /label:\s*"Stage 2 · DeBERTa-v3 NLI"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /!\s*s1Snapshot/);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
