// Unit, WAV codec, 20 ms CNN frame envelope, 4-class SUPERB IEMOCAP ER normalization,
// sliding-window timeline, call-take grader, Whisper Stage 2 fusion, DSP acoustic stress,
// OWASP formula-safe CSV/JSON exports, worker FIFO/epoch/dispose, mic recorder lifecycle,
// NON_LITERAL_STAGE_PATTERNS, and static gate contract tests for models/wav2vec2-base-superb-er/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  addBabbleNoiseAtSnr,
  applyBandpassFilter,
  applyGainDb,
  applyHardClipDb,
  applyPerturbation,
  buildSlidingWindows,
  buildVoiceNoteReport,
  CATALOG_SIZE_MB,
  CNN_HOP_SAMPLES,
  CNN_RECEPTIVE_FIELD_SAMPLES,
  COMBINED_SIZE_MB,
  computeAudioStats,
  computeCnnFrameEnvelope,
  computeWaveformBins,
  countNonFiniteSamples,
  encodeMonoWav,
  ER_LABEL_META,
  escapeCsvCell,
  estimateCnnFrames,
  formatCsvRows,
  formatJsonExport,
  generateProsodyProbe,
  generateSilence,
  gradeAffectTake,
  HF_MODEL_ID,
  MODEL_DTYPE,
  MODEL_LICENSE,
  MODEL_PARAMS,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  normalizeErScores,
  parseWavToMono16k,
  PERTURBATION_PRESETS,
  PRESET_CLIPS,
  resampleLinear,
  resampleSpeed,
  SAMPLE_RATE,
  sanitizeExportText,
  sanitizePcm,
  sliceRangeSec,
  summarizeTimeline,
  SUPERB_ER_LABELS,
  UPSTREAM_HF_ID,
  WHISPER_DTYPE,
  WHISPER_MODEL_ID,
  WHISPER_SIZE_BYTES,
  WHISPER_SIZE_MB,
} from "../models/wav2vec2-base-superb-er/er-core.mjs";
import {
  createMicRecorder,
  formatDisposeStatus,
  isDisposedError,
  SuperbErEngine,
  WhisperStage2Client,
} from "../models/wav2vec2-base-superb-er/er.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "wav2vec2-base-superb-er");

// ── 1. Model Metadata & Grounding Constants ───────────────────────────────────

test("model metadata constants match Hugging Face ?blobs=true and config.json", () => {
  assert.equal(HF_MODEL_ID, "onnx-community/wav2vec2-base-superb-er-ONNX");
  assert.equal(UPSTREAM_HF_ID, "superb/wav2vec2-base-superb-er");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(MODEL_DTYPE, "q4");
  assert.equal(MODEL_SIZE_BYTES, 89_863_840);
  assert.equal(MODEL_SIZE_MB, 89.86);
  assert.equal(CATALOG_SIZE_MB, 89.9);
  assert.equal(MODEL_PARAMS, "94.6M");
  assert.equal(SAMPLE_RATE, 16000);
  assert.equal(CNN_RECEPTIVE_FIELD_SAMPLES, 400);
  assert.equal(CNN_HOP_SAMPLES, 320);
  assert.deepEqual(SUPERB_ER_LABELS, ["neu", "hap", "ang", "sad"]);
  for (const code of SUPERB_ER_LABELS) {
    assert.ok(ER_LABEL_META[code]?.name);
    assert.ok(ER_LABEL_META[code]?.cue);
  }
  assert.equal(WHISPER_MODEL_ID, "Xenova/whisper-tiny.en");
  assert.equal(WHISPER_DTYPE, "q8");
  assert.equal(WHISPER_SIZE_BYTES, 40_852_295);
  assert.equal(WHISPER_SIZE_MB, 40.85);
  assert.equal(COMBINED_SIZE_MB, 130.7);
  assert.equal(PERTURBATION_PRESETS.length, 10);
  assert.ok(PRESET_CLIPS.length >= 6);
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

test("parseWavToMono16k decodes 8/16/24/32-bit PCM, 32-bit float, stereo downmix, resampling, and LIST chunks", () => {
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
  assert.ok(Number.isFinite(stats.rmsDb) && Number.isFinite(stats.crestDb));

  const { pcm, nonFiniteCount } = sanitizePcm(dirty);
  assert.equal(nonFiniteCount, 2);
  assert.equal(pcm[1], 0);
  assert.equal(pcm[2], -1);
  assert.equal(pcm[3], 0);

  const bins = computeWaveformBins(pcm, 16);
  assert.equal(bins.peaks.length, 16);
  assert.ok(bins.maxPeak >= 0.99);
});

// ── 3. CNN Envelope, 4-Class Normalization, Sliding Windows, Grader & Fusion ──

test("estimateCnnFrames, computeCnnFrameEnvelope, sliceRangeSec, and buildSlidingWindows cover 20 ms & 2 s framing", () => {
  assert.equal(estimateCnnFrames(399), 0);
  assert.equal(estimateCnnFrames(400), 1);
  assert.equal(estimateCnnFrames(16000), 49);

  const probe = generateProsodyProbe("emphatic", 5.0, SAMPLE_RATE);
  const env = computeCnnFrameEnvelope(probe, SAMPLE_RATE);
  assert.equal(env.frames, estimateCnnFrames(probe.length));
  assert.equal(env.frameRateHz, 50);
  assert.equal(env.nanCount, 0);
  assert.ok(env.maxRms > 0.05);

  const sliced = sliceRangeSec(probe, 1.0, 3.0, SAMPLE_RATE);
  assert.equal(sliced.length, 32000);

  const wins = buildSlidingWindows(probe, { windowSec: 2.0, hopSec: 1.0, sampleRate: SAMPLE_RATE });
  assert.equal(wins.length, 4); // [0-2], [1-3], [2-4], [3-5]
  assert.equal(wins[0].startSec, 0);
  assert.equal(wins[0].endSec, 2);
  assert.equal(wins[3].endSec, 5);
  assert.equal(wins[1].pcm.length, 32000);

  const shortPcm = generateProsodyProbe("calm", 1.2, SAMPLE_RATE);
  const shortWins = buildSlidingWindows(shortPcm, { windowSec: 2.0, hopSec: 1.0 });
  assert.equal(shortWins.length, 1);
  assert.equal(shortWins[0].pcm.length, shortPcm.length);
});

test("normalizeErScores, summarizeTimeline, gradeAffectTake, and buildVoiceNoteReport cover all 4 IEMOCAP classes", () => {
  const norm = normalizeErScores([
    { label: "ang", score: 0.8593 },
    { label: "hap", score: 0.0698 },
    { label: "neu", score: 0.05 },
    { label: "sad", score: 0.0209 },
  ]);
  assert.equal(norm.scores.length, 4);
  assert.equal(norm.topLabel, "ang");
  assert.equal(norm.topName, "Angry");
  assert.equal(norm.secondLabel, "hap");
  assert.equal(norm.nanCount, 0);
  assert.ok(Math.abs(norm.highArousalMass - 0.9291) < 1e-4);
  assert.ok(norm.entropyBits > 0 && norm.entropyBits < 2.0);
  assert.equal(norm.maxEntropyBits, 2);

  const esc = gradeAffectTake(norm, { alertThreshold: 0.5, escalateLabels: ["ang", "sad"] });
  assert.equal(esc.tier, "escalate");
  assert.equal(esc.badge, "ESCALATE");

  const ambig = normalizeErScores([
    { label: "neu", score: 0.42 },
    { label: "hap", score: 0.35 },
    { label: "sad", score: 0.13 },
    { label: "ang", score: 0.1 },
  ]);
  assert.equal(gradeAffectTake(ambig, { alertThreshold: 0.5 }).tier, "ambiguous");

  const clearHap = normalizeErScores([
    { label: "hap", score: 0.78 },
    { label: "neu", score: 0.14 },
    { label: "ang", score: 0.05 },
    { label: "sad", score: 0.03 },
  ]);
  assert.equal(
    gradeAffectTake(clearHap, { alertThreshold: 0.5, escalateLabels: ["ang", "sad"] }).tier,
    "confident",
  );

  const tl = summarizeTimeline(
    { topLabel: "ang", nanCount: 0 },
    [
      { topLabel: "neu", ms: 400, nanCount: 0 },
      { topLabel: "ang", ms: 450, nanCount: 0 },
      { topLabel: "ang", ms: 500, nanCount: 0 },
    ],
  );
  assert.equal(tl.windowCount, 3);
  assert.ok(Math.abs(tl.agreementRate - 2 / 3) < 1e-6);
  assert.equal(tl.transitions, 1);
  assert.equal(tl.dominantWindowLabel, "ang");
  assert.equal(tl.meanLatencyMs, 450);

  const report = buildVoiceNoteReport(
    { ...norm, ms: 620 },
    {
      text: "Ask not what your country can do for you.",
      ms: 940,
      speedup: 11.7,
      chunks: [],
      nanCount: 0,
    },
    { clipLabel: "JFK", durationSec: 4.0 },
  );
  assert.equal(report.vocalAffect.topLabel, "ang");
  assert.equal(report.transcript.wordCount, 9);
  assert.equal(report.transcript.speakingRateWpm, 135);
});

// ── 4. Acoustic Stress DSP Perturbations & In-Memory Prosody Synthesis ────────

test("DSP degradations (clipping, 3 kHz bandpass, pitch/tempo shift, calibrated babble SNR, gain, silence) work", () => {
  const sr = SAMPLE_RATE;
  const sig = new Float32Array(sr);
  for (let i = 0; i < sr; i++) sig[i] = 0.25 * Math.sin((2 * Math.PI * 1000 * i) / sr);

  const babble0 = addBabbleNoiseAtSnr(sig, 0, 2026, sr);
  let sigP = 0;
  let noiseP = 0;
  for (let i = 0; i < sr; i++) {
    sigP += sig[i] * sig[i];
    const d = babble0[i] - sig[i];
    noiseP += d * d;
  }
  const measuredSnr = 10 * Math.log10(sigP / noiseP);
  assert.ok(
    Math.abs(measuredSnr - 0) < 0.8,
    `Expected ~0 dB babble SNR, got ${measuredSnr.toFixed(2)}`,
  );

  const clipped = applyHardClipDb(sig, 20);
  assert.ok(computeAudioStats(clipped, sr).peak >= 0.99);

  const quiet = applyGainDb(sig, -18);
  assert.ok(computeAudioStats(quiet, sr).peak < 0.04);

  const hum = new Float32Array(sr);
  for (let i = 0; i < sr; i++) hum[i] = 0.5 * Math.sin((2 * Math.PI * 60 * i) / sr);
  assert.ok(computeAudioStats(applyBandpassFilter(hum, 300, 3000, sr), sr).rms < 0.04);

  assert.ok(resampleSpeed(sig, 0.82).length > sig.length);
  assert.ok(resampleSpeed(sig, 1.2).length < sig.length);

  const silence = generateSilence(2.0, sr);
  assert.equal(silence.length, sr * 2);
  assert.equal(computeAudioStats(silence, sr).peak, 0);

  for (const style of ["calm", "emphatic", "subdued"]) {
    const p = generateProsodyProbe(style, 1.5, sr);
    assert.equal(p.length, Math.round(1.5 * sr));
    assert.equal(countNonFiniteSamples(p), 0);
  }

  for (const p of PERTURBATION_PRESETS) {
    const out = applyPerturbation(sig, p.id);
    assert.ok(out.length > 0);
    assert.equal(countNonFiniteSamples(out), 0);
  }
});

// ── 5. OWASP Formula-Safe CSV & Structured JSON Exports ───────────────────────

test("escapeCsvCell, formatCsvRows (0-row headers), sanitizeExportText, and formatJsonExport", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=cmd"), "'\t=cmd");

  assert.equal(formatCsvRows([], ["index", "take", "top_label"]), "index,take,top_label\r\n");
  assert.equal(sanitizeExportText("ok\u0007\r\nline2"), "ok\nline2");

  const json = JSON.parse(formatJsonExport({ latencyMs: 620 }));
  assert.equal(json.upstreamModel, UPSTREAM_HF_ID);
  assert.equal(json.onnxModel, HF_MODEL_ID);
  assert.equal("model" in json, false);
});

// ── 6. Mocked Worker Clients: FIFO, Coalesced Load, Teardown & isDisposed ─────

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

test("SuperbErEngine & WhisperStage2Client enforce coalesced load, strict FIFO, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new SuperbErEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "WASM init failed" });
  await assert.rejects(l1, /WASM init failed/);
  await assert.rejects(l2, /WASM init failed/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q4", sizeMB: 89.86 },
  });
  await l3;

  const c1 = engine.classify(new Float32Array(16000), { audioDur: 1.0 });
  const c2 = engine.classify(new Float32Array(16000), { audioDur: 1.0 });
  assert.equal(spawned[1].posted.filter((m) => m.type === "classify").length, 1);

  const id1 = spawned[1].posted.find((m) => m.type === "classify").id;
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: id1,
      topLabel: "ang",
      topName: "Angry",
      topScore: 0.86,
      byLabel: { neu: 0.05, hap: 0.07, ang: 0.86, sad: 0.02 },
      scores: [{ label: "ang", name: "Angry", score: 0.86 }],
      entropyBits: 0.77,
      maxEntropyBits: 2,
      cnnFrames: 49,
      ms: 420,
      audioSec: 1.0,
      nanCount: 0,
      device: "wasm",
    },
  });
  assert.equal((await c1).topLabel, "ang");
  assert.equal(spawned[1].posted.filter((m) => m.type === "classify").length, 2);

  engine.dispose("Released");
  await assert.rejects(c2, (err) => isDisposedError(err));
  assert.equal(spawned[1].terminated, true);
  assert.ok(spawned[1].posted.some((m) => m.type === "dispose"));

  // Stage 2 WhisperStage2Client reuses ../whisper-tiny-en/worker.js
  const s2 = createMockWorkerFactory();
  const wClient = new WhisperStage2Client({ workerFactory: s2.factory });
  const pl = wClient.load();
  assert.match(s2.spawned[0].url, /models\/whisper-tiny-en\/worker\.js$/);
  s2.spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 40.85 },
  });
  await pl;

  const r1 = wClient.transcribe(new Float32Array(16000), { audioDur: 1.0 });
  const r2 = wClient.transcribe(new Float32Array(16000), { audioDur: 1.0 });
  assert.equal(s2.spawned[0].posted.filter((m) => m.type === "transcribe").length, 1);
  wClient.dispose("Stage 2 released");
  await assert.rejects(r1, (err) => err?.isDisposed === true);
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(s2.spawned[0].terminated, true);
  assert.ok(s2.spawned[0].posted.some((m) => m.type === "dispose"));
});

// ── 7. Live Microphone Recorder Lifecycle & 0-Chunk Safety ────────────────────

test("createMicRecorder stops tracks cleanly and clears decoding before onFinish/onError", async () => {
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

  const rec = createMicRecorder({
    maxDurationSec: 8,
    mediaDevices: {
      getUserMedia: () =>
        new Promise((res) => {
          resolveGum = res;
        }),
    },
    MediaRecorderCtor: FakeMediaRecorder,
  });

  let finishArg = "unset";
  const startP = rec.start({
    onFinish: (pcm) => {
      finishArg = pcm;
    },
  });
  resolveGum({
    getTracks: () => [
      {
        stop: () => {
          tracksStopped += 1;
        },
      },
    ],
  });
  assert.equal(await startP, true);
  assert.equal(await rec.stop(), null);
  assert.equal(finishArg, null);
  assert.equal(tracksStopped, 1);

  let decodeFail = false;
  const chunkRec = createMicRecorder({
    maxDurationSec: 8,
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [
          {
            stop: () => {
              tracksStopped += 1;
            },
          },
        ],
      }),
    },
    MediaRecorderCtor: class extends FakeMediaRecorder {
      stop() {
        this.emit("dataavailable", { data: new Blob(["abc"], { type: "audio/webm" }) });
        super.stop();
      }
    },
    decodeAudio: async () => {
      if (decodeFail) throw new Error("Simulated decode failure");
      return new Float32Array([0.1, -0.1, 0.2]);
    },
  });

  let pendingOnFinish = null;
  await chunkRec.start({
    onFinish: () => {
      pendingOnFinish = chunkRec.isPending;
    },
  });
  await chunkRec.stop();
  assert.equal(pendingOnFinish, false);

  decodeFail = true;
  let pendingOnError = null;
  await chunkRec.start({
    onError: () => {
      pendingOnError = chunkRec.isPending;
    },
  });
  await chunkRec.stop();
  assert.equal(pendingOnError, false);

  assert.equal(formatDisposeStatus("Wav2Vec2-Base SUPERB ER", "Model load failed"), null);
  assert.match(
    formatDisposeStatus("Wav2Vec2-Base SUPERB ER", "Cache cleared"),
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

test("all 5 Wav2Vec2-Base SUPERB ER routes, worker, JS/CSS, Show the code, and metadata satisfy gate invariants", () => {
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

  // Zero bundled audio/raster media files & no acceptance.json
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
      assert.doesNotMatch(src, /\b999px\b/, `${rel} must not use 999px pill radii`);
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

  // CSS contract: explicit [hidden]{display:none!important}
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "er.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);

  // Worker checks: shared ../../lib/webai.js, literal pipeline ID, q4 dtype, FIFO opQueue, epochs, dispose
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"audio-classification",\s*"onnx-community\/wav2vec2-base-superb-er-ONNX"/,
  );
  assert.match(workerSrc, /dtype:\s*"q4"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);

  const routes = [
    {
      rel: "models/wav2vec2-base-superb-er/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-er/",
    },
    {
      rel: "models/wav2vec2-base-superb-er/basics/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-er/basics/",
    },
    {
      rel: "models/wav2vec2-base-superb-er/practical/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-er/practical/",
    },
    {
      rel: "models/wav2vec2-base-superb-er/wild/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-er/wild/",
    },
    {
      rel: "models/wav2vec2-base-superb-er/multi-model/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-er/multi-model/",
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
    assert.match(html, /modelId:\s*"onnx-community\/wav2vec2-base-superb-er-ONNX"/);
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
  assert.equal(totalShowCode, 11, "Expected 11 Show the code disclosures across all 5 routes");

  // Multi-model Stage 2 contract with tuckIndividual: true
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/whisper-tiny\.en"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /tuckIndividual:\s*true/);

  // Conformance suite & critique schema validation
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
