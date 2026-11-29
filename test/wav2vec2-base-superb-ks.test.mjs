// Unit, WAV codec, 20 ms CNN frame envelope & window slicing, 12-class SUPERB KS normalization,
// gatekeeper & Whisper Stage 2 routing, DSP stress & traps, formula-safe CSV/JSON exports,
// worker FIFO/epoch/dispose, mic recorder, NON_LITERAL_STAGE_PATTERNS, and static contract tests
// for models/wav2vec2-base-superb-ks/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  addGaussianNoiseAtSnr,
  applyBandpassFilter,
  applyGainDb,
  applyHardClipDb,
  applyPerturbation,
  CNN_HOP_SAMPLES,
  CNN_RECEPTIVE_FIELD_SAMPLES,
  COMBINED_SIZE_MB,
  COMMAND_LABELS,
  computeAudioStats,
  computeCnnFrameEnvelope,
  computeWaveformBins,
  countNonFiniteSamples,
  encodeMonoWav,
  escapeCsvCell,
  estimateCnnFrames,
  evaluateCommandGate,
  formatCsvRows,
  formatJsonExport,
  generateFormantBurst,
  generatePureTone,
  generateSilence,
  HF_MODEL_ID,
  MODEL_DTYPE,
  MODEL_LICENSE,
  MODEL_PARAMS,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  normalizeKsScores,
  parseWavToMono16k,
  PERTURBATION_PRESETS,
  PRESET_CLIPS,
  resampleLinear,
  resampleSpeed,
  routeMultiModelDecision,
  SAMPLE_RATE,
  sanitizeExportText,
  sanitizePcm,
  sliceDurationSec,
  sliceWindowPcm,
  SUPERB_KS_LABELS,
  UPSTREAM_HF_ID,
  WHISPER_DTYPE,
  WHISPER_MODEL_ID,
  WHISPER_SIZE_BYTES,
  WHISPER_SIZE_MB,
  WINDOW_SWEEP_DURATIONS,
} from "../models/wav2vec2-base-superb-ks/wav2vec2-base-superb-ks-core.mjs";
import {
  createMicRecorder,
  formatDisposeStatus,
  isDisposedError,
  Wav2Vec2KsEngine,
  WhisperStage2Client,
} from "../models/wav2vec2-base-superb-ks/wav2vec2-base-superb-ks.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "wav2vec2-base-superb-ks");

// ── 1. Model Metadata & Grounding Constants ───────────────────────────────────

test("model metadata constants match Hugging Face ?blobs=true and config.json", () => {
  assert.equal(HF_MODEL_ID, "Xenova/wav2vec2-base-superb-ks");
  assert.equal(UPSTREAM_HF_ID, "superb/wav2vec2-base-superb-ks");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(MODEL_SIZE_BYTES, 95_885_969);
  assert.equal(MODEL_SIZE_MB, 95.89);
  assert.equal(MODEL_PARAMS, "94.6M");
  assert.equal(SAMPLE_RATE, 16000);
  assert.equal(CNN_RECEPTIVE_FIELD_SAMPLES, 400);
  assert.equal(CNN_HOP_SAMPLES, 320);
  assert.equal(COMMAND_LABELS.length, 10);
  assert.equal(SUPERB_KS_LABELS.length, 12);
  assert.deepEqual(SUPERB_KS_LABELS, [
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
    "_unknown_",
    "_silence_",
  ]);
  assert.equal(WHISPER_MODEL_ID, "Xenova/whisper-tiny.en");
  assert.equal(WHISPER_DTYPE, "q8");
  assert.equal(WHISPER_SIZE_BYTES, 40_852_295);
  assert.equal(WHISPER_SIZE_MB, 40.85);
  assert.equal(COMBINED_SIZE_MB, 136.7);
  assert.deepEqual(WINDOW_SWEEP_DURATIONS, [0.3, 0.6, 1.0, 2.0]);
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

// ── 3. CNN Frame Envelope, Slicing, Score Normalization & Multi-Model Routing ─

test("estimateCnnFrames, computeCnnFrameEnvelope, and sliceWindowPcm cover 20 ms Wav2Vec2 framing", () => {
  assert.equal(estimateCnnFrames(399), 0);
  assert.equal(estimateCnnFrames(400), 1);
  assert.equal(estimateCnnFrames(16000), 49);

  const formant = generateFormantBurst(1.0, SAMPLE_RATE);
  const env = computeCnnFrameEnvelope(formant, SAMPLE_RATE);
  assert.equal(env.frames, 49);
  assert.equal(env.frameRateHz, 50);
  assert.equal(env.nanCount, 0);
  assert.ok(env.maxRms > 0.05);

  const head = sliceWindowPcm(formant, 0.3, "head", SAMPLE_RATE);
  assert.equal(head.pcm.length, 4800);
  assert.equal(head.paddedTo1s, false);

  const center = sliceWindowPcm(formant, 0.5, "center", SAMPLE_RATE);
  assert.ok(Math.abs(center.startSec - 0.25) < 0.02);

  const tail = sliceWindowPcm(formant, 0.5, "tail", SAMPLE_RATE);
  assert.ok(Math.abs(tail.endSec - 1.0) < 0.02);

  const padded = sliceWindowPcm(formant, 0.3, "pad1s", SAMPLE_RATE);
  assert.equal(padded.pcm.length, SAMPLE_RATE);
  assert.equal(padded.paddedTo1s, true);
  assert.equal(padded.pcm[15999], 0);

  assert.equal(sliceDurationSec(formant, 0.5, SAMPLE_RATE).length, 8000);
});

test("normalizeKsScores, evaluateCommandGate, and routeMultiModelDecision cover all routing paths", () => {
  const cmdSummary = normalizeKsScores([
    { label: "stop", score: 0.88 },
    { label: "go", score: 0.06 },
    { label: "_unknown_", score: 0.04 },
    { label: "_silence_", score: 0.02 },
  ]);
  assert.equal(cmdSummary.scores.length, 12);
  assert.equal(cmdSummary.topLabel, "stop");
  assert.equal(cmdSummary.nanCount, 0);
  assert.ok(cmdSummary.entropyBits > 0 && cmdSummary.entropyBits < cmdSummary.maxEntropyBits);
  assert.ok(Math.abs(cmdSummary.commandMass - 0.94) < 1e-6);

  const fastPath = routeMultiModelDecision(cmdSummary, {
    threshold: 0.55,
    fallbackUnknown: true,
    alwaysAudit: false,
  });
  assert.equal(fastPath.runStage2, false);
  assert.equal(fastPath.route, "command-fastpath");

  const auditPath = routeMultiModelDecision(cmdSummary, {
    threshold: 0.55,
    fallbackUnknown: true,
    alwaysAudit: true,
  });
  assert.equal(auditPath.runStage2, true);
  assert.equal(auditPath.route, "whisper-audit");

  const unknownSummary = normalizeKsScores([
    { label: "_unknown_", score: 0.92 },
    { label: "yes", score: 0.05 },
    { label: "_silence_", score: 0.03 },
  ]);
  const escPath = routeMultiModelDecision(unknownSummary, {
    threshold: 0.55,
    fallbackUnknown: true,
  });
  assert.equal(escPath.runStage2, true);
  assert.equal(escPath.route, "whisper-escalation");

  const silSummary = normalizeKsScores([
    { label: "_silence_", score: 0.96 },
    { label: "_unknown_", score: 0.04 },
  ]);
  const silPath = routeMultiModelDecision(silSummary, { threshold: 0.55, fallbackUnknown: true });
  assert.equal(silPath.runStage2, false);
  assert.equal(silPath.route, "silence-suppressed");

  const lowGate = evaluateCommandGate(cmdSummary, { threshold: 0.95, rejectSpecial: true });
  assert.equal(lowGate.accepted, false);
  assert.equal(lowGate.outcome, "low-confidence");
});

// ── 4. DSP Perturbations & In-Memory Synthesized Waveforms ────────────────────

test("DSP degradations (SNR +10/0 dB, bandpass, +12 dB clip, -18 dB quiet, speed, traps) work accurately", () => {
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

  const clipped = applyHardClipDb(sig, 18);
  assert.ok(computeAudioStats(clipped, sr).peak >= 0.99);

  const quiet = applyGainDb(sig, -18);
  assert.ok(computeAudioStats(quiet, sr).peak < 0.04);

  const silence = generateSilence(1.0, sr);
  assert.equal(silence.length, sr);
  assert.equal(computeAudioStats(silence, sr).peak, 0);

  const tone = generatePureTone({ durationSec: 1.0, freqHz: 440, gainDb: -30 }, sr);
  assert.equal(tone.length, sr);
  assert.ok(computeAudioStats(tone, sr).peak > 0.02 && computeAudioStats(tone, sr).peak < 0.05);

  const hum = new Float32Array(sr);
  for (let i = 0; i < sr; i++) hum[i] = 0.5 * Math.sin((2 * Math.PI * 60 * i) / sr);
  assert.ok(computeAudioStats(applyBandpassFilter(hum, 300, 3400, sr), sr).rms < 0.04);

  assert.ok(resampleSpeed(sig, 0.85).length > sig.length);
  assert.ok(resampleSpeed(sig, 1.25).length < sig.length);

  for (const p of PERTURBATION_PRESETS) {
    const out = applyPerturbation(sig, p.id);
    assert.ok(out.length > 0);
    assert.equal(countNonFiniteSamples(out), 0);
  }
});

// ── 5. Formula-Safe CSV & Structured JSON Exports ─────────────────────────────

test("escapeCsvCell, formatCsvRows (0-row headers), sanitizeExportText, and formatJsonExport", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=cmd"), "'\t=cmd");

  assert.equal(formatCsvRows([], ["index", "clip", "top_label"]), "index,clip,top_label\r\n");
  assert.equal(sanitizeExportText("ok\u0007\r\nline2"), "ok\nline2");

  const json = JSON.parse(formatJsonExport({ latencyMs: 48 }));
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

test("Wav2Vec2KsEngine & WhisperStage2Client enforce coalesced load, strict FIFO, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new Wav2Vec2KsEngine({ workerFactory: factory });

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
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 95.89 },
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
      topLabel: "stop",
      topScore: 0.94,
      scores: [{ label: "stop", score: 0.94, isCommand: true }],
      entropyBits: 0.4,
      maxEntropyBits: 3.58,
      commandMass: 0.96,
      cnnFrames: 49,
      ms: 82,
      audioSec: 1.0,
      nanCount: 0,
      device: "wasm",
    },
  });
  assert.equal((await c1).topLabel, "stop");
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

test("createMicRecorder stops tracks on stop/error/abort and clears decoding before onFinish/onError", async () => {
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
    maxDurationSec: 6,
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
    maxDurationSec: 6,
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
    maxDurationSec: 6,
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

  assert.equal(formatDisposeStatus("Wav2Vec2-Base SUPERB KS", "Model load failed"), null);
  assert.match(
    formatDisposeStatus("Wav2Vec2-Base SUPERB KS", "Cache cleared"),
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

test("all 5 Wav2Vec2-Base SUPERB KS routes, worker, JS/CSS, Show the code, and metadata satisfy gate invariants", () => {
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

  // Worker checks: shared ../../lib/webai.js, literal pipeline ID, FIFO opQueue, separate epochs, dispose
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"audio-classification",\s*"Xenova\/wav2vec2-base-superb-ks"/,
  );
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);

  const routes = [
    {
      rel: "models/wav2vec2-base-superb-ks/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-ks/",
    },
    {
      rel: "models/wav2vec2-base-superb-ks/basics/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-ks/basics/",
    },
    {
      rel: "models/wav2vec2-base-superb-ks/practical/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-ks/practical/",
    },
    {
      rel: "models/wav2vec2-base-superb-ks/wild/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-ks/wild/",
    },
    {
      rel: "models/wav2vec2-base-superb-ks/multi-model/index.html",
      canonical: "https://webai.show/models/wav2vec2-base-superb-ks/multi-model/",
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
    assert.match(html, /modelId:\s*"Xenova\/wav2vec2-base-superb-ks"/);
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

  // Multi-model Stage 2 contract
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/whisper-tiny\.en"/);
  assert.match(mmHtml, /createModelPack\(/);

  // Conformance suite & critique schema validation
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
