// Unit, WAV codec, scaling regression, DSP perturbation, WER diff, CSV formula-safety,
// worker FIFO/epoch/dispose, mic recorder, NON_LITERAL_STAGE_PATTERNS, and static contract
// tests for models/moonshine-tiny/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  addGaussianNoiseAtSnr,
  applyBandpassFilter,
  COMBINED_SIZE_MB,
  computeAudioStats,
  computeLinearScalingStats,
  computeWaveformBins,
  computeWerAndDiff,
  countNonFiniteSamples,
  encodeMonoWav,
  escapeCsvCell,
  estimateWhisperPadComparison,
  formatCsvRows,
  formatJsonExport,
  formatMarkdown,
  formatSrt,
  formatVtt,
  MODEL_DTYPE,
  MODEL_LICENSE,
  MODEL_PARAMS,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  normalizeWordsForWer,
  ONNX_MODEL_ID,
  parseWavToMono16k,
  PERTURBATION_PRESETS,
  PRESET_CLIPS,
  RAMPART_DTYPE,
  RAMPART_MODEL_ID,
  RAMPART_SIZE_BYTES,
  RAMPART_SIZE_MB,
  redactTranscript,
  resampleLinear,
  resampleSpeed,
  SAMPLE_RATE,
  sanitizeExportText,
  sanitizePcm,
  SCALING_DURATIONS,
  sliceDurationSec,
  UPSTREAM_HF_ID,
} from "../models/moonshine-tiny/moonshine-tiny-core.mjs";
import {
  createMicRecorder,
  formatDisposeStatus,
  isDisposedError,
  MoonshineTinyEngine,
  RampartPiiClient,
} from "../models/moonshine-tiny/moonshine-tiny.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "moonshine-tiny");

// ── 1. Model Metadata & Grounding Constants ───────────────────────────────────

test("model metadata constants match Hugging Face ?blobs=true and upstream model card", () => {
  assert.equal(UPSTREAM_HF_ID, "UsefulSensors/moonshine-tiny");
  assert.equal(ONNX_MODEL_ID, "onnx-community/moonshine-tiny-ONNX");
  assert.equal(MODEL_LICENSE, "MIT");
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(MODEL_SIZE_BYTES, 28_180_947);
  assert.equal(MODEL_SIZE_MB, 28.2);
  assert.equal(MODEL_PARAMS, "27.1M");
  assert.equal(SAMPLE_RATE, 16000);
  assert.equal(RAMPART_MODEL_ID, "nationaldesignstudio/rampart");
  assert.equal(RAMPART_DTYPE, "q4");
  assert.equal(RAMPART_SIZE_BYTES, 14_693_379);
  assert.equal(RAMPART_SIZE_MB, 14.7);
  assert.equal(COMBINED_SIZE_MB, 42.9);
  assert.deepEqual(SCALING_DURATIONS, [2, 4, 6, 8, 11]);
  assert.ok(PRESET_CLIPS.length >= 4);
  assert.equal(PERTURBATION_PRESETS.length, 7);
});

// ── 2. Multi-Bit-Depth WAV Parser & PCM Utilities ─────────────────────────────

function buildCustomWav(
  {
    sampleRate = 16000,
    channels = 1,
    bitsPerSample = 16,
    audioFormat = 1,
    samples = [],
    extraListChunk = false,
  },
) {
  const bytesPerSample = bitsPerSample / 8;
  const dataBytes = samples.length * bytesPerSample;
  const listBytes = extraListChunk ? 12 : 0; // "LIST" + 4-byte size(4) + "INFO"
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

test("parseWavToMono16k decodes 8/16/24/32-bit PCM, 32-bit float, stereo downmix, 48kHz resampling, and skips LIST chunks", () => {
  // 16-bit encode/decode round-trip
  const tone = new Float32Array(1600);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  }
  const wav16 = encodeMonoWav(tone, SAMPLE_RATE);
  const dec16 = parseWavToMono16k(wav16);
  assert.equal(dec16.length, tone.length);
  assert.ok(Math.abs(dec16[100] - tone[100]) < 1e-3);

  // 24-bit signed PCM with LIST chunk + stereo downmix (+0.6, -0.2 -> +0.2)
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

  // 32-bit signed PCM at 32 kHz -> resampled to 16 kHz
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

  // 32-bit IEEE float WAV with NaN sample sanitized to 0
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
  assert.ok(Math.abs(decFloat[2] + 0.4) < 1e-5);

  // 8-bit unsigned PCM
  const wav8 = buildCustomWav({
    sampleRate: 16000,
    channels: 1,
    bitsPerSample: 8,
    audioFormat: 1,
    samples: [0.5, -0.5],
  });
  const dec8 = parseWavToMono16k(wav8);
  assert.equal(dec8.length, 2);
  assert.ok(Math.abs(dec8[0] - 0.5) < 0.02);

  // Unsupported format & bit depth throw cleanly
  const badFmt = buildCustomWav({
    sampleRate: 16000,
    channels: 1,
    bitsPerSample: 16,
    audioFormat: 6,
    samples: [0, 0],
  });
  assert.throws(() => parseWavToMono16k(badFmt), /AudioContext fallback/i);
  const badDepth = buildCustomWav({
    sampleRate: 16000,
    channels: 1,
    bitsPerSample: 40,
    audioFormat: 1,
    samples: [],
  });
  assert.throws(() => parseWavToMono16k(badDepth), /Unsupported WAV PCM bit depth/i);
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

// ── 3. Variable-Length Slicing, Padding Comparison & Scaling Regression ───────

test("sliceDurationSec, estimateWhisperPadComparison, and computeLinearScalingStats compute exact scaling metrics", () => {
  const pcm11s = new Float32Array(11 * SAMPLE_RATE).fill(0.1);
  const s2 = sliceDurationSec(pcm11s, 2, SAMPLE_RATE);
  assert.equal(s2.length, 2 * SAMPLE_RATE);

  const cmp2 = estimateWhisperPadComparison(2);
  assert.equal(cmp2.whisperWindowSec, 30);
  assert.equal(cmp2.padSeconds, 28);
  assert.equal(cmp2.padRatio, 15);
  assert.ok(Math.abs(cmp2.wastedFraction - 28 / 30) < 1e-6);

  const reg = computeLinearScalingStats([
    { durationSec: 2, ms: 80 },
    { durationSec: 4, ms: 140 },
    { durationSec: 6, ms: 200 },
    { durationSec: 8, ms: 260 },
    { durationSec: 11, ms: 350 },
  ]);
  assert.equal(reg.count, 5);
  assert.ok(Math.abs(reg.slopeMsPerSec - 30) < 1e-6);
  assert.ok(Math.abs(reg.interceptMs - 20) < 1e-6);
  assert.ok(Math.abs(reg.rSquared - 1) < 1e-6);
});

// ── 4. DSP Perturbations & Levenshtein WER Diff ───────────────────────────────

test("DSP perturbations calibrate SNR, bandpass high/low attenuation, and speed resampling", () => {
  const sr = SAMPLE_RATE;
  const sig = new Float32Array(sr); // 1.0 s @ 1 kHz
  for (let i = 0; i < sr; i++) sig[i] = 0.25 * Math.sin((2 * Math.PI * 1000 * i) / sr);

  const noisy10 = addGaussianNoiseAtSnr(sig, 10, 42);
  let sigP = 0;
  let noiseP = 0;
  for (let i = 0; i < sr; i++) {
    sigP += sig[i] * sig[i];
    const d = noisy10[i] - sig[i];
    noiseP += d * d;
  }
  const measuredSnr = 10 * Math.log10(sigP / noiseP);
  assert.ok(
    Math.abs(measuredSnr - 10) < 0.6,
    `Expected ~10 dB SNR, got ${measuredSnr.toFixed(2)} dB`,
  );

  // Bandpass 300-3400 Hz preserves 1 kHz passband and strongly attenuates 60 Hz hum
  const hum = new Float32Array(sr);
  for (let i = 0; i < sr; i++) hum[i] = 0.5 * Math.sin((2 * Math.PI * 60 * i) / sr);
  const bpPass = applyBandpassFilter(sig, 300, 3400, sr);
  const bpStop = applyBandpassFilter(hum, 300, 3400, sr);
  const rmsPass = computeAudioStats(bpPass, sr).rms;
  const rmsStop = computeAudioStats(bpStop, sr).rms;
  assert.ok(rmsPass > 0.14);
  assert.ok(rmsStop < 0.04, `Expected 60 Hz hum attenuated, got RMS=${rmsStop}`);

  // Speed resampling
  const slow = resampleSpeed(sig, 0.85);
  const fast = resampleSpeed(sig, 1.25);
  assert.ok(slow.length > sig.length);
  assert.ok(fast.length < sig.length);
});

test("normalizeWordsForWer and computeWerAndDiff produce exact WER and op alignment", () => {
  assert.deepEqual(normalizeWordsForWer("And so, my fellow Americans!"), [
    "and",
    "so",
    "my",
    "fellow",
    "americans",
  ]);

  const perfect = computeWerAndDiff("Ask what you can do", "ask what you can do!");
  assert.equal(perfect.wer, 0);
  assert.equal(perfect.accuracy, 1);

  const diff = computeWerAndDiff("the quick brown fox", "the fast brown cat jumps");
  // "quick"->"fast" (sub), "fox"->"cat" (sub), "jumps" (ins) => distance 3 / 4 = 0.75
  assert.equal(diff.distance, 3);
  assert.equal(diff.substitutions, 2);
  assert.equal(diff.insertions, 1);
  assert.equal(diff.deletions, 0);
  assert.equal(diff.wer, 0.75);
});

// ── 5. Formula-Safe CSV, Subtitles, Markdown, JSON & Redaction ────────────────

test("escapeCsvCell, formatCsvRows (with 0-row headers), SRT/VTT/MD/JSON exports, and redactTranscript", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=cmd"), "'\t=cmd");
  assert.equal(escapeCsvCell('hello, "world"'), '"hello, ""world"""');

  // Explicit headers on 0 rows
  const emptyCsv = formatCsvRows([], ["index", "clip", "transcript"]);
  assert.equal(emptyCsv, "index,clip,transcript\r\n");

  const populatedCsv = formatCsvRows([{ index: 1, clip: "=evil()", transcript: "Hi, there" }], [
    "index",
    "clip",
    "transcript",
  ]);
  assert.equal(populatedCsv, 'index,clip,transcript\r\n1,\'=evil(),"Hi, there"\r\n');

  assert.equal(sanitizeExportText("a --> b\u0007"), "a -> b");
  assert.equal(sanitizeExportText("a ---> b"), "a -> b");
  const srt = formatSrt([{ startSec: 0, endSec: 2.5, text: "Hello ---> world\n\nSecond line" }]);
  assert.match(srt, /^1\n00:00:00,000 --> 00:00:02,500\nHello -> world\nSecond line\n$/);
  const vtt = formatVtt([{ startSec: 0, endSec: 2.5, text: "<v Eve> A ---> B & C\n\nLine 2" }]);
  assert.match(
    vtt,
    /^WEBVTT\n\n00:00:00\.000 --> 00:00:02\.500\n&lt;v Eve&gt; A -&gt; B &amp; C\nLine 2\n$/,
  );
  const md = formatMarkdown([
    { label: "Clip | 1\nNext", durationSec: 2.5, ms: 95, text: "Col A | Col B\nLine 2" },
  ], { title: "Title | A\nB" });
  assert.match(md, /^# Title \\| A B/);
  assert.match(md, /## 1\. Clip \\| 1 Next \(2\.50 s · 95 ms\)/);
  assert.match(md, /Col A \\| Col B Line 2/);
  assert.match(md, /UsefulSensors\/moonshine-tiny/);
  const json = JSON.parse(formatJsonExport({ latencyMs: 120 }));
  assert.equal(json.upstreamModel, UPSTREAM_HF_ID);
  assert.equal(json.onnxModel, ONNX_MODEL_ID);

  const red = redactTranscript("Call Clara at clara@acme.org or Clara", [
    { type: "GIVEN_NAME", start: 5, end: 10, score: 0.99 },
    { type: "EMAIL", start: 14, end: 28, score: 0.98 },
    { type: "GIVEN_NAME", start: 32, end: 37, score: 0.97 },
  ], "tag");
  assert.equal(red.redactedText, "Call [GIVEN_NAME_1] at [EMAIL_1] or [GIVEN_NAME_1]");
  assert.equal(red.redactedCount, 3);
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

test("MoonshineTinyEngine & RampartPiiClient enforce coalesced load, strict FIFO, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new MoonshineTinyEngine({ workerFactory: factory });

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
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 28.2 },
  });
  await l3;

  const t1 = engine.transcribe(new Float32Array(1600), { audioDur: 0.1 });
  const t2 = engine.transcribe(new Float32Array(1600), { audioDur: 0.1 });
  assert.equal(spawned[1].posted.filter((m) => m.type === "transcribe").length, 1);

  const id1 = spawned[1].posted.find((m) => m.type === "transcribe").id;
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: id1,
      text: "Hello",
      ms: 42,
      audioSec: 0.1,
      speedup: 2.38,
      nanCount: 0,
      device: "wasm",
    },
  });
  assert.equal((await t1).text, "Hello");
  assert.equal(spawned[1].posted.filter((m) => m.type === "transcribe").length, 2);

  engine.dispose("Released");
  await assert.rejects(t2, (err) => isDisposedError(err));
  assert.equal(spawned[1].terminated, true);

  // Stage 2 RampartPiiClient reuses ../../models/rampart-pii/worker.js
  const s2 = createMockWorkerFactory();
  const pii = new RampartPiiClient({ workerFactory: s2.factory });
  const pl = pii.load();
  assert.match(s2.spawned[0].url, /models\/rampart-pii\/worker\.js$/);
  s2.spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q4", sizeMB: 14.7 },
  });
  await pl;

  const a1 = pii.analyze("Clara Bennett");
  const a2 = pii.analyze("clara@acme.org");
  assert.equal(s2.spawned[0].posted.filter((m) => m.type === "analyze").length, 1);
  pii.dispose("Stage 2 released");
  await assert.rejects(a1, (err) => err?.isDisposed === true);
  await assert.rejects(a2, (err) => err?.isDisposed === true);
  assert.equal(s2.spawned[0].terminated, true);
});

// ── 7. Live Microphone Recorder Lifecycle & 0-Chunk Safety ────────────────────

test("createMicRecorder stops tracks on stop/error/abort and invokes onFinish(null) on 0-chunk stop", async () => {
  let tracksStopped = 0;
  let resolveGum = null;
  let gumCalls = 0;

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
    getUserMedia: () => {
      gumCalls += 1;
      return new Promise((res) => {
        resolveGum = res;
      });
    },
  };

  const rec = createMicRecorder({
    maxDurationSec: 10,
    mediaDevices: fakeMediaDevices,
    MediaRecorderCtor: FakeMediaRecorder,
  });

  // Start then stop with 0 chunks -> tracks stopped + onFinish(null) called
  let finishArg = "unset";
  const startP = rec.start({
    onFinish: (pcm) => {
      finishArg = pcm;
    },
  });
  assert.equal(gumCalls, 1);
  resolveGum({
    getTracks: () => [{
      stop: () => {
        tracksStopped += 1;
      },
    }],
  });
  assert.equal(await startP, true);
  assert.equal(rec.isRecording, true);

  const stopRes = await rec.stop();
  assert.equal(stopRes, null);
  assert.equal(finishArg, null);
  assert.equal(tracksStopped, 1);
  assert.equal(rec.isRecording, false);

  // Mid-getUserMedia abort stops acquired tracks immediately upon resolution and never calls onFinish(null)
  let abortFinishCalls = 0;
  const start2 = rec.start({
    onFinish: () => {
      abortFinishCalls += 1;
    },
  });
  assert.equal(rec.isPending, true);
  rec.abort();
  resolveGum({
    getTracks: () => [{
      stop: () => {
        tracksStopped += 1;
      },
    }],
  });
  assert.equal(await start2, false);
  assert.equal(tracksStopped, 2);
  assert.equal(abortFinishCalls, 0);
  assert.equal(rec.isPending, false);

  // Non-empty stop: rec.isPending === false inside BOTH onFinish and onError, and onFinish skipped on decode error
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
  let finishPcm = null;
  assert.equal(
    await chunkRec.start({
      onFinish: (pcm) => {
        pendingDuringFinish = chunkRec.isPending;
        finishPcm = pcm;
      },
    }),
    true,
  );
  await chunkRec.stop();
  assert.equal(pendingDuringFinish, false);
  assert.equal(finishPcm, fakeDecodedPcm);
  assert.equal(chunkRec.isPending, false);

  decodeShouldFail = true;
  let pendingDuringError = null;
  let errFinishCalls = 0;
  let errMsg = "";
  assert.equal(
    await chunkRec.start({
      onFinish: () => {
        errFinishCalls += 1;
      },
      onError: (err) => {
        pendingDuringError = chunkRec.isPending;
        errMsg = err.message;
      },
    }),
    true,
  );
  await chunkRec.stop();
  assert.equal(pendingDuringError, false);
  assert.equal(errFinishCalls, 0);
  assert.equal(errMsg, "Simulated decode failure");
  assert.equal(chunkRec.isPending, false);

  // formatDisposeStatus branches honestly on failed / clear / update / release
  assert.equal(formatDisposeStatus("Moonshine Tiny", "Model load failed"), null);
  assert.match(formatDisposeStatus("Moonshine Tiny", "Cache cleared"), /cached files cleared/i);
  assert.match(formatDisposeStatus("Moonshine Tiny", "Updating model"), /updating/i);
  assert.match(
    formatDisposeStatus(
      "Stage 1 (Moonshine Tiny)",
      "Released",
      "Stage 2 (Rampart PII) stays ready.",
    ),
    /Stage 2 \(Rampart PII\) stays ready\./,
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

test("all 5 Moonshine Tiny routes, worker, JS/CSS, Show the code, and metadata satisfy gate invariants", () => {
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
    /pipeline\(\s*"automatic-speech-recognition",\s*"onnx-community\/moonshine-tiny-ONNX"/,
  );
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);

  // All 5 HTML routes structural checks
  const routes = [
    {
      rel: "models/moonshine-tiny/index.html",
      canonical: "https://webai.show/models/moonshine-tiny/",
    },
    {
      rel: "models/moonshine-tiny/basics/index.html",
      canonical: "https://webai.show/models/moonshine-tiny/basics/",
    },
    {
      rel: "models/moonshine-tiny/practical/index.html",
      canonical: "https://webai.show/models/moonshine-tiny/practical/",
    },
    {
      rel: "models/moonshine-tiny/wild/index.html",
      canonical: "https://webai.show/models/moonshine-tiny/wild/",
    },
    {
      rel: "models/moonshine-tiny/multi-model/index.html",
      canonical: "https://webai.show/models/moonshine-tiny/multi-model/",
    },
  ];

  let totalShowCode = 0;
  for (const { rel, canonical } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical mismatch`);
    assert.match(html, /<main[\s>]/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"onnx-community\/moonshine-tiny-ONNX"/);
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
  assert.equal(totalShowCode, 10, "Expected 10 Show the code disclosures across all 5 routes");

  // Overview & Multi-model specific checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /id="micBtn"/);
  assert.match(ovHtml, /<input id="fileInput"[^>]*accept="audio\/\*"/);

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>\s*<div class="mt-stage-cards">/);
  assert.match(mmHtml, /modelId:\s*"nationaldesignstudio\/rampart"/);
  assert.match(mmHtml, /group:\s*false/);
  assert.match(mmHtml, /label:\s*"Stage 1 · Moonshine Tiny ASR"/);
  assert.match(mmHtml, /label:\s*"Stage 2 · Rampart PII"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /s2Ready\s*\?/);
  assert.match(mmHtml, /s1Ready\s*\?/);

  // Schemas
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
