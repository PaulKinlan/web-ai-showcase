// Unit, WAV codec, 3s/5s enrollment fitter, ECAPA voiceprint tensor pooling, calibrated
// 0/+6/+12 dB SNR crosstalk synthesis, SI-SNR & bystander suppression metrics, WER, OWASP
// formula-safe CSV/JSON exports, mocked VoxLockEngine & MoonshineStage2Client FIFO/dispose,
// mic recorder lifecycle, NON_LITERAL_STAGE_PATTERNS, runtime pin hygiene, vm.Script-balanced
// show-code slices, and conformance/critique schema tests for models/voxlock/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  buildScenarioClip,
  buildSnrMix,
  CATALOG_SIZE_MB,
  CHUNK_SIZE_BYTES,
  COMBINED_SIZE_MB,
  computeAudioStats,
  computeBandProfile32,
  computeFrameEnergyEnvelope,
  computeWaveformBins,
  computeWordErrorRate,
  cosineSimilarity,
  countNonFiniteSamples,
  encodeMonoWav,
  ENROLL_SIZE_BYTES,
  ENROLL_WINDOWS_SEC,
  escapeCsvCell,
  fitVoxLockEnrollment,
  formatCsvRows,
  formatJsonExport,
  HF_MODEL_ID,
  measureIsolationMetrics,
  MODEL_DTYPE,
  MODEL_LICENSE,
  MODEL_PARAMS,
  MODEL_RUNTIME,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  MODEL_TASK,
  MOONSHINE_DTYPE,
  MOONSHINE_MODEL_ID,
  MOONSHINE_SIZE_BYTES,
  MOONSHINE_SIZE_MB,
  OVERVIEW_SCENARIOS,
  parseWavToMono16k,
  poolCrossAttnKeys,
  poolCrossAttnValues,
  poolEnrollSpectrogram,
  PRACTICAL_STARTER_CLIPS,
  resampleLinear,
  rms,
  SAMPLE_RATE,
  sanitizeExportText,
  sanitizePcm,
  SNR_MATRIX_CONDITIONS,
  summarizeVoiceprintTensors,
  synthesizeAmbience,
  VOXLOCK_ENROLL_SAMPLES,
  VOXLOCK_GAIN,
} from "../models/voxlock/voxlock-core.mjs";
import {
  createMicRecorder,
  formatDisposeStatus,
  isDisposedError,
  MoonshineStage2Client,
  VoxLockEngine,
} from "../models/voxlock/voxlock.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";
import { createDownloadTracker } from "../lib/download-tracker.mjs";
import { transformersAdapter } from "../lib/download-adapters.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "voxlock");

// ── 1. Grounded Model Metadata & Constants ────────────────────────────────────

test("model metadata constants match Hugging Face arbazsiddiqui/voxlock (?blobs=true & card)", () => {
  assert.equal(HF_MODEL_ID, "arbazsiddiqui/voxlock");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(MODEL_TASK, "audio-classification");
  assert.equal(MODEL_DTYPE, "fp16");
  assert.equal(MODEL_RUNTIME, "onnxruntime-web");
  assert.equal(MODEL_PARAMS, "27M");
  assert.equal(ENROLL_SIZE_BYTES, 10_893_975);
  assert.equal(CHUNK_SIZE_BYTES, 38_947_947);
  assert.equal(MODEL_SIZE_BYTES, 49_841_922);
  assert.equal(MODEL_SIZE_MB, 49.84);
  assert.equal(CATALOG_SIZE_MB, 49.8);
  assert.equal(VOXLOCK_ENROLL_SAMPLES, 48000);
  assert.equal(VOXLOCK_GAIN, -0.5);
  assert.deepEqual([...ENROLL_WINDOWS_SEC], [1, 3, 5]);
  assert.equal(OVERVIEW_SCENARIOS.length, 3);
  assert.equal(PRACTICAL_STARTER_CLIPS.length, 4);
  assert.equal(SNR_MATRIX_CONDITIONS.length, 6);
  const snrVals = SNR_MATRIX_CONDITIONS.map((c) => c.snrDb);
  assert.ok(snrVals.includes(0) && snrVals.includes(6) && snrVals.includes(12));

  assert.equal(MOONSHINE_MODEL_ID, "onnx-community/moonshine-tiny-ONNX");
  assert.equal(MOONSHINE_DTYPE, "q8");
  assert.equal(MOONSHINE_SIZE_BYTES, 28_180_947);
  assert.equal(MOONSHINE_SIZE_MB, 28.18);
  assert.equal(COMBINED_SIZE_MB, 78.0);
});

// ── 2. Multi-Bit-Depth WAV Codec & PCM Utilities ──────────────────────────────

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

test("parseWavToMono16k & encodeMonoWav handle 8/16/24/32-bit PCM, float32, LIST chunks, and invalid files", () => {
  const tone = new Float32Array(1600);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  }
  const encoded = encodeMonoWav(tone, SAMPLE_RATE);
  const decoded = parseWavToMono16k(encoded);
  assert.equal(decoded.length, tone.length);
  assert.ok(Math.abs(decoded[120] - tone[120]) < 1e-3);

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

  const wavF32 = buildCustomWav({
    sampleRate: 16000,
    channels: 1,
    bitsPerSample: 32,
    audioFormat: 3,
    samples: [0.35, Number.NaN, -0.35],
  });
  const decF32 = parseWavToMono16k(wavF32);
  assert.equal(decF32.length, 3);
  assert.equal(decF32[1], 0);

  assert.throws(() => parseWavToMono16k(new ArrayBuffer(10)), /too small/i);
  assert.throws(
    () => parseWavToMono16k(new TextEncoder().encode("not a wav file at all, definitely invalid bytes here").buffer),
    /RIFF\/WAVE/i,
  );
  assert.throws(() => resampleLinear(new Float32Array([0.1]), 0, 16000), /Invalid source sample rate/i);
});

test("sanitizePcm, computeAudioStats, cosineSimilarity, and computeWaveformBins handle edge cases", () => {
  const dirty = new Float32Array([0.5, Number.NaN, -1.9, Number.POSITIVE_INFINITY, -0.25]);
  assert.equal(countNonFiniteSamples(dirty), 2);
  const stats = computeAudioStats(dirty, SAMPLE_RATE);
  assert.equal(stats.nonFiniteSamples, 2);
  assert.equal(stats.allFinite, false);
  const { pcm, nonFiniteCount } = sanitizePcm(dirty);
  assert.equal(nonFiniteCount, 2);
  assert.equal(pcm[1], 0);
  assert.equal(pcm[2], -1);
  assert.equal(pcm[3], 0);

  assert.ok(Math.abs(cosineSimilarity([1, 0, 0], [1, 0, 0]) - 1) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-6);
  assert.equal(cosineSimilarity([0, 0], [0, 0]), 0);

  const bins = computeWaveformBins(pcm, 16);
  assert.equal(bins.peaks.length, 16);
  assert.ok(bins.maxPeak >= 0.99);
});

// ── 3. Enrollment Window Fitting & Voiceprint Tensor Pooling ──────────────────

test("fitVoxLockEnrollment handles 1s crossfade tiling, 3s exact fit, and 5s loudest-3s window selection", () => {
  // 1.0 s clip -> tiled smoothly to 48,000 samples
  const oneSec = new Float32Array(16000);
  for (let i = 0; i < oneSec.length; i++) oneSec[i] = 0.4 * Math.sin((2 * Math.PI * 220 * i) / 16000);
  const fit1 = fitVoxLockEnrollment(oneSec);
  assert.equal(fit1.enroll3s.length, VOXLOCK_ENROLL_SAMPLES);
  assert.equal(fit1.padded, true);
  assert.equal(countNonFiniteSamples(fit1.enroll3s), 0);

  // 5.0 s clip with loudest speech placed in [2.0s..5.0s] -> should select start near 2.0s
  const fiveSec = new Float32Array(80000);
  for (let i = 0; i < 32000; i++) fiveSec[i] = 0.02 * Math.sin((2 * Math.PI * 180 * i) / 16000);
  for (let i = 32000; i < 80000; i++) fiveSec[i] = 0.65 * Math.sin((2 * Math.PI * 300 * i) / 16000);
  const fit5 = fitVoxLockEnrollment(fiveSec);
  assert.equal(fit5.enroll3s.length, VOXLOCK_ENROLL_SAMPLES);
  assert.equal(fit5.padded, false);
  assert.ok(fit5.windowStartSec >= 1.8 && fit5.windowStartSec <= 2.1, `Expected loudest span near 2.0s, got ${fit5.windowStartSec}s`);
  assert.ok(rms(fit5.enroll3s) > 0.4);
});

test("voiceprint tensor pooling and summarizeVoiceprintTensors compute exact dims, profiles, and NaN counts", () => {
  // Small synthetic dimensions to verify exact pooling arithmetic and NaN accounting
  const enData = new Float32Array(4 * 3);
  for (let f = 0; f < 4; f++) {
    for (let t = 0; t < 3; t++) enData[f * 3 + t] = f + 1;
  }
  const enPool = poolEnrollSpectrogram(enData, [4, 3]);
  assert.deepEqual(Array.from(enPool), [1, 2, 3, 4]);

  const kData = new Float32Array(2 * 1 * 2 * 3).fill(0.5);
  const kPool = poolCrossAttnKeys(kData, [2, 1, 2, 3]);
  assert.equal(kPool.length, 4);
  assert.ok(Math.abs(kPool[0] - 0.5) < 1e-6);

  const vData = new Float32Array(32 * 2 * 4 * 4).fill(0.25);
  vData[5] = Number.NaN;
  const vPool = poolCrossAttnValues(vData, [32, 2, 4, 4]);
  assert.equal(vPool.length, 32 * 2 * 4);
  const bands = computeBandProfile32(vPool);
  assert.equal(bands.length, 32);

  const summary = summarizeVoiceprintTensors({
    enrollN: { data: enData, dims: [4, 3] },
    k: { data: kData, dims: [2, 1, 2, 3] },
    v: { data: vData, dims: [32, 2, 4, 4] },
  });
  assert.equal(summary.nanCount, 1);
  assert.equal(summary.v.nanCount, 1);
  assert.equal(summary.enrollN.nanCount, 0);
  assert.equal(summary.bandEnergy.length, 32);
});

// ── 4. Calibrated SNR Mixing, Isolation Metrics & WER ─────────────────────────

test("buildSnrMix, buildScenarioClip, computeFrameEnergyEnvelope, measureIsolationMetrics, and WER work cleanly", () => {
  const spkA = new Float32Array(16000 * 11);
  const spkB = new Float32Array(16000 * 5);
  for (let i = 0; i < spkA.length; i++) spkA[i] = 0.45 * Math.sin((2 * Math.PI * 240 * i) / SAMPLE_RATE);
  for (let i = 0; i < spkB.length; i++) spkB[i] = 0.45 * Math.sin((2 * Math.PI * 510 * i) / SAMPLE_RATE);

  const mix0 = buildSnrMix(spkA, spkB, { durationSec: 4.0, snrDb: 0, noiseLevel: 0.002, humLevel: 0 });
  const mix12 = buildSnrMix(spkA, spkB, { durationSec: 4.0, snrDb: 12, noiseLevel: 0.002, humLevel: 0 });
  assert.equal(mix0.mix.length, 64000);
  assert.ok(mix0.bystanderOnlyRanges.length === 1);
  assert.ok(rms(mix0.interfererTrack) > rms(mix12.interfererTrack) * 2.5);

  const perfectMetrics = measureIsolationMetrics(mix0.mix, mix0.targetTrack, {
    targetTrack: mix0.targetTrack,
    bystanderOnlyRanges: mix0.bystanderOnlyRanges,
  });
  assert.equal(perfectMetrics.nans, 0);
  assert.ok(perfectMetrics.targetCorr > 0.99);
  assert.ok(perfectMetrics.bystanderCutDb > 40);
  assert.ok(perfectMetrics.snrImprovementDb > 20);

  const env = computeFrameEnergyEnvelope(mix0.mix, mix0.targetTrack, 50);
  assert.equal(env.frameCount, 80);
  assert.equal(env.nanCount, 0);

  const built = buildScenarioClip(OVERVIEW_SCENARIOS[0], spkA, spkB);
  assert.equal(built.enrollClip.length, 80000);
  assert.ok(built.mix.length > 0);
  assert.equal(countNonFiniteSamples(synthesizeAmbience(4000)), 0);

  const w0 = computeWordErrorRate("Ask not what your country can do", "ask not what your country can do.");
  assert.equal(w0.wer, 0);
  const w1 = computeWordErrorRate("he began a confused complaint", "he began a complaint");
  assert.equal(w1.edits, 1);
  assert.ok(Math.abs(w1.wer - 0.2) < 1e-6);
});

// ── 5. OWASP Formula-Safe CSV & Structured JSON Export ────────────────────────

test("escapeCsvCell, formatCsvRows (incl. 0-row headers), sanitizeExportText, and formatJsonExport", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=cmd"), "'\t=cmd");
  assert.equal(formatCsvRows([], ["index", "clip", "bystander_cut_db"]), "index,clip,bystander_cut_db\r\n");
  assert.equal(sanitizeExportText("ok\u0007\r\nline2"), "ok\nline2");

  const json = JSON.parse(formatJsonExport({ totalMs: 420 }));
  assert.equal(json.hfModel, HF_MODEL_ID);
  assert.equal(json.task, MODEL_TASK);
  assert.equal(json.license, MODEL_LICENSE);
  assert.equal(json.sizeMB, MODEL_SIZE_MB);
});

// ── 6. Mocked Worker Clients: Coalesced Load, FIFO, Teardown & isDisposed ─────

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

test("VoxLockEngine & MoonshineStage2Client enforce coalesced load, strict FIFO, teardown, and isDisposedError", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new VoxLockEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "ORT WASM init failed" });
  await assert.rejects(l1, /ORT WASM init failed/);
  await assert.rejects(l2, /ORT WASM init failed/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "fp16", sizeMB: 49.84 },
  });
  await l3;

  const e1 = engine.enroll(new Float32Array(48000));
  const i1 = engine.isolate(new Float32Array(16000), new Float32Array(48000));
  // Strict FIFO: only enroll sent first
  assert.equal(spawned[1].posted.filter((m) => m.type === "enroll").length, 1);
  assert.equal(spawned[1].posted.filter((m) => m.type === "isolate").length, 0);

  const enrollId = spawned[1].posted.find((m) => m.type === "enroll").id;
  spawned[1].emit("message", {
    data: {
      type: "enroll-result",
      id: enrollId,
      enrollMs: 80,
      nanCount: 0,
      enVec: new Float32Array(257),
      kVec: new Float32Array(4096),
      vVec: new Float32Array(4096),
      bandEnergy: new Float32Array(32),
    },
  });
  const eRes = await e1;
  assert.equal(eRes.enrollMs, 80);
  assert.equal(spawned[1].posted.filter((m) => m.type === "isolate").length, 1);

  engine.dispose("Released");
  await assert.rejects(i1, (err) => isDisposedError(err));
  assert.equal(spawned[1].terminated, true);
  assert.ok(spawned[1].posted.some((m) => m.type === "dispose"));

  // Stage 2 MoonshineStage2Client reuses ../moonshine-tiny/worker.js
  const s2 = createMockWorkerFactory();
  const moonshine = new MoonshineStage2Client({ workerFactory: s2.factory });
  const pl = moonshine.load();
  assert.match(s2.spawned[0].url, /models\/moonshine-tiny\/worker\.js$/);
  s2.spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 28.18 },
  });
  await pl;

  const t1 = moonshine.transcribe(new Float32Array(16000), { audioDur: 1.0 });
  const t2 = moonshine.transcribe(new Float32Array(16000), { audioDur: 1.0 });
  assert.equal(s2.spawned[0].posted.filter((m) => m.type === "transcribe").length, 1);
  moonshine.dispose("Stage 2 released");
  await assert.rejects(t1, (err) => isDisposedError(err));
  await assert.rejects(t2, (err) => isDisposedError(err));
  assert.equal(s2.spawned[0].terminated, true);
});

// ── 7. Live Microphone Recorder Lifecycle & Dispose Copy ──────────────────────

test("createMicRecorder stops tracks cleanly and clears isPending before callbacks", async () => {
  let tracksStopped = 0;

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
      this.emit("dataavailable", { data: new Blob(["abc"], { type: "audio/webm" }) });
      this.emit("stop", {});
    }
  }

  let pendingOnFinish = null;
  const rec = createMicRecorder({
    maxDurationSec: 5,
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [{ stop: () => { tracksStopped += 1; } }],
      }),
    },
    MediaRecorderCtor: FakeMediaRecorder,
    decodeAudio: async () => new Float32Array([0.1, -0.1, 0.2]),
  });

  await rec.start({
    onFinish: () => {
      pendingOnFinish = rec.isPending;
    },
  });
  await rec.stop();
  assert.equal(pendingOnFinish, false);
  assert.equal(tracksStopped, 1);

  assert.equal(formatDisposeStatus("VoxLock v2", "Model load failed"), null);
  assert.match(formatDisposeStatus("VoxLock v2", "Cache cleared"), /cached files cleared/i);
  assert.match(formatDisposeStatus("Stage 1", "", "Stage 2 stays Ready."), /Stage 2 stays Ready/);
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
      while (i < src.length && src[i] !== "\n") { out += " "; i++; }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) { out += "  "; i += 2; }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") { out += "  "; i += 2; }
        else { out += src[i] === "\n" ? "\n" : " "; i++; }
      }
      if (i < src.length) { out += q; i++; }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

test("all 5 VoxLock routes, worker, JS/CSS, Show the code, pin hygiene, and schemas satisfy repo gates", () => {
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

  // Zero bundled audio or raster media files, and no acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  // Exact audit-model-currency.mjs VERSION_TOKEN pin check
  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /\bted\.wav\b/i, `${rel} must never reference ted.wav`);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad, never --ok/--err`);
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
      // Allow zero raw hex colors outside SVG data URIs
      const withoutSvgUri = src.replace(/data:image\/svg\+xml,[^"'\s>]+/g, "");
      assert.doesNotMatch(withoutSvgUri, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
      assert.doesNotMatch(src, /\b999px\b/, `${rel} must not use 999px pill radii`);
    }
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid pin token "${m[0]}" in ${rel}`);
      assert.equal(m[1], "1.21.0", `Unexpected runtime pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `Non-literal stage load in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStrings(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}`);
        }
      }
    }
  }

  // CSS contract: explicit [hidden] { display: none !important; } and zero dashed borders
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "voxlock.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.doesNotMatch(cssSrc, /\bdashed\b/i);

  // Worker checks: allowlisted `onnxruntime-web@1.21.0`, exact HF v2 URLs, FIFO, epochs, dispose, per-file download events
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /onnxruntime-web@1\.21\.0/);
  assert.match(workerSrc, /arbazsiddiqui\/voxlock\/resolve\/main\/onnx\/v2\/enroll_fp16\.onnx/);
  assert.match(workerSrc, /arbazsiddiqui\/voxlock\/resolve\/main\/onnx\/v2\/chunk_fp16\.onnx/);
  assert.match(workerSrc, /status:\s*"initiate"/);
  assert.match(workerSrc, /status:\s*"download"/);
  assert.match(workerSrc, /status:\s*"done"/);
  assert.doesNotMatch(workerSrc, /\bloadedSum\b|\btotalSum\b/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /release\?\.\(\)/);

  const routes = [
    { rel: "models/voxlock/index.html", canonical: "https://webai.show/models/voxlock/" },
    { rel: "models/voxlock/basics/index.html", canonical: "https://webai.show/models/voxlock/basics/" },
    { rel: "models/voxlock/practical/index.html", canonical: "https://webai.show/models/voxlock/practical/" },
    { rel: "models/voxlock/wild/index.html", canonical: "https://webai.show/models/voxlock/wild/" },
    { rel: "models/voxlock/multi-model/index.html", canonical: "https://webai.show/models/voxlock/multi-model/" },
  ];

  let totalShowCode = 0;
  for (const { rel, canonical } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical mismatch`);
    assert.ok(html.includes('<meta name="color-scheme" content="light dark" />'), `${rel} missing color-scheme meta`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"arbazsiddiqui\/voxlock"/);
    assert.match(html, /isDisposedError/);
    assert.match(html, /pagehide/);
    assert.doesNotMatch(html, /stopPropagation\(\)/);

    const dir = path.dirname(routePath);
    for (const m of html.matchAll(/<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)">\s*<summary>/g)) {
      totalShowCode += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(startLine >= 1 && endLine <= lines.length && startLine < endLine);
      assert.match(lines[startLine - 1], /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/);
      assert.equal(lines[endLine - 1], "}");

      // Verify snippet parses cleanly as valid JS via vm.Script (after stripping leading export)
      const snippet = lines.slice(startLine - 1, endLine).join("\n").replace(/^export\s+/gm, "");
      assert.doesNotThrow(
        () => new vm.Script(snippet),
        `${rel}: show-code slice ${m[1]}:${startLine}-${endLine} is not balanced valid JS`,
      );
    }
  }
  assert.equal(totalShowCode, 11);

  // Overview At-a-glance exact identity
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.ok(overviewHtml.includes("arbazsiddiqui/voxlock"));
  assert.ok(overviewHtml.includes("audio-classification"));
  assert.ok(overviewHtml.includes("fp16"));
  assert.ok(overviewHtml.includes("Apache-2.0"));

  // Multi-model Pack Bar & Stage 2 Moonshine Tiny contract
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /tuckIndividual:\s*true/);
  assert.match(mmHtml, /modelId:\s*"onnx-community\/moonshine-tiny-ONNX"/);

  // Conformance suite & Critique validation
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "voxlock");
  assert.equal(suite.identity.hfId, "arbazsiddiqui/voxlock");
  assert.equal(suite.identity.task, "audio-classification");
  assert.equal(suite.identity.backend, "wasm");

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "voxlock");
  assert.ok(critique.guidanceConsulted.length >= 4);
});

test("per-file VoxLock progress events aggregate to exact 49,841,922 B (never doubled) and advance 0/2 -> 1/2 -> 2/2", () => {
  // Cold download path: initiate both -> download + progress per file -> done per file
  const coldTracker = createDownloadTracker();
  const coldFeed = transformersAdapter((evt) => coldTracker.ingest(evt));

  coldFeed({ status: "initiate", file: "onnx/v2/enroll_fp16.onnx", name: "onnx/v2/enroll_fp16.onnx", total: ENROLL_SIZE_BYTES });
  coldFeed({ status: "initiate", file: "onnx/v2/chunk_fp16.onnx", name: "onnx/v2/chunk_fp16.onnx", total: CHUNK_SIZE_BYTES });
  let snap = coldTracker.snapshot();
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.files.length, 2);
  assert.equal(snap.aggregate.complete, 0);
  assert.equal(snap.phase, "discovering");

  coldFeed({ status: "download", file: "onnx/v2/enroll_fp16.onnx", name: "onnx/v2/enroll_fp16.onnx", total: ENROLL_SIZE_BYTES });
  coldFeed({ status: "download", file: "onnx/v2/chunk_fp16.onnx", name: "onnx/v2/chunk_fp16.onnx", total: CHUNK_SIZE_BYTES });
  coldFeed({ status: "progress", file: "onnx/v2/enroll_fp16.onnx", name: "onnx/v2/enroll_fp16.onnx", loaded: 5_000_000, total: ENROLL_SIZE_BYTES });
  coldFeed({ status: "progress", file: "onnx/v2/chunk_fp16.onnx", name: "onnx/v2/chunk_fp16.onnx", loaded: 15_000_000, total: CHUNK_SIZE_BYTES });
  snap = coldTracker.snapshot();
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.aggregate.loadedBytes, 20_000_000);
  assert.equal(snap.phase, "downloading");

  coldFeed({ status: "done", file: "onnx/v2/enroll_fp16.onnx", name: "onnx/v2/enroll_fp16.onnx", loaded: ENROLL_SIZE_BYTES, total: ENROLL_SIZE_BYTES });
  snap = coldTracker.snapshot();
  assert.equal(snap.aggregate.complete, 1);
  assert.equal(snap.files.find((f) => f.id === "onnx/v2/enroll_fp16.onnx")?.state, "complete");

  coldFeed({ status: "done", file: "onnx/v2/chunk_fp16.onnx", name: "onnx/v2/chunk_fp16.onnx", loaded: CHUNK_SIZE_BYTES, total: CHUNK_SIZE_BYTES });
  snap = coldTracker.snapshot();
  assert.equal(snap.aggregate.complete, 2);
  assert.equal(snap.aggregate.loadedBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.phase, "initialising");

  // Cache-hit path: initiate both -> done without prior progress => state === "cached"
  const warmTracker = createDownloadTracker();
  const warmFeed = transformersAdapter((evt) => warmTracker.ingest(evt));
  warmFeed({ status: "initiate", file: "onnx/v2/enroll_fp16.onnx", name: "onnx/v2/enroll_fp16.onnx", total: ENROLL_SIZE_BYTES });
  warmFeed({ status: "initiate", file: "onnx/v2/chunk_fp16.onnx", name: "onnx/v2/chunk_fp16.onnx", total: CHUNK_SIZE_BYTES });
  warmFeed({ status: "done", file: "onnx/v2/enroll_fp16.onnx", name: "onnx/v2/enroll_fp16.onnx", total: ENROLL_SIZE_BYTES });
  warmFeed({ status: "done", file: "onnx/v2/chunk_fp16.onnx", name: "onnx/v2/chunk_fp16.onnx", total: CHUNK_SIZE_BYTES });
  const warmSnap = warmTracker.snapshot();
  assert.equal(warmSnap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(warmSnap.aggregate.complete, 2);
  assert.ok(warmSnap.files.every((f) => f.state === "cached"));
  assert.equal(warmSnap.phase, "initialising");
});
