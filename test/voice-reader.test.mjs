// Unit, Whisper 8s Slaney log-mel & FFT parity, WAV codec, RCS & margin calibration,
// duration sweep, customer-call audit triage, 5-condition acoustic stress DSP,
// 3-stage Silero VAD -> Voice Reader -> Moonshine Tiny fusion, OWASP formula-safe CSV/JSON,
// per-file download tracker (cold + warm, zero double counting), worker FIFO/dispose,
// mic recorder lifecycle, NON_LITERAL_STAGE_PATTERNS, vm.Script show-code balance,
// and static gate contract tests for models/voice-reader/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  addCafeNoiseAtSnr,
  applyAcousticStress,
  applyGainAttenuation,
  applyPhoneBandpass,
  assessWordVsTone,
  buildDurationSlice,
  buildSlidingWindows,
  CATALOG_SIZE_MB,
  classifyAuditRow,
  COMBINED_PACK_SIZE_MB,
  computeAudioStats,
  computeToneMargin,
  computeValence,
  computeVoiceReaderLogMel,
  computeWaveformBins,
  countNonFiniteSamples,
  derivePreTempToneLogits,
  DURATION_SWEEP_SECS,
  encodeMonoWav,
  escapeCsvCell,
  formatCsvRows,
  formatJsonExport,
  formatRcsHeader,
  fuseThreeStagePipeline,
  getDominantTone,
  HF_MODEL_ID,
  IN_GRAPH_CALIBRATION,
  INT8_MODEL_FILE,
  INT8_SIZE_BYTES,
  LEDGERED_AUDIO_CLIPS,
  MODEL_BASE_MODEL,
  MODEL_DTYPE,
  MODEL_FILE,
  MODEL_LICENSE,
  MODEL_REVISION,
  MODEL_RUNTIME,
  MODEL_SHA256,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  MOONSHINE_DTYPE,
  MOONSHINE_LICENSE,
  MOONSHINE_MODEL_ID,
  MOONSHINE_SIZE_MB,
  OUTPUT_NAMES,
  parseWavToMono16k,
  pitchShiftSemitones,
  PRESET_CLIPS,
  probToLogOdds,
  READ_FRAMES,
  READ_SECS,
  resampleLinear,
  resampleSpeed,
  rfft400Power,
  SAMPLE_RATE,
  sanitizeExportText,
  sanitizePcm,
  SARCASM_THRESHOLD,
  SILERO_DTYPE,
  SILERO_LICENSE,
  SILERO_MODEL_ID,
  SILERO_SIZE_MB,
  sliceRangeSec,
  STARTER_AUDIT_CALLS,
  STRESS_CONDITIONS,
  summarizeContourReadings,
  summarizeDurationCalibration,
  summarizeStressMatrix,
  synthesizeExpressiveProbe,
  synthesizeNeutralMonotoneProbe,
  timeStretchOla,
  TONE_LABELS,
} from "../models/voice-reader/vr-core.mjs";
import {
  createMicRecorder,
  formatDisposeStatus,
  isDisposedError,
  MoonshineStageClient,
  SileroVadStageClient,
  VoiceReaderEngine,
} from "../models/voice-reader/vr.js";
import { createDownloadTracker } from "../lib/download-tracker.mjs";
import { transformersAdapter } from "../lib/download-adapters.mjs";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "voice-reader");

// ── 1. Model Metadata & HF Hub Grounding Constants ───────────────────────────

test("model metadata constants match Hugging Face ?blobs=true, README.md, MANIFEST.json, and config.json", () => {
  assert.equal(HF_MODEL_ID, "pipecat-ai/voice-reader");
  assert.equal(MODEL_REVISION, "268fea4e14ce57410f033f75f8026060e5cc3419");
  assert.equal(MODEL_BASE_MODEL, "laion/whisper-tiny-base-emotion-voice-burst");
  assert.equal(MODEL_LICENSE, "bsd-2-clause");
  assert.equal(MODEL_DTYPE, "fp32");
  assert.equal(MODEL_RUNTIME, "onnxruntime-web");
  assert.equal(MODEL_FILE, "voice-reader-tiny/model.onnx");
  assert.equal(MODEL_SHA256, "9c9f724faca010184af8eaee1b779aae6d3f239f0c378e60c4c616e2e80d0e19");
  assert.equal(MODEL_SIZE_BYTES, 53_375_285);
  assert.equal(MODEL_SIZE_MB, 53.38);
  assert.equal(CATALOG_SIZE_MB, 53.4);
  assert.equal(INT8_MODEL_FILE, "voice-reader-tiny/model.int8.onnx");
  assert.equal(INT8_SIZE_BYTES, 14_150_616);
  assert.equal(SAMPLE_RATE, 16000);
  assert.deepEqual(READ_SECS, [4.0, 6.0, 8.0]);
  assert.deepEqual(READ_FRAMES, [400, 600, 800]);
  assert.deepEqual(TONE_LABELS, ["positive", "neutral", "sad", "frustrated"]);
  assert.equal(OUTPUT_NAMES.length, 7);
  assert.ok(Math.abs(SARCASM_THRESHOLD - 0.06787968330793281) < 1e-12);
  assert.ok(Math.abs(IN_GRAPH_CALIBRATION.toneTemperature - 0.8544074839361352) < 1e-12);
  assert.equal(SILERO_MODEL_ID, "onnx-community/silero-vad");
  assert.equal(SILERO_LICENSE, "mit");
  assert.equal(SILERO_DTYPE, "fp32");
  assert.equal(SILERO_SIZE_MB, 2.2);
  assert.equal(MOONSHINE_MODEL_ID, "onnx-community/moonshine-tiny-ONNX");
  assert.equal(MOONSHINE_LICENSE, "mit");
  assert.equal(MOONSHINE_DTYPE, "q8");
  assert.equal(MOONSHINE_SIZE_MB, 28.2);
  assert.equal(COMBINED_PACK_SIZE_MB, 83.8);
  assert.equal(DURATION_SWEEP_SECS.length, 4);
  assert.equal(STRESS_CONDITIONS.length, 6);
  assert.equal(STARTER_AUDIT_CALLS.length, 6);
  assert.equal(PRESET_CLIPS.length, 6);

  // Ledgered WAV paths exist on disk and never include ted.wav
  for (const clip of Object.values(LEDGERED_AUDIO_CLIPS)) {
    assert.doesNotMatch(clip.relativePath, /ted\.wav/i);
    const resolved = path.resolve(MODEL_DIR, clip.relativePath);
    assert.ok(fs.existsSync(resolved), `Missing ledgered fixture: ${resolved}`);
  }
});

// ── 2. Exact 400-pt Cooley-Tukey Real-FFT & Whisper 8s Log-Mel Features ──────

test("rfft400Power matches naive DFT to < 1e-9 and computeVoiceReaderLogMel emits exact [1,80,400|600|800]", () => {
  const frame = new Float64Array(400);
  for (let n = 0; n < 400; n++) {
    frame[n] = 0.6 * Math.sin((2 * Math.PI * 17 * n) / 400) + 0.3 * Math.cos((2 * Math.PI * 63 * n) / 400);
  }
  const fast = new Float64Array(201);
  rfft400Power(frame, fast);

  let maxErr = 0;
  for (const k of [0, 1, 17, 63, 128, 200]) {
    let re = 0;
    let im = 0;
    for (let n = 0; n < 400; n++) {
      const a = (-2 * Math.PI * k * n) / 400;
      re += frame[n] * Math.cos(a);
      im += frame[n] * Math.sin(a);
    }
    const naive = re * re + im * im;
    maxErr = Math.max(maxErr, Math.abs(fast[k] - naive));
  }
  assert.ok(maxErr < 1e-9, `Expected rfft400Power error < 1e-9, got ${maxErr}`);

  const shortPcm = new Float32Array(SAMPLE_RATE * 2);
  for (let i = 0; i < shortPcm.length; i++) shortPcm[i] = 0.25 * Math.sin((2 * Math.PI * 220 * i) / SAMPLE_RATE);
  const f400 = computeVoiceReaderLogMel(shortPcm);
  assert.deepEqual(f400.dims, [1, 80, 400]);
  assert.equal(f400.data.length, 80 * 400);
  assert.equal(countNonFiniteSamples(f400.data), 0);

  const medPcm = new Float32Array(SAMPLE_RATE * 5);
  medPcm.fill(0.1);
  const f600 = computeVoiceReaderLogMel(medPcm);
  assert.deepEqual(f600.dims, [1, 80, 600]);
  assert.equal(countNonFiniteSamples(f600.data), 0);

  const longPcm = new Float32Array(SAMPLE_RATE * 7);
  const f800 = computeVoiceReaderLogMel(longPcm);
  assert.deepEqual(f800.dims, [1, 80, 800]);
  assert.equal(countNonFiniteSamples(f800.data), 0);
});

// ── 3. WAV Codec, Sanitization, Prosody Calibration & RCS Formatting ─────────

test("parseWavToMono16k handles 16-bit/float WAVs, stereo downmix, resampling, and bad headers", () => {
  const tone = new Float32Array(1600);
  for (let i = 0; i < tone.length; i++) tone[i] = 0.45 * Math.sin((2 * Math.PI * 320 * i) / SAMPLE_RATE);
  const encoded = encodeMonoWav(tone, SAMPLE_RATE);
  const decoded = parseWavToMono16k(encoded);
  assert.equal(decoded.length, tone.length);
  assert.ok(Math.abs(decoded[80] - tone[80]) < 1e-3);

  assert.throws(() => parseWavToMono16k(new ArrayBuffer(12)), /Invalid WAV/i);
  assert.throws(() => resampleLinear(new Float32Array([0.2]), 0, 16000), /Invalid source sample rate/i);

  const dirty = new Float32Array([0.5, Number.NaN, -1.8, Number.POSITIVE_INFINITY, -0.25]);
  assert.equal(countNonFiniteSamples(dirty), 2);
  const { pcm, nonFiniteCount } = sanitizePcm(dirty);
  assert.equal(nonFiniteCount, 2);
  assert.equal(pcm[1], 0);
  assert.equal(pcm[2], -1);
  assert.equal(pcm[3], 0);
  assert.equal(computeWaveformBins(pcm, 16).peaks.length, 16);
});

test("prosody margin, valence, pre-temp tone logits, RCS header, and contour summaries behave cleanly", () => {
  const tone = { positive: 0.12, neutral: 0.2, sad: 0.05, frustrated: 0.63 };
  assert.equal(getDominantTone(tone).label, "frustrated");
  const margin = computeToneMargin(tone);
  assert.equal(margin.top1Label, "frustrated");
  assert.equal(margin.top2Label, "neutral");
  assert.ok(Math.abs(margin.margin - 0.43) < 1e-6);
  assert.ok(margin.entropy > 1.0 && margin.entropy < 2.0);
  assert.ok(computeValence(tone) < -0.5);

  const pre = derivePreTempToneLogits(tone);
  const preSum = TONE_LABELS.reduce((a, k) => a + pre[k], 0);
  assert.ok(Math.abs(preSum) < 1e-3);
  assert.ok(probToLogOdds(0.9) > 2.0);
  assert.ok(Number.isNaN(probToLogOdds(Number.NaN)));

  const rcs = formatRcsHeader({
    tone,
    arousal: 0.72,
    laughter: 0.02,
    speech_rate: 3.4,
    sarcasm: 0.08,
    sad: 0.05,
    upset: 0.61,
  }, { includeSad: true, includeUpset: true });
  assert.match(rcs, /\[tone frustrated=0\.63, neutral=0\.20\]/);
  assert.match(rcs, /\[sarcasm_voice value=0\.08 flag=true\]/);
  assert.match(rcs, /\[speech_rate value=3\.4\]/);

  const windows = buildSlidingWindows(11.0, { stepSec: 1.5, windowSec: 4.0 });
  assert.ok(windows.length >= 4);

  const contour = summarizeContourReadings([
    { tone, arousal: 0.72, sarcasm: 0.03, laughter: 0.02, sad: 0.05, upset: 0.55, speech_rate: 3.4 },
    { tone: { positive: 0.25, neutral: 0.55, sad: 0.05, frustrated: 0.15 }, arousal: 0.4, sarcasm: 0.01, laughter: 0.01, sad: 0.04, upset: 0.15, speech_rate: 4.2 },
  ]);
  assert.equal(contour.count, 2);
  assert.ok(contour.peakArousal >= 0.71);
  assert.ok(Math.abs(contour.meanSpeechRate - 3.8) < 1e-6);
});

// ── 4. Basics Calibration, Practical Triage, Wild 5-Condition Stress & Multi-Model ─

test("duration calibration, audit triage, 5 acoustic stress transforms, and 3-stage fusion work deterministically", () => {
  const cal = summarizeDurationCalibration(
    [{ dominantTone: "frustrated", arousal: 0.74, margin: 0.52 }, { dominantTone: "frustrated", arousal: 0.78, margin: 0.6 }],
    [{ dominantTone: "neutral", arousal: 0.25, margin: 0.92 }, { dominantTone: "neutral", arousal: 0.27, margin: 0.9 }],
  );
  assert.ok(cal.arousalGap > 0.45);
  assert.equal(cal.expConsistentTone, true);
  assert.equal(cal.neuConsistentTone, true);

  assert.equal(
    classifyAuditRow({ tone: { positive: 0.05, neutral: 0.2, sad: 0.05, frustrated: 0.7 }, upset: 0.65, sarcasm: 0.01 }).tag,
    "escalation",
  );
  assert.equal(
    classifyAuditRow({ tone: { positive: 0.2, neutral: 0.65, sad: 0.05, frustrated: 0.1 }, upset: 0.1, sarcasm: 0.12 }).tag,
    "sarcasm",
  );
  assert.equal(
    classifyAuditRow({ tone: { positive: 0.7, neutral: 0.2, sad: 0.05, frustrated: 0.05 }, upset: 0.05, sarcasm: 0.01 }).tag,
    "warm",
  );

  const exp = synthesizeExpressiveProbe();
  const mono = synthesizeNeutralMonotoneProbe();
  assert.equal(countNonFiniteSamples(exp), 0);
  assert.equal(countNonFiniteSamples(mono), 0);
  assert.equal(buildDurationSlice(exp, 2.0).length, 32000);
  assert.equal(sliceRangeSec(exp, 0.5, 1.5).length, 16000);

  // All 5 acoustic stress DSP transforms finite & properly shaped
  const noisy = addCafeNoiseAtSnr(exp, 6);
  const pitched = pitchShiftSemitones(exp, 3);
  const slow08 = timeStretchOla(exp, 0.8);
  const fast125 = timeStretchOla(exp, 1.25);
  const phone = applyPhoneBandpass(exp);
  const atten = applyGainAttenuation(exp, -18);
  assert.equal(noisy.length, exp.length);
  assert.equal(pitched.length, exp.length);
  assert.ok(slow08.length > exp.length);
  assert.ok(fast125.length < exp.length);
  assert.equal(phone.length, exp.length);
  assert.equal(atten.length, exp.length);
  assert.ok(computeAudioStats(atten).rmsDb < computeAudioStats(exp).rmsDb - 12);
  for (const cond of STRESS_CONDITIONS) {
    assert.equal(countNonFiniteSamples(applyAcousticStress(exp, cond.id)), 0);
  }

  const stressSummary = summarizeStressMatrix([
    { conditionId: "clean", dominantTone: "frustrated", dominantScore: 0.75, tone: { frustrated: 0.75, neutral: 0.2 }, arousal: 0.72, speech_rate: 3.5, nanCount: 0 },
    { conditionId: "cafe-noise", dominantTone: "neutral", dominantScore: 0.6, tone: { frustrated: 0.35, neutral: 0.6 }, arousal: 0.58, speech_rate: 3.4, nanCount: 0 },
    { conditionId: "pitch-shift", dominantTone: "frustrated", dominantScore: 0.68, tone: { frustrated: 0.68, neutral: 0.25 }, arousal: 0.74, speech_rate: 3.5, nanCount: 0 },
    { conditionId: "time-stretch", dominantTone: "frustrated", dominantScore: 0.7, tone: { frustrated: 0.7, neutral: 0.22 }, arousal: 0.71, speech_rate: 2.9, nanCount: 0 },
    { conditionId: "phone-bandpass", dominantTone: "neutral", dominantScore: 0.55, tone: { frustrated: 0.4, neutral: 0.55 }, arousal: 0.62, speech_rate: 3.6, nanCount: 0 },
    { conditionId: "gain-attenuation", dominantTone: "frustrated", dominantScore: 0.74, tone: { frustrated: 0.74, neutral: 0.21 }, arousal: 0.71, speech_rate: 3.5, nanCount: 0 },
  ]);
  assert.equal(stressSummary.perturbedCount, 5);
  assert.equal(stressSummary.flippedCount, 2);
  assert.equal(stressSummary.flipRatePct, 40);
  assert.ok(stressSummary.maxConfidenceDrift >= 0.39);
  assert.equal(stressSummary.totalNanCount, 0);

  // Word-vs-Tone & 3-stage pipeline fusion
  const wt = assessWordVsTone("Oh great, wonderful job!", {
    tone: { positive: 0.08, neutral: 0.18, sad: 0.04, frustrated: 0.7 },
    arousal: 0.75,
    sarcasm: 0.02,
    speech_rate: 3.5,
  });
  assert.equal(wt.status, "mismatch-tension");

  const fused = fuseThreeStagePipeline(
    { ms: 40, durationS: 10.0, speechRatio: 0.6, segments: [{ start: 0.5, end: 4.5 }, { start: 6.0, end: 8.0 }], nanCount: 0 },
    [
      { index: 1, startSec: 0.5, endSec: 4.5, reading: { dominantTone: "frustrated", dominantScore: 0.7, tone: { positive: 0.1, neutral: 0.15, sad: 0.05, frustrated: 0.7 }, arousal: 0.75, sarcasm: 0.02, speech_rate: 3.3 }, inferMs: 85, totalMs: 85, nanCount: 0 },
      { index: 2, startSec: 6.0, endSec: 8.0, reading: { dominantTone: "neutral", dominantScore: 0.9, tone: { positive: 0.05, neutral: 0.9, sad: 0.03, frustrated: 0.02 }, arousal: 0.28, sarcasm: 0.01, speech_rate: 4.8 }, inferMs: 72, totalMs: 72, nanCount: 0 },
    ],
    [
      { index: 1, startSec: 0.5, endSec: 4.5, text: "Great news everyone", ms: 160, nanCount: 0 },
      { index: 2, startSec: 6.0, endSec: 8.0, text: "The report is attached", ms: 120, nanCount: 0 },
    ],
    { clipLabel: "Test Call", durationSec: 10.0 },
  );
  assert.equal(fused.stage1Vad.model, "onnx-community/silero-vad");
  assert.equal(fused.stage2VoiceReader.model, "pipecat-ai/voice-reader");
  assert.equal(fused.stage3Moonshine.model, "onnx-community/moonshine-tiny-ONNX");
  assert.equal(fused.stage2VoiceReader.ms, 157);
  assert.equal(fused.stage3Moonshine.ms, 280);
  assert.equal(fused.mismatchCount, 1);
  assert.equal(fused.skippedSilencePct, 40);
});

// ── 5. OWASP Formula-Safe RFC 4180 CSV & JSON Export ──────────────────────────

test("escapeCsvCell, formatCsvRows, sanitizeExportText, and formatJsonExport neutralize OWASP formulas", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+cmd|' /C calc'!A0"), "'+cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("-1+1"), "'-1+1");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), `"'@HYPERLINK(""x"")"`);
  assert.equal(escapeCsvCell("  =IMPORTXML(x)"), "'  =IMPORTXML(x)");
  assert.equal(sanitizeExportText("hello\u0000\u0007  world"), "hello world");

  const csv = formatCsvRows(
    [{ call_id: "CALL-101", label: "=EVIL()", tone: "frustrated" }],
    ["call_id", "label", "tone"],
  );
  assert.match(csv, /^call_id,label,tone\r\nCALL-101,'=EVIL\(\),frustrated\r\n$/);
  assert.equal(JSON.parse(formatJsonExport({ ok: true })).ok, true);
});

// ── 6. Per-File Download Event Hygiene (Zero Double Counting) ────────────────

test("worker download progress events drive createDownloadTracker cleanly (cold download + warm cache hit, 0 double counting)", () => {
  // Cold download path: initiate -> download -> progress -> done
  const coldTracker = createDownloadTracker();
  const coldFeed = transformersAdapter((evt) => coldTracker.ingest(evt));
  coldFeed({ status: "initiate", file: MODEL_FILE, name: MODEL_FILE, total: MODEL_SIZE_BYTES });
  let snap = coldTracker.snapshot();
  assert.equal(snap.files.length, 1);
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.phase, "discovering");

  coldFeed({ status: "download", file: MODEL_FILE, name: MODEL_FILE, total: MODEL_SIZE_BYTES });
  coldFeed({ status: "progress", file: MODEL_FILE, name: MODEL_FILE, loaded: 20_000_000, total: MODEL_SIZE_BYTES });
  snap = coldTracker.snapshot();
  assert.equal(snap.files.length, 1);
  assert.equal(snap.aggregate.loadedBytes, 20_000_000);
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.phase, "downloading");

  coldFeed({ status: "done", file: MODEL_FILE, name: MODEL_FILE, loaded: MODEL_SIZE_BYTES, total: MODEL_SIZE_BYTES });
  snap = coldTracker.snapshot();
  assert.equal(snap.files.length, 1);
  assert.equal(snap.aggregate.complete, 1);
  assert.equal(snap.aggregate.loadedBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.files[0].state, "complete");
  assert.equal(snap.phase, "initialising");

  // Warm cache hit path: initiate -> done (NO prior loaded/progress => state === "cached")
  const warmTracker = createDownloadTracker();
  const warmFeed = transformersAdapter((evt) => warmTracker.ingest(evt));
  warmFeed({ status: "initiate", file: MODEL_FILE, name: MODEL_FILE, total: MODEL_SIZE_BYTES });
  warmFeed({ status: "done", file: MODEL_FILE, name: MODEL_FILE, total: MODEL_SIZE_BYTES });
  const warmSnap = warmTracker.snapshot();
  assert.equal(warmSnap.files.length, 1);
  assert.equal(warmSnap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(warmSnap.aggregate.loadedBytes, MODEL_SIZE_BYTES);
  assert.equal(warmSnap.aggregate.complete, 1);
  assert.equal(warmSnap.files[0].state, "cached");
  assert.equal(warmSnap.phase, "initialising");
});

// ── 7. Worker Clients (FIFO, Clean Dispose, isDisposedError) & Mic Recorder ──

function createMockWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(ev, fn) {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    emit(ev, payload) {
      for (const fn of listeners.get(ev) || []) fn(payload);
    },
    postMessage(data) {
      posted.push(data);
    },
    terminate() {
      terminated = true;
    },
  };
}

test("VoiceReaderEngine, SileroVadStageClient, and MoonshineStageClient enforce FIFO and immediate-reject dispose", async () => {
  const vrWorkers = [];
  const engine = new VoiceReaderEngine({
    workerFactory: () => {
      const w = createMockWorker();
      vrWorkers.push(w);
      return w;
    },
  });

  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(vrWorkers.length, 1);
  assert.equal(vrWorkers[0].posted.length, 1);
  vrWorkers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 53.38 } });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "fp32");
  assert.equal(r2.sizeMB, 53.38);

  const a1 = engine.analyze(new Float32Array(1600));
  const a2 = engine.analyze(new Float32Array(1600));
  assert.equal(vrWorkers[0].posted.length, 2);
  const firstId = vrWorkers[0].posted[1].id;
  vrWorkers[0].emit("message", { data: { type: "result", id: firstId, readings: [], nanCount: 0 } });
  await a1;
  assert.equal(vrWorkers[0].posted.length, 3);

  engine.dispose("User clicked Release");
  assert.equal(vrWorkers[0].terminated, true);
  await assert.rejects(a2, (err) => isDisposedError(err));

  // Stage 1 Silero VAD independent client
  const vadWorkers = [];
  const vad = new SileroVadStageClient({
    workerFactory: () => {
      const w = createMockWorker();
      vadWorkers.push(w);
      return w;
    },
  });
  const vp = vad.load();
  vadWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await vp;
  const dp = vad.detect(new Float32Array(512));
  vad.dispose("Stage 1 released");
  assert.equal(vadWorkers[0].terminated, true);
  await assert.rejects(dp, (err) => isDisposedError(err));

  // Stage 3 Moonshine Tiny independent client
  const asrWorkers = [];
  const asr = new MoonshineStageClient({
    workerFactory: () => {
      const w = createMockWorker();
      asrWorkers.push(w);
      return w;
    },
  });
  const ap = asr.load();
  asrWorkers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 28.2 } });
  await ap;
  const tp = asr.transcribe(new Float32Array(1600));
  asr.dispose("Stage 3 released");
  assert.equal(asrWorkers[0].terminated, true);
  await assert.rejects(tp, (err) => isDisposedError(err));

  assert.equal(formatDisposeStatus("Voice Reader", "Model load failed"), null);
  assert.match(formatDisposeStatus("Voice Reader", "Cache cleared"), /cached files cleared/i);
});

test("createMicRecorder stops tracks on stop/abort and clears isPending before callbacks", async () => {
  let tracksStopped = 0;
  class FakeMR {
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

  let pendingAtFinish = null;
  const rec = createMicRecorder({
    maxDurationSec: 5,
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [{ stop: () => { tracksStopped += 1; } }],
      }),
    },
    MediaRecorderCtor: FakeMR,
    decodeAudio: async () => new Float32Array([0.1, -0.1]),
  });

  await rec.start({
    onFinish: () => {
      pendingAtFinish = rec.isPending;
    },
  });
  await rec.stop();
  assert.equal(pendingAtFinish, false);
  assert.equal(tracksStopped, 1);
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

test("all 5 Voice Reader routes, worker, JS/CSS, Show the code, and metadata satisfy every repo static gate", () => {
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

  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /ted\.wav/i, `${rel} must never reference ted.wav`);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad, never --ok/--err`);
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
      assert.doesNotMatch(src, /\b9999?px\b/, `${rel} must not use 999px/9999px pill radii`);
      assert.doesNotMatch(src, /border[^;]*\bdashed\b/i, `${rel} must not use dashed borders`);
    }
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid semver pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStrings(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`);
        }
      }
    }
  }

  // CSS contract: explicit [hidden]{display:none!important}
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "vr.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);

  // Worker checks: allowlisted ORT 1.21.0, exact HF fp32 URL, FIFO opQueue, epochs, release, clean events
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.match(workerSrc, /pipecat-ai\/voice-reader\/resolve\/main\/voice-reader-tiny\/model\.onnx/);
  assert.match(workerSrc, /status:\s*"initiate"/);
  assert.match(workerSrc, /status:\s*"download"/);
  assert.match(workerSrc, /status:\s*"progress"/);
  assert.match(workerSrc, /status:\s*"done"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /release\?\.\(\)/);

  const routes = [
    { rel: "models/voice-reader/index.html", canonical: "https://webai.show/models/voice-reader/" },
    { rel: "models/voice-reader/basics/index.html", canonical: "https://webai.show/models/voice-reader/basics/" },
    { rel: "models/voice-reader/practical/index.html", canonical: "https://webai.show/models/voice-reader/practical/" },
    { rel: "models/voice-reader/wild/index.html", canonical: "https://webai.show/models/voice-reader/wild/" },
    { rel: "models/voice-reader/multi-model/index.html", canonical: "https://webai.show/models/voice-reader/multi-model/" },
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
    assert.match(html, /modelId:\s*"pipecat-ai\/voice-reader"/);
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
      const snippet = lines.slice(startLine - 1, endLine).join("\n").replace(/^export\s+/, "");
      new vm.Script(snippet);
    }
  }
  assert.equal(totalShowCode, 11, "Expected 11 balanced Show the code disclosures across all 5 routes");

  // Multi-model 3-stage pack contract
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.match(mmHtml, /modelId:\s*"onnx-community\/silero-vad"/);
  assert.match(mmHtml, /modelId:\s*"pipecat-ai\/voice-reader"/);
  assert.match(mmHtml, /modelId:\s*"onnx-community\/moonshine-tiny-ONNX"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /tuckIndividual:\s*true/);

  // Conformance suite & critique schema validation
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  if (fs.existsSync(path.join(MODEL_DIR, "_questions.json"))) {
    const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
});
