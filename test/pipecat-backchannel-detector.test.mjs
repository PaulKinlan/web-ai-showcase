// Unit, WAV codec, bot_state framing, 3-way turn-taking policy, threshold sweep,
// acoustic stress perturbations, Silero VAD -> Pipecat fusion, OWASP formula-safe CSV/JSON,
// worker FIFO/epoch/dispose, mic recorder lifecycle, NON_LITERAL_STAGE_PATTERNS,
// vm.Script show-code balance, and static gate contract tests for models/pipecat-backchannel-detector/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  addCafeBabbleAtSnr,
  applyAcousticStress,
  applyTelephonyBandpass,
  buildBotStateTensorData,
  buildDurationSliceClip,
  buildThresholdSweep,
  CATALOG_SIZE_MB,
  CHUNK_SAMPLES,
  classifyTurnFrames,
  COMBINED_SIZE_MB,
  computeAudioStats,
  computeWaveformBins,
  countNonFiniteSamples,
  DURATION_LADDER_MS,
  encodeMonoWav,
  escapeCsvCell,
  formatCsvRows,
  formatJsonExport,
  FRAMES_PER_CHUNK,
  fuseVadAndBackchannel,
  generateBackchannelProbe,
  generateQuietPause,
  HF_MODEL_ID,
  INTENT_CLASSES,
  mixClipOverlap,
  MODEL_DTYPE,
  MODEL_LICENSE,
  MODEL_PARAMS,
  MODEL_REVISION,
  MODEL_RUNTIME,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  parseWavToMono16k,
  PRESET_CLIPS,
  probToLogOdds,
  resampleLinear,
  resampleSpeed,
  SAMPLE_RATE,
  sanitizeExportText,
  sanitizePcm,
  SILERO_DTYPE,
  SILERO_LICENSE,
  SILERO_MODEL_ID,
  SILERO_SIZE_BYTES,
  SILERO_SIZE_MB,
  sliceRangeSec,
  STATE_SHAPES,
  STRESS_CONDITIONS,
  summarizeStressFlips,
  VAP_HORIZONS,
} from "../models/pipecat-backchannel-detector/bc-core.mjs";
import {
  BackchannelEngine,
  createMicRecorder,
  formatDisposeStatus,
  isDisposedError,
  SileroVadStageClient,
} from "../models/pipecat-backchannel-detector/bc.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "pipecat-backchannel-detector");

// ── 1. Model Metadata & Grounding Constants ───────────────────────────────────

test("model metadata constants match Hugging Face ?blobs=true, README.md, and model.json", () => {
  assert.equal(HF_MODEL_ID, "pipecat-ai/backchannel-detector");
  assert.equal(MODEL_REVISION, "4896f4774cdf1a9c5b581b0cd4a0c4000e8bb854");
  assert.equal(MODEL_LICENSE, "bsd-2-clause");
  assert.equal(MODEL_DTYPE, "fp32");
  assert.equal(MODEL_RUNTIME, "onnxruntime-web");
  assert.equal(MODEL_SIZE_BYTES, 3_869_783);
  assert.equal(MODEL_SIZE_MB, 3.87);
  assert.equal(CATALOG_SIZE_MB, 3.9);
  assert.equal(MODEL_PARAMS, "734K");
  assert.equal(SAMPLE_RATE, 16000);
  assert.equal(CHUNK_SAMPLES, 640);
  assert.equal(FRAMES_PER_CHUNK, 2);
  assert.equal(Object.keys(STATE_SHAPES).length, 7);
  assert.equal(INTENT_CLASSES.length, 5);
  assert.equal(VAP_HORIZONS.length, 8);
  assert.equal(SILERO_MODEL_ID, "onnx-community/silero-vad");
  assert.equal(SILERO_LICENSE, "mit");
  assert.equal(SILERO_DTYPE, "fp32");
  assert.equal(SILERO_SIZE_BYTES, 2_243_022);
  assert.equal(SILERO_SIZE_MB, 2.24);
  assert.equal(COMBINED_SIZE_MB, 6.1);
  assert.equal(DURATION_LADDER_MS.length, 5);
  assert.equal(STRESS_CONDITIONS.length, 6);
  assert.ok(PRESET_CLIPS.length >= 6);
});

// ── 2. WAV Codec, Sanitization & Audio Stats ──────────────────────────────────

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
    if (audioFormat === 3 && bitsPerSample === 32) dv.setFloat32(p, v, true);
    else if (bitsPerSample === 8) dv.setUint8(p, Math.max(0, Math.min(255, Math.round(v * 128 + 128))));
    else if (bitsPerSample === 16) dv.setInt16(p, Math.round(v * 32767), true);
    else if (bitsPerSample === 24) {
      const iv = Math.round(v * 8388607);
      dv.setUint8(p, iv & 0xff);
      dv.setUint8(p + 1, (iv >> 8) & 0xff);
      dv.setUint8(p + 2, (iv >> 16) & 0xff);
    } else {
      dv.setInt32(p, Math.round(v * 2147483647), true);
    }
  }
  return buf;
}

test("parseWavToMono16k handles 16/24-bit PCM, 32-bit float, stereo downmix, LIST chunks, and bad headers", () => {
  const tone = new Float32Array(1600);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.5 * Math.sin((2 * Math.PI * 300 * i) / SAMPLE_RATE);
  }
  const encoded = encodeMonoWav(tone, SAMPLE_RATE);
  const decoded = parseWavToMono16k(encoded);
  assert.equal(decoded.length, tone.length);
  assert.ok(Math.abs(decoded[80] - tone[80]) < 1e-3);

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

  const wavFloat = buildCustomWav({
    sampleRate: 16000,
    channels: 1,
    bitsPerSample: 32,
    audioFormat: 3,
    samples: [0.4, Number.NaN, -0.4],
  });
  const decFloat = parseWavToMono16k(wavFloat);
  assert.equal(decFloat.length, 3);
  assert.equal(decFloat[1], 0);

  assert.throws(() => parseWavToMono16k(new ArrayBuffer(10)), /Invalid WAV/i);
  assert.throws(() => resampleLinear(new Float32Array([0.1]), 0, 16000), /Invalid source sample rate/i);
});

test("sanitizePcm, computeAudioStats, computeWaveformBins, and probToLogOdds guard NaN/Inf cleanly", () => {
  const dirty = new Float32Array([0.4, Number.NaN, -1.5, Number.POSITIVE_INFINITY, -0.2]);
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

  assert.ok(Math.abs(probToLogOdds(0.5)) < 1e-9);
  assert.ok(probToLogOdds(0.9) > 2.0);
  assert.ok(probToLogOdds(0.1) < -2.0);
  assert.ok(Number.isNaN(probToLogOdds(Number.NaN)));
});

// ── 3. Bot-State Tensor, Procedural Probes & 3-Way Turn-Taking Classifier ─────

test("buildBotStateTensorData builds exact [1, 2, 8] bot_state per HF model card", () => {
  const speaking = buildBotStateTensorData(10, { agentSpeaking: true, fillerPlaying: true });
  assert.equal(speaking.length, 16);
  assert.equal(speaking[0], 1);
  assert.equal(speaking[4], 1);
  assert.equal(speaking[3], 0);
  assert.ok(speaking[1] > 0 && speaking[1] <= 1);
  assert.equal(speaking[5], 0);
  assert.equal(speaking[8], 1);

  const silent = buildBotStateTensorData(10, { agentSpeaking: false, fillerPlaying: true });
  assert.equal(silent[0], 0);
  assert.equal(silent[4], 0);
  assert.ok(silent[3] > 0 && silent[3] <= 1);
});

test("classifyTurnFrames separates Backchannel vs Floor Barge-In vs Silence/Pause + threshold sweep", () => {
  const makeFrame = (t, c, a, neg, ft, ns, vad) => ({
    t,
    continuer: c,
    assessment: a,
    negative: neg,
    floorTake: ft,
    nonSpeech: ns,
    pBackchannel: c + a,
    pFloor: neg + ft,
    vad,
    vap: [0.3, 0.2, 0.1, 0.1, 0.7, 0.6, 0.5, 0.4],
  });

  // 1. Short Backchannel frames
  const bcFrames = [];
  for (let i = 0; i < 40; i++) {
    const active = i >= 10 && i < 25;
    bcFrames.push(
      active
        ? makeFrame(i * 0.02, 0.62, 0.18, 0.05, 0.07, 0.08, 0.85)
        : makeFrame(i * 0.02, 0.01, 0.01, 0.01, 0.01, 0.96, 0.04),
    );
  }
  const bcRes = classifyTurnFrames(bcFrames, { decisionThreshold: 0.65 });
  assert.equal(bcRes.verdict, "backchannel");
  assert.equal(bcRes.bargeInCount, 0);
  assert.equal(bcRes.backchannelCount, 1);
  assert.ok(bcRes.peakBackchannel >= 0.79);
  assert.equal(bcRes.classSummary.length, 5);

  // 2. Sustained Floor Barge-In frames
  const flFrames = [];
  for (let i = 0; i < 60; i++) {
    const active = i >= 10 && i < 50;
    flFrames.push(
      active
        ? makeFrame(i * 0.02, 0.05, 0.05, 0.18, 0.68, 0.04, 0.92)
        : makeFrame(i * 0.02, 0.01, 0.01, 0.01, 0.01, 0.96, 0.04),
    );
  }
  const flRes = classifyTurnFrames(flFrames, { decisionThreshold: 0.65 });
  assert.equal(flRes.verdict, "barge-in");
  assert.equal(flRes.bargeInCount, 1);
  assert.ok(flRes.peakFloor >= 0.85);
  assert.ok(flRes.firstTriggerMs >= 0);

  // 3. Silence / Pause frames
  const silFrames = Array.from({ length: 40 }, (_, i) =>
    makeFrame(i * 0.02, 0.01, 0.01, 0.01, 0.01, 0.96, 0.03),
  );
  const silRes = classifyTurnFrames(silFrames, { decisionThreshold: 0.65 });
  assert.equal(silRes.verdict, "silence");
  assert.equal(silRes.bargeInCount, 0);
  assert.equal(silRes.backchannelCount, 0);

  // 4. Threshold sweep discovers a clean separation band
  const sweep = buildThresholdSweep(bcFrames, flFrames);
  assert.equal(sweep.hasSeparationBand, true);
  assert.ok(sweep.sweetSpotMin <= 0.65 && sweep.sweetSpotMax >= 0.65);
});

// ── 4. Slicing, Procedural Probes, Acoustic Stress & Silero VAD Fusion ────────

test("duration slicing, procedural probes, acoustic stress perturbations, and flip summaries work deterministically", () => {
  const probe = generateBackchannelProbe();
  assert.equal(probe.length, Math.round(1.8 * SAMPLE_RATE));
  assert.equal(countNonFiniteSamples(probe), 0);

  const quiet = generateQuietPause();
  assert.equal(quiet.length, Math.round(1.6 * SAMPLE_RATE));
  assert.ok(computeAudioStats(quiet).rmsDb < -40);

  const sliced = buildDurationSliceClip(probe, { durationMs: 350, leadSilenceSec: 0.4, tailSilenceSec: 0.6 });
  assert.equal(sliced.length, Math.round(1.35 * SAMPLE_RATE));
  assert.equal(sliceRangeSec(probe, 0.5, 1.0).length, 8000);

  const noisy = addCafeBabbleAtSnr(probe, 6);
  const fast = resampleSpeed(probe, 1.3);
  const overlap = mixClipOverlap(probe, probe, { bleedDb: -3 });
  const phone = applyTelephonyBandpass(probe, { driveDb: 8 });
  assert.equal(noisy.length, probe.length);
  assert.ok(fast.length < probe.length);
  assert.equal(overlap.length, probe.length);
  assert.equal(phone.length, probe.length);
  assert.equal(countNonFiniteSamples(applyAcousticStress(probe, "babble-noise")), 0);

  const summary = summarizeStressFlips([
    { conditionId: "clean", verdict: "backchannel", peakFloor: 0.25, peakBackchannel: 0.78 },
    { conditionId: "babble-noise", verdict: "barge-in", peakFloor: 0.74, peakBackchannel: 0.30 },
    { conditionId: "speed-fast", verdict: "backchannel", peakFloor: 0.28, peakBackchannel: 0.75 },
    { conditionId: "speed-slow", verdict: "barge-in", peakFloor: 0.70, peakBackchannel: 0.42 },
    { conditionId: "clip-overlap", verdict: "barge-in", peakFloor: 0.85, peakBackchannel: 0.22 },
    { conditionId: "telephony-band", verdict: "backchannel", peakFloor: 0.31, peakBackchannel: 0.71 },
  ]);
  assert.equal(summary.perturbedCount, 5);
  assert.equal(summary.flippedCount, 3);
  assert.equal(summary.flipRatePct, 60);
  assert.ok(summary.maxFloorDrift >= 0.59);
});

test("fuseVadAndBackchannel aggregates Stage 1 Silero VAD + Stage 2 Pipecat telemetry cleanly", () => {
  const fused = fuseVadAndBackchannel(
    { ms: 24, durationS: 4.2, speechRatio: 0.55, segments: [{ start: 0.2, end: 1.5 }, { start: 2.4, end: 3.4 }] },
    [
      { index: 1, startSec: 0.2, endSec: 1.5, verdict: "backchannel", peakBackchannel: 0.72, peakFloor: 0.31, inferMs: 18, nanCount: 0 },
      { index: 2, startSec: 2.4, endSec: 3.4, verdict: "barge-in", peakBackchannel: 0.22, peakFloor: 0.84, inferMs: 14, nanCount: 0 },
    ],
    { clipLabel: "Two-Turn JFK", durationSec: 4.2, decisionThreshold: 0.65 },
  );
  assert.equal(fused.overallVerdict, "barge-in");
  assert.equal(fused.stage1Vad.ms, 24);
  assert.equal(fused.stage2Backchannel.ms, 32);
  assert.equal(fused.stage2Backchannel.bargeInSegments, 1);
  assert.equal(fused.stage2Backchannel.backchannelSegments, 1);
  assert.equal(fused.stage2Backchannel.nanCount, 0);
  assert.ok(fused.skippedSilencePct > 40 && fused.skippedSilencePct < 50);
});

// ── 5. OWASP Formula-Safe RFC 4180 CSV & JSON Export ──────────────────────────

test("escapeCsvCell, formatCsvRows, sanitizeExportText, and formatJsonExport neutralize OWASP formulas", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+cmd|' /C calc'!A0"), "'+cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("-1+1"), "'-1+1");
  assert.equal(escapeCsvCell("@HYPERLINK(\"x\")"), `"'@HYPERLINK(""x"")"`);
  assert.equal(escapeCsvCell("  =IMPORTXML(x)"), "'  =IMPORTXML(x)");
  assert.equal(sanitizeExportText("hello\u0000\u0007  world"), "hello world");

  const csv = formatCsvRows(
    [{ id: "T-001", label: "=EVIL()", verdict: "backchannel" }],
    ["id", "label", "verdict"],
  );
  assert.match(csv, /^id,label,verdict\r\nT-001,'=EVIL\(\),backchannel\r\n$/);
  const json = formatJsonExport({ ok: true });
  assert.equal(JSON.parse(json).ok, true);
});

// ── 6. Worker Clients (FIFO, Epoch/Identity, Immediate-Reject Dispose) & Mic ──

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

test("BackchannelEngine and SileroVadStageClient enforce strict FIFO, clean dispose, and isDisposedError", async () => {
  const workers = [];
  const engine = new BackchannelEngine({
    workerFactory: () => {
      const w = createMockWorker();
      workers.push(w);
      return w;
    },
  });

  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.length, 1);
  assert.equal(workers[0].posted[0].type, "load");

  workers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 3.87 } });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "fp32");
  assert.equal(r2.sizeMB, 3.87);

  // Strict FIFO: second analyze stays queued until first finishes
  const a1 = engine.analyze(new Float32Array(640));
  const a2 = engine.analyze(new Float32Array(640));
  assert.equal(workers[0].posted.length, 2); // load + first analyze only
  const firstId = workers[0].posted[1].id;
  workers[0].emit("message", { data: { type: "result", id: firstId, frames: [], nanCount: 0 } });
  await a1;
  assert.equal(workers[0].posted.length, 3); // second analyze dispatched after first completes

  // Immediate-reject dispose marks error as isDisposed = true
  engine.dispose("User clicked Release");
  assert.equal(workers[0].terminated, true);
  await assert.rejects(a2, (err) => isDisposedError(err));

  // SileroVadStageClient independent lifecycle
  const vadWorkers = [];
  const vad = new SileroVadStageClient({
    workerFactory: () => {
      const w = createMockWorker();
      vadWorkers.push(w);
      return w;
    },
  });
  const vp = vad.load();
  vadWorkers[0].emit("message", { data: { type: "ready", device: "wasm (onnxruntime-web)" } });
  await vp;
  const detP = vad.detect(new Float32Array(512));
  vad.dispose("Stage 1 released");
  assert.equal(vadWorkers[0].terminated, true);
  await assert.rejects(detP, (err) => isDisposedError(err));

  assert.equal(formatDisposeStatus("Pipecat", "Model load failed"), null);
  assert.match(formatDisposeStatus("Pipecat", "Cache cleared"), /cached files cleared/i);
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

// ── 7. Static Contracts, Pin Hygiene, NON_LITERAL_STAGE_PATTERNS & Schemas ────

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

test("all 5 Pipecat Backchannel routes, worker, JS/CSS, Show the code, and metadata satisfy repo gates", () => {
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
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "bc.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);

  // Worker checks: allowlisted ORT 1.21.0, HF resolve URL, FIFO opQueue, epochs, release
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.match(workerSrc, /pipecat-ai\/backchannel-detector\/resolve\/main\/backchannel-fp32\.onnx/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);
  assert.match(workerSrc, /release\?\.\(\)/);

  const routes = [
    { rel: "models/pipecat-backchannel-detector/index.html", canonical: "https://webai.show/models/pipecat-backchannel-detector/" },
    { rel: "models/pipecat-backchannel-detector/basics/index.html", canonical: "https://webai.show/models/pipecat-backchannel-detector/basics/" },
    { rel: "models/pipecat-backchannel-detector/practical/index.html", canonical: "https://webai.show/models/pipecat-backchannel-detector/practical/" },
    { rel: "models/pipecat-backchannel-detector/wild/index.html", canonical: "https://webai.show/models/pipecat-backchannel-detector/wild/" },
    { rel: "models/pipecat-backchannel-detector/multi-model/index.html", canonical: "https://webai.show/models/pipecat-backchannel-detector/multi-model/" },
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
    assert.match(html, /modelId:\s*"pipecat-ai\/backchannel-detector"/);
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

  // Multi-model Stage 1 Silero VAD + Pack contract
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.match(mmHtml, /modelId:\s*"onnx-community\/silero-vad"/);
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
