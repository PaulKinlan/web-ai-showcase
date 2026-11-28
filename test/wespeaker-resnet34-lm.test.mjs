// Unit, clustering, DSP, mic-guard, lifecycle, NON_LITERAL_STAGE_PATTERNS, and static-contract tests
// for models/wespeaker-resnet34-lm/ (WeSpeaker ResNet34-LM + PyAnnote Segmentation 3.0 Stage 1).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  agglomerativeCluster,
  applyDisguise,
  applyPitchShift,
  applyRoomNoise,
  applySpeedWarp,
  applyTelephoneBandpass,
  applyWhisperSim,
  ARCHITECTURE,
  ARCHITECTURE_STAGES,
  barcodeDiff,
  buildClusteredTimeline,
  COMBINED_MULTI_MB,
  computeAudioStats,
  computeCentroid,
  cosineMatrix,
  cosineSimilarity,
  decideVerification,
  DIARIZATION_ONNX_REPO,
  DISGUISE_PRESETS,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateEerSummary,
  FBANK_BINS,
  formatExportCsv,
  formatExportJson,
  FP16_SIZE_MB,
  FP32_SIZE_MB,
  generateFormantVoice,
  generateSineTone,
  identifySpeaker,
  l2Norm,
  l2Normalize,
  LICENSE,
  mergeDiarizationTurns,
  ONNX_REPO,
  resampleLinear,
  SAMPLE_RATE,
  sliceAudio,
  stitchConversation,
  summarizeVoiceprint,
  TASK,
  UPSTREAM_MODEL,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "../models/wespeaker-resnet34-lm/wespeaker-core.mjs";
import {
  computeLabelBoxes,
  createMicGuard,
  createMicRecorder,
  DiarizationStageClient,
  encodeWavBuffer,
  parseWavBuffer,
  WeSpeakerEngine,
} from "../models/wespeaker-resnet34-lm/wespeaker.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/wespeaker-resnet34-lm");

// ── 1. Vector Math, Verification, Centroid Enrollment & EER ──────────────────

test("l2Norm, l2Normalize, cosineSimilarity, cosineMatrix, summarizeVoiceprint, and barcodeDiff are exact", () => {
  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);
  assert.ok(Math.abs(l2Norm(vector) - 1) < 1e-6);

  const zero = l2Normalize([0, 0, 0]);
  assert.equal(zero.norm, 0);
  assert.deepEqual(Array.from(zero.vector), [0, 0, 0]);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-12);

  const mat = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(mat[0][0], 1);
  assert.equal(mat[1][1], 1);
  assert.ok(Math.abs(mat[0][1]) < 1e-12);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-12);
  assert.equal(mat[0][2], mat[2][0]);

  const sum = summarizeVoiceprint([0.6, -0.8, 0.002, 0]);
  assert.equal(sum.dim, 4);
  assert.equal(sum.finiteCount, 4);
  assert.equal(sum.min, -0.8);
  assert.equal(sum.max, 0.6);
  assert.equal(sum.topDims[0].index, 1);

  const diff = barcodeDiff([0.6, 0.8], [0.6, -0.8]);
  assert.ok(Math.abs(diff.dot - (0.36 - 0.64)) < 1e-6);
  assert.equal(diff.sameSignPct, 50);
  assert.equal(diff.topAgree[0].index, 0);
  assert.equal(diff.topDisagree[0].index, 1);
});

test("decideVerification, computeCentroid, identifySpeaker, and estimateEerSummary behave accurately", () => {
  const strong = decideVerification(0.72, 0.50);
  assert.equal(strong.match, true);
  assert.equal(strong.confidenceBand, "strong-match");
  assert.ok(Math.abs(strong.margin - 0.22) < 1e-9);

  const nonMatch = decideVerification(0.16, 0.50);
  assert.equal(nonMatch.match, false);
  assert.equal(nonMatch.confidenceBand, "non-match");

  const cent = computeCentroid([[1, 0, 0], [0.96, 0.28, 0]]);
  assert.equal(cent.count, 2);
  assert.ok(Math.abs(l2Norm(cent.vector) - 1) < 1e-6);
  assert.ok(cent.intraMeanCosine > 0.95);

  const profiles = [
    { id: "libri", label: "LibriSpeech 61", centroid: [1, 0, 0] },
    { id: "jfk", label: "JFK", centroid: [0, 1, 0] },
    { id: "jazz", label: "Jazz", centroid: [0, 0, 1] },
  ];
  const id = identifySpeaker([0.92, 0.39, 0], profiles, 0.50);
  assert.equal(id.accepted, true);
  assert.equal(id.best.id, "libri");
  assert.equal(id.best.rank, 1);
  assert.equal(id.secondBest.id, "jfk");
  assert.ok(id.separationMargin > 0.5);

  const eer = estimateEerSummary([0.72, 0.68, 0.81], [0.12, 0.18, 0.24]);
  assert.equal(eer.eer, 0);
  assert.ok(eer.threshold > 0.24 && eer.threshold < 0.68);
  assert.ok(eer.separation > 0.5);
});

// ── 2. Agglomerative Speaker Clustering & Diarization Turn Merging ───────────

test("agglomerativeCluster, mergeDiarizationTurns, and buildClusteredTimeline cluster speakers accurately", () => {
  // 4 turns: [Spk A, Spk B, Spk A, Spk B]
  const embs = [
    [0.98, 0.19, 0.0, 0.0],
    [0.05, 0.99, 0.12, 0.0],
    [0.95, 0.28, -0.1, 0.0],
    [-0.04, 0.98, 0.19, 0.0],
  ];
  const cl = agglomerativeCluster(embs, { threshold: 0.50, maxClusters: 6 });
  assert.equal(cl.clusterCount, 2);
  assert.deepEqual(cl.labels, [0, 1, 0, 1]);
  assert.ok(cl.intraClusterCosine > 0.95);

  const rawSegs = [
    { id: 0, start: 0.2, end: 1.0, confidence: 0.9 },
    { id: 0, start: 1.15, end: 2.1, confidence: 0.88 }, // merges with turn 0 (gap 0.15s)
    { id: 1, start: 2.5, end: 2.6, confidence: 0.7 }, // dropped (< 0.35s glitch)
    { id: 1, start: 2.8, end: 4.9, confidence: 0.92 },
    { id: 2, start: 5.3, end: 7.4, confidence: 0.91 },
    { id: 0, start: 7.8, end: 9.7, confidence: 0.93 },
  ];
  const turns = mergeDiarizationTurns(rawSegs, { minDurationSec: 0.35, maxGapSec: 0.25, totalDurationSec: 10.0 });
  assert.equal(turns.length, 4);
  assert.ok(Math.abs(turns[0].end - 2.1) < 1e-6);

  const timeline = buildClusteredTimeline(turns, embs, { threshold: 0.50 });
  assert.equal(timeline.clusterCount, 2);
  assert.equal(timeline.speakers.length, 2);
  assert.equal(timeline.turns[0].speakerLabel, "Speaker A");
  assert.equal(timeline.turns[1].speakerLabel, "Speaker B");
  assert.equal(timeline.turns[2].speakerLabel, "Speaker A");
  assert.equal(timeline.turns[3].speakerLabel, "Speaker B");
  assert.ok(timeline.meanCrossSpeakerCosine < 0.35);
});

// ── 3. Deterministic Pure-JS Audio, WAV Codec & DSP Disguise Transforms ──────

test("WAV roundtrip, audio slicing, conversation stitching, and all DSP disguises are deterministic and finite", () => {
  const tone = generateSineTone({ durationSec: 0.5, freqHz: 440 });
  assert.equal(tone.length, 8000);
  const wavBuf = encodeWavBuffer(tone, SAMPLE_RATE);
  const decoded = parseWavBuffer(wavBuf);
  assert.ok(decoded instanceof Float32Array);
  assert.equal(decoded.length, tone.length);
  let maxErr = 0;
  for (let i = 0; i < tone.length; i++) maxErr = Math.max(maxErr, Math.abs(tone[i] - decoded[i]));
  assert.ok(maxErr < 1e-3, `Expected 16-bit PCM roundtrip error < 1e-3, got ${maxErr}`);

  const resampled = resampleLinear(tone, 16000, 8000);
  assert.equal(resampled.length, 4000);

  const voice = generateFormantVoice({ durationSec: 1.0, f0: 130, seed: 7 });
  const stats = computeAudioStats(voice);
  assert.ok(stats.peak > 0.7 && stats.peak <= 0.9);
  assert.ok(Number.isFinite(stats.rmsDb));

  const sliced = sliceAudio(voice, 0.1, 0.6);
  assert.equal(sliced.length, 8000);

  const conv = stitchConversation([
    { speakerKey: "a", speakerName: "A", clipLabel: "A1", samples: sliced },
    { speakerKey: "b", speakerName: "B", clipLabel: "B1", samples: sliced },
  ], { gapSec: 0.3 });
  assert.equal(conv.groundTruth.length, 2);
  assert.ok(conv.durationSec > 1.5);

  const pitchUp = applyPitchShift(voice, 4);
  assert.equal(pitchUp.length, voice.length);
  const speedFast = applySpeedWarp(voice, 1.25);
  assert.ok(speedFast.length < voice.length);
  const phone = applyTelephoneBandpass(voice);
  assert.equal(phone.length, voice.length);
  const noisy = applyRoomNoise(voice, 6);
  assert.equal(noisy.length, voice.length);
  const whisper = applyWhisperSim(voice, 0.85);
  assert.equal(whisper.length, voice.length);

  for (const preset of DISGUISE_PRESETS) {
    const out = applyDisguise(voice, preset.params);
    assert.ok(out.samples.length >= 3200);
    for (let i = 0; i < out.samples.length; i += 97) {
      assert.ok(Number.isFinite(out.samples[i]), `Non-finite sample in disguise ${preset.id}`);
    }
  }
});

// ── 4. Formula-Safe CSV & JSON Exports + Metadata ────────────────────────────

test("formula-safe escapeCsvCell neutralizes spreadsheet formulas and control chars per strict regex", () => {
  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell(" =1+1"), "' =1+1");
  assert.equal(escapeCsvCell("\t+2+3"), "'\t+2+3");
  assert.equal(escapeCsvCell("-SUM(A1:A2)"), "'-SUM(A1:A2)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\nleading"), "\"'\nleading\"");
  assert.equal(escapeCsvCell("\rleading"), "\"'\rleading\"");
  assert.equal(escapeCsvCell('quoted "speaker", name'), '"quoted ""speaker"", name"');
  assert.equal(escapeCsvCell("LibriSpeech 61"), "LibriSpeech 61");

  const csv = formatExportCsv([{ speaker: " =EVIL", score: "0.7156" }], ["speaker", "score"]);
  assert.match(csv, /^speaker,score\r\n' =EVIL,0\.7156\r\n$/);

  const json = JSON.parse(formatExportJson({ turns: 4 }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, "cc-by-4.0");
  assert.equal(json.embeddingDim, 256);
  assert.equal(json.sizeMB, 6.69);

  assert.equal(UPSTREAM_MODEL, "Wespeaker/wespeaker-voxceleb-resnet34-LM");
  assert.equal(ONNX_REPO, "onnx-community/wespeaker-voxceleb-resnet34-LM");
  assert.equal(DIARIZATION_ONNX_REPO, "onnx-community/pyannote-segmentation-3.0");
  assert.equal(TASK, "audio-feature-extraction");
  assert.equal(LICENSE, "cc-by-4.0");
  assert.equal(ARCHITECTURE, "WeSpeaker ResNet34-LM");
  assert.equal(EMBEDDING_DIM, 256);
  assert.equal(FBANK_BINS, 80);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_MB, 6.69);
  assert.equal(FP16_SIZE_MB, 13.28);
  assert.equal(FP32_SIZE_MB, 26.54);
  assert.equal(COMBINED_MULTI_MB, 12.69);
  assert.equal(ARCHITECTURE_STAGES.length, 5);
});

// ── 5. 360px Narrow Mobile Canvas Label Non-Overlap ──────────────────────────

test("computeLabelBoxes produces zero overlapping boxes on 360px narrow mobile canvas", () => {
  const items = [
    { px: 60, py: 90, w: 34, h: 14 },
    { px: 76, py: 92, w: 34, h: 14 },
    { px: 94, py: 95, w: 34, h: 14 },
    { px: 130, py: 90, w: 34, h: 14 },
    { px: 170, py: 140, w: 34, h: 14 },
    { px: 210, py: 142, w: 34, h: 14 },
    { px: 250, py: 180, w: 34, h: 14 },
    { px: 295, py: 182, w: 34, h: 14 },
  ];
  const boxes = computeLabelBoxes(items, 324, 210, { pad: 4 });
  assert.equal(boxes.length, items.length);
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.x >= 4 && a.x + a.w <= 320, `Box ${i} clipped horizontally`);
    assert.ok(a.y >= 4 && a.y + a.h <= 206, `Box ${i} clipped vertically`);
    for (let j = i + 1; j < boxes.length; j++) {
      const b = boxes[j];
      const overlaps = !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y);
      assert.equal(overlaps, false, `Boxes ${i} and ${j} overlap on 360px canvas`);
    }
  }
});

// ── 6. Generation-Guarded Microphone Acquisition (Zero Hot-Mic Leak) ─────────

test("createMicGuard stops late-resolving getUserMedia tracks on abort/pagehide and guards concurrent starts", async () => {
  let resolveStream;
  let stoppedCount = 0;
  const fakeStream = {
    getTracks: () => [
      { stop: () => { stoppedCount += 1; } },
      { stop: () => { stoppedCount += 1; } },
    ],
  };

  const guard = createMicGuard({
    getUserMedia: () => new Promise((resolve) => { resolveStream = resolve; }),
  });

  const acq1 = guard.acquire({ audio: true });
  assert.equal(guard.starting, true);

  // Concurrent acquire while pending is rejected safely without spawning a second prompt
  const acqDup = await guard.acquire({ audio: true });
  assert.equal(acqDup.ok, false);
  assert.equal(acqDup.reason, "already-starting");

  // User clicks Stop or pagehide fires BEFORE getUserMedia resolves!
  guard.abort();
  assert.equal(guard.starting, false);

  // Now browser resolves getUserMedia late -> tracks MUST stop immediately!
  resolveStream(fakeStream);
  const res1 = await acq1;
  assert.equal(res1.ok, false);
  assert.equal(res1.reason, "aborted");
  assert.equal(res1.stream, null);
  assert.equal(stoppedCount, 2, "Every track on aborted pending MediaStream must be stopped immediately");

  // Clean subsequent acquisition + release stops tracks
  let stopped2 = 0;
  const guard2 = createMicGuard({
    getUserMedia: async () => ({ getTracks: () => [{ stop: () => { stopped2 += 1; } }] }),
  });
  const okRes = await guard2.acquire({ audio: true });
  assert.equal(okRes.ok, true);
  assert.ok(okRes.stream);
  guard2.release();
  assert.equal(stopped2, 1);
});

test("createMicRecorder cleans up stream tracks when mediaRecorder.start() throws, on error event, and suppresses onFinish on abort()", async () => {
  // 1. mediaRecorder.start() throws -> tracks stopped & recording === false
  let stoppedOnThrow = 0;
  class ThrowingRecorder {
    constructor() { this.state = "inactive"; }
    addEventListener() {}
    start() { throw new Error("Unsupported codec on start()"); }
  }
  const guard1 = createMicGuard({
    getUserMedia: async () => ({ getTracks: () => [{ stop: () => { stoppedOnThrow += 1; } }] }),
  });
  const rec1 = createMicRecorder({ micGuard: guard1, MediaRecorderCtor: ThrowingRecorder });
  await assert.rejects(rec1.start(), /Unsupported codec/);
  assert.equal(stoppedOnThrow, 1, "Tracks must be stopped when mediaRecorder.start() throws");
  assert.equal(rec1.recording, false, "recording flag must reset to false after start() throw");

  // 2. mediaRecorder runtime "error" event -> tracks stopped & onError called
  let stoppedOnErr = 0;
  let errorSeen = null;
  let errInstance = null;
  class FakeRecorder {
    constructor() {
      this.state = "inactive";
      this.listeners = new Map();
      errInstance = this;
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    emit(type, ev) {
      for (const fn of this.listeners.get(type) || []) fn(ev);
    }
    start() { this.state = "recording"; }
    stop() {
      this.state = "inactive";
      this.emit("stop", {});
    }
  }
  const guard2 = createMicGuard({
    getUserMedia: async () => ({ getTracks: () => [{ stop: () => { stoppedOnErr += 1; } }] }),
  });
  const rec2 = createMicRecorder({ micGuard: guard2, MediaRecorderCtor: FakeRecorder });
  const started2 = await rec2.start({ onError: (e) => { errorSeen = e; } });
  assert.equal(started2, true);
  assert.equal(rec2.recording, true);
  errInstance.emit("error", { error: new Error("Hardware disconnected") });
  assert.equal(stoppedOnErr, 1, "Tracks must stop on recorder error event");
  assert.equal(rec2.recording, false);
  assert.match(String(errorSeen?.message), /Hardware disconnected/);

  // 3. abort() mid-recording clears chunks and suppresses onFinish even if stop fires
  let stoppedOnAbort = 0;
  let finishCalled = false;
  const guard3 = createMicGuard({
    getUserMedia: async () => ({ getTracks: () => [{ stop: () => { stoppedOnAbort += 1; } }] }),
  });
  const rec3 = createMicRecorder({ micGuard: guard3, MediaRecorderCtor: FakeRecorder });
  await rec3.start({
    onFinish: () => { finishCalled = true; },
  });
  errInstance.emit("dataavailable", { data: new Blob([encodeWavBuffer(new Float32Array(3200))], { type: "audio/wav" }) });
  rec3.abort();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(stoppedOnAbort, 1, "Tracks must stop immediately on abort()");
  assert.equal(rec3.recording, false);
  assert.equal(finishCalled, false, "abort() must suppress onFinish(samples)");
});

// ── 7. Fake Worker Helper & Lifecycle Tests (WeSpeaker + Diarization Stage) ──

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() { return terminated; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("WeSpeakerEngine enforces FIFO serialization, coalesced load(), worker-identity guards, error/messageerror/load-error teardown, and immediate-reject dispose()", async () => {
  const spawned = [];
  const engine = new WeSpeakerEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase worker error tears down worker so Retry spawns a clean worker
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX fetch failed" } });
  await assert.rejects(l1, /ONNX fetch failed/);
  await assert.rejects(l2, /ONNX fetch failed/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  // Retry spawns worker #2
  const retryP = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 6.69, dim: 256, sampleRate: 16000, fbankBins: 80 },
  });
  const info = await retryP;
  assert.equal(info.dim, 256);
  assert.equal(info.sizeMB, 6.69);

  // Stale error from terminated worker #1 is ignored cleanly
  spawned[0].emit("error", { message: "stale crash" });
  assert.equal(engine.ready, true);
  assert.equal(engine.worker, spawned[1]);

  // Strict outbound FIFO: queue 2 embed calls; ONLY #1 is posted until #1 finishes
  const e1 = engine.embedClips([{ key: "a", audio: new Float32Array(3200) }]);
  const e2 = engine.embedClips([{ key: "b", audio: new Float32Array(3200) }]);
  const sent1 = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent1.length, 1);
  assert.equal(sent1[0].clips[0].key, "a");

  spawned[1].emit("message", {
    data: { type: "result", id: sent1[0].id, keys: ["a"], embeddings: [[1, 0]], postNorms: [1], fbankFrames: [200], ms: 192 },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 192);

  // Op #2 now auto-pumps
  const sent2 = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent2.length, 2);
  assert.equal(sent2[1].clips[0].key, "b");

  // Queue op #3 behind in-flight op #2, then dispose() -> BOTH reject immediately!
  const e3 = engine.embedClips([{ key: "c", audio: new Float32Array(3200) }]);
  engine.dispose("User released WeSpeaker");
  await assert.rejects(e2, /User released WeSpeaker/);
  await assert.rejects(e3, /User released WeSpeaker/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.ready, false);

  // Worker messageerror tears down cleanly
  const l3 = engine.load();
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[2].terminated, true);
});

test("DiarizationStageClient enforces FIFO serialization, coalesced load(), error teardown, and immediate-reject dispose()", async () => {
  const spawned = [];
  const client = new DiarizationStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "PyAnnote worker failed" });
  await assert.rejects(l1, /PyAnnote worker failed/);
  await assert.rejects(l2, /PyAnnote worker failed/);
  assert.equal(spawned[0].terminated, true);

  const retry = client.load();
  spawned[1].emit("message", { data: { type: "ready", device: "wasm" } });
  const info = await retry;
  assert.equal(info.device, "wasm");

  const d1 = client.diarize(new Float32Array(16000), 16000);
  const d2 = client.diarize(new Float32Array(16000), 16000);
  const sent1 = spawned[1].posted.filter((m) => m.type === "run");
  assert.equal(sent1.length, 1);

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: sent1[0].id,
      segments: [{ id: 0, start: 0.1, end: 0.9, confidence: 0.9 }],
      speakerIds: [0],
      durationSec: 1.0,
      ms: 85,
      device: "wasm",
    },
  });
  const res1 = await d1;
  assert.equal(res1.segments.length, 1);
  assert.equal(spawned[1].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("PyAnnote released");
  await assert.rejects(d2, /PyAnnote released/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(client.ready, false);
});

// ── 8. Exact NON_LITERAL_STAGE_PATTERNS & Static Invariant Suite ─────────────

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStringsForStageScan(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") { out += " "; i++; }
    } else if (ch === "/" && nxt === "*") {
      out += "  "; i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) { out += src[i] === "\n" ? "\n" : " "; i++; }
      if (i < src.length) { out += "  "; i += 2; }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q; i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") { out += "  "; i += 2; }
        else { out += src[i] === "\n" ? "\n" : " "; i++; }
      }
      if (i < src.length) { out += q; i++; }
    } else {
      out += ch; i++;
    }
  }
  return out;
}

test("all 5 routes, worker, client, and metadata satisfy strict static contracts and NON_LITERAL_STAGE_PATTERNS", () => {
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

  // Zero bundled raster images or audio files!
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");

  // No dangling acceptance.json
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must not create acceptance.json");

  // Zero .innerHTML, zero ted.wav references, zero non-semver runtime pin markers anywhere
  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /\bted\.wav\b/i, `${rel} must NEVER reference ted.wav`);
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Non-semver runtime pin "${m[0]}" in ${rel}`);
    }

    // Exact NON_LITERAL_STAGE_PATTERNS scan on JS/MJS and <script> blocks in HTML
    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`);
        }
      }
    }
  }

  // Zero raw hex colors in wespeaker.js
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "wespeaker.js"), "utf8");
  assert.doesNotMatch(clientSrc, /#[0-9a-fA-F]{3,8}\b/, "wespeaker.js must contain zero raw hex colors");
  assert.match(clientSrc, /new URL\("\.\.\/speaker-diarization\/worker\.js",\s*import\.meta\.url\)/, "wespeaker.js must reuse ../speaker-diarization/worker.js");

  // Worker static invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "worker.js must use shared ../../lib/webai.js");
  assert.match(
    workerSrc,
    /AutoFeatureExtractor\.from_pretrained\(\s*"onnx-community\/wespeaker-voxceleb-resnet34-LM"/,
    "worker.js must pass literal model ID to AutoFeatureExtractor.from_pretrained",
  );
  assert.match(
    workerSrc,
    /AutoModel\.from_pretrained\(\s*"onnx-community\/wespeaker-voxceleb-resnet34-LM"/,
    "worker.js must pass literal model ID to AutoModel.from_pretrained",
  );
  assert.match(workerSrc, /dtype:\s*"q8"/, "worker.js must load q8");
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/, "worker.js must serialize via FIFO opQueue");
  assert.match(workerSrc, /loadingPromise/, "worker.js must coalesce concurrent loads");
  assert.match(workerSrc, /let loadEpoch = 0/, "worker.js must track loadEpoch");
  assert.match(workerSrc, /let disposeEpoch = 0/, "worker.js must track disposeEpoch");
  assert.match(workerSrc, /const myDisposeEpoch = disposeEpoch;[\s\S]*?ensureLoaded[\s\S]*?const myLoadEpoch = loadEpoch;/, "embed() must capture myDisposeEpoch before and myLoadEpoch after ensureLoaded()");
  assert.match(workerSrc, /dispose\?\.\(\)/, "worker.js must call genuine model.dispose?.()");
  assert.match(workerSrc, /cancelledByEpoch/, "worker.js must suppress cancelledByEpoch errors");

  // All 5 HTML routes structural checks
  const routes = [
    { rel: "models/wespeaker-resnet34-lm/index.html", canonical: "https://webai.show/models/wespeaker-resnet34-lm/" },
    { rel: "models/wespeaker-resnet34-lm/basics/index.html", canonical: "https://webai.show/models/wespeaker-resnet34-lm/basics/" },
    { rel: "models/wespeaker-resnet34-lm/practical/index.html", canonical: "https://webai.show/models/wespeaker-resnet34-lm/practical/" },
    { rel: "models/wespeaker-resnet34-lm/wild/index.html", canonical: "https://webai.show/models/wespeaker-resnet34-lm/wild/" },
    { rel: "models/wespeaker-resnet34-lm/multi-model/index.html", canonical: "https://webai.show/models/wespeaker-resnet34-lm/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"onnx-community\/wespeaker-voxceleb-resnet34-LM"/,
      `${rel} must pass literal WeSpeaker ONNX modelId`,
    );
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} must toggle .status.err visibly`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /micRecorder\.abort\(\)/, `${rel} must abort mic tracks on pagehide`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} must enforce >=44px height tap targets`);
    assert.match(html, /min-inline-size:\s*44px/, `${rel} must enforce >=44px width tap targets`);
    assert.match(html, /\.ws-upload-label:has\(input:focus-visible\)/, `${rel} must style accessible 44x44 file upload focus`);
    assert.doesNotMatch(html, /audio\s*\{[^}]*block-size:\s*3[0-9]px/, `${rel} must not crush <audio> below 44px`);
    assert.match(html, /initialPreloadPromise/, `${rel} must await single shared startup preload promise`);
    assert.doesNotMatch(html, /<span class="sc-badge">/, `${rel} decorative .sc-badge must include aria-hidden="true"`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
    }
  }

  // Exact Show the code data-lines checks
  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "wespeaker-core.mjs"), "utf8").split("\n");

  const checkShowCode = (htmlRel, baseDir) => {
    const html = fs.readFileSync(path.join(ROOT, htmlRel), "utf8");
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 1, `${htmlRel} must expose Show the code with data-lines`);
    for (const m of panels) {
      const targetFile = path.resolve(baseDir, m[1]);
      const lines = targetFile.endsWith("worker.js") ? workerLines : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${htmlRel} data-lines="${start}-${end}" start must open a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${htmlRel} data-lines="${start}-${end}" end must close with '}'`);
    }
  };
  checkShowCode("models/wespeaker-resnet34-lm/index.html", MODEL_DIR);
  checkShowCode("models/wespeaker-resnet34-lm/basics/index.html", path.join(MODEL_DIR, "basics"));
  checkShowCode("models/wespeaker-resnet34-lm/multi-model/index.html", path.join(MODEL_DIR, "multi-model"));

  // Multi-model dual loader, decoupled seqs, Promise.allSettled, aligned exports, and cleanup
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/pyannote-segmentation-3\.0"/);
  assert.match(multiHtml, /pyannoteSeq/);
  assert.match(multiHtml, /wespeakerSeq/);
  assert.match(multiHtml, /pyannoteBusy/);
  assert.match(multiHtml, /wespeakerBusy/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /revokePendingDownloads/);
  assert.match(multiHtml, /if \(!s1Aligned && !s2Aligned\) return;/);

  // Validate conformance.json and _questions.json
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  assert.equal(fs.existsSync(qPath), true, "_questions.json must exist");
  const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
  assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  for (const fg of q.followUpGoals || []) {
    assert.equal(typeof fg.goal, "string", "followUpGoals[].goal must be string");
    assert.ok(
      ["additive-demo", "targeted-fix"].includes(fg.kind),
      `followUpGoals[].kind must be additive-demo or targeted-fix, got "${fg.kind}"`,
    );
    assert.ok(
      ["low", "medium", "high"].includes(fg.priority),
      `followUpGoals[].priority must be low, medium, or high, got "${fg.priority}"`,
    );
  }
});
