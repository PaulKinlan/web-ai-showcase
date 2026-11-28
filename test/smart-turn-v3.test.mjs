import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  classifyTurn,
  CLIP_PRESETS,
  computeAudioStats,
  computeWaveformBins,
  describeWindowAlignment,
  encodeMonoWav,
  escapeCsvCell,
  findTurnBoundaries,
  formatTimelineCsv,
  formatTimelineJson,
  generateSlidingWindows,
  injectPause,
  leftPadTo8s,
  MODEL_REPO,
  parseWavToMono16k,
  resamplePcm,
  rightPadTo8s,
  SAMPLE_RATE,
  sigmoid,
  simulateVoiceAgent,
  slicePrefix,
  SOURCE_CLIPS,
  UPSTREAM_REPO,
  WINDOW_SAMPLES,
} from "../models/smart-turn-v3/smart-turn-core.mjs";
import { createMicRecorder, MoonshineStageClient, SmartTurnEngine } from "../models/smart-turn-v3/smart-turn.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("leftPadTo8s right-aligns speech to sample 128,000, truncates >8 s to tail, resamples, and sanitizes non-finite samples", () => {
  assert.equal(SAMPLE_RATE, 16000);
  assert.equal(WINDOW_SAMPLES, 128000);

  // Short clip (4 samples) -> left-padded with 127,996 leading zeros; speech ends at index 127,999
  const short = new Float32Array([0.25, -0.5, Number.NaN, 0.75]);
  const left = leftPadTo8s(short, SAMPLE_RATE);
  assert.equal(left.length, WINDOW_SAMPLES);
  assert.equal(left[0], 0);
  assert.equal(left[WINDOW_SAMPLES - 5], 0);
  assert.equal(left[WINDOW_SAMPLES - 4], 0.25);
  assert.equal(left[WINDOW_SAMPLES - 3], -0.5);
  assert.equal(left[WINDOW_SAMPLES - 2], 0); // NaN sanitized to 0
  assert.equal(left[WINDOW_SAMPLES - 1], 0.75);

  // Contrast with naive right-padding: speech starts at 0, trailing samples are zeros
  const right = rightPadTo8s(short, SAMPLE_RATE);
  assert.equal(right.length, WINDOW_SAMPLES);
  assert.equal(right[0], 0.25);
  assert.equal(right[1], -0.5);
  assert.equal(right[3], 0.75);
  assert.equal(right[WINDOW_SAMPLES - 1], 0);

  // Clip longer than 8 s (10 s = 160,000 samples) keeps ONLY the last 128,000 samples
  const long = new Float32Array(160000);
  long[0] = 0.11;
  long[32000] = 0.42;
  long[159999] = 0.99;
  const trimmed = leftPadTo8s(long, SAMPLE_RATE);
  assert.equal(trimmed.length, WINDOW_SAMPLES);
  assert.ok(Math.abs(trimmed[0] - 0.42) < 1e-6);
  assert.ok(Math.abs(trimmed[WINDOW_SAMPLES - 1] - 0.99) < 1e-6);

  // Resampling from 32 kHz (64,000 samples = 2.0 s) -> 32,000 samples @ 16 kHz right-aligned
  const hiRate = new Float32Array(64000).fill(0.5);
  const resampledLeft = leftPadTo8s(hiRate, 32000);
  assert.equal(resampledLeft.length, WINDOW_SAMPLES);
  assert.equal(resampledLeft[WINDOW_SAMPLES - 32001], 0);
  assert.ok(Math.abs(resampledLeft[WINDOW_SAMPLES - 32000] - 0.5) < 1e-6);
  assert.ok(Math.abs(resampledLeft[WINDOW_SAMPLES - 1] - 0.5) < 1e-6);

  // Window alignment accounting
  const alignShort = describeWindowAlignment(78480, 16000);
  assert.equal(alignShort.speechSamples, 78480);
  assert.equal(alignShort.padSamples, 128000 - 78480);
  assert.equal(alignShort.truncatedSamples, 0);

  const alignLong = describeWindowAlignment(176000, 16000);
  assert.equal(alignLong.speechSamples, 128000);
  assert.equal(alignLong.padSamples, 0);
  assert.equal(alignLong.truncatedSamples, 48000);

  // Non-positive sample rates throw cleanly
  assert.throws(() => resamplePcm(new Float32Array([0.1]), 0, 16000), /positive/i);
  assert.throws(() => resamplePcm(new Float32Array([0.1]), 16000, -1), /positive/i);
});

test("sigmoid, classifyTurn, slicePrefix, and injectPause behave accurately across edge cases", () => {
  assert.equal(sigmoid(0), 0.5);
  assert.ok(Math.abs(sigmoid(2.778) - 0.9415) < 0.001);
  assert.ok(sigmoid(-1000) === 0);
  assert.ok(sigmoid(1000) === 1);
  assert.equal(sigmoid(Number.NaN), 0.5);
  assert.equal(sigmoid(Number.POSITIVE_INFINITY), 1);
  assert.equal(sigmoid(Number.NEGATIVE_INFINITY), 0);

  const complete = classifyTurn(0.9415, 0.5);
  assert.equal(complete.complete, true);
  assert.equal(complete.label, "END_OF_TURN");
  assert.ok(complete.margin > 0.44);

  const incomplete = classifyTurn(0.4983, 0.5);
  assert.equal(incomplete.complete, false);
  assert.equal(incomplete.label, "INCOMPLETE");
  assert.ok(incomplete.margin < 0);

  // slicePrefix + trailing silence
  const base = new Float32Array(SAMPLE_RATE * 2).fill(0.4); // 2.0 s
  const cut = slicePrefix(base, 0.4, { trailingSilenceSec: 0.5, sr: SAMPLE_RATE });
  assert.equal(cut.length, Math.round(SAMPLE_RATE * 2 * 0.4) + Math.round(SAMPLE_RATE * 0.5));
  assert.equal(cut[cut.length - 1], 0);
  assert.ok(Math.abs(cut[0] - 0.4) < 1e-6);

  // injectPause inserts clean zero band mid-utterance
  const paused = injectPause(base, { splitFrac: 0.5, pauseSec: 0.7, sr: SAMPLE_RATE });
  assert.equal(paused.pcm.length, base.length + Math.round(0.7 * SAMPLE_RATE));
  assert.ok(Math.abs(paused.pauseStartSec - 1.0) < 1e-3);
  assert.ok(Math.abs(paused.pauseEndSec - 1.7) < 1e-3);
  const midPauseIdx = Math.round(1.35 * SAMPLE_RATE);
  assert.equal(paused.pcm[midPauseIdx], 0);
  assert.ok(Math.abs(paused.pcm[paused.pcm.length - 1] - 0.4) < 1e-6);
});

test("generateSlidingWindows, findTurnBoundaries, and simulateVoiceAgent detect pauses vs completions accurately", () => {
  const durSec = 4.0;
  const pcm = new Float32Array(SAMPLE_RATE * durSec);
  // Speech [0..1.5s], silence pause [1.5..2.3s] (800 ms!), speech [2.3..4.0s]
  for (let i = 0; i < pcm.length; i++) {
    const t = i / SAMPLE_RATE;
    const silent = t >= 1.5 && t < 2.3;
    pcm[i] = silent ? 0 : 0.3 * Math.sin(2 * Math.PI * 300 * t);
  }

  const wins = generateSlidingWindows(pcm, { stepSec: 0.5, minSec: 0.5, sr: SAMPLE_RATE });
  assert.equal(wins.length, 8);
  assert.equal(wins[0].tSec, 0.5);
  assert.equal(wins.at(-1).tSec, 4.0);
  assert.equal(wins.at(-1).sampleEnd, pcm.length);

  // Synthetic timeline mirroring early active-speech spike (must NOT trigger while talking),
  // mid-pause hold (must NOT barge in during silence), and true completion at end (4.0 s)
  const timeline = [
    { tSec: 0.5, prob: 0.92, logit: 2.44, ms: 180 }, // actively speaking -> pause-gated Listening!
    { tSec: 1.0, prob: 0.22, logit: -1.27, ms: 190 },
    { tSec: 1.5, prob: 0.31, logit: -0.80, ms: 195 },
    { tSec: 2.0, prob: 0.35, logit: -0.62, ms: 200 }, // during 800 ms pause -> Smart-Turn Thinking Hold!
    { tSec: 2.5, prob: 0.28, logit: -0.94, ms: 188 },
    { tSec: 3.0, prob: 0.45, logit: -0.20, ms: 192 },
    { tSec: 3.5, prob: 0.82, logit: 1.52, ms: 198 },
    { tSec: 4.0, prob: 0.94, logit: 2.75, ms: 201 }, // utterance end -> Agent Turn!
  ];

  const b = findTurnBoundaries(timeline, { threshold: 0.65, minHoldSteps: 2 });
  assert.equal(b.boundaries.length, 1);
  assert.equal(b.firstCompleteSec, 4.0);
  assert.equal(b.peakProb, 0.94);
  assert.equal(b.minProb, 0.22);

  const sim = simulateVoiceAgent(timeline, pcm, {
    threshold: 0.65,
    naiveSilenceMs: 400,
    rmsThreshold: 0.015,
    sr: SAMPLE_RATE,
  });
  assert.equal(sim.prematureNaiveCount, 1);
  assert.equal(sim.prematureBargesAvoided, 1);
  assert.ok(sim.firstNaiveCutoffSec >= 1.85 && sim.firstNaiveCutoffSec <= 2.0);
  // Pause-gated semantic handoff ignores active-speech spikes (0.5 s, 3.5 s) and fires at end (4.0 s)
  assert.equal(sim.semanticHandoffSec, 4.0);
  assert.equal(sim.steps[0].semanticState, "listening");
  assert.equal(sim.steps[3].semanticState, "thinking-hold");
  assert.equal(sim.steps[7].semanticState, "agent-turn");
  assert.ok(sim.thinkingHolds >= 1);
});

test("WAV round-trip encoding/decoding, waveform bins, audio stats, and formula-safe RFC 4180 CSV/JSON export work cleanly", () => {
  const tone = new Float32Array(SAMPLE_RATE / 2); // 0.5 s @ 16 kHz
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.6 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  }
  tone[10] = Number.NaN;
  tone[11] = Number.POSITIVE_INFINITY;

  const stats = computeAudioStats(tone, SAMPLE_RATE);
  assert.equal(stats.finite, false);
  assert.ok(stats.rms > 0.35 && stats.rms < 0.5);

  const wav = encodeMonoWav(tone, SAMPLE_RATE);
  assert.equal(wav.byteLength, 44 + tone.length * 2);
  const decoded = parseWavToMono16k(wav);
  assert.equal(decoded.length, tone.length);
  assert.equal(decoded[10], 0); // NaN sanitized cleanly
  assert.equal(decoded[11], 0); // +Inf sanitized cleanly
  assert.ok(Math.abs(decoded[100] - tone[100]) < 1e-3);

  // Unsupported WAV bit depths (e.g. 64-bit float or 40-bit PCM) throw instead of decoding silent zeros
  const bad64Float = wav.slice(0);
  const badDv = new DataView(bad64Float);
  badDv.setUint16(20, 3, true); // IEEE float
  badDv.setUint16(34, 64, true); // 64-bit float unsupported
  assert.throws(() => parseWavToMono16k(bad64Float), /Unsupported WAV bit depth/i);

  const bad40Pcm = wav.slice(0);
  new DataView(bad40Pcm).setUint16(34, 40, true); // 40-bit PCM unsupported
  assert.throws(() => parseWavToMono16k(bad40Pcm), /Unsupported WAV bit depth/i);

  const bins = computeWaveformBins(decoded, 40);
  assert.equal(bins.peaks.length, 40);
  assert.ok(bins.maxPeak > 0.55);

  // Formula-safe RFC 4180 CSV escaping (OWASP CSV injection protection)
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-2+cmd|'/C calc'!A0"), "'-2+cmd|'/C calc'!A0");
  assert.equal(escapeCsvCell("@HYPERLINK(\"http://x\")"), "\"'@HYPERLINK(\"\"http://x\"\")\"");
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("plain, with \"quotes\""), "\"plain, with \"\"quotes\"\"\"");

  const csv = formatTimelineCsv(
    [{ tSec: 1.5, prob: 0.4983, logit: -0.0068, ms: 202 }],
    { clipLabel: "=HYPERLINK(\"evil\")", threshold: 0.5 },
  );
  const lines = csv.trim().split("\r\n");
  assert.equal(lines.length, 2);
  assert.match(lines[0], /^step,clip,time_sec,prob_end_of_turn,logit,threshold,prediction,inference_ms$/);
  assert.match(lines[1], /"'=HYPERLINK\(""evil""\)"/);
  assert.match(lines[1], /INCOMPLETE/);

  const jsonStr = formatTimelineJson(
    [{ tSec: 4.9, prob: 0.9415, logit: 2.778, ms: 198 }],
    { clipLabel: "LibriSpeech", threshold: 0.5, minHoldSteps: 1 },
  );
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.model, UPSTREAM_REPO);
  assert.equal(parsed.onnxRepo, MODEL_REPO);
  assert.equal(parsed.padding, "left");
  assert.equal(parsed.summary.firstCompleteSec, 4.9);
});

test("SmartTurnEngine enforces coalesced load(), strict FIFO serialization, stale-id safety, error/Retry teardown, scan cancel, and dispose()", async () => {
  const workers = [];
  class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      workers.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  }

  const engine = new SmartTurnEngine({ workerFactory: (url) => new FakeWorker(url) });

  // 1) Coalesced load() posts exactly one { type: "load" }
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  // 2) Load-phase error terminates & clears worker so Retry spawns a clean fresh worker
  workers[0].emit("message", { data: { type: "error", message: "CDN offline" } });
  await assert.rejects(l1, /CDN offline/);
  await assert.rejects(l2, /CDN offline/);
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.worker, null);

  // 3) Worker "error" & "messageerror" events also tear down cleanly
  const l3 = engine.load();
  assert.equal(workers.length, 2);
  workers[1].emit("error", { message: "WASM instantiate failed" });
  await assert.rejects(l3, /WASM instantiate failed/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  assert.equal(workers.length, 3);
  workers[2].emit("messageerror", {});
  await assert.rejects(l4, /deserialization failed/i);
  assert.equal(workers[2].terminated, true);

  // 4) Retry spawns worker #4 and resolves ready
  const l5 = engine.load();
  assert.equal(workers.length, 4);
  workers[3].emit("message", { data: { type: "ready", device: "wasm" } });
  await l5;
  assert.equal(engine.ready, true);

  // 5) Strict FIFO outbound serialization: only 1 predict posted until it resolves
  const p1 = engine.predict(new Float32Array(1600));
  const p2 = engine.predict(new Float32Array(1600));
  const postedPredicts = () => workers[3].posted.filter((m) => m.type === "predict");
  assert.equal(postedPredicts().length, 1);
  const firstId = postedPredicts()[0].id;

  // Stale/unmatched response ID is ignored cleanly
  workers[3].emit("message", { data: { type: "result", id: 99999, prob: 0.1 } });
  assert.equal(postedPredicts().length, 1);

  // Resolving #1 automatically pumps #2
  workers[3].emit("message", { data: { type: "result", id: firstId, prob: 0.94 } });
  const r1 = await p1;
  assert.equal(r1.prob, 0.94);
  assert.equal(postedPredicts().length, 2);
  const secondId = postedPredicts()[1].id;
  workers[3].emit("message", { data: { type: "result", id: secondId, prob: 0.42 } });
  const r2 = await p2;
  assert.equal(r2.prob, 0.42);

  // 6) scanTimeline + cancelScan + dispose() rejects in-flight and queued promises cleanly
  const steps = [];
  const s1 = engine.scanTimeline(new Float32Array(8000), { stepSec: 0.5 }, (ev) => steps.push(ev));
  const s2 = engine.scanTimeline(new Float32Array(8000), { stepSec: 0.5 });
  // Canceling queued s2 resolves immediately with cancelled:true without touching worker
  engine.cancelScan(s2.jobId);
  const s2Res = await s2.promise;
  assert.equal(s2Res.cancelled, true);

  // Canceling in-flight s1 posts { type: "cancel", id }
  engine.cancelScan(s1.jobId);
  assert.ok(workers[3].posted.some((m) => m.type === "cancel" && m.id === s1.jobId));

  // dispose() immediately rejects remaining in-flight s1 and terminates worker
  engine.dispose("Released mid-scan");
  await assert.rejects(s1.promise, /Released mid-scan/);
  assert.equal(workers[3].terminated, true);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);
});

test("MoonshineStageClient enforces coalesced load(), FIFO serialization, error teardown, and dispose()", async () => {
  const workers = [];
  class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      workers.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  }

  const client = new MoonshineStageClient({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = client.load();
  const l2 = client.load();
  assert.equal(workers.length, 1);
  assert.match(workers[0].url, /\/models\/moonshine-asr\/worker\.js$/);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "error", message: "Network failed" } });
  await assert.rejects(l1, /Network failed/);
  await assert.rejects(l2, /Network failed/);
  assert.equal(workers[0].terminated, true);

  const l3 = client.load();
  assert.equal(workers.length, 2);
  workers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await l3;

  const t1 = client.transcribe(new Float32Array(1600), 0.1);
  const t2 = client.transcribe(new Float32Array(1600), 0.1);
  const runs = () => workers[1].posted.filter((m) => m.type === "run");
  assert.equal(runs().length, 1);

  workers[1].emit("message", { data: { type: "result", id: runs()[0].id, text: "First cut", ms: 200 } });
  assert.equal((await t1).text, "First cut");
  assert.equal(runs().length, 2);

  client.dispose("Stage 2 released");
  await assert.rejects(t2, /Stage 2 released/);
  assert.equal(workers[1].terminated, true);
  assert.equal(client.worker, null);
});

test("All 5 Smart-Turn v3 routes pass pin hygiene, zero hex, zero innerHTML, exact Show the code lines, zero bundled media, and valid metadata", () => {
  const dir = path.join(ROOT, "models/smart-turn-v3");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  // No dangling acceptance.json
  assert.equal(fs.existsSync(path.join(dir, "acceptance.json")), false, "Must not create dangling acceptance.json");

  // Only rights-cleared repo clips referenced; never ted.wav or silero-vad/speech.wav
  assert.equal(Object.keys(SOURCE_CLIPS).length, 2);
  assert.ok(CLIP_PRESETS.length >= 6);

  for (const f of allFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i,
      `Unexpected bundled media file: ${f}`,
    );
    const content = fs.readFileSync(f, "utf8");
    // Strict pin hygiene: onnxruntime-web@1.21.0 must never have trailing punctuation
    for (const m of content.matchAll(/onnxruntime-web@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\r\n]*)/g)) {
      assert.equal(m[1], "1.21.0", `Invalid ORT version token "${m[1]}" in ${f}`);
    }
    // Never reference forbidden legacy audio clips
    assert.doesNotMatch(content, /ted\.wav|silero-vad\/speech\.wav/i, `Forbidden legacy audio path in ${f}`);
    // Zero .innerHTML across all authored HTML/JS/MJS files
    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(content, /\.innerHTML\b/, `Disallowed .innerHTML usage in ${f}`);
    }
  }

  // Worker checks: exact ORT 1.21.0 + shared TRANSFORMERS_URL + AutoFeatureExtractor + opQueue + no AutoModelForAudioClassification
  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.match(worker, /TRANSFORMERS_URL/);
  assert.match(worker, /AutoFeatureExtractor/);
  assert.match(worker, /opQueue/);
  assert.doesNotMatch(worker, /AutoModelForAudioClassification/);

  const routes = [
    "models/smart-turn-v3/index.html",
    "models/smart-turn-v3/basics/index.html",
    "models/smart-turn-v3/practical/index.html",
    "models/smart-turn-v3/wild/index.html",
    "models/smart-turn-v3/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/smart-turn-v3\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main>/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"onnx-community\/smart-turn-v3-ONNX"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /revokePendingDownloads/);
    assert.match(html, /min-block-size:\s*44px/);
    // Full CC BY 4.0 attribution (creators + license URL) on every route
    assert.match(html, /Paul-Gabriel Wiener/);
    assert.match(html, /Panayotov et al\./);
    assert.match(html, /https:\/\/creativecommons\.org\/licenses\/by\/4\.0\//);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (no raw hex)`,
      );
    }
  }

  // Verify multi-model per-stage disposal token decoupling + drainQueuedRun + resetOutputs URL cleanup
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /let turnSeq = 0;/);
  assert.match(multiHtml, /let asrSeq = 0;/);
  assert.match(multiHtml, /function drainQueuedRun\(/);
  assert.match(multiHtml, /if \(tSeq === turnSeq\)/);
  assert.match(multiHtml, /if \(aSeq === asrSeq\)/);
  assert.match(multiHtml, /removeAttribute\("src"\)/);

  // Verify basics/ Show the code data-lines point to exact complete functions
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  const coreLines = fs.readFileSync(path.join(dir, "smart-turn-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");

  const coreMatch = basicsHtml.match(
    /data-src="\/web-ai-showcase\/models\/smart-turn-v3\/smart-turn-core\.mjs"[\s\S]*?data-lines="(\d+)-(\d+)"/,
  );
  assert.ok(coreMatch, "basics/index.html must include Show the code for smart-turn-core.mjs");
  const coreSlice = coreLines.slice(Number(coreMatch[1]) - 1, Number(coreMatch[2])).join("\n");
  assert.match(coreSlice, /^export function leftPadTo8s/);
  assert.match(coreSlice, /export function classifyTurn/);
  assert.equal(coreSlice.trimEnd().endsWith("}"), true, "smart-turn-core.mjs slice must end on a complete block");

  const workerMatch = basicsHtml.match(
    /data-src="\/web-ai-showcase\/models\/smart-turn-v3\/worker\.js"[\s\S]*?data-lines="(\d+)-(\d+)"/,
  );
  assert.ok(workerMatch, "basics/index.html must include Show the code for worker.js");
  const workerSlice = workerLines.slice(Number(workerMatch[1]) - 1, Number(workerMatch[2])).join("\n");
  assert.match(workerSlice, /^async function predictWindow/);
  assert.match(workerSlice, /session\.run/);
  assert.equal(workerSlice.trimEnd().endsWith("}"), true, "worker.js slice must end on a complete function boundary");

  // Validate conformance.json and _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});

test("createMicRecorder prevents overlapping starts, stops leaked tracks on mid-start abort, and resumes suspended AudioContext", async () => {
  const prevNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const prevWindow = globalThis.window;

  let resolveGum;
  let gumCalls = 0;
  let tracksStopped = 0;
  let ctxResumed = 0;
  let ctxClosed = 0;

  class FakeAudioContext {
    constructor() {
      this.sampleRate = 16000;
      this.state = "suspended";
      this.destination = {};
    }
    async resume() {
      ctxResumed++;
      this.state = "running";
    }
    createMediaStreamSource() {
      return { connect() {}, disconnect() {} };
    }
    createScriptProcessor() {
      return { connect() {}, disconnect() {}, onaudioprocess: null };
    }
    async close() {
      ctxClosed++;
    }
  }

  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      mediaDevices: {
        getUserMedia: () => {
          gumCalls++;
          return new Promise((res) => {
            resolveGum = res;
          });
        },
      },
    },
  });
  globalThis.window = { AudioContext: FakeAudioContext };

  try {
    const rec = createMicRecorder({ maxSeconds: 8 });

    // 1) Overlapping start() calls coalesce (only one getUserMedia invocation)
    const p1 = rec.start();
    const p2 = rec.start();
    assert.equal(gumCalls, 1);

    // 2) abort() while getUserMedia is pending stops acquired tracks immediately upon resolution
    rec.abort();
    resolveGum({
      getTracks: () => [{ stop: () => { tracksStopped++; } }],
    });
    await Promise.all([p1, p2]);
    assert.equal(tracksStopped, 1);
    assert.equal(rec.isRecording, false);

    // 3) Clean subsequent start resumes suspended AudioContext and starts recording, then stop() cleans up
    const p3 = rec.start();
    assert.equal(gumCalls, 2);
    resolveGum({
      getTracks: () => [{ stop: () => { tracksStopped++; } }],
    });
    await p3;
    assert.equal(ctxResumed, 1);
    assert.equal(rec.isRecording, true);

    rec.stop();
    assert.equal(rec.isRecording, false);
    assert.equal(tracksStopped, 2);
    assert.equal(ctxClosed, 1);
  } finally {
    if (prevNavDesc) Object.defineProperty(globalThis, "navigator", prevNavDesc);
    else delete globalThis.navigator;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
  }
});
