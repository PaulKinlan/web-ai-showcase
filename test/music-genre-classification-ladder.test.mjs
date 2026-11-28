import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateWindowDistributions,
  applyAudioPerturbation,
  BASE_MODEL_ID,
  BUNDLED_CLIPS,
  compareGenreDistributions,
  computeAudioDescriptors,
  computeDistributionMetrics,
  computeWaveformBins,
  encodeMonoWav,
  escapeCsvCell,
  formatJsonReport,
  formatLibraryCsv,
  formatLibraryM3u8,
  formatMultiModelCsv,
  GENRE_META,
  GENRE_ORDER,
  genreEmoji,
  genreHue,
  GTZAN_GENRES,
  MODEL_ID,
  MODEL_SAMPLE_RATE,
  normalizeGenreDistribution,
  normalizeGenreId,
  PERTURBATION_PRESETS,
  prettyGenreLabel,
  resampleLinear,
  sliceAudioWindows,
  SNAC_MODEL_ID,
  SNAC_SAMPLE_RATE,
  SYNTH_PRESETS,
  synthesizeTrack,
  TASK,
} from "../models/music-genre-classification/genre-core.mjs";

import {
  EMOJI,
  emoji,
  GENRE_CSS,
  GenreEngine,
  HUE,
  hue,
  MicRecorder,
  prettyLabel,
  SnacStageClient,
} from "../models/music-genre-classification/genre.js";

const ROOT = path.resolve(import.meta.dirname, "..");

test("GTZAN 10-genre taxonomy, constants, presets, and backwards-compatible helpers", () => {
  assert.equal(MODEL_ID, "onnx-community/Musical-genres-Classification-Hubert-V1-ONNX");
  assert.equal(BASE_MODEL_ID, "ntu-spml/distilhubert");
  assert.equal(TASK, "audio-classification");
  assert.equal(MODEL_SAMPLE_RATE, 16000);
  assert.equal(SNAC_MODEL_ID, "onnx-community/snac_24khz-ONNX");
  assert.equal(SNAC_SAMPLE_RATE, 24000);

  assert.equal(GTZAN_GENRES.length, 10);
  assert.equal(GENRE_ORDER.length, 10);
  assert.equal(Object.keys(GENRE_META).length, 10);
  assert.equal(Object.keys(EMOJI).length, 10);
  assert.equal(Object.keys(HUE).length, 10);

  assert.equal(normalizeGenreId("Hip-Hop"), "hiphop");
  assert.equal(prettyGenreLabel("hiphop"), "Hip-hop");
  assert.equal(prettyLabel("classical"), "Classical");
  assert.equal(genreEmoji("jazz"), "🎷");
  assert.equal(emoji("metal"), "🤘");
  assert.equal(genreHue("blues"), 220);
  assert.equal(hue("unknown"), 210);

  assert.equal(BUNDLED_CLIPS.length, 2);
  assert.deepEqual(
    BUNDLED_CLIPS.map((c) => c.file).sort(),
    ["sample-hiphop.wav", "sample-jazz.wav"],
  );
  assert.ok(SYNTH_PRESETS.length >= 6);
  assert.ok(PERTURBATION_PRESETS.length >= 6);
});

test("distribution metrics, entropy, margin, and before-vs-after comparisons", () => {
  const sharp = normalizeGenreDistribution([
    { label: "jazz", score: 0.88 },
    { label: "blues", score: 0.08 },
    { label: "classical", score: 0.04 },
  ]);
  assert.equal(sharp.sorted.length, 10);
  assert.equal(sharp.sorted[0].label, "jazz");
  assert.equal(sharp.byGenre.metal, 0);

  const mSharp = computeDistributionMetrics(sharp.sorted);
  assert.equal(mSharp.top1.label, "jazz");
  assert.equal(mSharp.top2.label, "blues");
  assert.equal(mSharp.marginPp, 80);
  assert.equal(mSharp.confidenceTier, "high");
  assert.ok(mSharp.entropyBits > 0 && mSharp.entropyBits < 1.0);

  const uniform = GENRE_ORDER.map((label) => ({ label, score: 0.1 }));
  const mUnif = computeDistributionMetrics(uniform);
  assert.equal(mUnif.margin, 0);
  assert.equal(mUnif.confidenceTier, "ambiguous");
  assert.ok(Math.abs(mUnif.entropyBits - Math.log2(10)) < 0.01);
  assert.equal(mUnif.normalizedEntropy, 1);

  // Preserved comparison
  const cmpSame = compareGenreDistributions(
    [
      { label: "jazz", score: 0.85 },
      { label: "blues", score: 0.1 },
      { label: "classical", score: 0.05 },
    ],
    [
      { label: "jazz", score: 0.82 },
      { label: "blues", score: 0.12 },
      { label: "classical", score: 0.06 },
    ],
  );
  assert.equal(cmpSame.top1Preserved, true);
  assert.equal(cmpSame.top1Flipped, false);
  assert.equal(cmpSame.verdict, "preserved");
  assert.ok(cmpSame.cosineSimilarity > 0.99);
  assert.ok(cmpSame.tvDistance < 0.05);

  // Flipped comparison (e.g. heavy overdrive pushing jazz -> metal)
  const cmpFlip = compareGenreDistributions(
    [
      { label: "jazz", score: 0.85 },
      { label: "metal", score: 0.03 },
      { label: "rock", score: 0.12 },
    ],
    [
      { label: "metal", score: 0.72 },
      { label: "rock", score: 0.2 },
      { label: "jazz", score: 0.08 },
    ],
  );
  assert.equal(cmpFlip.top1Preserved, false);
  assert.equal(cmpFlip.top1Flipped, true);
  assert.equal(cmpFlip.verdict, "flipped");
  assert.equal(cmpFlip.biggestGainer.label, "metal");
  assert.equal(cmpFlip.biggestLoser.label, "jazz");
  assert.ok(cmpFlip.origWinnerDeltaPp < -70);
  assert.equal(cmpFlip.perGenreDeltas.length, 10);
});

test("acoustic descriptors, waveform bins, sliding-window slicer, and window aggregation", () => {
  const sr = MODEL_SAMPLE_RATE;
  const makeSine = (hz, sec = 2.0, amp = 0.5) => {
    const out = new Float32Array(Math.round(sr * sec));
    for (let i = 0; i < out.length; i++) out[i] = amp * Math.sin((2 * Math.PI * hz * i) / sr);
    return out;
  };

  const lowTone = makeSine(220, 2.0, 0.5);
  const highTone = makeSine(3200, 2.0, 0.5);
  const dLow = computeAudioDescriptors(lowTone, sr);
  const dHigh = computeAudioDescriptors(highTone, sr);

  assert.ok(Math.abs(dLow.durationSec - 2.0) < 0.01);
  assert.ok(Math.abs(dLow.peak - 0.5) < 0.01);
  assert.ok(Math.abs(dLow.rms - 0.5 / Math.SQRT2) < 0.02);
  assert.ok(dLow.spectralCentroidHz < 400, `220 Hz sine centroid should be low, got ${dLow.spectralCentroidHz}`);
  assert.ok(dHigh.spectralCentroidHz > 2600, `3200 Hz sine centroid should be high, got ${dHigh.spectralCentroidHz}`);
  assert.ok(dHigh.zcrHz > dLow.zcrHz * 8);
  assert.ok(dLow.lowBandRatio > 0.8);
  assert.ok(dHigh.highBandRatio > 0.8);

  const bins = computeWaveformBins(lowTone, 64);
  assert.equal(bins.length, 64);
  assert.ok(bins[10].max > 0.45 && bins[10].min < -0.45);

  // Sliding windows: short clip -> 1 window; 8s clip -> overlapping windows; 120s clip -> capped at maxWindows
  const wShort = sliceAudioWindows(makeSine(440, 2.0), { sampleRate: sr, windowSec: 3.0, hopSec: 1.5 });
  assert.equal(wShort.length, 1);
  assert.equal(wShort[0].startSec, 0);

  const wEight = sliceAudioWindows(makeSine(440, 8.0), { sampleRate: sr, windowSec: 3.0, hopSec: 1.5 });
  assert.ok(wEight.length >= 4 && wEight.length <= 6);
  assert.equal(wEight[0].startSec, 0);
  assert.equal(wEight[wEight.length - 1].endSec, 8);

  const longPcm = new Float32Array(sr * 120);
  const wLong = sliceAudioWindows(longPcm, { sampleRate: sr, windowSec: 3.0, hopSec: 1.5, maxWindows: 8 });
  assert.equal(wLong.length, 8);

  const agg = aggregateWindowDistributions([
    { labels: [{ label: "jazz", score: 0.8 }, { label: "blues", score: 0.2 }] },
    { labels: [{ label: "jazz", score: 0.7 }, { label: "blues", score: 0.3 }] },
    { labels: [{ label: "blues", score: 0.6 }, { label: "jazz", score: 0.4 }] },
  ]);
  assert.equal(agg.count, 3);
  assert.equal(agg.consensusTop.label, "jazz");
  assert.equal(agg.agreementCount, 2);
  assert.equal(agg.transitions, 1);
  assert.ok(Math.abs(agg.stabilityPct - 66.7) < 0.2);
});

test("deterministic music synthesizer, WAV encoder, resampler, and DSP perturbation rack", () => {
  for (const p of SYNTH_PRESETS) {
    const a = synthesizeTrack(p.id, { durationSec: 2.0, sampleRate: MODEL_SAMPLE_RATE });
    const b = synthesizeTrack(p.id, { durationSec: 2.0, sampleRate: MODEL_SAMPLE_RATE });
    assert.equal(a.length, MODEL_SAMPLE_RATE * 2);
    assert.deepEqual(a, b, `synth preset ${p.id} must be deterministic`);
    const desc = computeAudioDescriptors(a, MODEL_SAMPLE_RATE);
    assert.ok(desc.rms > 0.05 && desc.peak <= 1.0, `synth preset ${p.id} has healthy amplitude`);
  }

  // WAV encoding integrity
  const samplePcm = synthesizeTrack("classical-piano", { durationSec: 1.0, sampleRate: MODEL_SAMPLE_RATE });
  const wav = encodeMonoWav(samplePcm, MODEL_SAMPLE_RATE);
  assert.equal(wav.byteLength, 44 + samplePcm.length * 2);
  const view = new DataView(wav);
  assert.equal(String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3)), "RIFF");
  assert.equal(String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11)), "WAVE");
  assert.equal(view.getUint16(22, true), 1);
  assert.equal(view.getUint32(24, true), MODEL_SAMPLE_RATE);
  assert.equal(view.getUint16(34, true), 16);

  // Linear resampler 16 kHz -> 24 kHz -> 16 kHz preserves sample count
  const up24k = resampleLinear(samplePcm, MODEL_SAMPLE_RATE, SNAC_SAMPLE_RATE);
  assert.equal(up24k.length, SNAC_SAMPLE_RATE);
  const down16k = resampleLinear(up24k, SNAC_SAMPLE_RATE, MODEL_SAMPLE_RATE);
  assert.equal(down16k.length, MODEL_SAMPLE_RATE);

  // Perturbation rack physics sanity
  const baseMetal = synthesizeTrack("metal-riff", { durationSec: 2.0, sampleRate: MODEL_SAMPLE_RATE });
  const baseDesc = computeAudioDescriptors(baseMetal, MODEL_SAMPLE_RATE);

  const slow = applyAudioPerturbation(baseMetal, { speedRatio: 0.75 });
  assert.ok(slow.durationSec > 2.55, `0.75x varispeed should lengthen 2s clip, got ${slow.durationSec}`);

  const fast = applyAudioPerturbation(baseMetal, { speedRatio: 1.32 });
  assert.ok(fast.durationSec < 1.6, `1.32x varispeed should shorten 2s clip, got ${fast.durationSec}`);

  const muffled = applyAudioPerturbation(baseMetal, { lowPassHz: 600 });
  const mufDesc = computeAudioDescriptors(muffled.pcm, MODEL_SAMPLE_RATE);
  assert.ok(
    mufDesc.spectralCentroidHz < baseDesc.spectralCentroidHz * 0.65,
    `600 Hz LPF should darken centroid (${mufDesc.spectralCentroidHz} vs ${baseDesc.spectralCentroidHz})`,
  );

  const thin = applyAudioPerturbation(baseMetal, { highPassHz: 1800 });
  const thinDesc = computeAudioDescriptors(thin.pcm, MODEL_SAMPLE_RATE);
  assert.ok(
    thinDesc.spectralCentroidHz > baseDesc.spectralCentroidHz * 1.15,
    `1800 Hz HPF should brighten centroid (${thinDesc.spectralCentroidHz} vs ${baseDesc.spectralCentroidHz})`,
  );

  const fuzz1 = applyAudioPerturbation(samplePcm, { overdrive: 0.9, bitcrushBits: 5, noiseLevel: 0.1, seed: 7 });
  const fuzz2 = applyAudioPerturbation(samplePcm, { overdrive: 0.9, bitcrushBits: 5, noiseLevel: 0.1, seed: 7 });
  assert.deepEqual(fuzz1.pcm, fuzz2.pcm, "seeded perturbation must be reproducible");
  assert.ok(fuzz1.activeEffects.length === 3);
});

test("formula-safe CSV escaping, library CSV/M3U8, and multi-model CSV/JSON exporters", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+42"), "'+42");
  assert.equal(escapeCsvCell("-10.5"), "'-10.5");
  assert.equal(escapeCsvCell("@track"), "'@track");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("   =SUM(A1:A2),x"), "\"'   =SUM(A1:A2),x\"");
  assert.equal(escapeCsvCell("\r=1+1"), "\"'\r=1+1\"");
  assert.equal(escapeCsvCell('song,"live"\nedit'), '"song,""live""\nedit"');

  const libCsv = formatLibraryCsv([
    {
      track: "=evil-track.wav",
      source: "Local upload",
      durationS: 8,
      status: "auto-tagged",
      primaryGenre: "jazz",
      primaryPct: 85.2,
      secondaryGenre: "blues",
      secondaryPct: 9.1,
      marginPp: 76.1,
      entropyBits: 0.72,
      rmsDb: -12.4,
      centroidHz: 1120,
      zcrHz: 840,
      device: "WASM",
      ms: 210,
    },
  ]);
  assert.match(libCsv, /^track,source,duration_s,status,primary_genre,/);
  assert.ok(libCsv.includes("'=evil-track.wav,Local upload,8,auto-tagged,jazz,85.2"));
  assert.ok(libCsv.includes("'-12.4"), "negative dBFS cells are formula-neutralized");

  const m3u = formatLibraryM3u8([
    { track: "My\nInjected\rTrack", fileRef: "track1.wav", durationS: 8.2, primaryGenre: "jazz", primaryPct: 85.2 },
    { track: "Beat", fileRef: "beat.wav", durationS: 8.0, primaryGenre: "hiphop", primaryPct: 76.4 },
  ]);
  assert.match(m3u, /^#EXTM3U\n/);
  assert.ok(m3u.includes("#EXTGRP:hiphop"));
  assert.ok(m3u.includes("#EXTGRP:jazz"));
  assert.ok(m3u.includes("#EXTINF:8,My Injected Track [jazz 85.2%]"));
  assert.ok(!m3u.includes("My\nInjected"), "newlines in track names must not inject M3U directives");

  const mmCsv = formatMultiModelCsv([
    {
      track: "@Track",
      durationS: 4,
      codecMode: "all",
      bitrateKbps: 0.99,
      compressionX: 387.9,
      snrDb: 11.2,
      envelopeCorr: 0.94,
      origGenre: "jazz",
      origPct: 85.0,
      codecGenre: "jazz",
      codecPct: 81.2,
      top1Preserved: true,
      origWinnerAfterPct: 81.2,
      deltaPp: -3.8,
      tvDistance: 0.05,
      cosineSim: 0.996,
      codecMs: 1400,
      genreMs: 320,
    },
  ]);
  assert.ok(mmCsv.includes("'@Track,4,all,0.99,387.9,11.2,0.94,jazz,85,jazz,81.2,true,81.2,'-3.8,0.05,0.996,1400,320"));
  assert.equal(JSON.parse(formatJsonReport({ ok: 1 })).ok, 1);
});

test("GenreEngine and SnacStageClient enforce coalesced load, strict FIFO serialization, error/messageerror + load-error teardown, unmatched id isolation, and clean dispose", async () => {
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg, transfer) {
      this.posted.push({ msg, transfer });
    }
    terminate() {
      this.terminated++;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) GenreEngine lifecycle ---
  const gWorkers = [];
  const eng = new GenreEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      gWorkers.push(w);
      return w;
    },
  });

  // Coalesced concurrent load()
  const l1 = eng.load();
  const l2 = eng.load();
  assert.equal(gWorkers.length, 1);
  assert.equal(gWorkers[0].posted.filter((p) => p.msg.type === "load").length, 1);

  // Fatal "error" terminates & nulls worker
  gWorkers[0].emit("error", { message: "WASM OOM" });
  await assert.rejects(l1, /WASM OOM/);
  await assert.rejects(l2, /WASM OOM/);
  assert.equal(gWorkers[0].terminated, 1);
  assert.equal(eng.worker, null);
  assert.equal(eng.ready, false);

  // Load-phase { type: "error" } ALSO terminates & nulls worker so Retry spawns fresh worker
  const l3 = eng.load();
  assert.equal(gWorkers.length, 2);
  // Stale ready from terminated worker 0 ignored
  gWorkers[0].emit("message", { data: { type: "ready", device: "stale" } });
  assert.equal(eng.ready, false);

  gWorkers[1].emit("message", { data: { type: "error", message: "HTTP 503 fetching DistilHuBERT" } });
  await assert.rejects(l3, /HTTP 503/);
  assert.equal(gWorkers[1].terminated, 1);
  assert.equal(eng.worker, null);

  // Retry succeeds on fresh worker #3
  const l4 = eng.load();
  assert.equal(gWorkers.length, 3);
  gWorkers[2].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(await l4, "wasm");
  assert.equal(eng.ready, true);

  // Strictly FIFO classify queue + unmatched msg.id isolation
  const clipA = new Float32Array([0.1, -0.1, 0.2]);
  const clipB = new Float32Array([0.3, -0.3, 0.4]);
  const clipC = new Float32Array([0.5, -0.5, 0.6]);
  const r1 = eng.classify(clipA);
  const r2 = eng.classify(clipB);
  const r3 = eng.classify(clipC);
  const runs1 = gWorkers[2].posted.filter((p) => p.msg.type === "run");
  assert.equal(runs1.length, 1, "GenreEngine must send strictly 1 run in flight at a time");
  assert.equal(runs1[0].transfer.length, 1, "PCM ArrayBuffer transferred");

  // Unmatched result/error id must NOT resolve r1 or advance queue
  gWorkers[2].emit("message", { data: { type: "result", id: 99999, labels: [], ms: 1, device: "wasm" } });
  gWorkers[2].emit("message", { data: { type: "error", id: 88888, message: "stale" } });
  assert.equal(gWorkers[2].posted.filter((p) => p.msg.type === "run").length, 1);

  gWorkers[2].emit("message", {
    data: { type: "result", id: runs1[0].msg.id, labels: [{ label: "jazz", score: 0.9 }], ms: 12, device: "wasm", durationS: 1 },
  });
  assert.equal((await r1).labels[0].label, "jazz");

  const runs2 = gWorkers[2].posted.filter((p) => p.msg.type === "run");
  assert.equal(runs2.length, 2);

  // Fatal "messageerror" rejects in-flight r2 + queued r3, terminates & nulls worker
  gWorkers[2].emit("messageerror", {});
  await assert.rejects(r2, /deserialization/i);
  await assert.rejects(r3, /deserialization/i);
  assert.equal(gWorkers[2].terminated, 1);
  assert.equal(eng.worker, null);

  // Reload + dispose mid-flight rejects in-flight + queued immediately
  const l5 = eng.load();
  gWorkers[3].emit("message", { data: { type: "ready", device: "wasm" } });
  await l5;
  const r4 = eng.classify(clipA);
  const r5 = eng.classify(clipB);
  eng.dispose("Released mid-batch");
  await assert.rejects(r4, /Released mid-batch/);
  await assert.rejects(r5, /Released mid-batch/);
  assert.equal(gWorkers[3].terminated, 1);
  assert.equal(eng.worker, null);
  assert.ok(gWorkers[3].posted.some((p) => p.msg.type === "dispose"));

  // --- 2) SnacStageClient lifecycle (reusing snac-24khz-audio-codec/worker.js) ---
  const sWorkers = [];
  const snac = new SnacStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      sWorkers.push(w);
      return w;
    },
  });

  const s1 = snac.load();
  const s2 = snac.load();
  assert.equal(sWorkers.length, 1);
  assert.match(sWorkers[0].url, /snac-24khz-audio-codec\/worker\.js$/);
  assert.equal(sWorkers[0].posted.filter((p) => p.msg.type === "load").length, 1);

  sWorkers[0].emit("message", { data: { type: "error", message: "SNAC fetch failed" } });
  await assert.rejects(s1, /SNAC fetch failed/);
  await assert.rejects(s2, /SNAC fetch failed/);
  assert.equal(sWorkers[0].terminated, 1);
  assert.equal(snac.worker, null);

  const s3 = snac.load();
  sWorkers[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "fp32", fallbackReason: "No WebGPU", meta: {} },
  });
  const sInfo = await s3;
  assert.equal(sInfo.device, "wasm");
  assert.equal(sInfo.dtype, "fp32");

  const rt1 = snac.roundtrip(new Float32Array([0.1, 0.2]));
  const enc2 = snac.encode(new Float32Array([0.3, 0.4]));
  const ops1 = sWorkers[1].posted.filter((p) => p.msg.type !== "load");
  assert.equal(ops1.length, 1, "SnacStageClient posts strictly 1 op in flight FIFO");
  assert.equal(ops1[0].msg.type, "roundtrip");

  sWorkers[1].emit("message", {
    data: { type: "result", op: "roundtrip", id: ops1[0].msg.id, pcm: new Float32Array([0.1, 0.2]) },
  });
  assert.equal((await rt1).op, "roundtrip");

  const ops2 = sWorkers[1].posted.filter((p) => p.msg.type !== "load");
  assert.equal(ops2.length, 2);
  assert.equal(ops2[1].msg.type, "encode");

  snac.dispose("Stage 2 released mid-run");
  await assert.rejects(enc2, /Stage 2 released mid-run/);
  assert.equal(sWorkers[1].terminated, 1);
  assert.equal(snac.worker, null);
  assert.ok(sWorkers[1].posted.some((p) => p.msg.type === "dispose"));

  // --- 3) MicRecorder _startGen guard stops late getUserMedia stream if abort() runs while pending ---
  const origNav = globalThis.navigator;
  let resolveGUM;
  let trackStopped = 0;
  const fakeStream = { getTracks: () => [{ stop: () => { trackStopped++; } }] };
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      mediaDevices: {
        getUserMedia: () => new Promise((res) => { resolveGUM = res; }),
      },
    },
  });
  try {
    const rec = new MicRecorder();
    const startP = rec.start();
    rec.abort();
    resolveGUM(fakeStream);
    await startP;
    assert.equal(trackStopped, 1, "late stream track must be stopped when abort() ran mid-start()");
    assert.equal(rec.stream, null);
    assert.equal(rec.rec, null);
  } finally {
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: origNav });
  }
});

test("all 5 routes satisfy design tokens, zero hex, zero innerHTML, Show-the-code bounds, pin hygiene, audio provenance, and lifecycle invariants", () => {
  const routes = [
    { rel: "models/music-genre-classification/index.html", rung: null },
    { rel: "models/music-genre-classification/basics/index.html", rung: "basics" },
    { rel: "models/music-genre-classification/practical/index.html", rung: "practical" },
    { rel: "models/music-genre-classification/wild/index.html", rung: "wild" },
    { rel: "models/music-genre-classification/multi-model/index.html", rung: "multi-model" },
  ];

  // Zero raw hex & zero innerHTML in genre.js and genre-core.mjs
  assert.doesNotMatch(GENRE_CSS, /#[0-9a-fA-F]{3,8}\b/, "GENRE_CSS must contain zero raw hex");
  const genreJs = fs.readFileSync(path.join(ROOT, "models/music-genre-classification/genre.js"), "utf8");
  assert.doesNotMatch(genreJs, /\.innerHTML\s*=/, "genre.js must never assign innerHTML");
  assert.doesNotMatch(genreJs, /#[0-9a-fA-F]{3,8}\b/, "genre.js must contain zero raw hex");
  assert.doesNotMatch(genreJs, /ted\.wav/i, "genre.js must never reference ted.wav");

  const genreCore = fs.readFileSync(path.join(ROOT, "models/music-genre-classification/genre-core.mjs"), "utf8");
  assert.doesNotMatch(genreCore, /#[0-9a-fA-F]{3,8}\b/, "genre-core.mjs must contain zero raw hex");
  assert.doesNotMatch(genreCore, /ted\.wav/i, "genre-core.mjs must never reference ted.wav");

  // Worker invariants
  const workerJs = fs.readFileSync(path.join(ROOT, "models/music-genre-classification/worker.js"), "utf8");
  assert.ok(
    workerJs.includes('"onnx-community/Musical-genres-Classification-Hubert-V1-ONNX"'),
    "worker preserves literal repo ID",
  );
  assert.match(workerJs, /\/web-ai-showcase\/lib\/webai\.js/, "worker uses shared lib/webai.js");
  assert.match(workerJs, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerJs, /enqueueOp\(/);
  assert.match(workerJs, /let loadEpoch = 0;/);
  assert.match(workerJs, /let disposeEpoch = 0;/);
  assert.match(workerJs, /reqDisposeEpoch !== disposeEpoch/);
  assert.match(workerJs, /dispose\?\.\(\)/);
  assert.match(workerJs, /cancelledByEpoch/);
  // Regression guard: disposeLoaded() must NOT double-increment disposeEpoch/loadEpoch
  const disposeFnMatch = workerJs.match(/async function disposeLoaded\(\)\s*\{([\s\S]*?)\n\}/);
  assert.ok(disposeFnMatch, "worker defines disposeLoaded()");
  assert.doesNotMatch(disposeFnMatch[1], /disposeEpoch\s*\+=/, "disposeLoaded must not duplicate disposeEpoch increment");
  assert.doesNotMatch(disposeFnMatch[1], /loadEpoch\s*\+=/, "disposeLoaded must not duplicate loadEpoch increment");

  for (const { rel, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} links styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.match(html, /<main[\s>][\s\S]*<\/main>/, `${rel} includes <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes 5-route .ladder-nav`);
    assert.match(html, /role="status"/, `${rel} exposes polite status live region`);
    assert.match(html, /pagehide/, `${rel} cleans up on pagehide`);
    assert.match(html, /onDispose:/, `${rel} hooks createModelLoader onDispose`);
    assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} must never assign innerHTML`);
    assert.doesNotMatch(html, /ted\.wav/i, `${rel} must never reference ted.wav`);

    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (zero raw hex)`,
      );
    }

    if (rung) {
      assert.match(
        html,
        new RegExp(`<link rel="canonical" href="https://webai\\.show/models/music-genre-classification/${rung}/" />`),
        `${rel} declares canonical URL`,
      );
      assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
      assert.match(html, /min-block-size:\s*44px/, `${rel} enforces >=44px interactive targets`);
      assert.ok(html.includes('href="../"'), `${rel} .ladder-nav links overview`);
    } else {
      for (const id of [
        "glance-h",
        "run-h",
        "model-loader",
        "runStatus",
        "drop",
        "pickBtn",
        "recBtn",
        "file",
        "samples",
        "wave",
        "clipInfo",
        "verdict",
        "bars",
        "readout",
        "rBackend",
        "rMs",
        "rDur",
      ]) {
        assert.match(html, new RegExp(`id="${id}"`), `overview preserves id="${id}"`);
      }
      for (const href of ["./basics/", "./practical/", "./wild/", "./multi-model/"]) {
        assert.ok(html.includes(`href="${href}"`), `overview links ${href}`);
      }
    }
  }

  // Exact complete-function data-lines verification in basics/index.html
  const basicsHtml = fs.readFileSync(
    path.join(ROOT, "models/music-genre-classification/basics/index.html"),
    "utf8",
  );
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const showCodeMatches = [
    ...basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(showCodeMatches.length >= 3, "basics/ includes >= 3 Show the code panels");
  for (const [, src, sStr, eStr] of showCodeMatches) {
    const start = Number(sStr);
    const end = Number(eStr);
    const resolved = path.resolve(ROOT, "models/music-genre-classification/basics", src);
    const lines = fs.readFileSync(resolved, "utf8").split("\n");
    assert.ok(start >= 1 && end >= start && end <= lines.length, `${src} ${start}-${end} within bounds`);
    assert.match(
      lines[start - 1],
      /^(export\s+)?(async\s+)?function\s+\w+/,
      `${src}:${start} starts at function header: ${lines[start - 1]}`,
    );
    assert.equal(lines[end - 1], "}", `${src}:${end} ends at exact closing brace: ${lines[end - 1]}`);
  }

  // Multi-model invariants: decoupled seqs, Promise.allSettled, snapshot-aligned exports, muted tier display, SNAC worker reuse
  const multiHtml = fs.readFileSync(
    path.join(ROOT, "models/music-genre-classification/multi-model/index.html"),
    "utf8",
  );
  assert.match(multiHtml, /let genreSeq = 0;/);
  assert.match(multiHtml, /let snacSeq = 0;/);
  assert.match(multiHtml, /let genreBusy = false;/);
  assert.match(multiHtml, /let snacBusy = false;/);
  assert.match(multiHtml, /let lastExportSnap = null;/);
  assert.match(multiHtml, /function currentExportSnapshot\(\)/);
  assert.match(multiHtml, /0 \(muted\)/);
  assert.match(multiHtml, /Promise\.allSettled\(/);
  assert.match(multiHtml, /codecMode:\s*snap\.codecMode/);
  assert.match(multiHtml, /clipSec:\s*snap\.clipSec/);
  assert.match(multiHtml, /onnx-community\/snac_24khz-ONNX/);
  assert.match(multiHtml, /snac-24khz-audio-codec\/worker\.js/);
  assert.match(multiHtml, /revokePendingDownloads\(\)/);

  // Wild rung regression guards: step="10" on #hpfRange (exact 450 Hz) + busy reset on supersede & decode catch
  const wildHtml = fs.readFileSync(
    path.join(ROOT, "models/music-genre-classification/wild/index.html"),
    "utf8",
  );
  assert.match(wildHtml, /id="hpfRange"[^>]*step="10"/, "hpfRange must use step=10 so 450 Hz does not snap");
  assert.match(
    wildHtml,
    /async function selectBaseTrack\(item\)\s*\{\s*const mySeq = \+\+runSeq;\s*busy = false;\s*syncButtons\(\);/,
    "selectBaseTrack must clear busy when superseding a run",
  );
  assert.match(
    wildHtml,
    /async function loadUploadedFile\(file\)\s*\{\s*const mySeq = \+\+runSeq;\s*busy = false;\s*syncButtons\(\);/,
    "loadUploadedFile must clear busy when superseding a run",
  );

  // Overview + Basics regression guard: clear stuck "Listening…" verdict on Release from memory
  const overviewHtml = fs.readFileSync(
    path.join(ROOT, "models/music-genre-classification/index.html"),
    "utf8",
  );
  assert.match(overviewHtml, /if \(\$\("verdict"\)\.textContent === "Listening…"\) \$\("verdict"\)\.textContent = "";/);
  assert.match(basicsHtml, /if \(\$\("verdict"\)\.textContent === "Listening…"\) \$\("verdict"\)\.textContent = "";/);

  // Practical regression guard: Play/Stop aria-label stays synced on toggle
  const practicalHtml = fs.readFileSync(
    path.join(ROOT, "models/music-genre-classification/practical/index.html"),
    "utf8",
  );
  assert.match(practicalHtml, /playBtn\.setAttribute\("aria-label", `Stop \$\{r\.track\}`\)/);
  assert.match(practicalHtml, /btn\.setAttribute\("aria-label", `Play \$\{btn\.dataset\.trackName \|\| "track"\}`\)/);

  // Pin hygiene across ALL text files under models/music-genre-classification/ (including _questions.json)
  // AND audio/media provenance check: ONLY the 2 pre-existing tracked WAV files, ZERO new media files!
  const pinRe = /@huggingface\/transformers@([^/\s"'<>`]*)/g;
  const mediaFiles = [];
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        walk(full);
        continue;
      }
      if (/\.(wav|mp3|ogg|webm|flac|m4a|aac|opus|mp4|mkv|mov|png|jpe?g|webp|avif|gif)$/i.test(ent.name)) {
        mediaFiles.push(path.relative(path.join(ROOT, "models/music-genre-classification"), full));
        continue;
      }
      if (/\.(html|js|mjs|json|css)$/i.test(ent.name)) {
        const txt = fs.readFileSync(full, "utf8");
        assert.doesNotMatch(txt, /ted\.wav/i, `${full} must never reference ted.wav`);
        for (const m of txt.matchAll(pinRe)) {
          assert.match(
            m[1],
            /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/,
            `${full} contains non-semver @huggingface/transformers@${m[1]}`,
          );
        }
      }
    }
  };
  walk(path.join(ROOT, "models/music-genre-classification"));
  assert.deepEqual(
    mediaFiles.sort(),
    ["sample-hiphop.wav", "sample-jazz.wav"],
    "only the 2 existing tracked WAV samples may exist under models/music-genre-classification/",
  );
});
