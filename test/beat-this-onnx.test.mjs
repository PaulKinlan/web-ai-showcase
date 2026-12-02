import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import { transformersAdapter } from "../lib/download-adapters.mjs";
import { createDownloadTracker } from "../lib/download-tracker.mjs";
import {
  aggregateLogitChunks,
  applyRhythmPerturbation,
  BEAT_THIS_ONNX_BYTES,
  BORDER_SIZE,
  CHUNK_SIZE,
  classifyOctaveError,
  computeLogMelSpectrogram,
  computeQuantizationMetrics,
  computeWaveformEnvelope,
  downmixMeanChannels,
  encodeBeatGridMidi,
  encodeMelodicMidi,
  encodeWav16BitMono,
  escapeCsvCell,
  fftRadix2,
  formatCsvRows,
  FPS,
  GROOVE_PRESETS,
  MEL_FILTERBANK_BYTES,
  MODEL_SIZE_BYTES,
  N_BINS,
  N_MELS,
  parseWavToMono22k,
  PERTURBATION_SPECS,
  pickBasicPitchNotes,
  postprocessBeatLogits,
  quantizeNotesToBeatGrid,
  reflectPad,
  runPeakPickingAblation,
  SAMPLE_RATE,
  scoreBeatFMeasure,
  splitSpectrogramChunks,
  summarizeRawLogits,
  synthesizeGroovePreset,
} from "../models/beat-this-onnx/beat-this-core.mjs";
import {
  BasicPitchStage2Client,
  BeatThisEngine,
  createMicRecorder,
  decodeAudioBufferToMono22k,
  formatDisposeStatus,
  isDisposedError,
} from "../models/beat-this-onnx/beat-this.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "beat-this-onnx");

// ── 1. Procedural Grooves & Arithmetic-Mean Downmix ──────────────────────────

test("all 5 procedural grooves synthesize deterministically with exact ground-truth beats and arithmetic-mean downmix", () => {
  for (const preset of GROOVE_PRESETS) {
    const a = synthesizeGroovePreset(preset.id);
    const b = synthesizeGroovePreset(preset.id);
    assert.equal(a.sampleRate, SAMPLE_RATE);
    assert.equal(a.pcm.length, b.pcm.length);
    assert.ok(a.pcm.length > SAMPLE_RATE * 5);
    assert.equal(a.pcm[1234], b.pcm[1234], `${preset.id} must be deterministic`);
    assert.equal(a.groundTruthBeats.length, preset.bars * preset.meter);
    assert.equal(a.groundTruthDownbeats.length, preset.bars);
    let peak = 0;
    for (let i = 0; i < a.pcm.length; i++) {
      assert.ok(Number.isFinite(a.pcm[i]), `${preset.id} sample ${i} finite`);
      const v = Math.abs(a.pcm[i]);
      if (v > peak) peak = v;
    }
    assert.ok(peak > 0.25 && peak <= 0.95);
  }

  // Arithmetic-mean downmix (L + R) / 2 (never sqrt(2) energy rematrix)
  const mono = downmixMeanChannels([new Float32Array([1, 0, -0.5]), new Float32Array([0, 1, -0.5])]);
  assert.ok(Math.abs(mono[0] - 0.5) < 1e-6);
  assert.ok(Math.abs(mono[1] - 0.5) < 1e-6);
  assert.ok(Math.abs(mono[2] - -0.5) < 1e-6);
});

// ── 2. STFT, Log-Mel Spectrogram, 1500-Frame Chunking & Raw Logit Summary ────

test("Beat This! reflect-pad STFT, log1p(1000*mel) spectrogram, and keep_first chunking match contract", () => {
  const pad = reflectPad(new Float32Array([1, 2, 3, 4]), 2);
  assert.deepEqual([...pad], [3, 2, 1, 2, 3, 4, 3, 2]);

  const re = new Float32Array(8);
  const im = new Float32Array(8);
  re[0] = 1;
  fftRadix2(re, im);
  for (let i = 0; i < 8; i++) assert.ok(Math.abs(re[i] - 1) < 1e-5);

  const fb = new Float32Array(N_BINS * N_MELS).fill(1 / N_BINS);
  const pcm = synthesizeGroovePreset("house-120").pcm.subarray(0, SAMPLE_RATE * 2);
  const { spect, nFrames, nMels } = computeLogMelSpectrogram(pcm, fb);
  assert.equal(nMels, 128);
  assert.ok(nFrames >= 98 && nFrames <= 102);
  assert.equal(spect.length, nFrames * 128);
  for (let i = 0; i < spect.length; i++) assert.ok(Number.isFinite(spect[i]) && spect[i] >= 0);

  // Multi-window chunking + keep_first overlap
  const longFrames = 2200;
  const longSpect = new Float32Array(longFrames * N_MELS);
  const { chunks, starts } = splitSpectrogramChunks(longSpect, longFrames, CHUNK_SIZE, BORDER_SIZE);
  assert.equal(starts.length, 2);
  assert.equal(chunks[0].length, CHUNK_SIZE * N_MELS);

  const out0 = { beat: new Float32Array(CHUNK_SIZE).fill(1), downbeat: new Float32Array(CHUNK_SIZE).fill(2) };
  const out1 = { beat: new Float32Array(CHUNK_SIZE).fill(9), downbeat: new Float32Array(CHUNK_SIZE).fill(8) };
  const agg = aggregateLogitChunks([out0, out1], starts, longFrames, CHUNK_SIZE, BORDER_SIZE);
  // Overlap region must retain chunk 0 values (keep_first)
  assert.equal(agg.beat[1000], 1);
  assert.equal(agg.downbeat[1000], 2);
  // Tail region comes from chunk 1
  assert.equal(agg.beat[2000], 9);
  assert.equal(agg.downbeat[2000], 8);

  const stats = summarizeRawLogits(agg.beat, agg.downbeat, longFrames, 2);
  assert.deepEqual(stats.tensorShape, [2, 1500]);
  assert.equal(stats.nanCount, 0);
  assert.ok(stats.topFrames.length === 10);
});

// ── 3. Peak Picking, Meter Estimation (3/4, 4/4, 5/4) & Refractory Ablation ──

test("postprocessBeatLogits accurately recovers 3/4, 4/4, and 5/4 meters and runs refractory ablation", () => {
  const makeSyntheticLogits = (bpm, meter, bars) => {
    const beatSec = 60 / bpm;
    const durSec = bars * meter * beatSec + 0.5;
    const nFrames = Math.ceil(durSec * FPS);
    const beat = new Float32Array(nFrames).fill(-6);
    const downbeat = new Float32Array(nFrames).fill(-7);
    for (let bar = 0; bar < bars; bar++) {
      for (let b = 0; b < meter; b++) {
        const f = Math.round(((bar * meter + b) * beatSec + 0.1) * FPS);
        if (f > 1 && f < nFrames - 2) {
          beat[f - 1] = 2.0;
          beat[f] = 5.5;
          beat[f + 1] = 2.0;
          if (b === 0) {
            downbeat[f - 1] = 1.5;
            downbeat[f] = 4.8;
            downbeat[f + 1] = 1.5;
          }
        }
      }
    }
    return { beat, downbeat, nFrames, durSec };
  };

  for (const [bpm, meter, bars] of [
    [110, 3, 6],
    [120, 4, 4],
    [116, 5, 4],
  ]) {
    const syn = makeSyntheticLogits(bpm, meter, bars);
    const res = postprocessBeatLogits(syn.beat, syn.downbeat, syn.nFrames, { durationSec: syn.durSec });
    assert.ok(Math.abs(res.bpm - bpm) < 1.5, `Expected ~${bpm} BPM, got ${res.bpm}`);
    assert.equal(res.beatsPerBar, meter);
    assert.equal(res.meterLabel, `${meter}/4`);
    assert.equal(res.downbeats.length, bars);
  }

  const syn4 = makeSyntheticLogits(120, 4, 4);
  // Inject a weak side-lobe peak at logit -0.5 to verify permissive vs default ablation difference
  syn4.beat[10] = -0.5;
  const ablation = runPeakPickingAblation(syn4.beat, syn4.downbeat, syn4.nFrames, syn4.durSec, {
    peakThreshold: 1.0,
    peakRadius: 4,
    deduplicateWidth: 1,
  });
  assert.equal(ablation.length, 4);
  const defRow = ablation.find((r) => r.id === "default");
  const permRow = ablation.find((r) => r.id === "permissive");
  assert.ok(permRow.result.beats.length > defRow.result.beats.length);
});

// ── 4. Wild 5-Perturbation DSP, MIR +/-70 ms F-Measure & Octave Classifier ───

test("all 5 rhythm perturbations, MIR +/-70 ms F-measure scorer, and octave classifier work deterministically", () => {
  const base = synthesizeGroovePreset("house-120");
  assert.equal(PERTURBATION_SPECS.length, 5);

  const pFast = applyRhythmPerturbation(base, "double-time-1-4x");
  assert.equal(pFast.expectedBpm, 168);
  assert.ok(pFast.durationSec < base.durationSec);

  const pSlow = applyRhythmPerturbation(base, "half-time-0-65x");
  assert.equal(pSlow.expectedBpm, 78);
  assert.ok(pSlow.durationSec > base.durationSec);

  const pSwing = applyRhythmPerturbation(base, "micro-swing-30ms");
  assert.equal(pSwing.expectedBeats.length, base.groundTruthBeats.length);
  assert.ok(Math.abs(pSwing.expectedBeats[1] - base.groundTruthBeats[1]) >= 0.02);

  const pKick = applyRhythmPerturbation(base, "kick-cut-12db");
  const pCrowd = applyRhythmPerturbation(base, "crowd-ambience-6db");
  for (const p of [pFast, pSlow, pSwing, pKick, pCrowd]) {
    assert.ok(p.pcm.length > 1000);
    for (let i = 0; i < p.pcm.length; i += 257) assert.ok(Number.isFinite(p.pcm[i]));
  }

  // MIR +/-70 ms F-measure scoring
  const ref = [0.0, 0.5, 1.0, 1.5, 2.0];
  const exact = scoreBeatFMeasure([0.01, 0.52, 0.99, 1.51, 2.02], ref, 0.07);
  assert.equal(exact.fMeasure, 1);
  assert.equal(exact.tp, 5);
  assert.ok(exact.meanAbsErrMs < 20);

  const partial = scoreBeatFMeasure([0.0, 0.5, 1.25], ref, 0.07);
  assert.equal(partial.tp, 2);
  assert.equal(partial.fp, 1);
  assert.equal(partial.fn, 3);
  assert.equal(partial.fMeasure, 0.5);

  // Octave error categories
  assert.equal(classifyOctaveError(120.4, 120).category, "exact-1x");
  assert.equal(classifyOctaveError(240.0, 120).category, "double-time-2x");
  assert.equal(classifyOctaveError(60.0, 120).category, "half-time-0.5x");
  assert.equal(classifyOctaveError(180.0, 120).category, "hemiola-3:2");
  assert.equal(classifyOctaveError(0, 120).category, "no-lock");
});

// ── 5. Basic Pitch Note Picking, Beat-Grid Quantization, WAV, MIDI & OWASP CSV ─

test("Basic Pitch note picking, beat-grid quantization, WAV round-trip, MIDI encoding, and OWASP CSV guard work", async () => {
  const frames = 20;
  const keys = 88;
  const note = new Float32Array(frames * keys);
  const onset = new Float32Array(frames * keys);
  const c4Idx = 60 - 21;
  onset[2 * keys + c4Idx] = 0.85;
  for (let f = 2; f < 10; f++) note[f * keys + c4Idx] = 0.78;
  const picked = pickBasicPitchNotes({ note, onset, frames, keys, midiLow: 21, frameSec: 0.0116 });
  assert.equal(picked.length, 1);
  assert.equal(picked[0].name, "C4");

  const quantized = quantizeNotesToBeatGrid(picked, [0.0, 0.5, 1.0, 1.5], [0.0, 2.0], 4);
  assert.equal(quantized.length, 1);
  assert.equal(quantized[0].quantizedStartSec, 0);
  assert.equal(quantized[0].onDownbeat, true);
  const qm = computeQuantizationMetrics(quantized);
  assert.equal(qm.downbeatAlignedCount, 1);

  // WAV round-trip + invalid .exe rejection
  const orig = synthesizeGroovePreset("house-120").pcm.subarray(0, 2205);
  const wavBytes = encodeWav16BitMono(orig, SAMPLE_RATE);
  const parsed = parseWavToMono22k(wavBytes);
  assert.equal(parsed.pcm.length, orig.length);
  assert.ok(Math.abs(parsed.pcm[100] - orig[100]) < 1e-3);

  const fakeExe = new Uint8Array([0x4d, 0x5a, 0x90, 0x00, ...new Array(64).fill(0)]);
  await assert.rejects(() => decodeAudioBufferToMono22k(fakeExe, "malware.exe"), /executable|MZ header/i);

  // Standard MIDI File Type 0 headers for both Beat Grid and Melodic MIDI
  const gridMid = encodeBeatGridMidi({ bpm: 120, beatsPerBar: 4, beats: [0, 0.5, 1.0, 1.5], downbeats: [0] });
  assert.equal(String.fromCharCode(...gridMid.slice(0, 4)), "MThd");
  assert.equal(String.fromCharCode(...gridMid.slice(14, 18)), "MTrk");

  const melMid = encodeMelodicMidi({ notes: quantized, bpm: 120, beatsPerBar: 4, useQuantized: true });
  assert.equal(String.fromCharCode(...melMid.slice(0, 4)), "MThd");
  assert.ok(melMid.byteLength > 40);

  // Waveform envelope
  const env = computeWaveformEnvelope(orig, 32);
  assert.equal(env.buckets, 32);

  // OWASP CSV formula injection guard
  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("  +SUM(A1:A2)"), "'  +SUM(A1:A2)");
  assert.equal(escapeCsvCell("-12.4"), "'-12.4");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');
  const csv = formatCsvRows([{ a: "=1+1", b: "safe" }], ["a", "b"]);
  assert.match(csv, /^a,b\r\n'=1\+1,safe\r\n$/);
});

// ── 6. Worker Clients, Mic Recorder Cleanup & Dispose Status ─────────────────

test("BeatThisEngine, BasicPitchStage2Client, and createMicRecorder enforce FIFO, identity guards, and clean dispose", async () => {
  const makeMockWorker = () => {
    const listeners = { message: [], error: [], messageerror: [] };
    return {
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        listeners[type]?.push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      emit(type, payload) {
        for (const fn of listeners[type] || []) fn(payload);
      },
      terminate() {
        this.terminated = true;
      },
    };
  };

  let mock1 = null;
  const engine = new BeatThisEngine({
    workerFactory: () => {
      mock1 = makeMockWorker();
      return mock1;
    },
  });

  const pLoad1 = engine.load();
  const pLoad2 = engine.load();
  assert.equal(mock1.posted.length, 1, "coalesced load posts once");
  mock1.emit("message", { data: { type: "ready", device: "webgpu", dtype: "fp32", sizeMB: 190.9 } });
  const info = await Promise.all([pLoad1, pLoad2]);
  assert.equal(info[0].device, "webgpu");

  const pA = engine.analyze(new Float32Array(256));
  const pB = engine.analyze(new Float32Array(256));
  assert.equal(mock1.posted.length, 2, "strict FIFO sends only first analyze");
  engine.dispose("User clicked Release");
  assert.equal(mock1.terminated, true);
  await assert.rejects(pA, (e) => isDisposedError(e));
  await assert.rejects(pB, (e) => isDisposedError(e));

  // Basic Pitch Stage 2 client
  let mock2 = null;
  const bp = new BasicPitchStage2Client({
    workerFactory: () => {
      mock2 = makeMockWorker();
      return mock2;
    },
  });
  const bpLoad = bp.load();
  mock2.emit("message", { data: { type: "ready", device: "wasm" } });
  await bpLoad;
  const bpRun = bp.transcribe(new Float32Array(128));
  const reqId = mock2.posted[1].id;
  mock2.emit("message", {
    data: {
      type: "roll",
      id: reqId,
      note: new Float32Array(88),
      onset: new Float32Array(88),
      frames: 1,
      keys: 88,
      midiLow: 21,
      frameSec: 0.0116,
      ms: 42,
    },
  });
  const roll = await bpRun;
  assert.equal(roll.nanCount, 0);
  bp.dispose("Stage 2 released");
  assert.equal(mock2.terminated, true);

  // Mic recorder track cleanup
  let tracksStopped = 0;
  const fakeStream = { getTracks: () => [{ stop: () => { tracksStopped += 1; } }] };
  class FakeMR {
    constructor() {
      this.state = "inactive";
      this.handlers = {};
    }
    addEventListener(k, fn) {
      this.handlers[k] = fn;
    }
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      this.handlers.stop?.();
    }
  }
  const rec = createMicRecorder({
    maxDurationSec: 2,
    mediaDevices: { getUserMedia: async () => fakeStream },
    MediaRecorderCtor: FakeMR,
    decodeBlob: async () => ({ pcm: new Float32Array(100), durationSec: 0.01 }),
  });
  await rec.start({});
  rec.abort();
  assert.equal(tracksStopped, 1);

  assert.equal(formatDisposeStatus("Beat This! ONNX", "Model load failed"), null);
  assert.match(formatDisposeStatus("Beat This! ONNX", "Cache cleared"), /cached files cleared/i);
  assert.match(formatDisposeStatus("Stage 1", "", "Stage 2 stays Ready."), /Stage 2 stays Ready/);
});

// ── 7. Per-File Download Tracker Progress (Never Doubled) ────────────────────

test("per-file Beat This! progress events aggregate to exact 190,911,682 B (never doubled) and advance 0/2 -> 1/2 -> 2/2", () => {
  // Cold download path: initiate both -> download + progress per file -> done per file
  const coldTracker = createDownloadTracker();
  const coldFeed = transformersAdapter((evt) => coldTracker.ingest(evt));

  coldFeed({ status: "initiate", file: "mel-filterbank.bin", name: "mel-filterbank.bin", total: MEL_FILTERBANK_BYTES });
  coldFeed({ status: "initiate", file: "beat_this.onnx", name: "beat_this.onnx", total: BEAT_THIS_ONNX_BYTES });
  let snap = coldTracker.snapshot();
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.files.length, 2);
  assert.equal(snap.aggregate.complete, 0);
  assert.equal(snap.phase, "discovering");

  coldFeed({ status: "download", file: "mel-filterbank.bin", name: "mel-filterbank.bin", total: MEL_FILTERBANK_BYTES });
  coldFeed({ status: "download", file: "beat_this.onnx", name: "beat_this.onnx", total: BEAT_THIS_ONNX_BYTES });
  coldFeed({ status: "progress", file: "mel-filterbank.bin", name: "mel-filterbank.bin", loaded: MEL_FILTERBANK_BYTES, total: MEL_FILTERBANK_BYTES });
  coldFeed({ status: "progress", file: "beat_this.onnx", name: "beat_this.onnx", loaded: 50_000_000, total: BEAT_THIS_ONNX_BYTES });
  snap = coldTracker.snapshot();
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.aggregate.loadedBytes, MEL_FILTERBANK_BYTES + 50_000_000);
  assert.equal(snap.phase, "downloading");

  coldFeed({ status: "done", file: "mel-filterbank.bin", name: "mel-filterbank.bin", loaded: MEL_FILTERBANK_BYTES, total: MEL_FILTERBANK_BYTES });
  snap = coldTracker.snapshot();
  assert.equal(snap.aggregate.complete, 1);
  assert.equal(snap.files.find((f) => f.id === "mel-filterbank.bin")?.state, "complete");

  coldFeed({ status: "done", file: "beat_this.onnx", name: "beat_this.onnx", loaded: BEAT_THIS_ONNX_BYTES, total: BEAT_THIS_ONNX_BYTES });
  snap = coldTracker.snapshot();
  assert.equal(snap.aggregate.complete, 2);
  assert.equal(snap.aggregate.loadedBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(snap.phase, "initialising");

  // Warm cache-hit path: initiate both -> done without prior download/progress => state === "cached"
  const warmTracker = createDownloadTracker();
  const warmFeed = transformersAdapter((evt) => warmTracker.ingest(evt));
  warmFeed({ status: "initiate", file: "mel-filterbank.bin", name: "mel-filterbank.bin", total: MEL_FILTERBANK_BYTES });
  warmFeed({ status: "initiate", file: "beat_this.onnx", name: "beat_this.onnx", total: BEAT_THIS_ONNX_BYTES });
  warmFeed({ status: "done", file: "mel-filterbank.bin", name: "mel-filterbank.bin", total: MEL_FILTERBANK_BYTES });
  warmFeed({ status: "done", file: "beat_this.onnx", name: "beat_this.onnx", total: BEAT_THIS_ONNX_BYTES });
  const warmSnap = warmTracker.snapshot();
  assert.equal(warmSnap.aggregate.totalBytes, MODEL_SIZE_BYTES);
  assert.equal(warmSnap.aggregate.complete, 2);
  assert.ok(warmSnap.files.every((f) => f.state === "cached"));
  assert.equal(warmSnap.phase, "initialising");
});

// ── 8. Static Gates, Pin Hygiene, NON_LITERAL_STAGE_PATTERNS, Show-Code & Schemas ──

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

test("all 5 Beat This! ONNX routes, worker, JS/CSS, Show the code, pin hygiene, and schemas satisfy repo gates", () => {
  assert.equal(fs.existsSync(path.join(ROOT, "deno.json")), false, "ZERO Deno config");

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

  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /\bted\.wav\b/i, `${rel} must never reference ted.wav`);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad, never --ok/--err`);
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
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
        assert.equal(re.exec(scan), null, `Non-literal stage pattern in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStrings(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          assert.equal(re.exec(scan), null, `Non-literal stage pattern in ${rel}`);
        }
      }
    }
  }

  // CSS contract
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "beat-this.css"), "utf8");
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.doesNotMatch(cssSrc, /\bdashed\b/i);
  assert.match(cssSrc, /details\.show-code\s+\.sc-meta\s+a/);

  // Worker contract: bit-exact CPU WASM EP on allowlisted 1.21.0 (no broken 1.21.0 WebGPU path) + ORT log suppression
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /onnxruntime-web@1\.21\.0/);
  assert.doesNotMatch(workerSrc, /ort\.webgpu\.min\.mjs/);
  assert.match(workerSrc, /executionProviders:\s*\["wasm"\]/);
  assert.match(workerSrc, /env\.logLevel\s*=\s*"error"/);
  assert.match(workerSrc, /logSeverityLevel:\s*3/);
  assert.match(workerSrc, /musetric\/beat-this-onnx\/resolve\/main\/beat_this\.onnx/);
  assert.match(workerSrc, /musetric\/beat-this-onnx\/resolve\/main\/mel-filterbank\.bin/);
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
    { rel: "models/beat-this-onnx/index.html", canonical: "https://webai.show/models/beat-this-onnx/" },
    { rel: "models/beat-this-onnx/basics/index.html", canonical: "https://webai.show/models/beat-this-onnx/basics/" },
    { rel: "models/beat-this-onnx/practical/index.html", canonical: "https://webai.show/models/beat-this-onnx/practical/" },
    { rel: "models/beat-this-onnx/wild/index.html", canonical: "https://webai.show/models/beat-this-onnx/wild/" },
    { rel: "models/beat-this-onnx/multi-model/index.html", canonical: "https://webai.show/models/beat-this-onnx/multi-model/" },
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
    assert.match(html, /modelId:\s*"musetric\/beat-this-onnx"/);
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

      const snippet = lines.slice(startLine - 1, endLine).join("\n").replace(/^export\s+/gm, "");
      assert.doesNotThrow(
        () => new vm.Script(snippet),
        `${rel}: show-code slice ${m[1]}:${startLine}-${endLine} is not balanced valid JS`,
      );
    }
  }
  assert.equal(totalShowCode, 11);

  // Overview At-a-glance identity
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.ok(overviewHtml.includes("musetric/beat-this-onnx"));
  assert.ok(overviewHtml.includes("audio-classification"));
  assert.ok(overviewHtml.includes("fp32"));
  assert.ok(overviewHtml.includes("MIT"));

  // Multi-model Pack Bar & Stage 2 Basic Pitch contract
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /tuckIndividual:\s*true/);
  assert.match(mmHtml, /modelId:\s*"spotify\/basic-pitch"/);
  assert.match(mmHtml, /basic-pitch-transcription\/worker\.js/);

  // Practical route keeps a single Resume control (#pauseBtn never displays "Resume queue")
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.doesNotMatch(practicalHtml, /Resume queue/);

  // Conformance suite exact schema + hash + identity
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));
  assert.equal(suite.id, "beat-this-onnx");
  assert.equal(suite.identity.hfId, "musetric/beat-this-onnx");
  assert.equal(suite.identity.task, "audio-classification");
  assert.equal(suite.identity.backend, "wasm");

  // Critique schema validation
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "beat-this-onnx");
  assert.ok(critique.guidanceConsulted.length >= 4);

  // Parity evidence regression check in reports/m2-beat-this-onnx.json
  const report = JSON.parse(fs.readFileSync(path.join(ROOT, "reports", "m2-beat-this-onnx.json"), "utf8"));
  assert.equal(report.backend, "wasm");
  assert.equal(report.modelsJsonEntry.backend, "wasm");
  assert.equal(report.epParityMeasurement.ort121WasmVsOrt124Wasm.waltz110.beatMaxAbs, 0);
  assert.ok(report.epParityMeasurement.ort121WasmVsOrt124WebGpu.waltz110.beatMaxAbs < 0.0001);
  assert.ok(report.epParityMeasurement.ort121WebGpuDivergenceVsExact.waltz110.beatMaxAbs > 10);
});
