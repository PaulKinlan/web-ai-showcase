import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ASR_SAMPLE_RATE,
  BLOB_SIZES_MB,
  clampCode,
  CODEBOOK_SIZE,
  computeBitrateStats,
  computeCompressionRatio,
  computeSnrAndResidual,
  computeTierEntropy,
  computeWaveformBins,
  computeWer,
  crossSpliceCodes,
  encodeMonoWav,
  FRAME_HOP,
  MAX_PACKET_COARSE_FRAMES,
  MODEL_ID,
  mutateCodes,
  normalizeCodeTiers,
  parseTokensJson,
  RAW_PCM16_BPS,
  REFERENCE_CLIPS,
  resampleLinear,
  SAMPLE_RATE,
  serializeTokensJson,
  synthTestSignal,
  TIERS,
} from "../models/snac-24khz-audio-codec/snac-core.mjs";
import { MicRecorder, MoonshineStageClient, SnacEngine } from "../models/snac-24khz-audio-codec/snac.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

function makeSampleCodes(coarseLen = 24) {
  const c0 = new Int32Array(coarseLen);
  const c1 = new Int32Array(coarseLen * 2);
  const c2 = new Int32Array(coarseLen * 4);
  for (let i = 0; i < c0.length; i++) c0[i] = (i * 173 + 11) % CODEBOOK_SIZE;
  for (let i = 0; i < c1.length; i++) c1[i] = (i * 257 + 29) % CODEBOOK_SIZE;
  for (let i = 0; i < c2.length; i++) c2[i] = (i * 389 + 53) % CODEBOOK_SIZE;
  return [c0, c1, c2];
}

function createFakeWorkerFactory() {
  const instances = [];
  const factory = (url) => {
    const w = {
      url: String(url),
      listeners: new Map(),
      posted: [],
      terminated: false,
      addEventListener(ev, fn) {
        if (!this.listeners.has(ev)) this.listeners.set(ev, []);
        this.listeners.get(ev).push(fn);
      },
      emit(ev, payload) {
        for (const fn of this.listeners.get(ev) || []) fn(payload);
      },
      postMessage(msg, transfer) {
        this.posted.push({ msg, transfer });
      },
      terminate() {
        this.terminated = true;
      },
    };
    instances.push(w);
    return w;
  };
  return { factory, instances };
}

test("snac-core bitrate accounting, compression ratio, entropy, and tier constants match SNAC 24kHz spec", () => {
  assert.equal(SAMPLE_RATE, 24000);
  assert.equal(ASR_SAMPLE_RATE, 16000);
  assert.equal(FRAME_HOP, 2048);
  assert.equal(CODEBOOK_SIZE, 4096);
  assert.equal(RAW_PCM16_BPS, 384000);
  assert.equal(TIERS.length, 3);
  assert.equal(BLOB_SIZES_MB.wasmFp32.total, 80.26);
  assert.equal(BLOB_SIZES_MB.webgpuFp16.total, 40.23);

  assert.equal(clampCode(-5), 0);
  assert.equal(clampCode(4096), 4095);
  assert.equal(clampCode(1234n), 1234);
  assert.equal(clampCode(Number.NaN), 0);

  // 2.0 s clip padded to 24 * 2048 = 49152 samples -> [24, 48, 96] = 168 tokens = 84 tok/s = 1.01 kbps
  const codes = makeSampleCodes(24);
  const full = computeBitrateStats(codes, 2.0);
  assert.equal(full.totalTokens, 168);
  assert.equal(full.activeTokens, 168);
  assert.equal(full.tokensPerSec, 84);
  assert.equal(full.realizedKbps, 1.01);
  assert.equal(full.asymptoticKbps, 0.98);
  assert.ok(full.compressionRatio > 375 && full.compressionRatio < 390);
  assert.ok(full.savingsPct > 99.5);
  assert.equal(full.tiers[0].tokens, 24);
  assert.equal(full.tiers[1].tokens, 48);
  assert.equal(full.tiers[2].tokens, 96);

  // Tier ablation reduces active bitrate accurately
  const cm = computeBitrateStats(codes, 2.0, [true, true, false]);
  assert.equal(cm.activeTokens, 72);
  assert.equal(cm.realizedKbps, 0.43);

  const coarseOnly = computeBitrateStats(codes, 2.0, [true, false, false]);
  assert.equal(coarseOnly.activeTokens, 24);
  assert.equal(coarseOnly.realizedKbps, 0.14);

  const ent = computeTierEntropy([10, 10, 20, 20]);
  assert.equal(ent.unique, 2);
  assert.equal(ent.entropyBits, 1);

  const comp = computeCompressionRatio(384000, 1008);
  assert.ok(comp.ratio > 380 && comp.ratio < 382);
  assert.deepEqual(computeCompressionRatio(384000, 0), { ratio: 0, savingsPct: 0 });
});

test("snac-core SNR/SI-SDR, residual, waveform bins, resampling, WAV encoding, and synthetic test signals", () => {
  const sig = synthTestSignal("formant", { durationSec: 1.0, sampleRate: SAMPLE_RATE });
  assert.equal(sig.length, SAMPLE_RATE);
  assert.ok(sig.every((v) => Number.isFinite(v)));

  const chord = synthTestSignal("chord", { durationSec: 0.5, sampleRate: SAMPLE_RATE });
  const sweep = synthTestSignal("sweep", { durationSec: 0.5, sampleRate: SAMPLE_RATE });
  assert.equal(chord.length, 12000);
  assert.equal(sweep.length, 12000);

  // Identical signals -> maximal SNR & correlation 1
  const exact = computeSnrAndResidual(sig, sig);
  assert.equal(exact.samples, sig.length);
  assert.equal(exact.snrDb, 96);
  assert.equal(exact.siSdrDb, 96);
  assert.equal(exact.correlation, 1);
  assert.equal(exact.envelopeCorr, 1);
  assert.equal(exact.rmsResidual, 0);

  // Perturbed signal -> exact finite SNR, residual, and 3-band deltas
  const noisy = new Float32Array(sig.length);
  for (let i = 0; i < sig.length; i++) noisy[i] = sig[i] + (i % 2 === 0 ? 0.02 : -0.02);
  const q = computeSnrAndResidual(sig, noisy);
  assert.ok(q.snrDb > 10 && q.snrDb < 40);
  assert.ok(q.siSdrDb > 10 && q.siSdrDb < 40);
  assert.ok(Math.abs(q.residual[0] - (sig[0] - noisy[0])) < 1e-6);
  assert.equal(typeof q.bandDeltaDb.low, "number");
  assert.equal(typeof q.bandDeltaDb.mid, "number");
  assert.equal(typeof q.bandDeltaDb.high, "number");

  // Waveform bins
  const bins = computeWaveformBins(sig, 64);
  assert.equal(bins.length, 64);
  assert.ok(bins.some((b) => b.max > 0.1 && b.min < -0.1));
  assert.equal(computeWaveformBins(new Float32Array(0), 16).length, 16);

  // Linear resampling 24 kHz -> 16 kHz & validation
  const pcm16k = resampleLinear(sig, 24000, 16000);
  assert.equal(pcm16k.length, 16000);
  assert.throws(() => resampleLinear(sig, 0, 16000), /positive/i);
  assert.throws(() => resampleLinear(sig, 24000, -1), /positive/i);

  // WAV encoding sanitizes non-finite values and writes exact 24 kHz header
  const wav = encodeMonoWav(new Float32Array([Number.NaN, Number.POSITIVE_INFINITY, -0.5, 0.5]), 24000);
  assert.equal(wav.byteLength, 44 + 8);
  const dv = new DataView(wav);
  assert.equal(dv.getUint32(24, true), 24000);
  assert.equal(dv.getInt16(44, true), 0);
  assert.equal(dv.getInt16(46, true), 0);
  assert.ok(dv.getInt16(48, true) < -16000);
  assert.ok(dv.getInt16(50, true) > 16000);
});

test("snac-core mutateCodes, crossSpliceCodes, JSON packet serialization/validation, and WER alignment", () => {
  const a = makeSampleCodes(12);
  const b = makeSampleCodes(16);

  // Tier ablation + packet loss + reversal + stutter + quantize + shift stay in [0, 4095] with 1:2:4 alignment
  const m1 = mutateCodes(a, {
    activeTiers: [true, true, false],
    ablationMode: "zero",
    packetLossPct: 25,
    concealMode: "repeat",
    reverseTiers: [false, true, false],
    stutterFactor: 2,
    quantizeStep: 16,
    shiftOffsets: [100, 0, 0],
    seed: 99,
  });
  assert.equal(m1.codes[0].length, 12);
  assert.equal(m1.codes[1].length, 24);
  assert.equal(m1.codes[2].length, 48);
  assert.ok(m1.codes[2].every((v) => v === 0)); // Fine tier muted to 0
  assert.ok(m1.codes.every((tier) => tier.every((v) => Number.isInteger(v) && v >= 0 && v < CODEBOOK_SIZE)));
  assert.ok(m1.droppedFrames > 0);

  // Cross-splice A & B aligns to min coarse length (12) and routes per-tier cleanly
  const spliced = crossSpliceCodes(a, b, ["A", "B", "half"], { splitRatio: 0.5 });
  assert.equal(spliced.coarseFrames, 12);
  assert.deepEqual(Array.from(spliced.codes[0]), Array.from(a[0]));
  assert.deepEqual(Array.from(spliced.codes[1]), Array.from(b[1].subarray(0, 24)));
  assert.equal(spliced.sourceMap[2][0], 0);
  assert.equal(spliced.sourceMap[2][47], 1);

  // JSON packet roundtrip + strict validation
  const packet = serializeTokensJson(a, { inputSamples: 24000, label: "Test clip" });
  const parsed = parseTokensJson(packet);
  assert.equal(parsed.inputSamples, 24000);
  assert.deepEqual(Array.from(parsed.codes[0]), Array.from(a[0]));
  assert.deepEqual(Array.from(parsed.codes[1]), Array.from(a[1]));
  assert.deepEqual(Array.from(parsed.codes[2]), Array.from(a[2]));

  assert.throws(() => parseTokensJson("not-json{"), /Invalid JSON/i);
  assert.throws(
    () => parseTokensJson(JSON.stringify({ tiers: { coarse: [1, 2], mid: [1, 2, 3], fine: [1, 2, 3, 4, 5, 6, 7, 8] } })),
    /1 : 2 : 4/,
  );
  assert.throws(
    () => parseTokensJson(JSON.stringify({ tiers: { coarse: [4096], mid: [0, 0], fine: [0, 0, 0, 0] } })),
    /not a valid integer/i,
  );
  // Strict JSON number validation: reject null, booleans, strings, arrays, objects without coercion
  for (const badVal of [null, true, false, "42", "", [1], {}]) {
    assert.throws(
      () => parseTokensJson(JSON.stringify({ tiers: { coarse: [badVal], mid: [0, 0], fine: [0, 0, 0, 0] } })),
      /not a valid integer/i,
      `Must reject coerced non-number token: ${JSON.stringify(badVal)}`,
    );
  }
  // Bounded packet size: reject packets exceeding MAX_PACKET_COARSE_FRAMES before allocating
  assert.equal(MAX_PACKET_COARSE_FRAMES, 720);
  const tooMany = MAX_PACKET_COARSE_FRAMES + 1;
  assert.throws(
    () =>
      parseTokensJson({
        tiers: {
          coarse: new Array(tooMany).fill(0),
          mid: new Array(tooMany * 2).fill(0),
          fine: new Array(tooMany * 4).fill(0),
        },
      }),
    /exceeds max length/i,
  );
  assert.throws(() => normalizeCodeTiers([[], [], []]), /non-empty/i);

  // WER alignment
  const exactWer = computeWer("And so, my fellow Americans!", "and so my fellow americans");
  assert.equal(exactWer.wer, 0);
  assert.equal(exactWer.matchPct, 100);
  assert.ok(exactWer.ops.every((o) => o.type === "eq"));

  const driftWer = computeWer("ask not what your country can do", "ask what your country can do now");
  assert.equal(driftWer.dels, 1);
  assert.equal(driftWer.ins, 1);
  assert.equal(driftWer.edits, 2);
});

test("SnacEngine enforces coalesced load(), FIFO serialization, error/messageerror/load-error Retry recovery, and immediate-reject dispose()", async () => {
  const { factory, instances } = createFakeWorkerFactory();
  const engine = new SnacEngine({ workerFactory: factory });

  // 1. Coalesced load
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(instances.length, 1);
  assert.equal(instances[0].posted.filter((p) => p.msg.type === "load").length, 1);

  // 2. Worker error tears down worker cleanly so Retry spawns a fresh worker
  instances[0].emit("error", { message: "WASM instantiate failed" });
  await assert.rejects(l1, /WASM instantiate failed/);
  await assert.rejects(l2, /WASM instantiate failed/);
  assert.equal(instances[0].terminated, true);
  assert.equal(engine.worker, null);

  // 3. Load-phase { type: "error" } tears down worker cleanly
  const l3 = engine.load();
  assert.equal(instances.length, 2);
  instances[1].emit("message", { data: { type: "error", message: "Network offline" } });
  await assert.rejects(l3, /Network offline/);
  assert.equal(instances[1].terminated, true);
  assert.equal(engine.worker, null);

  // 4. Retry #2 succeeds on worker #3; stale messages from worker #1 are ignored
  const l4 = engine.load();
  assert.equal(instances.length, 3);
  instances[0].emit("message", { data: { type: "ready", device: "stale" } });
  assert.equal(engine.ready, false);
  instances[2].emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32" } });
  const info = await l4;
  assert.equal(info.device, "wasm");
  assert.equal(info.dtype, "fp32");
  assert.equal(engine.ready, true);

  // 5. Strict FIFO outbound serialization: second encode waits until first resolves
  const req1 = engine.encode(new Float32Array(2048));
  const req2 = engine.encode(new Float32Array(2048));
  const encPosts = () => instances[2].posted.filter((p) => p.msg.type === "encode");
  assert.equal(encPosts().length, 1, "Only 1 in-flight request may be posted to worker at a time");
  const id1 = encPosts()[0].msg.id;
  instances[2].emit("message", { data: { type: "result", op: "encode", id: id1, codes: makeSampleCodes(1) } });
  await req1;
  assert.equal(encPosts().length, 2, "Second queued request pumps immediately after first settles");
  const id2 = encPosts()[1].msg.id;
  instances[2].emit("message", { data: { type: "result", op: "encode", id: id2, codes: makeSampleCodes(1) } });
  await req2;

  // 6. dispose() rejects both in-flight and queued work immediately and sends dispose
  const inf = engine.decode(makeSampleCodes(1));
  const qd = engine.decode(makeSampleCodes(1));
  engine.dispose("Released mid-run");
  await assert.rejects(inf, /Released mid-run/);
  await assert.rejects(qd, /Released mid-run/);
  assert.equal(instances[2].terminated, true);
  assert.equal(engine.worker, null);
  assert.ok(instances[2].posted.some((p) => p.msg.type === "dispose"));
});

test("MoonshineStageClient reuses shared moonshine-asr/worker.js with FIFO queue, error teardown, and dispose()", async () => {
  const { factory, instances } = createFakeWorkerFactory();
  const client = new MoonshineStageClient({ workerFactory: factory });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(instances.length, 1);
  assert.match(instances[0].url, /\/models\/moonshine-asr\/worker\.js$/);
  assert.equal(instances[0].posted.filter((p) => p.msg.type === "load").length, 1);

  // messageerror tears down worker so Retry creates worker #2
  instances[0].emit("messageerror", {});
  await assert.rejects(l1, /deserialization failed/i);
  await assert.rejects(l2, /deserialization failed/i);
  assert.equal(instances[0].terminated, true);

  const l3 = client.load();
  assert.equal(instances.length, 2);
  instances[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await l3;

  // FIFO serialization across two transcribe() calls
  const t1 = client.transcribe(new Float32Array(1600), 0.1);
  const t2 = client.transcribe(new Float32Array(1600), 0.1);
  const runs = () => instances[1].posted.filter((p) => p.msg.type === "run");
  assert.equal(runs().length, 1);
  instances[1].emit("message", { data: { type: "result", id: runs()[0].msg.id, text: "hello", ms: 50 } });
  assert.equal((await t1).text, "hello");
  assert.equal(runs().length, 2);

  client.dispose("Stage 2 released");
  await assert.rejects(t2, /Stage 2 released/);
  assert.equal(instances[1].terminated, true);
  assert.equal(client.worker, null);
});

test("MicRecorder prevents concurrent start() races and stops tracks if cancel() fires during getUserMedia()", async () => {
  const prevNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const prevMR = globalThis.MediaRecorder;
  let resolveGUM = null;
  let stoppedCount = 0;

  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      mediaDevices: {
        getUserMedia: () =>
          new Promise((resolve) => {
            resolveGUM = resolve;
          }),
      },
    },
  });
  globalThis.MediaRecorder = class FakeMediaRecorder {
    start() {}
    addEventListener() {}
  };

  try {
    const rec = new MicRecorder();
    const p1 = rec.start();
    assert.equal(rec.starting, true);
    await assert.rejects(rec.start(), /already starting or active/i);

    // Cancel while getUserMedia is still pending, then resolve getUserMedia -> tracks MUST be stopped
    rec.cancel();
    assert.equal(rec.starting, false);
    resolveGUM({
      getTracks: () => [
        {
          stop() {
            stoppedCount += 1;
          },
        },
      ],
    });
    await assert.rejects(p1, /cancelled/i);
    assert.equal(stoppedCount, 1, "MediaStream track must be stopped when cancelled mid-getUserMedia");
    assert.equal(rec.stream, null);
    assert.equal(rec.active, false);
  } finally {
    if (prevNavDesc) Object.defineProperty(globalThis, "navigator", prevNavDesc);
    else delete globalThis.navigator;
    globalThis.MediaRecorder = prevMR;
  }
});

test("All 5 SNAC 24kHz routes, metadata, Show-the-code slices, and provenance hygiene satisfy repo standards", () => {
  const dir = path.join(ROOT, "models/snac-24khz-audio-codec");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  // Zero bundled media, zero dangling acceptance.json, zero .innerHTML, zero ted.wav / silero-vad/speech.wav
  assert.equal(fs.existsSync(path.join(dir, "acceptance.json")), false, "Must not create dangling acceptance.json");
  for (const f of allFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i,
      `Unexpected bundled media file: ${f}`,
    );
    const content = fs.readFileSync(f, "utf8");
    if (/\.(html|js|mjs)$/i.test(f)) {
      assert.doesNotMatch(content, /\.innerHTML\b/, `Forbidden .innerHTML in ${f}`);
    }
    assert.doesNotMatch(content, /(?:^|[/\s"'`])ted\.wav\b|silero-vad\/speech\.wav/i, `Forbidden unverified clip ref in ${f}`);
  }

  // Worker uses shared TRANSFORMERS_URL (no local version override) and fp32 (never q8)
  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\/web-ai-showcase\/lib\/webai\.js"/);
  assert.doesNotMatch(worker, /@huggingface\/transformers@/);
  assert.match(worker, /wantDtype\s*=\s*"fp32"/);
  assert.match(worker, /dtype:\s*"fp32"/);
  assert.doesNotMatch(worker, /dtype:\s*"q8"/);
  assert.match(worker, /opQueue/);

  // snac.js has zero raw hex literals
  const snacJs = fs.readFileSync(path.join(dir, "snac.js"), "utf8");
  assert.doesNotMatch(snacJs, /#[0-9a-fA-F]{3,8}\b/, "snac.js must use design-system tokens only (no raw hex)");
  assert.match(snacJs, /min-block-size:\s*44px/);

  // Verify all 5 routes
  const routes = [
    "models/snac-24khz-audio-codec/index.html",
    "models/snac-24khz-audio-codec/basics/index.html",
    "models/snac-24khz-audio-codec/practical/index.html",
    "models/snac-24khz-audio-codec/wild/index.html",
    "models/snac-24khz-audio-codec/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/snac-24khz-audio-codec\//);
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/);
    assert.match(html, /<main>/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, new RegExp(`modelId:\\s*"${MODEL_ID.replace("/", "\\/")}"`));
    assert.match(html, /onDispose:/);
    assert.match(html, /revokePendingDownloads/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (no raw hex)`,
      );
    }
  }

  // Verify basics/ Show the code exact complete-function data-lines
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  const coreLines = fs.readFileSync(path.join(dir, "snac-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");

  const coreMatch = basicsHtml.match(
    /data-src="\/web-ai-showcase\/models\/snac-24khz-audio-codec\/snac-core\.mjs"[\s\S]*?data-lines="(\d+)-(\d+)"/,
  );
  assert.ok(coreMatch, "basics/index.html must include Show the code for snac-core.mjs");
  const coreSlice = coreLines.slice(Number(coreMatch[1]) - 1, Number(coreMatch[2])).join("\n");
  assert.match(coreSlice, /^export function computeBitrateStats\(/);
  assert.equal(coreSlice.trimEnd().endsWith("}"), true, "snac-core.mjs slice must end on a complete function boundary");

  const workerMatch = basicsHtml.match(
    /data-src="\/web-ai-showcase\/models\/snac-24khz-audio-codec\/worker\.js"[\s\S]*?data-lines="(\d+)-(\d+)"/,
  );
  assert.ok(workerMatch, "basics/index.html must include Show the code for worker.js");
  const workerSlice = workerLines.slice(Number(workerMatch[1]) - 1, Number(workerMatch[2])).join("\n");
  assert.match(workerSlice, /^async function encodeAudio\(/);
  assert.match(workerSlice, /async function decodeCodes\(/);
  assert.equal(workerSlice.trimEnd().endsWith("}"), true, "worker.js slice must end on a complete function boundary");

  // Validate conformance.json and _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite");

  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");

  // Verify reference clips list contains JFK & LibriSpeech with clear attributions
  assert.ok(REFERENCE_CLIPS.some((c) => c.id === "jfk" && /Public Domain/i.test(c.attribution)));
  assert.ok(REFERENCE_CLIPS.some((c) => c.id === "libri" && /CC BY 4\.0/i.test(c.attribution)));
});
